from __future__ import annotations

"""Dataset adapter for SRH-generated data (flat directory structure).

The SRH simulator outputs data in a flat format:
    srh_generated/{violation}/distances/tree_X_msa_Y.npz
    srh_generated/{violation}/sequences/tree_X_msa_Y.fasta

This adapter presents the same __getitem__ interface as SequencePairDataset
so it works with the existing collate_fn and Trainer.
"""

import hashlib
import logging
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from nde.tokenization.base import Tokenizer

logger = logging.getLogger(__name__)

_FILE_PATTERN = re.compile(r"^tree_(\d+)_msa_(\d+)\.npz$")


class SRHDataset(Dataset):
    """Dataset for SRH-generated flat-directory data.

    Produces the same dict format as SequencePairDataset so the existing
    collate_fn and Trainer work without modification.

    Args:
        data_root: Path to violation directory (e.g. srh_generated/srh_none)
        tree_ids: List of tree IDs to include (e.g. [0, 1, 2, ...])
        tokenizer: Tokenizer instance (CharacterTokenizer)
        max_seq_length: Truncate sequences to this length (None = no truncation)
    """

    def __init__(
        self,
        data_root: str | Path,
        tree_ids: list[int],
        tokenizer: Tokenizer,
        max_seq_length: int | None = None,
        max_distance: float | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.max_distance = max_distance
        self._tree_id_set = set(tree_ids)

        # Per-entry: (tree_id, msa_id, leaf_names, dist_matrix)
        self._msa_entries: list[tuple[int, int, list[str], np.ndarray]] = []
        self._cum_pairs: np.ndarray = np.array([], dtype=np.int64)
        self._total_pairs: int = 0

        # When max_distance is set, store explicit valid pair indices per MSA
        # instead of assuming all upper-triangle pairs are valid.
        self._pair_indices: list[np.ndarray] | None = None

        # Pre-tokenized sequences: (tree_id, msa_id) -> {leaf_name: np.array}
        self._fasta_cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}

        # MSA-level summary statistics: (tree_id, msa_id) -> np.array(5,)
        self._msa_stats: dict[tuple[int, int], np.ndarray] = {}

        # Per-column conservation scores: (tree_id, msa_id) -> np.array(seq_len,)
        self._column_conservation: dict[tuple[int, int], np.ndarray] = {}

        self._build_index()
        self._preload_fasta()
        self._load_or_compute_features()
        filter_str = f", max_distance={self.max_distance}" if self.max_distance else ""
        logger.info(
            f"SRHDataset: {self._total_pairs} pairs from "
            f"{len(self._msa_entries)} MSAs ({len(tree_ids)} trees requested"
            f"{filter_str})"
        )

    def _build_index(self) -> None:
        dist_dir = self.data_root / "distances"
        if not dist_dir.exists():
            raise FileNotFoundError(f"Distances directory not found: {dist_dir}")

        cum = []
        running_total = 0
        pair_indices_list: list[np.ndarray] = [] if self.max_distance is not None else None

        for npz_path in sorted(dist_dir.iterdir()):
            m = _FILE_PATTERN.match(npz_path.name)
            if m is None:
                continue
            tree_id = int(m.group(1))
            msa_id = int(m.group(2))

            if tree_id not in self._tree_id_set:
                continue

            data = np.load(npz_path, allow_pickle=True)
            leaf_names = data["leaf_names"].tolist()
            dist_matrix = data["distances"]

            n = len(leaf_names)
            if n < 2:
                continue

            if self.max_distance is not None:
                # Only keep pairs below the distance threshold
                iu_i, iu_j = np.triu_indices(n, k=1)
                dists = dist_matrix[iu_i, iu_j]
                mask = dists < self.max_distance
                if mask.sum() == 0:
                    continue
                # Store (i, j) pairs as Nx2 array
                valid_pairs = np.column_stack((iu_i[mask], iu_j[mask]))
                n_pairs = len(valid_pairs)
                pair_indices_list.append(valid_pairs)
            else:
                n_pairs = n * (n - 1) // 2

            self._msa_entries.append((tree_id, msa_id, leaf_names, dist_matrix))
            running_total += n_pairs
            cum.append(running_total)

        self._cum_pairs = np.array(cum, dtype=np.int64)
        self._total_pairs = running_total
        self._pair_indices = pair_indices_list

    def _preload_fasta(self) -> None:
        seq_dir = self.data_root / "sequences"
        for tree_id, msa_id, leaf_names, _ in self._msa_entries:
            fasta_path = seq_dir / f"tree_{tree_id}_msa_{msa_id}.fasta"
            seqs = _parse_fasta_all(fasta_path)

            token_dict: dict[str, np.ndarray] = {}
            for name in leaf_names:
                if name not in seqs:
                    logger.warning(f"Leaf {name} not in {fasta_path}")
                    continue
                tokens = self.tokenizer.encode(seqs[name])
                if self.max_seq_length is not None:
                    tokens = tokens[: self.max_seq_length]
                token_dict[name] = np.array(tokens, dtype=np.int32)

            self._fasta_cache[(tree_id, msa_id)] = token_dict
        logger.info(f"Preloaded {len(self._fasta_cache)} FASTA files")

    def _cache_key(self) -> str:
        """Deterministic hash of tree IDs + max_seq_length for cache filename."""
        tree_ids = sorted(self._tree_id_set)
        key_str = f"{tree_ids}_{self.max_seq_length}"
        return hashlib.md5(key_str.encode()).hexdigest()[:12]

    def _load_or_compute_features(self) -> None:
        """Load cached MSA stats + column conservation, or compute and save."""
        import time

        cache_dir = self.data_root / ".feature_cache"
        cache_key = self._cache_key()
        stats_path = cache_dir / f"msa_stats_{cache_key}.npz"
        cons_path = cache_dir / f"col_conservation_{cache_key}.npz"

        # Ordered keys for consistent array indexing
        ordered_keys = list(self._fasta_cache.keys())

        if stats_path.exists() and cons_path.exists():
            t0 = time.time()
            stats_data = np.load(stats_path, allow_pickle=True)
            cons_data = np.load(cons_path, allow_pickle=True)

            # Rebuild dicts from arrays
            keys = [tuple(k) for k in stats_data["keys"]]
            stats_arr = stats_data["values"]
            for i, key in enumerate(keys):
                self._msa_stats[key] = stats_arr[i]

            cons_keys = [tuple(k) for k in cons_data["keys"]]
            for i, key in enumerate(cons_keys):
                self._column_conservation[key] = cons_data[f"v_{i}"]

            logger.info(
                f"Loaded cached features for {len(keys)} MSAs "
                f"from {cache_dir.name}/ in {time.time()-t0:.1f}s"
            )
            return

        # Compute MSA stats
        self._compute_all_msa_stats()
        self._compute_all_column_conservation()

        # Save to cache
        cache_dir.mkdir(parents=True, exist_ok=True)

        # MSA stats: all same shape (5,), can stack
        keys_arr = np.array(ordered_keys, dtype=np.int64)
        stats_arr = np.stack([self._msa_stats[k] for k in ordered_keys])
        np.savez(stats_path, keys=keys_arr, values=stats_arr)

        # Column conservation: variable length, save individually
        cons_dict = {"keys": keys_arr}
        for i, k in enumerate(ordered_keys):
            cons_dict[f"v_{i}"] = self._column_conservation[k]
        np.savez(cons_path, **cons_dict)

        logger.info(f"Saved feature cache to {cache_dir}/")

    def _compute_all_msa_stats(self) -> None:
        """Precompute MSA-level summary statistics for all cached MSAs."""
        import time
        t0 = time.time()
        for i, ((tree_id, msa_id), token_dict) in enumerate(self._fasta_cache.items()):
            self._msa_stats[(tree_id, msa_id)] = _compute_msa_stats(
                list(token_dict.values())
            )
            if (i + 1) % 10000 == 0:
                logger.info(f"  MSA stats: {i+1}/{len(self._fasta_cache)} "
                            f"({time.time()-t0:.0f}s)")
        logger.info(f"Computed MSA stats for {len(self._msa_stats)} MSAs "
                    f"in {time.time()-t0:.1f}s")

    def _compute_all_column_conservation(self) -> None:
        """Precompute per-column conservation scores for all cached MSAs."""
        import time
        t0 = time.time()
        for i, ((tree_id, msa_id), token_dict) in enumerate(self._fasta_cache.items()):
            self._column_conservation[(tree_id, msa_id)] = _compute_column_conservation(
                list(token_dict.values())
            )
            if (i + 1) % 10000 == 0:
                logger.info(f"  Column conservation: {i+1}/{len(self._fasta_cache)} "
                            f"({time.time()-t0:.0f}s)")
        logger.info(f"Computed column conservation for {len(self._column_conservation)} MSAs "
                    f"in {time.time()-t0:.1f}s")

    def _resolve_index(self, idx: int) -> tuple[int, int, int]:
        """Map flat index to (msa_entry_idx, leaf_i, leaf_j).

        When max_distance is None, pairs are enumerated in row-major
        upper-triangle order. When max_distance is set, uses pre-computed
        valid pair indices.
        """
        msa_idx = int(np.searchsorted(self._cum_pairs, idx, side="right"))
        offset = idx - (int(self._cum_pairs[msa_idx - 1]) if msa_idx > 0 else 0)

        if self._pair_indices is not None:
            # Explicit pair list (filtered by max_distance)
            i, j = self._pair_indices[msa_idx][offset]
            return msa_idx, int(i), int(j)

        n = len(self._msa_entries[msa_idx][2])
        # Inverse upper-triangle mapping (row-major order)
        i = int(np.floor((2 * n - 1 - np.sqrt((2 * n - 1) ** 2 - 8 * offset)) / 2))
        j = offset - i * (2 * n - i - 1) // 2 + i + 1
        return msa_idx, i, j

    def __len__(self) -> int:
        return self._total_pairs

    def __getitem__(self, idx: int) -> dict:
        msa_idx, i, j = self._resolve_index(idx)
        tree_id, msa_id, leaf_names, dist_matrix = self._msa_entries[msa_idx]

        name_a = leaf_names[i]
        name_b = leaf_names[j]
        distance = float(dist_matrix[i, j])

        cache = self._fasta_cache[(tree_id, msa_id)]
        # Handle missing leaves (e.g., SRH simulation dropped some taxa)
        if name_a not in cache or name_b not in cache:
            raise KeyError(
                f"Missing leaf in FASTA cache: name_a={name_a!r} "
                f"(present={name_a in cache}), name_b={name_b!r} "
                f"(present={name_b in cache}), "
                f"tree={tree_id}, msa={msa_id}, idx={idx}"
            )
        else:
            tokens_a = cache[name_a]
            tokens_b = cache[name_b]

        msa_stats = self._msa_stats.get(
            (tree_id, msa_id), np.zeros(5, dtype=np.float32)
        )

        # Column conservation: truncate to match token length
        col_cons = self._column_conservation.get(
            (tree_id, msa_id), np.zeros(len(tokens_a), dtype=np.float32)
        )
        col_cons = col_cons[: len(tokens_a)]

        return {
            "tokens_a": torch.from_numpy(tokens_a).long(),
            "tokens_b": torch.from_numpy(tokens_b).long(),
            "length_a": len(tokens_a),
            "length_b": len(tokens_b),
            "distance": distance,
            "tree_id": f"tree_{tree_id}",
            "msa_id": msa_id,
            "cache_stem": f"tree_{tree_id}_msa_{msa_id}",
            "name_a": name_a,
            "name_b": name_b,
            "msa_stats": torch.from_numpy(msa_stats).float(),
            "column_conservation": torch.from_numpy(col_cons).float(),
        }


def _parse_fasta_all(path: Path) -> dict[str, str]:
    """Parse FASTA, keeping ALL sequences (SRH data uses non-taxon names)."""
    sequences: dict[str, str] = {}
    current_name: str | None = None
    current_seq: list[str] = []

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_name is not None:
                    sequences[current_name] = "".join(current_seq)
                current_name = line[1:].strip()
                current_seq = []
            else:
                current_seq.append(line)

    if current_name is not None:
        sequences[current_name] = "".join(current_seq)

    return sequences


def _compute_msa_stats(token_arrays: list[np.ndarray]) -> np.ndarray:
    """Compute MSA-level summary statistics from tokenized sequences.

    Args:
        token_arrays: List of tokenized sequences (all from the same MSA).
            Token IDs: PAD=0, UNK=1, A=2, C=3, G=4, T=5, gap=6.

    Returns:
        np.ndarray of shape (5,):
            [mean_column_entropy, frac_invariant, avg_pairwise_jc,
             n_seqs_normalized, std_pairwise_dist]
    """
    n_seqs = len(token_arrays)
    if n_seqs < 2:
        return np.zeros(5, dtype=np.float32)

    # Pad to same length
    max_len = max(len(t) for t in token_arrays)
    mat = np.zeros((n_seqs, max_len), dtype=np.int32)
    for i, t in enumerate(token_arrays):
        mat[i, :len(t)] = t

    # 1. Column entropy and invariant fraction
    entropies = []
    n_invariant = 0
    for col in range(max_len):
        column = mat[:, col]
        nucs = column[(column >= 2) & (column <= 5)]
        if len(nucs) < 2:
            continue
        counts = np.bincount(nucs, minlength=6)[2:6]
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log2(probs))
        entropies.append(entropy)
        if entropy < 0.01:
            n_invariant += 1

    mean_entropy = float(np.mean(entropies)) if entropies else 0.0
    frac_invariant = n_invariant / len(entropies) if entropies else 0.0

    # 2. Pairwise JC distances
    jc_dists = []
    for i, j in combinations(range(n_seqs), 2):
        a, b = mat[i], mat[j]
        valid = (a >= 2) & (a <= 5) & (b >= 2) & (b <= 5)
        a_v, b_v = a[valid], b[valid]
        L_v = len(a_v)
        if L_v == 0:
            continue
        p = np.sum(a_v != b_v) / L_v
        p_clip = min(p, 0.749)
        jc = -0.75 * np.log(1.0 - 4.0 / 3.0 * p_clip) if p_clip > 0.001 else p_clip
        jc_dists.append(jc)

    avg_jc = float(np.mean(jc_dists)) if jc_dists else 0.0
    std_jc = float(np.std(jc_dists)) if jc_dists else 0.0

    return np.array([
        mean_entropy,
        frac_invariant,
        avg_jc,
        n_seqs / 20.0,
        std_jc,
    ], dtype=np.float32)


def _compute_column_conservation(token_arrays: list[np.ndarray]) -> np.ndarray:
    """Compute per-column conservation score from tokenized MSA sequences.

    Conservation = 1 - entropy / log2(4), where entropy is computed over
    nucleotide tokens (2-5) in each column across all sequences.
    Score of 1.0 = fully conserved, 0.0 = maximum entropy.

    Args:
        token_arrays: List of tokenized sequences (all from the same MSA).
            Token IDs: PAD=0, UNK=1, A=2, C=3, G=4, T=5, gap=6.

    Returns:
        np.ndarray of shape (max_len,) with conservation scores per column.
    """
    n_seqs = len(token_arrays)
    if n_seqs < 2:
        max_len = max((len(t) for t in token_arrays), default=0)
        return np.zeros(max_len, dtype=np.float32)

    max_len = max(len(t) for t in token_arrays)
    mat = np.zeros((n_seqs, max_len), dtype=np.int32)
    for i, t in enumerate(token_arrays):
        mat[i, :len(t)] = t

    log2_4 = np.log2(4.0)
    conservation = np.zeros(max_len, dtype=np.float32)

    for col in range(max_len):
        column = mat[:, col]
        nucs = column[(column >= 2) & (column <= 5)]
        if len(nucs) < 2:
            conservation[col] = 0.0  # no signal = max entropy
            continue
        counts = np.bincount(nucs, minlength=6)[2:6]
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log2(probs))
        conservation[col] = 1.0 - entropy / log2_4

    return conservation


def get_srh_splits(
    data_root: str | Path,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> dict[str, list[int]]:
    """Deterministic train/val/test split by tree_id for SRH data.

    Scans the distances/ directory to find all unique tree IDs,
    then splits them.

    Returns:
        Dict with 'train', 'val', 'test' keys mapping to lists of int tree IDs.
    """
    import random

    dist_dir = Path(data_root) / "distances"
    tree_ids = set()
    for p in dist_dir.iterdir():
        m = _FILE_PATTERN.match(p.name)
        if m:
            tree_ids.add(int(m.group(1)))

    tree_ids_sorted = sorted(tree_ids)
    rng = random.Random(seed)
    rng.shuffle(tree_ids_sorted)

    n = len(tree_ids_sorted)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    return {
        "train": tree_ids_sorted[:n_train],
        "val": tree_ids_sorted[n_train : n_train + n_val],
        "test": tree_ids_sorted[n_train + n_val :],
    }
