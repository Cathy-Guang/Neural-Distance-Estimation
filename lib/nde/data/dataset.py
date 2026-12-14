from __future__ import annotations

"""PyTorch dataset for sequence pair distance estimation."""

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from nde.data.fasta import parse_fasta
from nde.tokenization.base import Tokenizer

logger = logging.getLogger(__name__)


def _scan_fasta_headers(path: Path) -> set[str]:
    """Quickly scan FASTA headers to get available sequence names."""
    names: set[str] = set()
    if not path.exists():
        return names
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                name = line[1:].strip()
                if name.startswith("taxon"):
                    names.add(name)
    return names


def _filter_consistent_lengths(path: Path, names: set[str]) -> set[str]:
    """Return only sequences whose length matches the majority alignment length.

    Some aligned FASTA files contain a small number of sequences (~0.1%)
    with lengths that differ from the rest of the alignment. These are
    excluded to avoid shape mismatches in pairwise operations.
    """
    lengths: dict[str, int] = {}
    current_name: str | None = None
    current_len = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_name is not None and current_name in names:
                    lengths[current_name] = current_len
                current_name = line[1:].strip()
                current_len = 0
            else:
                current_len += len(line)
    if current_name is not None and current_name in names:
        lengths[current_name] = current_len

    if not lengths:
        return names

    # Find majority length
    len_counts: dict[int, int] = {}
    for l in lengths.values():
        len_counts[l] = len_counts.get(l, 0) + 1
    majority_len = max(len_counts, key=len_counts.get)

    return {name for name, l in lengths.items() if l == majority_len}


class SequencePairDataset(Dataset):
    """Dataset yielding (tokens_a, tokens_b, distance, metadata) tuples.

    Uses a compact hierarchical index: per-MSA metadata with cumulative
    pair counts, resolving (leaf_i, leaf_j) at access time via the
    upper-triangle mapping. This avoids materializing all C(n,2) pairs
    per MSA, reducing memory from ~35GB to ~100MB for large datasets.

    Supports both original cache format (``msa_N.npz``) and filtered
    cache format (``msa_N_gK.npz`` with ``source_msa_id`` metadata).
    """

    def __init__(
        self,
        data_dir: str | Path,
        cache_dir: str | Path,
        tree_ids: list[str],
        tokenizer: Tokenizer,
        input_type: str = "aligned",
        num_msa: int = 5,
        max_seq_length: int | None = None,
        lru_cache_size: int = 500,  # kept for API compat, no longer used
    ) -> None:
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir)
        self.tokenizer = tokenizer
        self.input_type = input_type
        self.max_seq_length = max_seq_length

        # Per-entry metadata: (tree_id, source_msa_id, cache_stem, leaf_names, dist_matrix)
        self._msa_entries: list[tuple[str, int, str, list[str], np.ndarray]] = []
        # Cumulative pair counts for O(log n) index lookup
        self._cum_pairs: np.ndarray = np.array([], dtype=np.int64)
        self._total_pairs: int = 0

        self._build_index(tree_ids, num_msa)

        # Preload all FASTA sequences into memory (~200MB for 3K MSAs).
        # This avoids per-worker disk I/O during training and is inherited
        # by DataLoader workers via fork (copy-on-write).
        self._fasta_cache: dict[tuple[str, int], dict[str, str]] = {}
        self._preload_fasta()

        logger.info(f"Dataset: {self._total_pairs} pairs from {len(tree_ids)} trees")

    @staticmethod
    def _discover_cache_entries(
        cache_dir: Path, tree_id: str, num_msa: int,
    ) -> list[tuple[Path, int, str]]:
        """Discover cache entries for a tree.

        Returns list of ``(path, source_msa_id, cache_stem)`` tuples.
        Supports both original (``msa_N.npz``) and filtered
        (``msa_N_gK.npz``) formats.
        """
        tree_dir = cache_dir / tree_id
        if not tree_dir.exists():
            return []

        entries: list[tuple[Path, int, str]] = []

        # Check for group-filtered files (msa_N_gK.npz)
        group_files = sorted(tree_dir.glob("msa_*_g*.npz"))
        if group_files:
            for p in group_files:
                # Parse source_msa_id: msa_3_g1.npz -> 3
                source_msa_id = int(p.stem.split("_")[1])
                entries.append((p, source_msa_id, p.stem))
        else:
            # Original format (msa_N.npz)
            for msa_id in range(num_msa):
                p = tree_dir / f"msa_{msa_id}.npz"
                if p.exists():
                    entries.append((p, msa_id, p.stem))

        return entries

    def _build_index(self, tree_ids: list[str], num_msa: int) -> None:
        skipped = 0
        misaligned_seqs = 0
        cum = []
        running_total = 0
        uses_aligned = self.input_type in ("aligned", "pairwise_aligned")

        for tree_id in tree_ids:
            for cache_path, source_msa_id, cache_stem in self._discover_cache_entries(
                self.cache_dir, tree_id, num_msa,
            ):
                # Validate against FASTA headers to avoid KeyErrors at runtime
                fasta_name = "msa.fasta" if uses_aligned else "msa.unaligned.fasta"
                fasta_path = self.data_dir / tree_id / f"msa_{source_msa_id}" / fasta_name
                available = _scan_fasta_headers(fasta_path)
                if not available:
                    skipped += 1
                    continue

                # For aligned inputs, exclude sequences with inconsistent lengths
                if uses_aligned:
                    available = _filter_consistent_lengths(fasta_path, available)
                    n_excluded = 0  # counted below

                data = np.load(cache_path, allow_pickle=True)
                leaf_names = data["leaf_names"].tolist()
                dist_matrix = data["distances"]
                # Filter to leaves present in FASTA
                valid_mask = [name in available for name in leaf_names]
                valid_names = [n for n, v in zip(leaf_names, valid_mask) if v]
                if len(valid_names) < 2:
                    continue
                if uses_aligned:
                    n_excluded = sum(1 for v in valid_mask if not v)
                    misaligned_seqs += n_excluded
                valid_idx = [i for i, v in enumerate(valid_mask) if v]
                # Extract sub-matrix for valid leaves only
                sub_matrix = dist_matrix[np.ix_(valid_idx, valid_idx)]

                n = len(valid_names)
                n_pairs = n * (n - 1) // 2
                self._msa_entries.append((tree_id, source_msa_id, cache_stem, valid_names, sub_matrix))
                running_total += n_pairs
                cum.append(running_total)

        self._cum_pairs = np.array(cum, dtype=np.int64)
        self._total_pairs = running_total
        if skipped:
            logger.warning(f"Skipped {skipped} MSAs with empty/missing FASTA files")
        if misaligned_seqs:
            logger.warning(f"Excluded {misaligned_seqs} sequences with inconsistent alignment lengths")

    def _preload_fasta(self) -> None:
        """Load all FASTA files and pre-tokenize sequences.

        Stores pre-truncated token arrays keyed by (tree_id, msa_id, leaf_name).
        Eliminates all disk I/O and tokenization from the training hot path.

        For ``pairwise_aligned`` input, stores raw aligned sequences as byte
        arrays (uint8) so that per-pair double-gap column removal can be done
        efficiently at access time.
        """
        is_pairwise = self.input_type == "pairwise_aligned"
        fasta_name = "msa.fasta" if self.input_type in ("aligned", "pairwise_aligned") else "msa.unaligned.fasta"
        loaded: dict[tuple[str, int], dict[str, str]] = {}
        for tree_id, msa_id, _, _, _ in self._msa_entries:
            key = (tree_id, msa_id)
            if key not in loaded:
                path = self.data_dir / tree_id / f"msa_{msa_id}" / fasta_name
                loaded[key] = parse_fasta(path)

        for (tree_id, msa_id), seqs in loaded.items():
            if is_pairwise:
                # Store as byte arrays for efficient per-pair gap masking
                byte_dict: dict[str, np.ndarray] = {}
                for name, seq in seqs.items():
                    byte_dict[name] = np.frombuffer(
                        seq.upper().encode("ascii"), dtype=np.uint8,
                    ).copy()  # copy so array is writable/independent
                self._fasta_cache[(tree_id, msa_id)] = byte_dict
            else:
                # Pre-tokenize and store as numpy arrays
                token_dict: dict[str, np.ndarray] = {}
                for name, seq in seqs.items():
                    tokens = self.tokenizer.encode(seq)
                    if self.max_seq_length is not None:
                        tokens = tokens[:self.max_seq_length]
                    token_dict[name] = np.array(tokens, dtype=np.int32)
                self._fasta_cache[(tree_id, msa_id)] = token_dict
        logger.info(f"Preloaded and tokenized {len(self._fasta_cache)} FASTA files")

    def _resolve_index(self, idx: int) -> tuple[int, int, int]:
        """Map a flat index to (msa_entry_index, leaf_i, leaf_j)."""
        msa_idx = int(np.searchsorted(self._cum_pairs, idx, side="right"))
        offset = idx - (int(self._cum_pairs[msa_idx - 1]) if msa_idx > 0 else 0)
        # Map linear offset to upper-triangle (i, j) where i < j
        n = len(self._msa_entries[msa_idx][3])
        # Inverse upper-triangle mapping (row-major order)
        i = int(np.floor((2 * n - 1 - np.sqrt((2 * n - 1) ** 2 - 8 * offset)) / 2))
        j = offset - i * (2 * n - i - 1) // 2 + i + 1
        return msa_idx, i, j

    def __len__(self) -> int:
        return self._total_pairs

    def __getitem__(self, idx: int) -> dict:
        msa_idx, i, j = self._resolve_index(idx)
        tree_id, msa_id, cache_stem, leaf_names, dist_matrix = self._msa_entries[msa_idx]

        name_a = leaf_names[i]
        name_b = leaf_names[j]
        distance = float(dist_matrix[i, j])

        cache = self._fasta_cache[(tree_id, msa_id)]

        if self.input_type == "pairwise_aligned":
            # On-the-fly: remove columns where both sequences have gaps
            bytes_a = cache[name_a]
            bytes_b = cache[name_b]
            gap = ord("-")
            keep = ~((bytes_a == gap) & (bytes_b == gap))
            filtered_a = bytes_a[keep].tobytes().decode("ascii")
            filtered_b = bytes_b[keep].tobytes().decode("ascii")
            tok_a = self.tokenizer.encode(filtered_a)
            tok_b = self.tokenizer.encode(filtered_b)
            if self.max_seq_length is not None:
                tok_a = tok_a[:self.max_seq_length]
                tok_b = tok_b[:self.max_seq_length]
            tokens_a = np.array(tok_a, dtype=np.int32)
            tokens_b = np.array(tok_b, dtype=np.int32)
        else:
            tokens_a = cache[name_a]
            tokens_b = cache[name_b]

        return {
            "tokens_a": torch.from_numpy(tokens_a).long(),
            "tokens_b": torch.from_numpy(tokens_b).long(),
            "length_a": len(tokens_a),
            "length_b": len(tokens_b),
            "distance": distance,
            "tree_id": tree_id,
            "msa_id": msa_id,
            "cache_stem": cache_stem,
            "name_a": name_a,
            "name_b": name_b,
        }
