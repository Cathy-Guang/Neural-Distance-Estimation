#!/usr/bin/env python3
"""Convergence-rate study: estimator quality as a function of alignment length.

For each pair (s_a, s_b) in the dataset:
  - Compute the reference distance (full-length IQ-TREE for biological data,
    tree distance for simulated simulated).
  - For each subsample length L in {100, 200, 500, 1000, 2000, 5000}:
    - For each rep r in {0, ..., n_reps - 1}:
      - Subsample the pair to L columns (random columns, default).
      - Estimate distance with each method (JC, Model Z variants).
  - Save (pair_id, L, rep, method, est, ref) records.

Output: one JSONL of per-record estimates + summary CSV per (method, L).

Methods supported:
  - jc           : closed-form Jukes-Cantor on subsampled pair
  - model_z      : trained ColumnWisePairEncoder, requires --checkpoint
  - jc_pdiff     : raw mismatch fraction (no JC correction; for reference)

Datasets supported:
  -           : simulated simulated test split (ground truth = tree distance)
  - orthomam     : OrthoMaM real data (ref = pre-cached IQ-TREE GTR+Gamma)
  - onekite      : 1KITE real data (ref = pre-cached IQ-TREE GTR+Gamma)

Usage
-----
  # Smoke test on 5 OrthoMaM genes
  python evaluation/convergence_rate_study.py \
      --dataset orthomam \
      --orthomam-fasta-dir outputs/real_data_validation/a42_orthomam/orthomam_subsampled \
      --orthomam-iqtree-cache outputs/real_data_validation/iqtree_cache/orthomam \
      --max-genes 5 \
      --lengths 100 500 2000 \
      --n-reps 3 \
      --methods jc \
      --output outputs/convergence/smoke.jsonl

  # Full simulated test run (JC only — fast)
  python evaluation/convergence_rate_study.py \
      --dataset gtr \
      --gtr-data-dir data/simulation_data \
      --gtr-cache-dir data/cache_filtered_2.0 \
      --gtr-splits data/cache_filtered_2.0/splits.json \
      --gtr-split test \
      --lengths 100 200 500 1000 2000 5000 \
      --n-reps 20 \
      --methods jc \
      --output outputs/convergence/jc.jsonl

  # Adding Model Z (cluster)
  python evaluation/convergence_rate_study.py \
      --dataset orthomam ... \
      --methods jc model_z_v3_binbal model_z_v3_combined_mre \
      --model-z-v3-binbal-checkpoint .../wt_avg_v3_binbal/best_model.pt \
      --model-z-v3-combined-mre-checkpoint .../wt_avg_v3_combined_mre/best_model.pt \
      --gpu 1
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Iterator

import numpy as np

# Path setup — import nde from src/ regardless of cwd
_THIS = Path(__file__).resolve()
_PROJECT_ROOT = _THIS.parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT))
# Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
import os as _os, sys as _sys
_bundle = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
    _bundle = _os.path.dirname(_bundle)
for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# FASTA + JSON loaders
# ─────────────────────────────────────────────────────────────────────

def parse_fasta(path: Path) -> dict[str, str]:
    """Parse FASTA. Returns dict[name -> sequence].

    Tolerant of empty headers and blank lines.
    """
    seqs: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None and chunks:
                    seqs[name] = "".join(chunks)
                header = line[1:].strip()
                # Some FASTAs have ">" alone (e.g. "> some name") — fall back to whole header
                tokens = header.split()
                name = tokens[0] if tokens else None
                chunks = []
            else:
                if name is None:
                    continue  # orphaned sequence line, skip
                chunks.append(line)
    if name is not None and chunks:
        seqs[name] = "".join(chunks)
    return seqs


def load_iqtree_distances(cache_path: Path) -> dict[tuple[str, str], float]:
    """Load pairwise distances from IQ-TREE cache JSON. Keys: (taxon1, taxon2) sorted."""
    with open(cache_path) as f:
        data = json.load(f)
    out: dict[tuple[str, str], float] = {}
    for k, v in data["distances"].items():
        a, b = k.split("|||")
        key = (a, b) if a < b else (b, a)
        out[key] = float(v)
    return out


# ─────────────────────────────────────────────────────────────────────
# Dataset iterators — yield Pair dicts
# ─────────────────────────────────────────────────────────────────────

class Pair:
    """Single pair to evaluate."""
    __slots__ = ("pair_id", "msa_id", "name_a", "name_b", "seq_a", "seq_b", "ref_distance", "n_taxa")

    def __init__(self, pair_id, msa_id, name_a, name_b, seq_a, seq_b, ref_distance, n_taxa):
        self.pair_id = pair_id
        self.msa_id = msa_id
        self.name_a = name_a
        self.name_b = name_b
        self.seq_a = seq_a
        self.seq_b = seq_b
        self.ref_distance = ref_distance
        self.n_taxa = n_taxa


def iter_orthomam(
    fasta_dir: Path,
    iqtree_cache_dir: Path,
    max_genes: int | None = None,
    pairs_per_msa: int | None = None,
    rng: np.random.Generator | None = None,
) -> Iterator[Pair]:
    """Iterate OrthoMaM (gene_id_n{taxa}) pairs."""
    fasta_files = sorted(fasta_dir.glob("*.fasta"))
    if max_genes:
        fasta_files = fasta_files[:max_genes]
    for fasta_path in fasta_files:
        gene_msa = fasta_path.stem  # e.g. "10000_n12"
        cache_path = iqtree_cache_dir / f"{gene_msa}.json"
        if not cache_path.exists():
            logger.warning(f"No IQ-TREE cache for {gene_msa}; skipping")
            continue
        seqs = parse_fasta(fasta_path)
        ref_dists = load_iqtree_distances(cache_path)
        names = sorted(seqs.keys())
        n_taxa = len(names)
        all_pairs = list(combinations(names, 2))
        if pairs_per_msa and len(all_pairs) > pairs_per_msa:
            assert rng is not None
            idx = rng.choice(len(all_pairs), pairs_per_msa, replace=False)
            all_pairs = [all_pairs[i] for i in idx]
        for a, b in all_pairs:
            key = (a, b) if a < b else (b, a)
            if key not in ref_dists:
                continue
            yield Pair(
                pair_id=f"{gene_msa}__{a}__{b}",
                msa_id=gene_msa,
                name_a=a, name_b=b,
                seq_a=seqs[a], seq_b=seqs[b],
                ref_distance=ref_dists[key],
                n_taxa=n_taxa,
            )


def iter_onekite(*args, **kwargs):
    """1KITE iterator — same format as OrthoMaM (just different filenames)."""
    return iter_orthomam(*args, **kwargs)


def iter_gtr(
    data_dir: Path,
    cache_dir: Path,
    tree_ids: list[str],
    pairs_per_msa: int | None = None,
    msas_per_tree: int = 5,
    rng: np.random.Generator | None = None,
) -> Iterator[Pair]:
    """Iterate simulated simulated pairs.

    Sequence: data_dir/{tree_id}/msa_{N}/msa.fasta
    Distance: cache_dir/{tree_id}/msa_{N}.npz (leaf_names + distances)
    """
    for tree_id in tree_ids:
        tree_cache = cache_dir / tree_id
        if not tree_cache.exists():
            continue
        npz_files = sorted(tree_cache.glob("msa_*.npz"))[:msas_per_tree]
        for npz_path in npz_files:
            stem = npz_path.stem  # e.g. "msa_0" or "msa_0_g1"
            msa_id = int(stem.split("_")[1])
            fasta_path = data_dir / tree_id / f"msa_{msa_id}" / "msa.fasta"
            if not fasta_path.exists():
                continue
            data = np.load(npz_path, allow_pickle=True)
            leaf_names = data["leaf_names"].tolist()
            dist_matrix = data["distances"]
            seqs = parse_fasta(fasta_path)
            valid_names = [n for n in leaf_names if n in seqs]
            if len(valid_names) < 2:
                continue
            valid_idx = [leaf_names.index(n) for n in valid_names]
            n_taxa = len(valid_names)
            all_pairs = [(i, j) for i in range(n_taxa) for j in range(i + 1, n_taxa)]
            if pairs_per_msa and len(all_pairs) > pairs_per_msa:
                assert rng is not None
                idx = rng.choice(len(all_pairs), pairs_per_msa, replace=False)
                all_pairs = [all_pairs[i] for i in idx]
            for i, j in all_pairs:
                a, b = valid_names[i], valid_names[j]
                d_true = float(dist_matrix[valid_idx[i], valid_idx[j]])
                yield Pair(
                    pair_id=f"{tree_id}__{stem}__{a}__{b}",
                    msa_id=f"{tree_id}__{stem}",
                    name_a=a, name_b=b,
                    seq_a=seqs[a], seq_b=seqs[b],
                    ref_distance=d_true,
                    n_taxa=n_taxa,
                )


# ─────────────────────────────────────────────────────────────────────
# Subsampling
# ─────────────────────────────────────────────────────────────────────

def subsample_random(seq_a: str, seq_b: str, L: int, rng: np.random.Generator) -> tuple[str, str]:
    """Sample L columns uniformly without replacement (or all if L >= length)."""
    n = min(len(seq_a), len(seq_b))
    if L >= n:
        return seq_a[:n], seq_b[:n]
    idx = np.sort(rng.choice(n, L, replace=False))
    a_chars = np.frombuffer(seq_a[:n].encode("ascii"), dtype=np.uint8)
    b_chars = np.frombuffer(seq_b[:n].encode("ascii"), dtype=np.uint8)
    return a_chars[idx].tobytes().decode("ascii"), b_chars[idx].tobytes().decode("ascii")


def subsample_contiguous(seq_a: str, seq_b: str, L: int, start: int) -> tuple[str, str]:
    n = min(len(seq_a), len(seq_b))
    if L >= n:
        return seq_a[:n], seq_b[:n]
    if start + L > n:
        start = n - L
    return seq_a[start:start + L], seq_b[start:start + L]


# ─────────────────────────────────────────────────────────────────────
# Estimators
# ─────────────────────────────────────────────────────────────────────

def jc_distance(seq_a: str, seq_b: str, sat_clip: float = 5.0,
                sat_epsilon: float = 0.001) -> tuple[float, float]:
    """JC distance + raw p-distance. Returns (d_jc, p).

    Saturation handling: the JC formula d = -0.75 * log(1 - 4/3 * p) has a
    pole at p = 0.75. Previous behaviour returned NaN, which silently
    DROPPED saturated pairs from the JC eval while neural methods were
    still asked to predict on them — biasing comparisons on high-divergence
    corpora (1KITE in particular). We now CLIP instead: any p >= (0.75 -
    sat_epsilon) returns d = sat_clip. The default sat_clip = 5.0 is well
    beyond the 1KITE 99th-percentile distance (~3.3) and matches the
    saturation-distance convention used by IQ-TREE's saturation flag.

    Args:
        seq_a, seq_b: aligned nucleotide strings of equal length.
        sat_clip: distance value to return when p is saturated. Default 5.0.
        sat_epsilon: how close to p=0.75 triggers the clip. Default 0.001.

    Returns:
        (d_jc, p) — d_jc is in substitutions/site units; p is the raw
        mismatch fraction.
    """
    a = np.frombuffer(seq_a.upper().encode("ascii"), dtype=np.uint8)
    b = np.frombuffer(seq_b.upper().encode("ascii"), dtype=np.uint8)
    nuc = np.array([ord("A"), ord("C"), ord("G"), ord("T")], dtype=np.uint8)
    valid = np.isin(a, nuc) & np.isin(b, nuc)
    if valid.sum() == 0:
        return float("nan"), float("nan")
    p = float((a[valid] != b[valid]).sum()) / valid.sum()
    if p >= 0.75 - sat_epsilon:
        return float(sat_clip), float(p)  # clipped (was NaN before — biased eval)
    if p == 0:
        return 0.0, 0.0
    d_jc = -0.75 * np.log(1.0 - 4.0 / 3.0 * p)
    return float(d_jc), float(p)


class ModelZEstimator:
    """Wraps a Model Z checkpoint for batched pair-distance prediction.

    Architecture is auto-inferred from the checkpoint's distance_head.0.weight
    shape: input dim = 128 (d_model) + n_aux_features.
    """

    def __init__(self, checkpoint_path: Path, device: str = "cpu", n_aux_features: int | None = None):
        import torch
        from pair_model.architectures.pair_encoder import build_pair_encoder
        from nde.tokenization.character import CharacterTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = CharacterTokenizer()
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

        # Auto-infer n_aux_features if not given: the head's first layer takes
        # (d_model + n_aux_features) -> head_hidden[0]
        if n_aux_features is None:
            head_w = state.get("encoder.distance_head.0.weight")
            if head_w is None:
                raise ValueError("checkpoint missing encoder.distance_head.0.weight")
            in_dim = head_w.shape[1]
            n_aux_features = max(in_dim - 128, 0)
            logger.info(f"Auto-inferred n_aux_features={n_aux_features} from head shape {head_w.shape}")
        self.n_aux_features = n_aux_features

        self.model = build_pair_encoder(
            vocab_size=self.tokenizer.vocab_size,
            d_model=128, n_heads=4, n_layers=3, d_ff=512,
            dropout=0.1, max_seq_len=2000,
            symmetry_strategy="weight_tying", aggregation="avg",
            head_hidden_dims=[256, 128],
            wrap_for_compatibility=True,
            output_activation="softplus",
            n_aux_features=n_aux_features,
        ).to(device).eval()
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            logger.warning(f"Missing keys when loading {checkpoint_path}: {len(missing)}")
        if unexpected:
            logger.warning(f"Unexpected keys when loading {checkpoint_path}: {len(unexpected)}")

    @staticmethod
    def _msa_stats_default():
        # 5 MSA stats: mean entropy, frac invariant, avg pairwise JC, n_seqs/20, std JC
        # When evaluating on subsamples, we don't have meaningful MSA-level stats,
        # so we pass zeros. The model has been trained with these features so they
        # should be present, but zero is a reasonable "uninformative" default.
        return np.zeros(5, dtype=np.float32)

    def estimate_batch(self, pairs: list[tuple[str, str]], batch_size: int = 64) -> list[float]:
        """Predict distance for a list of (seq_a, seq_b) pairs."""
        torch = self.torch
        out: list[float] = []
        # Training-time preprocessing replaces ambiguous
        # bases (N) with gap (-) before tokenisation; reproduce that here so
        # neural inference does not see an <UNK> token the model never trained on.
        def _normalize(s: str) -> str:
            return s.replace("N", "-").replace("n", "-")
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            tok_a = [self.tokenizer.encode(_normalize(s)) for s, _ in chunk]
            tok_b = [self.tokenizer.encode(_normalize(s)) for _, s in chunk]
            len_a = [len(t) for t in tok_a]
            len_b = [len(t) for t in tok_b]
            max_len = max(max(len_a), max(len_b))
            B = len(chunk)
            seq_a = torch.zeros(B, max_len, dtype=torch.long)
            seq_b = torch.zeros(B, max_len, dtype=torch.long)
            for i, t in enumerate(tok_a):
                seq_a[i, :len(t)] = torch.tensor(t)
            for i, t in enumerate(tok_b):
                seq_b[i, :len(t)] = torch.tensor(t)
            seq_a = seq_a.to(self.device)
            seq_b = seq_b.to(self.device)
            la = torch.tensor(len_a, device=self.device)
            lb = torch.tensor(len_b, device=self.device)
            # Pass MSA stats only if model expects them; otherwise rely on
            # PairEncoderWrapper to compute aux features from raw tokens.
            kwargs = {}
            if self.n_aux_features >= 13:
                kwargs["msa_stats"] = torch.zeros(B, 5, device=self.device)
            with torch.no_grad():
                preds = self.model(seq_a, seq_b, la, lb, **kwargs).cpu().numpy()
            out.extend(float(p) for p in preds)
        return out


# ─────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)

    # ── Build pair iterator ──
    if args.dataset == "orthomam":
        pair_iter = iter_orthomam(
            fasta_dir=Path(args.orthomam_fasta_dir),
            iqtree_cache_dir=Path(args.orthomam_iqtree_cache),
            max_genes=args.max_genes,
            pairs_per_msa=args.pairs_per_msa,
            rng=rng,
        )
    elif args.dataset == "onekite":
        pair_iter = iter_onekite(
            fasta_dir=Path(args.onekite_fasta_dir),
            iqtree_cache_dir=Path(args.onekite_iqtree_cache),
            max_genes=args.max_genes,
            pairs_per_msa=args.pairs_per_msa,
            rng=rng,
        )
    elif args.dataset == "gtr":
        with open(args.gtr_splits) as f:
            splits = json.load(f)
        tree_ids = splits[args.gtr_split]
        if args.max_genes:
            tree_ids = tree_ids[:args.max_genes]
        pair_iter = iter_gtr(
            data_dir=Path(args.gtr_data_dir),
            cache_dir=Path(args.gtr_cache_dir),
            tree_ids=tree_ids,
            pairs_per_msa=args.pairs_per_msa,
            rng=rng,
        )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # ── Build estimators ──
    estimators: dict[str, ModelZEstimator] = {}
    if "model_z_v3_binbal" in args.methods:
        path = args.model_z_v3_binbal_checkpoint
        if not path:
            raise ValueError("--model-z-v3-binbal-checkpoint required")
        logger.info(f"Loading Model Z v3_binbal from {path}")
        estimators["model_z_v3_binbal"] = ModelZEstimator(Path(path), device=f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu")
    if "model_z_v3_combined_mre" in args.methods:
        path = args.model_z_v3_combined_mre_checkpoint
        if not path:
            raise ValueError("--model-z-v3-combined-mre-checkpoint required")
        logger.info(f"Loading Model Z v3_combined_mre from {path}")
        estimators["model_z_v3_combined_mre"] = ModelZEstimator(Path(path), device=f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu")

    # ── Materialize pairs (so we can iterate L × rep × method) ──
    pairs = list(pair_iter)
    logger.info(f"Loaded {len(pairs)} pairs from dataset={args.dataset}")
    if not pairs:
        raise RuntimeError("No pairs loaded; check paths")

    # ── Output ──
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_records = 0

    with open(out_path, "w") as fout:
        for L in args.lengths:
            for rep in range(args.n_reps):
                t0 = time.time()
                # Subsample all pairs at this (L, rep)
                rep_seed = args.seed * 10000 + L * 100 + rep
                rep_rng = np.random.default_rng(rep_seed)
                subsampled = []
                for p in pairs:
                    sa, sb = subsample_random(p.seq_a, p.seq_b, L, rep_rng)
                    subsampled.append((p, sa, sb))

                # ── JC ──
                if "jc" in args.methods:
                    for p, sa, sb in subsampled:
                        d, raw_p = jc_distance(sa, sb)
                        fout.write(json.dumps({
                            "pair_id": p.pair_id,
                            "msa_id": p.msa_id,
                            "n_taxa": p.n_taxa,
                            "L": L, "rep": rep,
                            "method": "jc",
                            "est": d if not np.isnan(d) else None,
                            "raw_p": raw_p if not np.isnan(raw_p) else None,
                            "ref": p.ref_distance,
                            "saturated": bool(np.isnan(d)),
                        }) + "\n")
                        n_records += 1

                # ── Model Z variants ──
                for method_name, est in estimators.items():
                    batch_pairs = [(sa, sb) for _, sa, sb in subsampled]
                    preds = est.estimate_batch(batch_pairs, batch_size=args.batch_size)
                    for (p, _, _), pred in zip(subsampled, preds):
                        fout.write(json.dumps({
                            "pair_id": p.pair_id,
                            "msa_id": p.msa_id,
                            "n_taxa": p.n_taxa,
                            "L": L, "rep": rep,
                            "method": method_name,
                            "est": float(pred),
                            "raw_p": None,
                            "ref": p.ref_distance,
                            "saturated": False,
                        }) + "\n")
                        n_records += 1

                elapsed = time.time() - t0
                logger.info(f"L={L} rep={rep} : {len(subsampled)} pairs × {len(args.methods)} methods in {elapsed:.1f}s")

    logger.info(f"Wrote {n_records} records to {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convergence-rate study")
    p.add_argument("--dataset", type=str, required=True, choices=["gtr", "orthomam", "onekite"])
    p.add_argument("--lengths", type=int, nargs="+", default=[100, 200, 500, 1000, 2000, 5000])
    p.add_argument("--n-reps", type=int, default=20)
    p.add_argument("--methods", type=str, nargs="+", default=["jc"],
                   choices=["jc", "model_z_v3_binbal", "model_z_v3_combined_mre"])
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-genes", type=int, default=None)
    p.add_argument("--pairs-per-msa", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gpu", type=int, default=-1, help="GPU index, -1 for CPU")
    # Dataset-specific
    p.add_argument("--orthomam-fasta-dir", type=str, default=None)
    p.add_argument("--orthomam-iqtree-cache", type=str, default=None)
    p.add_argument("--onekite-fasta-dir", type=str, default=None)
    p.add_argument("--onekite-iqtree-cache", type=str, default=None)
    p.add_argument("--gtr-data-dir", type=str, default=None)
    p.add_argument("--gtr-cache-dir", type=str, default=None)
    p.add_argument("--gtr-splits", type=str, default=None)
    p.add_argument("--gtr-split", type=str, default="test")
    # Model Z checkpoints
    p.add_argument("--model-z-v3-binbal-checkpoint", type=str, default=None)
    p.add_argument("--model-z-v3-combined-mre-checkpoint", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    run(args)
