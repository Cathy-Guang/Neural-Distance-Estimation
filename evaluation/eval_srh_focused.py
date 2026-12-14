#!/usr/bin/env python3
"""Focused SRH evaluation: JC + Model Z on each violation condition.

Self-contained: builds the model directly, without importing the training
entry point. Reuses the ModelZEstimator and jc_distance helpers.

Data layout expected (output of generate_srh_focused.py):
  srh-data-dir/
    {condition}/
      gamma_{γ}/
        distances/tree_X_msa_Y.npz   # leaf_names + distances matrix
        sequences/tree_X_msa_Y.fasta # leaf sequences

For each (condition, model, pair):
  - Compute JC distance from sequence pair
  - Compute Model Z distance via the trained checkpoint
  - Compare to ground-truth distance from the npz file

Output JSON per condition: Pearson r, Spearman ρ, MSE, MAE, MRE, n_pairs, n_saturated.

Usage:
  CUDA_VISIBLE_DEVICES=1 python3 evaluation/eval_srh_focused.py \
      --srh-data-dir outputs/data/srh_focused \
      --checkpoint outputs/exp1/wt_avg_v3_combined_mre/best_model.pt \
      --output outputs/srh_eval_v3_combined_mre.json \
      --max-trees-per-condition 500 \
      --gpu 0
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PROJECT_ROOT = _THIS.parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger(__name__)

# Reuse helpers from convergence_rate_study.py
sys.path.insert(0, str(_PROJECT_ROOT / "scripts" / "evaluation"))
# Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
import os as _os, sys as _sys
_bundle = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
    _bundle = _os.path.dirname(_bundle)
for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
from convergence_rate_study import parse_fasta, jc_distance, ModelZEstimator  # noqa: E402

_FILE_RE = re.compile(r"^tree_(\d+)_msa_(\d+)\.npz$")


def find_condition_dirs(root: Path) -> dict[str, Path]:
    """Return {condition_name: data_subdir} for each condition.

    Handles two layouts:
      - flat:   root/condition/distances/...
      - nested: root/condition/gamma_*/distances/...
    """
    out: dict[str, Path] = {}
    for cond_dir in sorted(root.iterdir()):
        if not cond_dir.is_dir():
            continue
        # Flat?
        if (cond_dir / "distances").is_dir():
            out[cond_dir.name] = cond_dir
            continue
        # Nested under gamma_*?
        for sub in sorted(cond_dir.iterdir()):
            if sub.is_dir() and (sub / "distances").is_dir():
                out[cond_dir.name] = sub
                break
    return out


def iter_pairs_for_condition(
    cond_data_dir: Path,
    max_trees: int | None = None,
    pairs_per_msa: int | None = None,
    rng: np.random.Generator | None = None,
):
    """Yield (msa_id, name_a, name_b, seq_a, seq_b, ref_distance)."""
    dist_dir = cond_data_dir / "distances"
    seq_dir = cond_data_dir / "sequences"
    npz_files = sorted(dist_dir.glob("tree_*_msa_*.npz"))

    # Group by tree_id, then take max_trees trees
    by_tree: dict[int, list[Path]] = {}
    for p in npz_files:
        m = _FILE_RE.match(p.name)
        if not m:
            continue
        tid = int(m.group(1))
        by_tree.setdefault(tid, []).append(p)
    tree_ids = sorted(by_tree.keys())
    if max_trees:
        tree_ids = tree_ids[:max_trees]

    for tid in tree_ids:
        for npz_path in by_tree[tid]:
            data = np.load(npz_path, allow_pickle=True)
            leaf_names = [str(n) for n in data["leaf_names"].tolist()]
            dist_matrix = data["distances"]
            stem = npz_path.stem  # tree_X_msa_Y
            fasta_path = seq_dir / f"{stem}.fasta"
            if not fasta_path.exists():
                continue
            seqs = parse_fasta(fasta_path)
            valid = [n for n in leaf_names if n in seqs]
            n = len(valid)
            if n < 2:
                continue
            valid_idx = [leaf_names.index(n) for n in valid]
            all_pairs = list(combinations(range(n), 2))
            if pairs_per_msa and len(all_pairs) > pairs_per_msa:
                assert rng is not None
                idx = rng.choice(len(all_pairs), pairs_per_msa, replace=False)
                all_pairs = [all_pairs[i] for i in idx]
            for i, j in all_pairs:
                a, b = valid[i], valid[j]
                d_true = float(dist_matrix[valid_idx[i], valid_idx[j]])
                yield (stem, a, b, seqs[a], seqs[b], d_true)


def evaluate_condition(
    cond_name: str,
    cond_data_dir: Path,
    estimators: dict[str, ModelZEstimator],
    max_trees: int,
    pairs_per_msa: int | None,
    rng: np.random.Generator,
    batch_size: int,
) -> dict:
    """Run JC + each Model Z estimator on one condition, return summary dict."""
    t0 = time.time()
    pairs_data = list(iter_pairs_for_condition(
        cond_data_dir, max_trees=max_trees,
        pairs_per_msa=pairs_per_msa, rng=rng,
    ))
    if not pairs_data:
        logger.warning(f"  {cond_name}: no pairs")
        return {"n_pairs": 0}

    refs = np.array([p[5] for p in pairs_data], dtype=np.float64)

    # ── JC ──
    jc_ests = []
    jc_sat = 0
    for (_, _, _, sa, sb, _) in pairs_data:
        d_jc, _ = jc_distance(sa, sb)
        if np.isnan(d_jc):
            jc_ests.append(np.nan)
            jc_sat += 1
        else:
            jc_ests.append(d_jc)
    jc_ests = np.array(jc_ests, dtype=np.float64)

    # ── Model Z variants ──
    seq_pairs = [(p[3], p[4]) for p in pairs_data]
    nn_results: dict[str, np.ndarray] = {}
    for name, est in estimators.items():
        ests = est.estimate_batch(seq_pairs, batch_size=batch_size)
        nn_results[name] = np.array(ests, dtype=np.float64)

    # ── Metrics ──
    def _metrics(est: np.ndarray, ref: np.ndarray) -> dict:
        from scipy.stats import pearsonr, spearmanr
        mask = ~np.isnan(est) & ~np.isnan(ref) & (ref > 0)
        if mask.sum() < 2:
            return {"r": None, "rho": None, "mse": None, "mae": None,
                    "mre": None, "n_used": int(mask.sum())}
        e = est[mask]
        r = ref[mask]
        return {
            "r":   float(pearsonr(e, r)[0]) if e.std() > 0 and r.std() > 0 else None,
            "rho": float(spearmanr(e, r)[0]) if e.std() > 0 and r.std() > 0 else None,
            "mse": float(((e - r) ** 2).mean()),
            "mae": float(np.abs(e - r).mean()),
            "mre": float((np.abs(e - r) / np.maximum(r, 1e-4)).mean()),
            "bias": float((e - r).mean()),
            "mean_est": float(e.mean()),
            "mean_ref": float(r.mean()),
            "n_used": int(mask.sum()),
        }

    out = {
        "condition": cond_name,
        "n_pairs": len(pairs_data),
        "jc_saturated": jc_sat,
        "jc_saturated_frac": jc_sat / len(pairs_data),
        "ref_mean": float(refs.mean()),
        "ref_max": float(refs.max()),
        "elapsed_sec": time.time() - t0,
        "jc": _metrics(jc_ests, refs),
    }
    for name, ests in nn_results.items():
        out[name] = _metrics(ests, refs)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--srh-data-dir", required=True)
    p.add_argument("--checkpoint", required=True, help="Model Z checkpoint")
    p.add_argument("--name", default="model_z", help="Name to use for the model in output")
    p.add_argument("--output", required=True)
    p.add_argument("--gpu", type=int, default=-1)
    p.add_argument("--max-trees-per-condition", type=int, default=500)
    p.add_argument("--pairs-per-msa", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--conditions", nargs="*", default=None)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    rng = np.random.default_rng(args.seed)

    root = Path(args.srh_data_dir)
    cond_map = find_condition_dirs(root)
    logger.info(f"Found {len(cond_map)} conditions: {sorted(cond_map.keys())}")

    if args.conditions:
        cond_map = {k: v for k, v in cond_map.items() if k in args.conditions}

    device = f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu"
    logger.info(f"Loading {args.name} from {args.checkpoint} on {device}")
    estimators = {args.name: ModelZEstimator(Path(args.checkpoint), device=device)}

    results = {}
    for cond_name in sorted(cond_map.keys()):
        logger.info(f"--- evaluating {cond_name} ---")
        results[cond_name] = evaluate_condition(
            cond_name, cond_map[cond_name], estimators,
            max_trees=args.max_trees_per_condition,
            pairs_per_msa=args.pairs_per_msa,
            rng=rng, batch_size=args.batch_size,
        )
        r = results[cond_name]
        logger.info(f"  n_pairs={r['n_pairs']} ref_mean={r['ref_mean']:.3f} "
                    f"JC r={r['jc'].get('r')} {args.name} r={r[args.name].get('r')}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"meta": vars(args), "results": results}, f, indent=2)
    logger.info(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
