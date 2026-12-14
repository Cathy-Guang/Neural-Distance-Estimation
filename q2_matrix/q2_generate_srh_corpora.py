#!/usr/bin/env python3
"""Matched-training experiment — generate SRH (non-reversibility) corpora at multiple gamma values.

Produces one corpus per target effective gamma
in {0.05, 0.10, 0.20, 0.23}, each with train + val + test splits. Uses
the clamp-fixed apply_nonreversibility so the achieved
violation magnitude matches the requested gamma whenever feasible.

The four corpora support a γ_train × γ_test matrix experiment: training
one model per gamma, then evaluating each on all four test sets,
including matched-gamma (diagonal) and off-diagonal extrapolation.

Usage:
    python q2_matrix/q2_generate_srh_corpora.py \\
        --out-root outputs/data/q2_srh_gamma_sweep \\
        --trees-per-gamma 500 \\
        --val-trees 100 \\
        --test-trees 100 \\
        --n-workers 8

Estimated runtime: ~20–40 min CPU for the default sizes.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True,
                    help="Root output dir; will create one subdir per gamma.")
    ap.add_argument("--gammas", type=float, nargs="+",
                    default=[0.05, 0.10, 0.20, 0.23])
    ap.add_argument("--trees-per-gamma", type=int, default=500,
                    help="Training trees per gamma (val + test added on top).")
    ap.add_argument("--val-trees",  type=int, default=100)
    ap.add_argument("--test-trees", type=int, default=100)
    ap.add_argument("--msas-per-tree", type=int, default=5)
    ap.add_argument("--taxa-range", type=int, nargs=2, default=[8, 20])
    ap.add_argument("--seq-length-range", type=int, nargs=2, default=[500, 1024])
    ap.add_argument("--branch-length-range", type=float, nargs=2, default=[0.01, 0.5])
    ap.add_argument("--gamma-alpha", type=float, default=0.5,
                    help="Among-site Γ rate shape; FIREFLY uses 0.5.")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=900_000)
    args = ap.parse_args()

    # Path manipulation: ensure local imports work
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "src"))
    # Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
    import os as _os, sys as _sys
    _bundle = _os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
        _bundle = _os.path.dirname(_bundle)
    for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
        if _p not in _sys.path:
            _sys.path.insert(0, _p)

    from nde.data.srh_simulator import SRHSimulator

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for split_name, n_trees in [("train", args.trees_per_gamma),
                                  ("val", args.val_trees),
                                  ("test", args.test_trees)]:
        for gamma in args.gammas:
            split_dir = out_root / f"gamma_{gamma:.2f}" / split_name
            if split_dir.exists() and (split_dir / "manifest.json").exists():
                logger.info(f"[skip] {split_dir} already exists")
                continue

            logger.info(f"=== Generating {split_name} γ={gamma} → {split_dir} ===")
            split_dir.mkdir(parents=True, exist_ok=True)

            # Each split has its own seed so train/val/test are disjoint
            split_seed = args.seed + hash(split_name) % 10_000

            sim = SRHSimulator(seed=split_seed)
            schedule = [{"types": ["nonreversibility"], "gamma": float(gamma)}]
            sim.generate_dataset(
                n_trees=n_trees,
                msas_per_tree=args.msas_per_tree,
                taxa_range=tuple(args.taxa_range),
                violation_schedule=schedule,
                seq_length_range=tuple(args.seq_length_range),
                output_dir=str(split_dir),
                n_workers=args.n_workers,
                seed=split_seed,
                gamma_alpha=args.gamma_alpha,
                branch_length_range=tuple(args.branch_length_range),
            )

    # Write a top-level manifest summarising the sweep
    manifest = {
        "gammas":          args.gammas,
        "trees_per_gamma": args.trees_per_gamma,
        "val_trees":       args.val_trees,
        "test_trees":      args.test_trees,
        "msas_per_tree":   args.msas_per_tree,
        "taxa_range":      args.taxa_range,
        "seq_length_range": args.seq_length_range,
        "gamma_alpha":     args.gamma_alpha,
        "seed":            args.seed,
        "note":            "Uses the clamp-fixed apply_nonreversibility. "
                            "Achieved γ ≤ requested γ; check simulator logs for "
                            "per-call gamma_effective when it differs.",
    }
    (out_root / "q2_manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info(f"Wrote manifest → {out_root / 'q2_manifest.json'}")


if __name__ == "__main__":
    main()
