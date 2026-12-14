#!/usr/bin/env python3
"""Generate focused SRH violation data — 7 key conditions at moderate severity.

First pass: 2000 trees per condition, γ=0.5 for all violation types.
Matches A38a's bl=(0.01, 0.5) so we can evaluate A38a directly on this data.

Conditions:
  0. Clean baseline (no violations)
  1. Nonstationarity (γ=0.5)
  2. Nonhomogeneity (γ=0.5)
  3. Nonreversibility (γ=0.5)
  4. CpG hypermutation (γ=0.5)
  5. Heterotachy (γ=0.5)
  6. Combined — all 5 types (γ=0.5)

Usage:
    python simulation/generate_srh_focused.py \
        --trees-per-condition 2000 --n-workers 8 \
        --output outputs/data/srh_focused \
        --seed 900000

To run specific conditions only (for splitting across machines):
    python simulation/generate_srh_focused.py \
        --trees-per-condition 2000 --conditions 0 1 2 3 \
        --output outputs/data/srh_focused --seed 900000
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
# Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
import os as _os, sys as _sys
_bundle = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
    _bundle = _os.path.dirname(_bundle)
for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from nde.data.srh_simulator import SRHSimulator

logger = logging.getLogger(__name__)

ALL_CONDITIONS = [
    {'types': [], 'gamma': 0.0, 'label': 'clean'},
    {'types': ['nonstationarity'], 'gamma': 0.5, 'label': 'nonstationarity'},
    {'types': ['nonhomogeneity'], 'gamma': 0.5, 'label': 'nonhomogeneity'},
    {'types': ['nonreversibility'], 'gamma': 0.5, 'label': 'nonreversibility'},
    {'types': ['cpg_hyper'], 'gamma': 0.5, 'label': 'cpg_hyper'},
    {'types': ['heterotachy'], 'gamma': 0.5, 'label': 'heterotachy'},
    {'types': ['nonstationarity', 'nonhomogeneity', 'nonreversibility',
               'cpg_hyper', 'heterotachy'], 'gamma': 0.5, 'label': 'combined'},
]


def main():
    parser = argparse.ArgumentParser(description="Generate focused SRH violation dataset")
    parser.add_argument('--trees-per-condition', type=int, default=2000)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--n-workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=900000)
    parser.add_argument('--conditions', type=int, nargs='*', default=None,
                        help="Which conditions to generate (0-6). Default: all.")
    parser.add_argument('--bl-min', type=float, default=0.01,
                        help="Min branch length (default: 0.01)")
    parser.add_argument('--bl-max', type=float, default=0.5,
                        help="Max branch length (default: 0.5)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    if args.conditions is not None:
        conditions = [ALL_CONDITIONS[i] for i in args.conditions]
    else:
        conditions = ALL_CONDITIONS

    schedule = [{'types': c['types'], 'gamma': c['gamma']} for c in conditions]

    logger.info(f"=== SRH Focused Data Generation ===")
    logger.info(f"  Trees per condition: {args.trees_per_condition}")
    logger.info(f"  Branch length range: ({args.bl_min}, {args.bl_max})")
    logger.info(f"  Conditions: {len(schedule)}")
    logger.info(f"  Total trees: {args.trees_per_condition * len(schedule)}")
    for c in conditions:
        logger.info(f"    {c['label']}: types={c['types']}, gamma={c['gamma']}")

    sim = SRHSimulator(seed=args.seed)

    manifest = sim.generate_dataset(
        n_trees=args.trees_per_condition,
        msas_per_tree=5,
        taxa_range=(5, 20),
        violation_schedule=schedule,
        seq_length_range=(300, 1000),
        output_dir=args.output,
        n_workers=args.n_workers,
        seed=args.seed,
        gamma_alpha=0.5,
        pinv=0.0,
        branch_length_range=(args.bl_min, args.bl_max),
    )

    manifest_dict = {
        'trees_per_condition': args.trees_per_condition,
        'conditions': conditions,
        'total_trees': args.trees_per_condition * len(conditions),
        'seed': args.seed,
        'total_pairs': manifest.total_pairs,
    }
    with open(Path(args.output) / 'manifest.json', 'w') as f:
        json.dump(manifest_dict, f, indent=2, default=str)

    logger.info(f"=== Done! {manifest.total_pairs:,} pairs ===")


if __name__ == '__main__':
    main()
