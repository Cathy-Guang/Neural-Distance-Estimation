#!/usr/bin/env python3
"""Generate SRH violation training/test data for robustness experiments.

Generates data across 5 violation types × 3 severity levels (γ = 0.25, 0.5, 1.0),
plus a clean baseline (γ = 0.0). Each condition gets 5,000 trees (matching A38a's
~3K trees per condition).

Violation types:
  1. nonstationarity   — equilibrium frequency drift across branches
  2. nonhomogeneity    — branch-specific rate matrices
  3. nonreversibility   — breaking detailed balance
  4. cpg_hyper         — CpG hypermutation (context-dependent rates)
  5. heterotachy       — branch-specific site rate variation

Output structure:
  outputs/data/srh_robustness/
    srh_none/                        # Clean baseline (γ=0)
    nonstationarity/gamma_0.25/      # Mild nonstationarity
    nonstationarity/gamma_0.50/      # Moderate
    nonstationarity/gamma_1.00/      # Severe
    nonhomogeneity/gamma_0.25/
    ...
    combined/gamma_0.50/             # All violations at once

Usage:
    python simulation/generate_srh_data.py \
        --trees-per-condition 5000 \
        --n-workers 8 \
        --output outputs/data/srh_robustness \
        --seed 900000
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


def build_violation_schedule():
    """Build the full violation schedule: baseline + 5 types × 3 severities + combined."""
    schedule = []

    # Clean baseline
    schedule.append({'types': [], 'gamma': 0.0})

    # Each violation type at 3 severity levels
    violation_types = [
        ['nonstationarity'],
        ['nonhomogeneity'],
        ['nonreversibility'],
        ['cpg_hyper'],
        ['heterotachy'],
    ]

    gammas = [0.25, 0.5, 1.0]

    for vtypes in violation_types:
        for gamma in gammas:
            schedule.append({'types': vtypes, 'gamma': gamma})

    # Combined (all violations) at moderate severity
    schedule.append({
        'types': ['nonstationarity', 'nonhomogeneity', 'nonreversibility',
                  'cpg_hyper', 'heterotachy'],
        'gamma': 0.5,
    })

    return schedule


def main():
    parser = argparse.ArgumentParser(description="Generate SRH violation dataset")
    parser.add_argument('--trees-per-condition', type=int, default=5000,
                        help="Trees per violation condition (default: 5000)")
    parser.add_argument('--output', type=str, required=True,
                        help="Output directory root")
    parser.add_argument('--n-workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=900000)
    parser.add_argument('--msas-per-tree', type=int, default=5)
    parser.add_argument('--taxa-range', type=int, nargs=2, default=[5, 20])
    parser.add_argument('--seq-length-range', type=int, nargs=2, default=[300, 1000])
    parser.add_argument('--branch-length-range', type=float, nargs=2, default=[0.01, 0.5],
                        help="Branch length range (default: 0.01 0.5, matching A38a)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    schedule = build_violation_schedule()

    logger.info(f"=== SRH Robustness Data Generation ===")
    logger.info(f"  Trees per condition: {args.trees_per_condition}")
    logger.info(f"  Conditions: {len(schedule)}")
    logger.info(f"  Total trees: {args.trees_per_condition * len(schedule)}")
    logger.info(f"  Branch lengths: {args.branch_length_range}")
    logger.info(f"  Taxa range: {args.taxa_range}")
    logger.info(f"  Seq length range: {args.seq_length_range}")
    logger.info(f"  Schedule:")
    for i, vs in enumerate(schedule):
        types_str = ', '.join(vs['types']) if vs['types'] else 'none (clean)'
        logger.info(f"    [{i}] types={types_str}, gamma={vs['gamma']}")

    sim = SRHSimulator(seed=args.seed)

    manifest = sim.generate_dataset(
        n_trees=args.trees_per_condition,
        msas_per_tree=args.msas_per_tree,
        taxa_range=tuple(args.taxa_range),
        violation_schedule=schedule,
        seq_length_range=tuple(args.seq_length_range),
        output_dir=args.output,
        n_workers=args.n_workers,
        seed=args.seed,
        gamma_alpha=0.5,
        pinv=0.0,
        branch_length_range=tuple(args.branch_length_range),
    )

    # Save manifest
    manifest_dict = {
        'trees_per_condition': args.trees_per_condition,
        'n_conditions': len(schedule),
        'total_trees': args.trees_per_condition * len(schedule),
        'seed': args.seed,
        'branch_length_range': args.branch_length_range,
        'taxa_range': args.taxa_range,
        'seq_length_range': args.seq_length_range,
        'schedule': schedule,
        'total_pairs': manifest.total_pairs,
    }
    with open(Path(args.output) / 'srh_manifest.json', 'w') as f:
        json.dump(manifest_dict, f, indent=2, default=str)

    logger.info(f"=== Done! {manifest.total_pairs:,} pairs across {len(schedule)} conditions ===")


if __name__ == '__main__':
    main()
