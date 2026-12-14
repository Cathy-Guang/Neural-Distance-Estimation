#!/usr/bin/env python3
"""Regenerate SRH violation data using SAME tree topologies as srh_none.

This ensures cross-condition comparisons are apples-to-apples: the only
difference between conditions is the violation applied during simulation,
not the tree topology or distance distribution.

Uses trees 0-1999 from srh_none as the source topologies.

Usage:
    python simulation/regenerate_violations_matched.py \
        --source-dir outputs/data/medium_d/srh_none \
        --output-dir outputs/data/medium_d \
        --n-trees 2000 --n-workers 16 --seed 5000000

    # Specific conditions only:
    python simulation/regenerate_violations_matched.py \
        --source-dir outputs/data/medium_d/srh_none \
        --output-dir outputs/data/medium_d \
        --conditions 1 2 3 --n-workers 16 --seed 5000000
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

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

VIOLATION_CONDITIONS = [
    {'types': ['nonstationarity'], 'gamma': 0.5, 'label': 'nonstationarity'},
    {'types': ['nonhomogeneity'], 'gamma': 0.5, 'label': 'nonhomogeneity'},
    {'types': ['nonreversibility'], 'gamma': 0.5, 'label': 'nonreversibility'},
    {'types': ['cpg_hyper'], 'gamma': 0.5, 'label': 'cpg_hyper'},
    {'types': ['heterotachy'], 'gamma': 0.5, 'label': 'heterotachy'},
    {'types': ['nonstationarity', 'nonhomogeneity', 'nonreversibility',
               'cpg_hyper', 'heterotachy'], 'gamma': 0.5, 'label': 'combined'},
]


def simulate_on_existing_tree(task: dict) -> int:
    """Simulate sequences on an existing tree topology with violations."""
    tree_idx = task['tree_idx']
    tree_newick = task['tree_newick']
    msas_per_tree = task['msas_per_tree']
    seq_length_range = task['seq_length_range']
    v_types = task['violation_types']
    v_gamma = task['gamma']
    out_dir = Path(task['output_dir'])
    seed = task['seed']
    gamma_alpha = task.get('gamma_alpha', 0.5)
    pinv = task.get('pinv', 0.0)

    rng = np.random.default_rng(seed)
    sim = SRHSimulator(seed=seed)

    # Save tree (same topology, but in the new condition directory)
    tree_file = out_dir / "trees" / f"tree_{tree_idx}.newick"
    tree_file.write_text(tree_newick)

    total_pairs = 0
    sl_min, sl_max = seq_length_range

    for msa_idx in range(msas_per_tree):
        seq_length = rng.integers(sl_min, sl_max + 1)

        try:
            msa = sim.simulate_tree(
                tree_newick, seq_length, v_types, v_gamma,
                gamma_alpha=gamma_alpha, pinv=pinv,
            )
        except Exception as e:
            logger.warning(f"Simulation failed tree={tree_idx} msa={msa_idx}: {e}")
            continue

        # Save aligned sequences
        fasta_path = out_dir / "sequences" / f"tree_{tree_idx}_msa_{msa_idx}.fasta"
        with open(fasta_path, 'w') as f:
            for name in msa.leaf_names:
                if name in msa.leaf_sequences:
                    f.write(f">{name}\n{msa.leaf_sequences[name]}\n")

        # Save ancestor sequences
        anc_path = out_dir / "ancestors" / f"tree_{tree_idx}_msa_{msa_idx}.fasta"
        with open(anc_path, 'w') as f:
            for name, seq in msa.ancestor_sequences.items():
                f.write(f">{name}\n{seq}\n")

        # Save distance matrix
        npz_path = out_dir / "distances" / f"tree_{tree_idx}_msa_{msa_idx}.npz"
        np.savez_compressed(
            npz_path,
            leaf_names=np.array(msa.leaf_names),
            distances=msa.distance_matrix,
        )

        n_leaves = len(msa.leaf_names)
        total_pairs += n_leaves * (n_leaves - 1) // 2

    # Save metadata
    meta_path = out_dir / "trees" / f"tree_{tree_idx}_metadata.json"
    with open(meta_path, 'w') as f:
        json.dump({
            'tree_idx': tree_idx,
            'violation_types': v_types,
            'gamma': v_gamma,
            'newick': tree_newick,
            'source': 'matched_from_srh_none',
        }, f, indent=2)

    return total_pairs


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate violation data on matched tree topologies")
    parser.add_argument('--source-dir', type=str, required=True,
                        help="Path to srh_none directory with source trees")
    parser.add_argument('--output-dir', type=str, required=True,
                        help="Root output directory (conditions as subdirs)")
    parser.add_argument('--n-trees', type=int, default=2000,
                        help="Number of trees to use (0 to n_trees-1)")
    parser.add_argument('--n-workers', type=int, default=16)
    parser.add_argument('--seed', type=int, default=5000000)
    parser.add_argument('--conditions', type=int, nargs='*', default=None,
                        help="Which conditions to generate (0-5). Default: all 6.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)

    # Select conditions
    if args.conditions is not None:
        conditions = [VIOLATION_CONDITIONS[i] for i in args.conditions]
    else:
        conditions = VIOLATION_CONDITIONS

    # Load source tree topologies
    logger.info(f"Loading {args.n_trees} tree topologies from {source_dir}")
    trees = {}
    for tree_idx in range(args.n_trees):
        newick_path = source_dir / "trees" / f"tree_{tree_idx}.newick"
        if not newick_path.exists():
            logger.error(f"Missing tree: {newick_path}")
            sys.exit(1)
        trees[tree_idx] = newick_path.read_text().strip()

    logger.info(f"Loaded {len(trees)} trees")

    # Build task list
    all_tasks = []
    for cond in conditions:
        v_types = cond['types']
        v_gamma = cond['gamma']

        if len(v_types) > 1:
            subdir = f"combined/gamma_{v_gamma}"
        else:
            subdir = f"{v_types[0]}/gamma_{v_gamma}"

        full_dir = output_dir / subdir
        (full_dir / "sequences").mkdir(parents=True, exist_ok=True)
        (full_dir / "trees").mkdir(parents=True, exist_ok=True)
        (full_dir / "ancestors").mkdir(parents=True, exist_ok=True)
        (full_dir / "distances").mkdir(parents=True, exist_ok=True)

        for tree_idx in range(args.n_trees):
            all_tasks.append({
                'tree_idx': tree_idx,
                'tree_newick': trees[tree_idx],
                'msas_per_tree': 5,
                'seq_length_range': (300, 1000),
                'violation_types': v_types,
                'gamma': v_gamma,
                'output_dir': str(full_dir),
                'seed': args.seed + tree_idx * 1000 + hash(cond['label']) % 10000,
                'gamma_alpha': 0.5,
                'pinv': 0.0,
            })

    logger.info(f"Generating {len(all_tasks)} tree simulations "
                f"({args.n_trees} trees x {len(conditions)} conditions)")
    for c in conditions:
        logger.info(f"  {c['label']}: types={c['types']}, gamma={c['gamma']}")

    total_pairs = 0
    if args.n_workers > 1:
        with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
            futures = {
                pool.submit(simulate_on_existing_tree, task): task
                for task in all_tasks
            }
            for i, future in enumerate(as_completed(futures)):
                try:
                    n_pairs = future.result()
                    total_pairs += n_pairs
                except Exception as e:
                    task = futures[future]
                    logger.error(f"Failed tree {task['tree_idx']} "
                                f"({task['violation_types']}): {e}")
                if (i + 1) % 200 == 0:
                    logger.info(f"  Completed {i+1}/{len(all_tasks)} tasks")
    else:
        for i, task in enumerate(all_tasks):
            try:
                n_pairs = simulate_on_existing_tree(task)
                total_pairs += n_pairs
            except Exception as e:
                logger.error(f"Failed tree {task['tree_idx']}: {e}")
            if (i + 1) % 50 == 0:
                logger.info(f"  Completed {i+1}/{len(all_tasks)} tasks")

    # Save manifest
    manifest = {
        'n_trees': args.n_trees,
        'conditions': conditions,
        'total_tasks': len(all_tasks),
        'total_pairs': total_pairs,
        'seed': args.seed,
        'source': str(source_dir),
        'matched_trees': True,
    }
    manifest_path = output_dir / 'manifest_matched.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2, default=str)

    logger.info(f"Done! {total_pairs:,} total pairs across {len(conditions)} conditions")
    logger.info(f"Manifest: {manifest_path}")


if __name__ == '__main__':
    main()
