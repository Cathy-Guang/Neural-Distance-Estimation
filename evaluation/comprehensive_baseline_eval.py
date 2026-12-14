#!/usr/bin/env python3
"""Comprehensive baseline evaluation: Pearson r, MSE, per-bin MSE, tree reconstruction (NRF).

For each condition, evaluates JC and IQ-TREE on all four metrics:
  1. Pearson r (per-tree mean + pooled)
  2. MSE (overall)
  3. Per-bin MSE (distance bins: [0,0.2), [0.2,0.5), [0.5,1.0), [1.0,2.0), [2.0,∞))
  4. Normalized Robinson-Foulds (NRF) from NJ tree reconstruction

Usage:
    python evaluation/comprehensive_baseline_eval.py \
        --data-dir outputs/data/medium_d \
        --output outputs/comprehensive_baselines.json \
        --iqtree-bin iqtree2 \
        --max-trees 500 --n-workers 16
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import stats

# Add project root to path for tree reconstruction imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
# Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
import os as _os, sys as _sys
_bundle = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
    _bundle = _os.path.dirname(_bundle)
for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from nde.evaluation.tree_reconstruction import neighbor_joining
from nde.evaluation.tree_comparison import robinson_foulds

logger = logging.getLogger(__name__)

DISTANCE_BINS = [
    (0.0, 0.2, "[0, 0.2)"),
    (0.2, 0.5, "[0.2, 0.5)"),
    (0.5, 1.0, "[0.5, 1.0)"),
    (1.0, 2.0, "[1.0, 2.0)"),
    (2.0, float('inf'), "[2.0, inf)"),
]

CONDITIONS = [
    ("srh_none", "srh_none"),
    ("nonstationarity", "nonstationarity/gamma_0.5"),
    ("nonhomogeneity", "nonhomogeneity/gamma_0.5"),
    ("nonreversibility", "nonreversibility/gamma_0.5"),
    ("cpg_hyper", "cpg_hyper/gamma_0.5"),
    ("heterotachy", "heterotachy/gamma_0.5"),
    ("combined", "combined/gamma_0.5"),
]


def parse_fasta(path: Path) -> dict[str, str]:
    seqs = {}
    name = None
    parts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name is not None and not name.lower().startswith(("node", "internal")):
                    seqs[name] = "".join(parts)
                name = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
    if name is not None and not name.lower().startswith(("node", "internal")):
        seqs[name] = "".join(parts)
    return seqs


def jc_distance(seq_a: str, seq_b: str) -> float:
    if len(seq_a) != len(seq_b):
        # Unequal lengths ⇒ not a valid alignment; zip() below would silently
        # truncate to the shorter sequence and score misaligned columns.
        # Return NaN so callers exclude this pair, same as saturation/all-gap.
        return float('nan')
    matches = valid = 0
    for a, b in zip(seq_a, seq_b):
        if a == '-' or b == '-':
            continue
        valid += 1
        if a == b:
            matches += 1
    if valid == 0:
        return float('nan')
    p = 1.0 - matches / valid
    arg = 1.0 - 4.0 * p / 3.0
    if arg <= 0:
        return float('nan')  # saturated; caller must exclude this pair
    return -0.75 * math.log(arg)


def run_iqtree_single(fasta_path: str, iqtree_bin: str) -> dict | None:
    with tempfile.TemporaryDirectory() as tmpdir:
        prefix = os.path.join(tmpdir, "iq")
        cmd = [
            iqtree_bin, "-s", fasta_path, "-m", "GTR+G",
            "--prefix", prefix, "-nt", "1", "--quiet", "-redo",
        ]
        try:
            subprocess.run(cmd, capture_output=True, timeout=120, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None
        mldist_path = prefix + ".mldist"
        if not os.path.exists(mldist_path):
            return None
        return parse_phylip_dist(mldist_path)


def parse_phylip_dist(path: str) -> dict[tuple[str, str], float]:
    with open(path) as f:
        lines = f.readlines()
    n = int(lines[0].strip())
    names = []
    matrix = []
    for i in range(1, n + 1):
        parts = lines[i].strip().split()
        names.append(parts[0])
        matrix.append([float(x) for x in parts[1:]])
    result = {}
    for i in range(n):
        for j in range(i + 1, n):
            result[(names[i], names[j])] = matrix[i][j]
    return result


def _iqtree_worker(args):
    fasta_path, iqtree_bin = args
    result = run_iqtree_single(fasta_path, iqtree_bin)
    return os.path.basename(fasta_path), result


def compute_nrf_for_tree(true_newick: str, leaf_names: list[str],
                         pred_dist_matrix: np.ndarray) -> float | None:
    """Reconstruct NJ tree from predicted distances, compute NRF vs true tree."""
    try:
        n = len(leaf_names)
        if n < 4:
            return None
        # Ensure symmetric, non-negative, zero diagonal
        dm = pred_dist_matrix.copy()
        dm = (dm + dm.T) / 2
        np.fill_diagonal(dm, 0.0)
        dm = np.clip(dm, 0.0, None)

        pred_newick = neighbor_joining(leaf_names, dm)
        result = robinson_foulds(pred_newick, true_newick)
        return result["normalized_rf"]
    except Exception:
        return None


def evaluate_condition_comprehensive(
    data_dir: Path,
    iqtree_bin: str | None,
    max_trees: int,
    n_workers: int = 16,
) -> dict:
    """Full evaluation: Pearson r, MSE, per-bin MSE, NRF."""
    seqs_dir = data_dir / "sequences"
    dists_dir = data_dir / "distances"
    trees_dir = data_dir / "trees"

    if not seqs_dir.exists():
        logger.warning(f"No sequences dir in {data_dir}")
        return {}

    # Group files by tree
    fasta_files = sorted(f for f in os.listdir(seqs_dir) if f.endswith(".fasta"))
    tree_msas = defaultdict(list)
    for f in fasta_files:
        parts = f.replace(".fasta", "").rsplit("_msa_", 1)
        if len(parts) == 2:
            tree_msas[parts[0]].append(f)

    tree_ids = sorted(tree_msas.keys())[:max_trees]
    logger.info(f"Evaluating {len(tree_ids)} trees from {data_dir}")

    # ---- Phase 1: JC distances (instant) ----
    logger.info("Phase 1: Computing JC distances...")
    # Per-tree collectors
    jc_per_tree = []  # list of dicts with r, mse, nrf, bin_mse

    for idx, tree_id in enumerate(tree_ids):
        tree_preds = []  # (pred, true) pairs across all MSAs for this tree
        tree_nrfs = []

        tree_idx_str = tree_id.replace("tree_", "")
        true_newick_path = trees_dir / f"{tree_id}.newick"
        true_newick = true_newick_path.read_text().strip() if true_newick_path.exists() else None

        for fname in tree_msas[tree_id]:
            fasta_path = seqs_dir / fname
            npz_name = fname.replace(".fasta", ".npz")
            dist_path = dists_dir / npz_name
            if not dist_path.exists():
                continue

            dist_data = np.load(dist_path, allow_pickle=True)
            leaf_names = list(dist_data["leaf_names"])
            dist_matrix = dist_data["distances"]
            name_to_idx = {n: i for i, n in enumerate(leaf_names)}

            seqs = parse_fasta(fasta_path)
            common = sorted(set(seqs.keys()) & set(leaf_names))
            if len(common) < 4:
                continue

            # Build JC distance matrix for NJ
            n_common = len(common)
            jc_matrix = np.zeros((n_common, n_common))

            for i, na in enumerate(common):
                for j in range(i + 1, n_common):
                    nb = common[j]
                    jc_d = jc_distance(seqs[na], seqs[nb])
                    if math.isnan(jc_d):
                        jc_d = 0.0
                    true_d = float(dist_matrix[name_to_idx[na], name_to_idx[nb]])
                    tree_preds.append((jc_d, true_d))
                    jc_matrix[i, j] = jc_d
                    jc_matrix[j, i] = jc_d

            # NRF for this MSA
            if true_newick and n_common >= 4:
                nrf = compute_nrf_for_tree(true_newick, common, jc_matrix)
                if nrf is not None:
                    tree_nrfs.append(nrf)

        if len(tree_preds) < 6:
            continue

        preds = np.array([p[0] for p in tree_preds])
        trues = np.array([p[1] for p in tree_preds])

        # Per-tree metrics
        r, _ = stats.pearsonr(preds, trues)
        mse = float(np.mean((preds - trues) ** 2))

        # Per-bin MSE
        bin_mse = {}
        for lo, hi, label in DISTANCE_BINS:
            mask = (trues >= lo) & (trues < hi)
            if mask.sum() > 0:
                bin_mse[label] = {
                    'mse': float(np.mean((preds[mask] - trues[mask]) ** 2)),
                    'count': int(mask.sum()),
                    'mean_true': float(np.mean(trues[mask])),
                    'mean_pred': float(np.mean(preds[mask])),
                    'bias': float(np.mean(preds[mask] - trues[mask])),
                }

        mean_nrf = float(np.mean(tree_nrfs)) if tree_nrfs else None

        jc_per_tree.append({
            'r': r, 'mse': mse, 'nrf': mean_nrf,
            'bin_mse': bin_mse, 'n_pairs': len(tree_preds),
        })

        if (idx + 1) % 100 == 0:
            logger.info(f"  JC [{idx+1}/{len(tree_ids)}] "
                       f"mean_r={np.mean([t['r'] for t in jc_per_tree]):.4f} "
                       f"mean_mse={np.mean([t['mse'] for t in jc_per_tree]):.4f}")

    # ---- Phase 2: IQ-TREE (parallel) ----
    iq_results_by_fname = {}
    if iqtree_bin:
        all_fastas = []
        for tree_id in tree_ids:
            for fname in tree_msas[tree_id]:
                all_fastas.append((str(seqs_dir / fname), iqtree_bin))

        logger.info(f"Phase 2: Running IQ-TREE on {len(all_fastas)} MSAs...")
        completed = 0
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_iqtree_worker, args): args for args in all_fastas}
            for future in as_completed(futures):
                fname, result = future.result()
                if result is not None:
                    iq_results_by_fname[fname] = result
                completed += 1
                if completed % 200 == 0:
                    logger.info(f"  IQ-TREE [{completed}/{len(all_fastas)}]")
        logger.info(f"IQ-TREE done: {len(iq_results_by_fname)}/{len(all_fastas)}")

    # ---- Phase 3: IQ-TREE per-tree metrics ----
    iq_per_tree = []
    if iq_results_by_fname:
        for idx, tree_id in enumerate(tree_ids):
            tree_preds = []
            tree_nrfs = []

            true_newick_path = trees_dir / f"{tree_id}.newick"
            true_newick = true_newick_path.read_text().strip() if true_newick_path.exists() else None

            for fname in tree_msas[tree_id]:
                npz_name = fname.replace(".fasta", ".npz")
                dist_path = dists_dir / npz_name
                if not dist_path.exists():
                    continue

                iq_dists = iq_results_by_fname.get(fname)
                if iq_dists is None:
                    continue

                dist_data = np.load(dist_path, allow_pickle=True)
                leaf_names = list(dist_data["leaf_names"])
                dist_matrix = dist_data["distances"]
                name_to_idx = {n: i for i, n in enumerate(leaf_names)}

                # Build IQ-TREE distance matrix
                common = sorted(set(k for pair in iq_dists for k in pair) & set(leaf_names))
                if len(common) < 4:
                    continue
                n_common = len(common)
                iq_matrix = np.zeros((n_common, n_common))
                common_idx = {n: i for i, n in enumerate(common)}

                for (na, nb), iq_d in iq_dists.items():
                    if na in common_idx and nb in common_idx:
                        i, j = common_idx[na], common_idx[nb]
                        true_d = float(dist_matrix[name_to_idx[na], name_to_idx[nb]])
                        tree_preds.append((iq_d, true_d))
                        iq_matrix[i, j] = iq_d
                        iq_matrix[j, i] = iq_d

                # NRF
                if true_newick and n_common >= 4:
                    nrf = compute_nrf_for_tree(true_newick, common, iq_matrix)
                    if nrf is not None:
                        tree_nrfs.append(nrf)

            if len(tree_preds) < 6:
                continue

            preds = np.array([p[0] for p in tree_preds])
            trues = np.array([p[1] for p in tree_preds])

            r, _ = stats.pearsonr(preds, trues)
            mse = float(np.mean((preds - trues) ** 2))

            bin_mse = {}
            for lo, hi, label in DISTANCE_BINS:
                mask = (trues >= lo) & (trues < hi)
                if mask.sum() > 0:
                    bin_mse[label] = {
                        'mse': float(np.mean((preds[mask] - trues[mask]) ** 2)),
                        'count': int(mask.sum()),
                        'mean_true': float(np.mean(trues[mask])),
                        'mean_pred': float(np.mean(preds[mask])),
                        'bias': float(np.mean(preds[mask] - trues[mask])),
                    }

            mean_nrf = float(np.mean(tree_nrfs)) if tree_nrfs else None

            iq_per_tree.append({
                'r': r, 'mse': mse, 'nrf': mean_nrf,
                'bin_mse': bin_mse, 'n_pairs': len(tree_preds),
            })

    # ---- Aggregate results ----
    def aggregate(per_tree_list):
        if not per_tree_list:
            return {}
        rs = [t['r'] for t in per_tree_list]
        mses = [t['mse'] for t in per_tree_list]
        nrfs = [t['nrf'] for t in per_tree_list if t['nrf'] is not None]

        # Aggregate per-bin MSE
        agg_bins = {}
        for lo, hi, label in DISTANCE_BINS:
            bin_preds_all = []
            for t in per_tree_list:
                if label in t['bin_mse']:
                    bin_preds_all.append(t['bin_mse'][label])
            if bin_preds_all:
                total_count = sum(b['count'] for b in bin_preds_all)
                # Weighted average MSE
                weighted_mse = sum(b['mse'] * b['count'] for b in bin_preds_all) / total_count
                weighted_bias = sum(b['bias'] * b['count'] for b in bin_preds_all) / total_count
                agg_bins[label] = {
                    'mse': weighted_mse,
                    'rmse': math.sqrt(weighted_mse),
                    'bias': weighted_bias,
                    'count': total_count,
                }

        return {
            'mean_per_tree_r': float(np.mean(rs)),
            'std_per_tree_r': float(np.std(rs)),
            'mean_mse': float(np.mean(mses)),
            'std_mse': float(np.std(mses)),
            'mean_nrf': float(np.mean(nrfs)) if nrfs else None,
            'std_nrf': float(np.std(nrfs)) if nrfs else None,
            'n_trees': len(per_tree_list),
            'n_trees_with_nrf': len(nrfs),
            'per_bin_mse': agg_bins,
        }

    results = {
        'jc': aggregate(jc_per_tree),
        'iqtree': aggregate(iq_per_tree),
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Comprehensive baseline evaluation")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Root data directory (contains srh_none/, nonstationarity/, etc.)")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--iqtree-bin", type=str, default=None)
    parser.add_argument("--max-trees", type=int, default=500)
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument("--conditions", type=str, nargs='*', default=None,
                        help="Specific conditions to evaluate (default: all 7)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data_dir = Path(args.data_dir)
    all_results = {}

    conds = CONDITIONS
    if args.conditions:
        conds = [(name, subdir) for name, subdir in CONDITIONS if name in args.conditions]

    for cond_name, cond_subdir in conds:
        cond_dir = data_dir / cond_subdir
        if not cond_dir.exists():
            logger.warning(f"Skipping {cond_name}: {cond_dir} not found")
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating: {cond_name}")
        logger.info(f"{'='*60}")

        results = evaluate_condition_comprehensive(
            cond_dir, args.iqtree_bin, args.max_trees, args.n_workers)
        all_results[cond_name] = results

    # Save full results
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nFull results saved to {args.output}")

    # Print summary tables
    print("\n" + "=" * 90)
    print("COMPREHENSIVE BASELINE EVALUATION — SUMMARY")
    print("=" * 90)

    # Table 1: Overview
    print(f"\n{'Condition':<20} {'Method':<8} {'Pearson r':>10} {'MSE':>10} {'RMSE':>10} {'NRF':>10}")
    print("-" * 70)
    for cond_name, _ in conds:
        if cond_name not in all_results:
            continue
        for method in ['jc', 'iqtree']:
            r = all_results[cond_name].get(method, {})
            if not r:
                continue
            nrf_str = f"{r['mean_nrf']:.4f}" if r.get('mean_nrf') is not None else "N/A"
            print(f"{cond_name:<20} {method.upper():<8} "
                  f"{r['mean_per_tree_r']:>10.4f} {r['mean_mse']:>10.4f} "
                  f"{math.sqrt(r['mean_mse']):>10.4f} {nrf_str:>10}")

    # Table 2: Per-bin MSE
    print(f"\n{'Condition':<20} {'Method':<8}", end="")
    for _, _, label in DISTANCE_BINS:
        print(f" {label:>12}", end="")
    print()
    print("-" * 90)
    for cond_name, _ in conds:
        if cond_name not in all_results:
            continue
        for method in ['jc', 'iqtree']:
            r = all_results[cond_name].get(method, {})
            if not r or 'per_bin_mse' not in r:
                continue
            print(f"{cond_name:<20} {method.upper():<8}", end="")
            for _, _, label in DISTANCE_BINS:
                bin_data = r['per_bin_mse'].get(label)
                if bin_data:
                    print(f" {bin_data['rmse']:>12.4f}", end="")
                else:
                    print(f" {'N/A':>12}", end="")
            print()

    # Table 3: Per-bin bias
    print(f"\n{'Condition':<20} {'Method':<8}", end="")
    for _, _, label in DISTANCE_BINS:
        print(f" {label:>12}", end="")
    print("  (BIAS: pred - true)")
    print("-" * 90)
    for cond_name, _ in conds:
        if cond_name not in all_results:
            continue
        for method in ['jc', 'iqtree']:
            r = all_results[cond_name].get(method, {})
            if not r or 'per_bin_mse' not in r:
                continue
            print(f"{cond_name:<20} {method.upper():<8}", end="")
            for _, _, label in DISTANCE_BINS:
                bin_data = r['per_bin_mse'].get(label)
                if bin_data:
                    print(f" {bin_data['bias']:>+12.4f}", end="")
                else:
                    print(f" {'N/A':>12}", end="")
            print()


if __name__ == "__main__":
    main()
