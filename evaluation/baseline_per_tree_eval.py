#!/usr/bin/env python3
"""Compute IQ-TREE and JC per-tree correlation on SRH data.

For each tree's MSA:
  - JC: Jukes-Cantor distance from pairwise sequence identity
  - IQ-TREE: ML distance estimates from iqtree2 (GTR+G model)

Reports per-tree Pearson r for both methods, plus pooled r.
Uses parallel IQ-TREE execution for speed.

Usage:
    python evaluation/baseline_per_tree_eval.py \
        --data-dir outputs/data/srh_focused/srh_none \
        --output outputs/baseline_per_tree.json \
        --iqtree-bin iqtree2 \
        --max-trees 200 --n-workers 16
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def parse_fasta(path: Path) -> dict[str, str]:
    """Parse FASTA, return {name: sequence} for leaf sequences."""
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
    """Jukes-Cantor corrected distance between two DNA sequences."""
    assert len(seq_a) == len(seq_b), f"Length mismatch: {len(seq_a)} vs {len(seq_b)}"
    matches = 0
    valid = 0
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
        return 5.0  # harmonised with convergence_rate_study sat_clip  # saturation
    return -0.75 * math.log(arg)


def compute_jc_distances(seqs: dict[str, str]) -> dict[tuple[str, str], float]:
    """Compute JC distances for all pairs."""
    names = sorted(seqs.keys())
    result = {}
    for i, na in enumerate(names):
        for j in range(i + 1, len(names)):
            nb = names[j]
            result[(na, nb)] = jc_distance(seqs[na], seqs[nb])
    return result


def run_iqtree_single(fasta_path: str, iqtree_bin: str) -> dict | None:
    """Run IQ-TREE on a single FASTA file. Returns parsed distance dict or None."""
    with tempfile.TemporaryDirectory() as tmpdir:
        prefix = os.path.join(tmpdir, "iq")
        cmd = [
            iqtree_bin,
            "-s", fasta_path,
            "-m", "GTR+G",
            "--prefix", prefix,
            "-nt", "1",
            "--quiet",
            "-redo",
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
    """Parse PHYLIP distance matrix file."""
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
    """Worker function for parallel IQ-TREE. Returns (fasta_name, dist_dict_or_None)."""
    fasta_path, iqtree_bin = args
    result = run_iqtree_single(fasta_path, iqtree_bin)
    return os.path.basename(fasta_path), result


def evaluate_condition(
    data_dir: Path,
    iqtree_bin: str | None,
    max_trees: int,
    n_workers: int = 16,
) -> dict:
    """Evaluate JC and IQ-TREE per-tree r on a single condition directory."""
    seqs_dir = data_dir / "sequences"
    dists_dir = data_dir / "distances"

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

    # ---- Phase 1: JC (instant) ----
    logger.info("Phase 1: Computing JC distances...")
    jc_per_tree_r = []
    jc_pooled_pred, jc_pooled_true = [], []

    for idx, tree_id in enumerate(tree_ids):
        jc_tree_pred, jc_tree_true = [], []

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

            jc_dists = compute_jc_distances({n: seqs[n] for n in common})
            for (na, nb), jc_d in jc_dists.items():
                if math.isnan(jc_d):
                    continue
                true_d = float(dist_matrix[name_to_idx[na], name_to_idx[nb]])
                jc_tree_pred.append(jc_d)
                jc_tree_true.append(true_d)

        if len(jc_tree_true) >= 6:
            r, _ = stats.pearsonr(jc_tree_pred, jc_tree_true)
            jc_per_tree_r.append(r)
            jc_pooled_pred.extend(jc_tree_pred)
            jc_pooled_true.extend(jc_tree_true)

        if (idx + 1) % 50 == 0:
            jc_mean = np.mean(jc_per_tree_r) if jc_per_tree_r else 0
            logger.info(f"  JC [{idx+1}/{len(tree_ids)}] mean r={jc_mean:.4f}")

    logger.info(f"JC done: {len(jc_per_tree_r)} trees, mean r={np.mean(jc_per_tree_r):.4f}")

    # ---- Phase 2: IQ-TREE (parallel) ----
    iq_results_by_fname = {}
    if iqtree_bin:
        # Collect all FASTA files to process
        all_fastas = []
        for tree_id in tree_ids:
            for fname in tree_msas[tree_id]:
                all_fastas.append((str(seqs_dir / fname), iqtree_bin))

        logger.info(f"Phase 2: Running IQ-TREE on {len(all_fastas)} MSAs with {n_workers} workers...")

        completed = 0
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_iqtree_worker, args): args for args in all_fastas}
            for future in as_completed(futures):
                fname, result = future.result()
                if result is not None:
                    iq_results_by_fname[fname] = result
                completed += 1
                if completed % 100 == 0:
                    logger.info(f"  IQ-TREE [{completed}/{len(all_fastas)}] ({len(iq_results_by_fname)} successful)")

        logger.info(f"IQ-TREE done: {len(iq_results_by_fname)}/{len(all_fastas)} successful")

    # ---- Phase 3: Aggregate IQ-TREE per-tree r ----
    iq_per_tree_r = []
    iq_pooled_pred, iq_pooled_true = [], []

    if iq_results_by_fname:
        for tree_id in tree_ids:
            iq_tree_pred, iq_tree_true = [], []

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

                for (na, nb), iq_d in iq_dists.items():
                    if na in name_to_idx and nb in name_to_idx:
                        true_d = float(dist_matrix[name_to_idx[na], name_to_idx[nb]])
                        iq_tree_pred.append(iq_d)
                        iq_tree_true.append(true_d)

            if len(iq_tree_true) >= 6:
                r, _ = stats.pearsonr(iq_tree_pred, iq_tree_true)
                iq_per_tree_r.append(r)
                iq_pooled_pred.extend(iq_tree_pred)
                iq_pooled_true.extend(iq_tree_true)

    # ---- Build results ----
    results = {}

    if jc_per_tree_r:
        jc_arr = np.array(jc_per_tree_r)
        jc_pooled_r, _ = stats.pearsonr(jc_pooled_pred, jc_pooled_true)
        results["jc"] = {
            "pooled_r": float(jc_pooled_r),
            "mean_per_tree_r": float(np.mean(jc_arr)),
            "median_per_tree_r": float(np.median(jc_arr)),
            "std_per_tree_r": float(np.std(jc_arr)),
            "min_per_tree_r": float(np.min(jc_arr)),
            "max_per_tree_r": float(np.max(jc_arr)),
            "n_trees": len(jc_per_tree_r),
            "n_pairs": len(jc_pooled_true),
            "per_tree_r_values": jc_arr.tolist(),
        }

    if iq_per_tree_r:
        iq_arr = np.array(iq_per_tree_r)
        iq_pooled_r, _ = stats.pearsonr(iq_pooled_pred, iq_pooled_true)
        results["iqtree"] = {
            "pooled_r": float(iq_pooled_r),
            "mean_per_tree_r": float(np.mean(iq_arr)),
            "median_per_tree_r": float(np.median(iq_arr)),
            "std_per_tree_r": float(np.std(iq_arr)),
            "min_per_tree_r": float(np.min(iq_arr)),
            "max_per_tree_r": float(np.max(iq_arr)),
            "n_trees": len(iq_per_tree_r),
            "n_pairs": len(iq_pooled_true),
            "per_tree_r_values": iq_arr.tolist(),
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Baseline per-tree evaluation (JC + IQ-TREE)")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Data directory with sequences/ and distances/ subdirs")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--iqtree-bin", type=str, default=None,
                        help="Path to iqtree2 binary. If not set, skip IQ-TREE.")
    parser.add_argument("--max-trees", type=int, default=200)
    parser.add_argument("--n-workers", type=int, default=16,
                        help="Number of parallel IQ-TREE workers")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data_dir = Path(args.data_dir)
    results = evaluate_condition(data_dir, args.iqtree_bin, args.max_trees, args.n_workers)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("BASELINE PER-TREE EVALUATION")
    logger.info("=" * 60)
    for method, r in results.items():
        logger.info(f"\n--- {method.upper()} ---")
        logger.info(f"  Trees evaluated: {r['n_trees']}")
        logger.info(f"  Total pairs:     {r['n_pairs']}")
        logger.info(f"  Pooled r:        {r['pooled_r']:.4f}")
        logger.info(f"  Mean per-tree r: {r['mean_per_tree_r']:.4f}")
        logger.info(f"  Median per-tree r: {r['median_per_tree_r']:.4f}")
        logger.info(f"  Std per-tree r:  {r['std_per_tree_r']:.4f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
