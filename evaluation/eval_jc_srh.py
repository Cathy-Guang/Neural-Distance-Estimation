#!/usr/bin/env python3
"""Compute JC pooled Pearson r on all SRH conditions."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

DATA_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "data" / "srh_robustness"


def jc_distance(seq_a: str, seq_b: str) -> float:
    nuc = set("ACGT")
    valid = diff = 0
    for a, b in zip(seq_a, seq_b):
        if a in nuc and b in nuc:
            valid += 1
            if a != b:
                diff += 1
    if valid == 0:
        return 0.0
    p = diff / valid
    if p >= 0.75:
        return 5.0
    return -0.75 * math.log(1 - 4 * p / 3)


def parse_fasta(path: Path) -> dict[str, str]:
    seqs, name, parts = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(parts)
                name = line[1:].split()[0]
                parts = []
            elif name:
                parts.append(line.upper())
    if name:
        seqs[name] = "".join(parts)
    return seqs


def eval_condition(seq_dir: Path, dist_dir: Path, max_trees: int = 100):
    all_pred, all_true = [], []
    fasta_files = sorted(seq_dir.glob("*.fasta"))

    trees_seen = set()
    import re
    _RE = re.compile(r"^(tree_\d+)_msa_\d+\.fasta$")

    for fpath in fasta_files:
        m = _RE.match(fpath.name)
        if not m:
            continue
        tree_id = m.group(1)
        if tree_id not in trees_seen:
            if len(trees_seen) >= max_trees:
                continue
            trees_seen.add(tree_id)

        npz_path = dist_dir / fpath.name.replace(".fasta", ".npz")
        if not npz_path.exists():
            continue

        seqs = parse_fasta(fpath)
        npz = np.load(npz_path, allow_pickle=True)
        leaf_names = list(npz["leaf_names"])
        true_dist = npz["distances"]
        name_to_idx = {n: i for i, n in enumerate(leaf_names)}

        names = sorted(seqs.keys())
        common = [n for n in names if n in name_to_idx]
        if len(common) < 4:
            continue

        for i in range(len(common)):
            for j in range(i + 1, len(common)):
                ni, nj = common[i], common[j]
                pred = jc_distance(seqs[ni], seqs[nj])
                true = float(true_dist[name_to_idx[ni], name_to_idx[nj]])
                all_pred.append(pred)
                all_true.append(true)

    if len(all_true) < 2:
        return None
    r, _ = stats.pearsonr(all_pred, all_true)
    return {"pooled_r": float(r), "n_pairs": len(all_true), "n_trees": len(trees_seen)}


CONDITIONS = [
    ("srh_none", DATA_ROOT / "srh_none"),
    ("nonstationarity_gamma_0.25", DATA_ROOT / "nonstationarity" / "gamma_0.25"),
    ("nonstationarity_gamma_0.5",  DATA_ROOT / "nonstationarity" / "gamma_0.5"),
    ("nonstationarity_gamma_1.0",  DATA_ROOT / "nonstationarity" / "gamma_1.0"),
    ("nonhomogeneity_gamma_0.25",  DATA_ROOT / "nonhomogeneity" / "gamma_0.25"),
    ("nonhomogeneity_gamma_0.5",   DATA_ROOT / "nonhomogeneity" / "gamma_0.5"),
    ("nonhomogeneity_gamma_1.0",   DATA_ROOT / "nonhomogeneity" / "gamma_1.0"),
    ("nonreversibility_gamma_0.25",DATA_ROOT / "nonreversibility" / "gamma_0.25"),
    ("nonreversibility_gamma_0.5", DATA_ROOT / "nonreversibility" / "gamma_0.5"),
    ("nonreversibility_gamma_1.0", DATA_ROOT / "nonreversibility" / "gamma_1.0"),
    ("cpg_hyper_gamma_0.25",       DATA_ROOT / "cpg_hyper" / "gamma_0.25"),
    ("cpg_hyper_gamma_0.5",        DATA_ROOT / "cpg_hyper" / "gamma_0.5"),
    ("cpg_hyper_gamma_1.0",        DATA_ROOT / "cpg_hyper" / "gamma_1.0"),
    ("heterotachy_gamma_0.25",     DATA_ROOT / "heterotachy" / "gamma_0.25"),
    ("heterotachy_gamma_0.5",      DATA_ROOT / "heterotachy" / "gamma_0.5"),
    ("heterotachy_gamma_1.0",      DATA_ROOT / "heterotachy" / "gamma_1.0"),
    ("combined_gamma_0.5",         DATA_ROOT / "combined" / "gamma_0.5"),
]


def main():
    results = {}
    print(f"{'Condition':<40} {'JC pooled r':>12} {'n_pairs':>8}")
    print("-" * 65)
    for name, cond_dir in CONDITIONS:
        seq_dir = cond_dir / "sequences"
        dist_dir = cond_dir / "distances"
        if not seq_dir.exists():
            print(f"{name:<40}   MISSING")
            continue
        res = eval_condition(seq_dir, dist_dir)
        if res is None:
            print(f"{name:<40}   FAILED")
            continue
        results[name] = res
        print(f"{name:<40} {res['pooled_r']:>12.4f} {res['n_pairs']:>8}")

    out = Path(__file__).resolve().parents[2] / "outputs" / "eval_firefly" / "jc_srh_baseline.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
