#!/usr/bin/env python3
"""Run log-det (Lockhart 1994) and paralinear (Lake 1994) distance baselines
on OrthoMaM and 1KITE and report Pearson r / Spearman rho against the
IQ-TREE GTR+Γ4 reference. These are the standard estimators that are
consistent under nonstationary / nonreversible substitution processes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
PROJECT_ROOT = _THIS.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "evaluation"))
# Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
import os as _os, sys as _sys
_bundle = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
    _bundle = _os.path.dirname(_bundle)
for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from convergence_rate_study import (
    parse_fasta, load_iqtree_distances, iter_orthomam, jc_distance,
)
from logdet_paralinear import logdet_distance, paralinear_distance


def metrics(est: np.ndarray, ref: np.ndarray) -> dict:
    from scipy.stats import pearsonr, spearmanr
    mask = np.isfinite(est) & np.isfinite(ref) & (ref > 0)
    if mask.sum() < 2:
        return {"n": int(mask.sum())}
    e = est[mask]; r = ref[mask]
    return {
        "n": int(mask.sum()),
        "pearson_r": float(pearsonr(e, r)[0]) if e.std() > 0 and r.std() > 0 else None,
        "spearman_rho": float(spearmanr(e, r)[0]) if e.std() > 0 and r.std() > 0 else None,
        "mse": float(((e - r) ** 2).mean()),
        "mae": float(np.abs(e - r).mean()),
        "mean_pred": float(e.mean()),
        "mean_ref": float(r.mean()),
        "scale": float(e.mean() / r.mean()) if r.mean() > 0 else None,
    }


def run(fasta_dir: str, cache_dir: str, label: str, max_pairs_per_msa: int = 200,
        seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pairs = list(iter_orthomam(Path(fasta_dir), Path(cache_dir),
                                max_genes=None, pairs_per_msa=max_pairs_per_msa, rng=rng))
    if not pairs:
        return {"label": label, "error": "no pairs"}
    refs, jc_est, ld_est, pl_est = [], [], [], []
    for p in pairs:
        sa, sb = p.seq_a, p.seq_b
        ml = min(len(sa), len(sb))
        sa = sa[:ml]; sb = sb[:ml]
        refs.append(p.ref_distance)
        jc_est.append(jc_distance(sa, sb)[0])
        ld, _, _ = logdet_distance(sa, sb)
        ld_est.append(ld)
        pl, _, _ = paralinear_distance(sa, sb)
        pl_est.append(pl)
    refs = np.array(refs); jc_est = np.array(jc_est)
    ld_est = np.array(ld_est); pl_est = np.array(pl_est)
    return {
        "label": label,
        "n_pairs": len(pairs),
        "n_msas": len({p.msa_id for p in pairs}),
        "jc": metrics(jc_est, refs),
        "logdet": metrics(ld_est, refs),
        "paralinear": metrics(pl_est, refs),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orthomam-fasta-dir",
                   default="outputs/real_data_validation/a42_orthomam/orthomam_subsampled")
    p.add_argument("--orthomam-cache",
                   default="outputs/real_data_validation/iqtree_cache/orthomam")
    p.add_argument("--onekite-fasta-dir",
                   default="outputs/real_data_validation/onekite_subsampled")
    p.add_argument("--onekite-cache",
                   default="outputs/real_data_validation/iqtree_cache/onekite")
    p.add_argument("--max-pairs-per-msa", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs/baselines/logdet_paralinear.json")
    args = p.parse_args()

    results = {}
    print("[*] OrthoMaM ...", flush=True)
    results["orthomam"] = run(args.orthomam_fasta_dir, args.orthomam_cache,
                              "OrthoMaM", args.max_pairs_per_msa, args.seed)
    print("[*] 1KITE ...", flush=True)
    results["onekite"] = run(args.onekite_fasta_dir, args.onekite_cache,
                             "1KITE", args.max_pairs_per_msa, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out}\n")

    for ds_name, d in results.items():
        if "error" in d:
            print(f"{ds_name}: {d['error']}"); continue
        print(f"=== {ds_name} (n={d['n_pairs']}, {d['n_msas']} MSAs) ===")
        for method in ["jc", "logdet", "paralinear"]:
            m = d[method]
            print(f"  {method:>10}  r={m.get('pearson_r')!s:>9} rho={m.get('spearman_rho')!s:>9} "
                  f"mse={m.get('mse')!s:>9} scale={m.get('scale')!s:>9}")


if __name__ == "__main__":
    main()
