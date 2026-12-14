#!/usr/bin/env python3
"""Compute cluster-bootstrap CIs on the JC / paralinear / log-det baseline
results, grouping pairs by gene (so the bootstrap accounts for
pseudo-replication from sampling multiple sub-MSAs per gene).
"""
from __future__ import annotations

import argparse
import json
import re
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

from convergence_rate_study import iter_orthomam, jc_distance
from logdet_paralinear import logdet_distance, paralinear_distance
from bootstrap_ci import bootstrap_metric_ci, bootstrap_pairwise_difference, holm_bonferroni


def _gene_id(msa_id: str) -> str:
    """Extract gene ID from msa_id like '10000_n12' -> '10000', 'EOG50000K_n30' -> 'EOG50000K'."""
    m = re.match(r"(.+)_n\d+$", msa_id)
    return m.group(1) if m else msa_id


def collect(fasta_dir: str, cache_dir: str, L: int, max_pairs_per_msa: int, seed: int):
    rng = np.random.default_rng(seed)
    pairs = list(iter_orthomam(Path(fasta_dir), Path(cache_dir),
                                max_genes=None, pairs_per_msa=max_pairs_per_msa, rng=rng))
    refs, jc, ld, pl, genes, msas = [], [], [], [], [], []
    for p in pairs:
        sa, sb = p.seq_a, p.seq_b
        ml = min(len(sa), len(sb), L)
        sa = sa[:ml]; sb = sb[:ml]
        refs.append(p.ref_distance)
        jc.append(jc_distance(sa, sb)[0])
        ld.append(logdet_distance(sa, sb)[0])
        pl.append(paralinear_distance(sa, sb)[0])
        genes.append(_gene_id(p.msa_id))
        msas.append(p.msa_id)
    return {
        "ref": np.array(refs),
        "JC": np.array(jc),
        "LogDet": np.array(ld),
        "Paralinear": np.array(pl),
        "genes": np.array(genes),
        "msas": np.array(msas),
    }


def _spearman(e, r):
    from scipy.stats import spearmanr
    return float(spearmanr(e, r)[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=2000)
    p.add_argument("--max-pairs-per-msa", type=int, default=200)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--orthomam-fasta-dir",
                   default="outputs/real_data_validation/a42_orthomam/orthomam_subsampled")
    p.add_argument("--orthomam-cache",
                   default="outputs/real_data_validation/iqtree_cache/orthomam")
    p.add_argument("--onekite-fasta-dir",
                   default="outputs/real_data_validation/onekite_subsampled")
    p.add_argument("--onekite-cache",
                   default="outputs/real_data_validation/iqtree_cache/onekite")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs/baselines/cluster_bootstrap_baselines.json")
    args = p.parse_args()

    out = {}
    for ds_name, fdir, cdir in [("OrthoMaM", args.orthomam_fasta_dir, args.orthomam_cache),
                                ("1KITE", args.onekite_fasta_dir, args.onekite_cache)]:
        print(f"[*] {ds_name}: collecting pairs at L={args.L}...", flush=True)
        d = collect(fdir, cdir, args.L, args.max_pairs_per_msa, args.seed)
        ref = d["ref"]
        n_pairs = len(ref)
        n_unique_msas = len(np.unique(d["msas"]))
        n_unique_genes = len(np.unique(d["genes"]))
        print(f"    n_pairs={n_pairs}, unique MSAs={n_unique_msas}, unique GENES={n_unique_genes}")
        out[ds_name] = {
            "n_pairs": n_pairs, "n_msas": n_unique_msas, "n_genes": n_unique_genes,
            "L_cap": args.L,
        }
        # Per-method CIs: PAIR bootstrap (current paper claim) vs CLUSTER bootstrap (corrected)
        for method in ["JC", "Paralinear", "LogDet"]:
            est = d[method]
            ci_pair = bootstrap_metric_ci(est, ref, _spearman,
                                          n_bootstrap=args.n_bootstrap, seed=args.seed)
            ci_msa = bootstrap_metric_ci(est, ref, _spearman, groups=d["msas"],
                                         n_bootstrap=args.n_bootstrap, seed=args.seed)
            ci_gene = bootstrap_metric_ci(est, ref, _spearman, groups=d["genes"],
                                          n_bootstrap=args.n_bootstrap, seed=args.seed)
            out[ds_name][method] = {
                "pair_bootstrap": ci_pair,
                "msa_cluster_bootstrap": ci_msa,
                "gene_cluster_bootstrap": ci_gene,
            }
            print(f"    {method:>10}  rho={ci_pair['point']:.4f}  "
                  f"pair-CI=[{ci_pair['lo']:.4f},{ci_pair['hi']:.4f}] "
                  f"msa-CI=[{ci_msa['lo']:.4f},{ci_msa['hi']:.4f}] "
                  f"gene-CI=[{ci_gene['lo']:.4f},{ci_gene['hi']:.4f}]  "
                  f"widths: {ci_pair['hi']-ci_pair['lo']:.4f}/"
                  f"{ci_msa['hi']-ci_msa['lo']:.4f}/{ci_gene['hi']-ci_gene['lo']:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
