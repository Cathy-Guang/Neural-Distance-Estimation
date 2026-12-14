#!/usr/bin/env python
"""Aggregate per-alignment Pythia scores into the paper's difficulty results.

Reads the per-corpus feature CSVs produced by score_pythia.py and reproduces,
for the Dataset-difficulty analysis of the paper:

  1. Per-corpus difficulty statistics  (n, median, mean, max, %>=0.7)
     -> outputs/difficulty_by_corpus.csv   [paper Table `tab:difficulty_full`]
  2. Simulated-vs-real effect sizes  (Mann-Whitney U p, common-language AUC)
     for the full-taxa and size-matched (<=30-taxon) simulated sets against the
     pooled real corpora           -> printed + outputs/sim_vs_real_stats.csv
  3. Spearman correlations of each Pythia feature with difficulty, across all
     scored alignments             -> outputs/feature_correlations.csv

Difficulty is a per-alignment property, so every scored alignment is one
observation (per-MSA pooling); the script also prints a per-tree-aggregated
robustness view for the simulated test set.

Usage:
  python analyze.py --results-dir RESULTS --out-dir OUT
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

# corpus label (in the CSV `label` column) -> (display name, type), in table order
CORPORA = [
    ("zhi_test_full", "Simulated test (full taxa)",     "simulated"),
    ("zhi_cap30",     "Simulated test (<=30 taxa)",     "simulated"),
    ("onekite",       "1KITE (arthropod)",              "real"),
    ("ds_lakner",     "DS1-DS8 (Lakner)",               "real"),
    ("orthomam",      "OrthoMaM (mammal)",              "real"),
]
FEATURES = ["parsimony_rf", "patterns_over_taxa", "entropy",
            "proportion_invariant", "unique_topologies", "sites_over_taxa",
            "bollback", "n_patterns", "n_sites", "n_taxa", "proportion_gaps",
            "patterns_over_sites", "pattern_entropy"]


def load(results_dir, label):
    df = pd.read_csv(os.path.join(results_dir, f"{label}_features.csv"))
    df = df[pd.to_numeric(df["difficulty"], errors="coerce").notna()].copy()
    df["difficulty"] = df["difficulty"].astype(float)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data = {}
    for label, name, typ in CORPORA:
        data[label] = load(args.results_dir, label)

    # ---- 1. per-corpus statistics (paper Table tab:difficulty_full) ----
    rows = []
    for label, name, typ in CORPORA:
        d = data[label]["difficulty"]
        rows.append(dict(corpus=name, type=typ, n=len(d),
                         median=round(d.median(), 3), mean=round(d.mean(), 3),
                         max=round(d.max(), 3),
                         pct_ge_0_7=round(100 * (d >= 0.7).mean(), 1)))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out_dir, "difficulty_by_corpus.csv"),
                 index=False)
    print("=== Per-corpus predicted Pythia difficulty (Table tab:difficulty_full) ===")
    print(table.to_string(index=False))

    # ---- 2. simulated vs real effect sizes ----
    real = pd.concat([data["orthomam"], data["onekite"], data["ds_lakner"]])
    realv = real["difficulty"].to_numpy()
    sv_rows = []
    print(f"\n=== Simulated vs real (pooled real n={len(realv)}, "
          f"median={np.median(realv):.3f}) ===")
    for label, name in [("zhi_test_full", "Simulated full taxa"),
                        ("zhi_cap30", "Simulated <=30 taxa")]:
        s = data[label]["difficulty"].to_numpy()
        u, p = mannwhitneyu(s, realv, alternative="two-sided")
        auc = u / (len(s) * len(realv))   # P(sim > real), common-language effect size
        sv_rows.append(dict(comparison=name, n_sim=len(s),
                            median_sim=round(float(np.median(s)), 3),
                            mannwhitney_p=p, auc_sim_gt_real=round(auc, 3)))
        print(f"  {name:22s} n={len(s):4d} median={np.median(s):.3f}  "
              f"vs real: MWU p={p:.2e}, AUC=P(sim>real)={auc:.3f}")
    pd.DataFrame(sv_rows).to_csv(
        os.path.join(args.out_dir, "sim_vs_real_stats.csv"), index=False)

    # ---- 3. feature correlations across all scored alignments ----
    alld = pd.concat(data.values())
    cor = []
    for c in FEATURES:
        v = pd.to_numeric(alld[c], errors="coerce")
        m = v.notna()
        if m.sum() < 3 or v[m].nunique() < 2:
            continue
        rho, p = spearmanr(v[m], alld["difficulty"][m])
        cor.append(dict(feature=c, spearman_rho=round(float(rho), 3),
                        p_value=p, n=int(m.sum())))
    cor = sorted(cor, key=lambda r: -abs(r["spearman_rho"]))
    pd.DataFrame(cor).to_csv(
        os.path.join(args.out_dir, "feature_correlations.csv"), index=False)
    print(f"\n=== Spearman correlation of features with difficulty "
          f"(n={len(alld)} alignments) ===")
    for r in cor:
        print(f"  {r['feature']:22s} rho={r['spearman_rho']:+.3f}")

    # ---- robustness: per-tree aggregation of the simulated test set ----
    print("\n=== Robustness: simulated full-taxa, per-tree aggregation ===")
    ft = data["zhi_test_full"].copy()
    ft["tree"] = ft["file"].str.replace(r"_msa_\d+\.fasta$", "", regex=True)
    print(f"  per-MSA pooled (reported): n={len(ft)} "
          f"median={ft.difficulty.median():.3f} "
          f"%>=0.7={100*(ft.difficulty>=0.7).mean():.1f}")
    for how in ("mean", "median"):
        g = ft.groupby("tree")["difficulty"].agg(how)
        print(f"  per-tree {how:6s}:            n={len(g)} "
              f"median={g.median():.3f} %>=0.7={100*(g>=0.7).mean():.1f}")

    print(f"\nWrote: difficulty_by_corpus.csv, sim_vs_real_stats.csv, "
          f"feature_correlations.csv  -> {args.out_dir}/")


if __name__ == "__main__":
    main()
