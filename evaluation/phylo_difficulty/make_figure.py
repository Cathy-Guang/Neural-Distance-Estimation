#!/usr/bin/env python
"""Figure: simulated-vs-real predicted Pythia difficulty (four panels).

(a) difficulty densities for the simulated test set at full taxon count and
    under the <=30-taxon protocol, and for the pooled real corpora;
(b) per-corpus box plots (red = simulated, blue = real);
(c) empirical CDFs by group;
(d) difficulty vs patterns-per-taxon (the strongest single correlate).

Reads the per-corpus feature CSVs from --results-dir and writes a PDF+PNG.

Usage:
  python make_figure.py --results-dir results --out outputs/fig_difficulty
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

# label -> (display, category), and colours per category
CORPORA = {
    "zhi_test_full": ("Sim test, full taxa", "Sim (full)"),
    "zhi_cap30":     ("Sim test, <=30 taxa", "Sim (cap-30)"),
    "onekite":       ("1KITE (arthropod)",   "Real"),
    "orthomam":      ("OrthoMaM (mammal)",   "Real"),
    "ds_lakner":     ("DS1-8 (benchmark)",   "Real"),
}
CAT_COLOR = {"Sim (full)": "#C44E52", "Sim (cap-30)": "#DD8452", "Real": "#4C72B0"}
CAT_ORDER = ["Sim (full)", "Sim (cap-30)", "Real"]


def load_all(results_dir):
    frames = []
    for label in CORPORA:
        d = pd.read_csv(os.path.join(results_dir, f"{label}_features.csv"))
        d = d[pd.to_numeric(d["difficulty"], errors="coerce").notna()].copy()
        d["difficulty"] = d["difficulty"].astype(float)
        d["label"] = label
        d["category"] = CORPORA[label][1]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="outputs/fig_difficulty")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    df = load_all(args.results_dir)
    cat_arr = {c: df[df.category == c]["difficulty"].to_numpy() for c in CAT_ORDER}

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    xs = np.linspace(0, 1, 300)

    # (a) densities
    ax = axes[0, 0]
    for c in CAT_ORDER:
        a = cat_arr[c]; col = CAT_COLOR[c]
        kde = gaussian_kde(a)
        ax.fill_between(xs, kde(xs), alpha=0.30, color=col)
        ax.plot(xs, kde(xs), color=col, lw=2,
                label=f"{c} (n={len(a)}, med {np.median(a):.2f})")
        ax.axvline(np.median(a), color=col, ls="--", lw=1.2)
    for x in (0.7, 0.8):
        ax.axvline(x, color="gray", ls=":", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Pythia difficulty"); ax.set_ylabel("density")
    ax.set_title("(a) Difficulty: sim (full & cap-30) vs real")
    ax.legend(fontsize=8)

    # (b) per-corpus box + jitter
    ax = axes[0, 1]
    order = (df.groupby("label")["difficulty"].median()
             .sort_values(ascending=False).index.tolist())
    boxes = [df[df.label == l]["difficulty"].to_numpy() for l in order]
    bp = ax.boxplot(boxes, showfliers=False, patch_artist=True, widths=0.6,
                    medianprops=dict(color="black"))
    for patch, l in zip(bp["boxes"], order):
        patch.set_facecolor(CAT_COLOR[CORPORA[l][1]]); patch.set_alpha(0.55)
    for i, (l, a) in enumerate(zip(order, boxes), 1):
        jit = (np.random.default_rng(i).random(len(a)) - 0.5) * 0.32
        ax.scatter(np.full(len(a), i) + jit, a, s=5, alpha=0.25,
                   color=CAT_COLOR[CORPORA[l][1]], linewidths=0, zorder=3)
    for y in (0.7, 0.8):
        ax.axhline(y, color="crimson", ls="--", lw=1)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([CORPORA[l][0] for l in order], rotation=20, ha="right",
                       fontsize=8)
    ax.set_ylabel("Pythia difficulty"); ax.set_ylim(-0.02, 1.0)
    ax.set_title("(b) By corpus (red=sim, blue=real)")

    # (c) ECDFs
    ax = axes[1, 0]
    for c in CAT_ORDER:
        a = np.sort(cat_arr[c])
        ax.step(a, np.arange(1, len(a) + 1) / len(a), where="post",
                color=CAT_COLOR[c], lw=2, label=c)
    ax.axvline(0.7, color="gray", ls="--", lw=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Pythia difficulty"); ax.set_ylabel("cumulative fraction")
    ax.set_title("(c) ECDF by group"); ax.legend(fontsize=8, loc="lower right")

    # (d) mechanism
    ax = axes[1, 1]
    for c in CAT_ORDER:
        sub = df[df.category == c]
        ax.scatter(pd.to_numeric(sub["patterns_over_taxa"], errors="coerce"),
                   sub["difficulty"], s=8, alpha=0.3, color=CAT_COLOR[c],
                   linewidths=0, label=c)
    ax.set_xscale("log")
    for y in (0.7, 0.8):
        ax.axhline(y, color="gray", ls=":", lw=1)
    ax.set_xlabel("Patterns / taxon (log) -- information density")
    ax.set_ylabel("Pythia difficulty"); ax.set_ylim(-0.02, 1.0)
    ax.set_title("(d) Mechanism: information density"); ax.legend(fontsize=8)

    fig.suptitle("Predicted phylogenetic difficulty: simulated vs real alignments",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}.pdf and {args.out}.png")


if __name__ == "__main__":
    main()
