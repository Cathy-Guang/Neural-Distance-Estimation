#!/usr/bin/env python3
"""Bootstrap CIs + Holm-Bonferroni correction for the paper's headline tables.

Reusable helpers:
- bootstrap_metric_ci: paired bootstrap (resample pairs WITH replacement,
  recompute metric on each resample) for any metric callable.
- holm_bonferroni: apply Holm step-down correction to a dict of raw p-values.

CLI driver: given a JSON with {method_name: array_of_predictions} +
{ref: array_of_targets}, output bootstrapped CIs for Pearson r and
Spearman rho per method, and pairwise Holm-Bonferroni-corrected p-values
for "method A beats method B".

The paper currently claims bootstrap CIs and Holm-Bonferroni at
main.tex:337 and main.tex:459 but the procedure was never committed
to the codebase — this file is the missing implementation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.stats import pearsonr, spearmanr


def bootstrap_metric_ci(
    est: np.ndarray,
    ref: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> dict:
    """Paired-bootstrap CI for a single metric over pair-level (est, ref).

    If ``groups`` is provided (length-N array of group IDs, one per pair),
    performs CLUSTER bootstrap: resample groups with replacement and use all
    pairs from each sampled group. This is the right procedure when pairs
    are not independent (e.g., 4 sub-alignments of n=8/12/16/20 taxa drawn
    from the same gene — pseudo-replication). Without grouping, CIs are
    artificially tight by a factor of ~sqrt(avg group size).
    """
    rng = np.random.default_rng(seed)
    mask = np.isfinite(est) & np.isfinite(ref)
    est = est[mask]; ref = ref[mask]
    if groups is not None:
        groups = np.asarray(groups)[mask]
    point = float(metric(est, ref))
    boots = np.empty(n_bootstrap)
    if groups is None:
        # Pair-level bootstrap
        for b in range(n_bootstrap):
            idx = rng.integers(0, len(est), size=len(est))
            boots[b] = metric(est[idx], ref[idx])
    else:
        # Cluster bootstrap: resample groups, then include all pairs from each
        unique_groups = np.unique(groups)
        group_to_idx = {g: np.where(groups == g)[0] for g in unique_groups}
        n_groups = len(unique_groups)
        for b in range(n_bootstrap):
            sampled = rng.choice(unique_groups, size=n_groups, replace=True)
            idx_lists = [group_to_idx[g] for g in sampled]
            idx = np.concatenate(idx_lists)
            boots[b] = metric(est[idx], ref[idx])
    alpha = 1 - confidence
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return {"point": point, "lo": lo, "hi": hi, "se": float(boots.std()),
            "n": int(mask.sum()),
            "n_groups": (int(len(np.unique(groups))) if groups is not None else None),
            "n_bootstrap": n_bootstrap, "confidence": confidence,
            "method": ("cluster_bootstrap" if groups is not None else "pair_bootstrap")}


def bootstrap_pairwise_difference(
    est_a: np.ndarray,
    est_b: np.ndarray,
    ref: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> dict:
    """Paired bootstrap on metric(A) - metric(B) over the SAME resampled pairs.
    Returns one-sided p-value for H0: metric(A) <= metric(B) (i.e., A wins if
    p is small). If ``groups`` is provided, performs cluster bootstrap."""
    rng = np.random.default_rng(seed)
    mask = np.isfinite(est_a) & np.isfinite(est_b) & np.isfinite(ref)
    est_a = est_a[mask]; est_b = est_b[mask]; ref = ref[mask]
    if groups is not None:
        groups = np.asarray(groups)[mask]
        unique_groups = np.unique(groups)
        group_to_idx = {g: np.where(groups == g)[0] for g in unique_groups}
        n_groups = len(unique_groups)
    diffs = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        if groups is None:
            idx = rng.integers(0, len(ref), size=len(ref))
        else:
            sampled = rng.choice(unique_groups, size=n_groups, replace=True)
            idx = np.concatenate([group_to_idx[g] for g in sampled])
        diffs[b] = metric(est_a[idx], ref[idx]) - metric(est_b[idx], ref[idx])
    p = float((diffs <= 0).mean())
    return {"mean_diff": float(diffs.mean()), "diff_lo": float(np.percentile(diffs, 2.5)),
            "diff_hi": float(np.percentile(diffs, 97.5)), "p_value": p,
            "n": int(mask.sum()),
            "n_groups": (int(len(np.unique(groups))) if groups is not None else None),
            "n_bootstrap": n_bootstrap,
            "method": ("cluster_bootstrap" if groups is not None else "pair_bootstrap")}


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down correction. Returns per-hypothesis: {raw_p, adj_p, reject_at_alpha}."""
    keys = list(p_values.keys())
    raw = np.array([p_values[k] for k in keys])
    n = len(raw)
    order = np.argsort(raw)
    adj = np.empty(n)
    prev = 0.0
    for rank, idx in enumerate(order):
        weight = n - rank
        adj_p = min(1.0, max(prev, raw[idx] * weight))
        adj[idx] = adj_p
        prev = adj_p
    return {keys[i]: {"raw_p": float(raw[i]), "adj_p": float(adj[i]),
                       "reject_at_alpha": bool(adj[i] <= alpha)} for i in range(n)}


def _pearson_r(e, r):
    if e.std() == 0 or r.std() == 0 or len(e) < 2:
        return 0.0
    return float(pearsonr(e, r)[0])


def _spearman_rho(e, r):
    if len(e) < 2:
        return 0.0
    return float(spearmanr(e, r)[0])


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--input-json", required=True,
                   help="JSON file with {ref: [...], methods: {name: [...]}}")
    p.add_argument("--metric", choices=["pearson", "spearman"], default="spearman")
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--baseline", default="JC",
                   help="Reference method for pairwise H0 (others compared to this)")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw = json.load(open(args.input_json))
    ref = np.array(raw["ref"])
    methods = {k: np.array(v) for k, v in raw["methods"].items()}
    groups = np.array(raw.get("groups")) if raw.get("groups") is not None else None
    metric_fn = _pearson_r if args.metric == "pearson" else _spearman_rho

    # Per-method CI
    out = {"metric": args.metric, "n_bootstrap": args.n_bootstrap,
           "cluster_bootstrap": (groups is not None), "methods": {}}
    for name, est in methods.items():
        out["methods"][name] = bootstrap_metric_ci(
            est, ref, metric_fn, n_bootstrap=args.n_bootstrap, seed=args.seed,
            groups=groups,
        )

    # Pairwise diffs vs baseline
    if args.baseline in methods:
        base = methods[args.baseline]
        out["pairwise_vs_" + args.baseline] = {}
        raw_p = {}
        for name, est in methods.items():
            if name == args.baseline:
                continue
            diff = bootstrap_pairwise_difference(
                base, est, ref, metric_fn, n_bootstrap=args.n_bootstrap, seed=args.seed,
                groups=groups,
            )
            out["pairwise_vs_" + args.baseline][name] = diff
            raw_p[name] = diff["p_value"]
        if raw_p:
            out["holm_bonferroni"] = holm_bonferroni(raw_p, alpha=0.05)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out}")
    for name, ci in out["methods"].items():
        print(f"  {name:<20} {args.metric}={ci['point']:.4f}  CI [{ci['lo']:.4f}, {ci['hi']:.4f}]  "
              f"SE={ci['se']:.4f}")
    if args.baseline in methods and out.get("holm_bonferroni"):
        print(f"\nPairwise tests: {args.baseline} beats X (H0: {args.baseline} <= X)")
        for name, h in out["holm_bonferroni"].items():
            print(f"  {name:<20} raw_p={h['raw_p']:.4g}  adj_p={h['adj_p']:.4g}  reject={h['reject_at_alpha']}")


if __name__ == "__main__":
    cli()
