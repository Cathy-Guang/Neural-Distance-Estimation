#!/usr/bin/env python3
"""Test-set evaluation: per-bin MSE + tree reconstruction (NJ → Robinson-Foulds).

Usage:
    python evaluation/evaluate_test_set.py \
        --checkpoint <path/to/best_model.pt> \
        --config <path/to/config.yaml> \
        --data-root <SRH-format corpus directory> \
        --n-samples 100000 --gpu 0
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))
# Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
import os as _os, sys as _sys
_bundle = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
    _bundle = _os.path.dirname(_bundle)
for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from nde.data.dataloader import collate_fn
from nde.tokenization.character import CharacterTokenizer
from training.train import build_exp1_model, load_exp1_config
from nde.data.srh_dataset import SRHDataset, get_srh_splits

logger = logging.getLogger(__name__)

DISTANCE_BINS = [
    (0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0),
    (2.0, 2.5), (2.5, 3.0), (3.0, 4.0), (4.0, float("inf")),
]


def evaluate_distances(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute overall + per-bin distance metrics."""
    overall_mse = float(np.mean((y_true - y_pred) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    overall_r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    bins = []
    for lo, hi in DISTANCE_BINS:
        mask = (y_true >= lo) & (y_true < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({"bin": f"[{lo:.1f},{hi:.1f})" if hi < 99 else f"[{lo:.1f},+inf)",
                         "count": 0})
            continue
        yt, yp = y_true[mask], y_pred[mask]
        label = f"[{lo:.1f},+inf)" if hi == float("inf") else f"[{lo:.1f},{hi:.1f})"
        bins.append({
            "bin": label, "count": count,
            "true_mean": float(yt.mean()), "pred_mean": float(yp.mean()),
            "mse": float(np.mean((yt - yp) ** 2)),
            "pred_min": float(yp.min()), "pred_max": float(yp.max()),
        })

    return {
        "overall_mse": overall_mse, "overall_r2": overall_r2,
        "pred_min": float(y_pred.min()), "pred_max": float(y_pred.max()),
        "n_samples": len(y_true), "bins": bins,
    }


def evaluate_trees(grouped: dict, data_root: str) -> dict:
    """Reconstruct trees via NJ and compute Robinson-Foulds distances."""
    try:
        from nde.evaluation.tree_reconstruction import neighbor_joining
        from nde.evaluation.tree_comparison import robinson_foulds
    except ImportError as e:
        logger.warning(f"Tree eval dependencies missing ({e}), skipping.")
        return {"error": str(e)}

    nrf_pred_vs_gt = []
    nrf_gtnj_vs_gt = []
    tree_results = []

    data_path = Path(data_root)

    for (tree_id, msa_id), pairs in grouped.items():
        try:
            # Get leaf names from pairs
            leaf_set = set()
            for p in pairs:
                leaf_set.add(p["name_a"])
                leaf_set.add(p["name_b"])
            leaves = sorted(leaf_set)
            n = len(leaves)
            if n < 4:
                continue

            name_to_idx = {name: i for i, name in enumerate(leaves)}

            # Build predicted and ground truth distance matrices
            pred_mat = np.zeros((n, n), dtype=np.float64)
            gt_mat = np.zeros((n, n), dtype=np.float64)
            for p in pairs:
                i, j = name_to_idx[p["name_a"]], name_to_idx[p["name_b"]]
                pred_mat[i, j] = pred_mat[j, i] = p["pred"]
                gt_mat[i, j] = gt_mat[j, i] = p["target"]

            # NJ reconstruction
            pred_newick = neighbor_joining(leaves, pred_mat)
            gt_nj_newick = neighbor_joining(leaves, gt_mat)

            # Ground truth tree from file
            treefile = data_path / "trees" / f"{tree_id}.newick"
            if not treefile.exists():
                # Try alternative nested path
                treefile = data_path / tree_id / f"msa_{msa_id}" / "msa.full.treefile"
            if not treefile.exists():
                continue
            gt_newick = treefile.read_text().strip()

            # RF comparisons
            rf_pred = robinson_foulds(pred_newick, gt_newick)
            rf_gtnj = robinson_foulds(gt_nj_newick, gt_newick)

            nrf_pred_vs_gt.append(rf_pred["normalized_rf"])
            nrf_gtnj_vs_gt.append(rf_gtnj["normalized_rf"])

            # Per-tree MSE
            mask = gt_mat > 0
            tree_mse = float(np.mean((pred_mat[mask] - gt_mat[mask]) ** 2)) if mask.any() else 0.0

            tree_results.append({
                "tree_id": tree_id, "msa_id": msa_id, "n_leaves": n,
                "nrf_pred": rf_pred["normalized_rf"],
                "nrf_gtnj": rf_gtnj["normalized_rf"],
                "tree_mse": tree_mse,
                "mean_distance": float(gt_mat[mask].mean()) if mask.any() else 0.0,
            })

        except Exception as e:
            logger.warning(f"Tree eval failed for {tree_id}/msa_{msa_id}: {e}")

    if not nrf_pred_vs_gt:
        return {"error": "No trees evaluated successfully"}

    nrf_pred = np.array(nrf_pred_vs_gt)
    nrf_gt = np.array(nrf_gtnj_vs_gt)

    return {
        "n_trees": len(nrf_pred),
        "pred_nj_vs_gt_tree": {
            "mean_nrf": float(nrf_pred.mean()),
            "median_nrf": float(np.median(nrf_pred)),
            "std_nrf": float(nrf_pred.std()),
            "perfect_pct": float((nrf_pred == 0).mean() * 100),
        },
        "gt_nj_vs_gt_tree": {
            "mean_nrf": float(nrf_gt.mean()),
            "median_nrf": float(np.median(nrf_gt)),
            "std_nrf": float(nrf_gt.std()),
            "perfect_pct": float((nrf_gt == 0).mean() * 100),
        },
        "per_tree": tree_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Test-set evaluation with tree reconstruction")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--n-samples", type=int, default=100000)
    parser.add_argument("--n-trees", type=int, default=500,
                        help="Max number of trees for NJ/RF evaluation")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    cfg = load_exp1_config(args.config)
    tokenizer = CharacterTokenizer()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # Load model
    model = build_exp1_model(cfg, vocab_size=tokenizer.vocab_size)
    model.to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info(f"Loaded checkpoint from {args.checkpoint}")

    # Build TEST dataset
    splits = get_srh_splits(args.data_root, seed=args.seed)
    logger.info(f"Test trees: {len(splits['test'])}")
    test_ds = SRHDataset(
        data_root=args.data_root,
        tree_ids=splits["test"],
        tokenizer=tokenizer,
        max_seq_length=cfg.get("max_seq_length", 512),
    )
    logger.info(f"Test dataset: {len(test_ds)} pairs")

    # --- Part 1: Distance prediction evaluation ---
    rng = np.random.RandomState(args.seed)
    n = min(args.n_samples, len(test_ds))
    indices = rng.choice(len(test_ds), size=n, replace=False)

    all_true, all_pred = [], []
    with torch.no_grad():
        for s in range(0, n, 256):
            e = min(s + 256, n)
            batch = [test_ds[int(i)] for i in indices[s:e]]
            c = collate_fn(batch)
            sa = c["seq_a"].to(device)
            sb = c["seq_b"].to(device)
            la = c["lengths_a"].to(device)
            lb = c["lengths_b"].to(device)
            ms = c.get("msa_stats")
            if ms is not None:
                ms = ms.to(device)
            cc = c.get("column_conservation")
            if cc is not None:
                cc = cc.to(device)
            preds = model(sa, sb, la, lb, msa_stats=ms, column_conservation=cc)
            all_true.append(c["distances"].numpy())
            all_pred.append(preds.cpu().numpy())
            if (s // 256) % 50 == 0:
                logger.info(f"  Inference: {s}/{n}")

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    dist_results = evaluate_distances(y_true, y_pred)

    print("\n" + "=" * 80)
    print("TEST SET — Distance Prediction")
    print("=" * 80)
    print(f"  Overall MSE={dist_results['overall_mse']:.6f}  "
          f"R2={dist_results['overall_r2']:.4f}  "
          f"pred_range=[{dist_results['pred_min']:.3f}, {dist_results['pred_max']:.3f}]")
    print(f"  {'Bin':<15s} {'Count':>7s} {'TrueMean':>10s} {'PredMean':>10s} "
          f"{'MSE':>10s} {'PredMin':>10s} {'PredMax':>10s}")
    print(f"  {'-'*73}")
    for b in dist_results["bins"]:
        if b["count"] == 0:
            continue
        print(f"  {b['bin']:<15s} {b['count']:>7d} {b['true_mean']:>10.4f} "
              f"{b['pred_mean']:>10.4f} {b['mse']:>10.6f} "
              f"{b['pred_min']:>10.4f} {b['pred_max']:>10.4f}")

    # --- Part 2: Tree reconstruction evaluation ---
    logger.info(f"\nCollecting complete MSA pairs for tree reconstruction...")

    # Group all pairs by (tree_id, msa_id) — need complete MSAs
    # Use a subset of test trees for efficiency
    test_tree_ids = splits["test"][:args.n_trees]
    tree_ds = SRHDataset(
        data_root=args.data_root,
        tree_ids=test_tree_ids,
        tokenizer=tokenizer,
        max_seq_length=cfg.get("max_seq_length", 512),
    )
    logger.info(f"Tree eval dataset: {len(tree_ds)} pairs from {len(test_tree_ids)} trees")

    grouped = defaultdict(list)
    with torch.no_grad():
        for s in range(0, len(tree_ds), 256):
            e = min(s + 256, len(tree_ds))
            items = [tree_ds[i] for i in range(s, e)]
            c = collate_fn(items)
            sa = c["seq_a"].to(device)
            sb = c["seq_b"].to(device)
            la = c["lengths_a"].to(device)
            lb = c["lengths_b"].to(device)
            ms = c.get("msa_stats")
            if ms is not None:
                ms = ms.to(device)
            cc = c.get("column_conservation")
            if cc is not None:
                cc = cc.to(device)
            preds = model(sa, sb, la, lb, msa_stats=ms, column_conservation=cc)
            preds_np = preds.cpu().numpy()
            dists_np = c["distances"].numpy()

            for i in range(len(preds_np)):
                item = items[i]
                grouped[(item["tree_id"], item["msa_id"])].append({
                    "name_a": item["name_a"], "name_b": item["name_b"],
                    "pred": float(preds_np[i]), "target": float(dists_np[i]),
                })

            if (s // 256) % 100 == 0:
                logger.info(f"  Tree inference: {s}/{len(tree_ds)}")

    logger.info(f"Collected {len(grouped)} MSAs for tree reconstruction")
    tree_results = evaluate_trees(grouped, args.data_root)

    print("\n" + "=" * 80)
    print("TEST SET — Tree Reconstruction (NJ → Robinson-Foulds)")
    print("=" * 80)

    if "error" in tree_results:
        print(f"  Error: {tree_results['error']}")
    else:
        pred = tree_results["pred_nj_vs_gt_tree"]
        gt = tree_results["gt_nj_vs_gt_tree"]
        print(f"  Trees evaluated: {tree_results['n_trees']}")
        print(f"  NJ(predicted) vs ground truth tree:")
        print(f"    Mean nRF = {pred['mean_nrf']:.4f}  "
              f"Median nRF = {pred['median_nrf']:.4f}  "
              f"Perfect = {pred['perfect_pct']:.1f}%")
        print(f"  NJ(true distances) vs ground truth tree (baseline):")
        print(f"    Mean nRF = {gt['mean_nrf']:.4f}  "
              f"Median nRF = {gt['median_nrf']:.4f}  "
              f"Perfect = {gt['perfect_pct']:.1f}%")

    # Save results
    out_path = Path(args.checkpoint).parent / "test_evaluation.json"
    results = {"distance": dist_results, "tree": tree_results}
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    print(f"\nResults saved to {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
