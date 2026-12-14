#!/usr/bin/env python3
"""Oracle test: Path-based distance features through the MSA.

The key insight: if d(A,B)=3 is too saturated to estimate directly from
sequence comparison, but there exists an intermediate sequence C in the MSA
where d(A,C)≈1.5 and d(C,B)≈1.5 (both in the "good" range), then:
    d_path(A,B) = d(A,C) + d(C,B) ≈ 3

This "routes around" the saturation ceiling by using transitive distance
estimates through the MSA graph.

Features computed:
  1. Direct JC distance (existing, saturates at ~2.2)
  2. min_C [d(A,C) + d(C,B)] — shortest 1-hop path through MSA
  3. min_{C,D} [d(A,C) + d(C,D) + d(D,B)] — shortest 2-hop path
  4. Median of [d(A,C) + d(C,B)] over all C — robust path estimate
  5. Std of [d(A,C) + d(C,B)] — spread of path estimates
  6. min_C max(d(A,C), d(C,B)) — "balanced" path (avoids one-sided)
  7. Number of intermediate sequences with d<1.5 to both A and B
  8. Weighted path: sum of paths weighted by 1/uncertainty

Usage:
    python oracle/extras/oracle_test_path.py \
        --data-root outputs/data/srh_generated/srh_none
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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

from nde.tokenization.character import CharacterTokenizer
from nde.data.srh_dataset import SRHDataset, get_srh_splits

logger = logging.getLogger(__name__)

# Token IDs: PAD=0, UNK=1, A=2, C=3, G=4, T=5, gap=6
TRANSITIONS = {(2, 4), (4, 2), (3, 5), (5, 3)}


def compute_jc_distance(tokens_a: np.ndarray, tokens_b: np.ndarray) -> float:
    """Compute JC distance between two tokenized sequences."""
    non_gap = (tokens_a >= 2) & (tokens_a <= 5) & (tokens_b >= 2) & (tokens_b <= 5)
    a_ng = tokens_a[non_gap]
    b_ng = tokens_b[non_gap]
    L = len(a_ng)
    if L == 0:
        return 0.0
    p = np.sum(a_ng != b_ng) / L
    p_clip = min(p, 0.749)
    if p_clip < 0.001:
        return p_clip
    return -0.75 * np.log(1.0 - 4.0 / 3.0 * p_clip)


def compute_pairwise_features(tokens_a: np.ndarray, tokens_b: np.ndarray) -> np.ndarray:
    """Standard pairwise features (8 features)."""
    mask = (tokens_a > 0) & (tokens_b > 0)
    a = tokens_a[mask]
    b = tokens_b[mask]
    L = len(a)
    if L == 0:
        return np.zeros(8, dtype=np.float32)

    non_gap = (a >= 2) & (a <= 5) & (b >= 2) & (b <= 5)
    a_ng = a[non_gap]
    b_ng = b[non_gap]
    L_ng = len(a_ng)

    matches = np.sum(a == b)
    gaps = np.sum((a == 6) | (b == 6))
    match_frac = matches / L

    n_ti = n_tv = 0
    if L_ng > 0:
        for ai, bi in zip(a_ng, b_ng):
            if ai == bi:
                continue
            if (int(ai), int(bi)) in TRANSITIONS:
                n_ti += 1
            else:
                n_tv += 1

    ti_frac = n_ti / L_ng if L_ng > 0 else 0.0
    tv_frac = n_tv / L_ng if L_ng > 0 else 0.0
    p_diff = (n_ti + n_tv) / L_ng if L_ng > 0 else 0.0

    p_clipped = min(p_diff, 0.749)
    jc_dist = -0.75 * np.log(1.0 - 4.0 / 3.0 * p_clipped) if p_clipped > 0.001 else p_clipped
    log_match = np.log(max(match_frac, 0.001))

    return np.array([
        match_frac, ti_frac, tv_frac, gaps / L,
        L / 1000.0, jc_dist, p_diff, log_match,
    ], dtype=np.float32)


def compute_all_pairwise_jc(token_dict: dict[str, np.ndarray]) -> dict[tuple[str, str], float]:
    """Compute JC distances for all pairs in an MSA."""
    names = list(token_dict.keys())
    result = {}
    for i, j in combinations(range(len(names)), 2):
        d = compute_jc_distance(token_dict[names[i]], token_dict[names[j]])
        result[(names[i], names[j])] = d
        result[(names[j], names[i])] = d
    return result


def compute_path_features(
    name_a: str,
    name_b: str,
    jc_direct: float,
    token_dict: dict[str, np.ndarray],
    all_jc: dict[tuple[str, str], float],
) -> np.ndarray:
    """Compute path-based features for a pair (A, B) through the MSA.

    Returns 10 features:
        [shortest_1hop, median_1hop, std_1hop, min_balanced,
         n_good_intermediates, shortest_2hop, median_2hop,
         path_vs_direct_ratio, max_1hop, percentile_25_1hop]
    """
    other_names = [n for n in token_dict.keys() if n != name_a and n != name_b]

    if len(other_names) == 0:
        # No intermediate sequences — return defaults
        return np.array([
            jc_direct, jc_direct, 0.0, jc_direct,
            0.0, jc_direct, jc_direct,
            1.0, jc_direct, jc_direct,
        ], dtype=np.float32)

    # 1-hop paths: d(A,C) + d(C,B) for each intermediate C
    one_hop_dists = []
    balanced_dists = []  # max(d(A,C), d(C,B)) — "balanced" measure
    for c in other_names:
        d_ac = all_jc.get((name_a, c), jc_direct)
        d_cb = all_jc.get((c, name_b), jc_direct)
        one_hop_dists.append(d_ac + d_cb)
        balanced_dists.append(max(d_ac, d_cb))

    one_hop = np.array(one_hop_dists)
    balanced = np.array(balanced_dists)

    shortest_1hop = float(np.min(one_hop))
    median_1hop = float(np.median(one_hop))
    std_1hop = float(np.std(one_hop))
    min_balanced = float(np.min(balanced))
    max_1hop = float(np.max(one_hop))
    p25_1hop = float(np.percentile(one_hop, 25))

    # Count intermediates where both legs are < 1.5 (unsaturated range)
    n_good = 0
    for c in other_names:
        d_ac = all_jc.get((name_a, c), jc_direct)
        d_cb = all_jc.get((c, name_b), jc_direct)
        if d_ac < 1.5 and d_cb < 1.5:
            n_good += 1
    n_good_norm = n_good / max(len(other_names), 1)

    # 2-hop paths: d(A,C) + d(C,D) + d(D,B) for each pair (C, D)
    if len(other_names) >= 2:
        two_hop_dists = []
        for c, d in combinations(other_names, 2):
            d_ac = all_jc.get((name_a, c), jc_direct)
            d_cd = all_jc.get((c, d), jc_direct)
            d_db = all_jc.get((d, name_b), jc_direct)
            two_hop_dists.append(d_ac + d_cd + d_db)
            # Also try the other direction
            d_ad = all_jc.get((name_a, d), jc_direct)
            d_dc = all_jc.get((d, c), jc_direct)
            d_cb = all_jc.get((c, name_b), jc_direct)
            two_hop_dists.append(d_ad + d_dc + d_cb)
        two_hop = np.array(two_hop_dists)
        shortest_2hop = float(np.min(two_hop))
        median_2hop = float(np.median(two_hop))
    else:
        shortest_2hop = shortest_1hop
        median_2hop = median_1hop

    # Ratio of path to direct (>1 means path is longer, which is expected;
    # how much longer tells us about tree structure)
    ratio = shortest_1hop / max(jc_direct, 0.01)

    return np.array([
        shortest_1hop, median_1hop, std_1hop, min_balanced,
        n_good_norm, shortest_2hop, median_2hop,
        ratio, max_1hop, p25_1hop,
    ], dtype=np.float32)


def extract_features(dataset: SRHDataset, n_samples: int, seed: int = 42):
    """Extract pairwise + path-based features."""
    rng = np.random.RandomState(seed)
    n_samples = min(n_samples, len(dataset))
    indices = rng.choice(len(dataset), size=n_samples, replace=False)

    # Cache all pairwise JC distances per MSA
    jc_cache: dict[tuple[int, int], dict[tuple[str, str], float]] = {}

    pairwise_feats = []
    path_feats = []
    distances = []

    for count, idx in enumerate(indices):
        sample = dataset[int(idx)]
        tokens_a = sample["tokens_a"].numpy()
        tokens_b = sample["tokens_b"].numpy()
        name_a = sample["name_a"]
        name_b = sample["name_b"]

        # Pairwise features
        pw = compute_pairwise_features(tokens_a, tokens_b)
        pairwise_feats.append(pw)
        distances.append(sample["distance"])

        # Get MSA info
        tree_id = int(sample["tree_id"].replace("tree_", ""))
        msa_id = sample["msa_id"]
        key = (tree_id, msa_id)

        # Get all sequences from this MSA
        token_dict = dataset._fasta_cache[key]

        # Compute all pairwise JC distances (cached per MSA)
        if key not in jc_cache:
            jc_cache[key] = compute_all_pairwise_jc(token_dict)

        # Path features
        jc_direct = pw[5]  # JC distance from pairwise features
        path = compute_path_features(name_a, name_b, jc_direct, token_dict, jc_cache[key])
        path_feats.append(path)

        if (count + 1) % 10000 == 0:
            logger.info(f"  Extracted {count + 1}/{n_samples} "
                        f"({len(jc_cache)} unique MSAs)")

    logger.info(f"  Total unique MSAs accessed: {len(jc_cache)}")
    return (np.stack(pairwise_feats), np.stack(path_feats),
            np.array(distances, dtype=np.float32))


def run_experiment(name, X_train, y_train, X_val, y_val, epochs=200, lr=1e-3):
    input_dim = X_train.shape[1]
    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=512, shuffle=True
    )
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=512
    )

    model = nn.Sequential(
        nn.Linear(input_dim, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 1)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_mse = float("inf")
    best_state = None
    patience = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for X_b, y_b in train_dl:
            pred = model(X_b).squeeze(-1)
            loss = nn.functional.mse_loss(pred, y_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for X_b, y_b in val_dl:
                preds.append(model(X_b).squeeze(-1).numpy())
                trues.append(y_b.numpy())
        y_pred = np.concatenate(preds)
        y_true = np.concatenate(trues)
        val_mse = float(np.mean((y_true - y_pred) ** 2))

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= 30:
            break

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X_b, y_b in val_dl:
            preds.append(model(X_b).squeeze(-1).numpy())
            trues.append(y_b.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)

    mse = float(np.mean((y_true - y_pred) ** 2))
    r2 = 1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)

    print(f"\n{'='*80}")
    print(f"  {name}")
    print(f"{'='*80}")
    print(f"  Input dim:  {input_dim}")
    print(f"  MSE:        {mse:.6f}")
    print(f"  R²:         {r2:.6f}")
    print(f"  Pred range: [{y_pred.min():.4f}, {y_pred.max():.4f}]")
    print(f"  True range: [{y_true.min():.4f}, {y_true.max():.4f}]")

    bins = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, float("inf"))]
    print(f"\n  {'Bin':<15s} {'Count':>7s} {'TrueMean':>10s} {'PredMean':>10s} "
          f"{'MSE':>10s} {'PredMin':>10s} {'PredMax':>10s}")
    print("  " + "-" * 73)
    for lo, hi in bins:
        m = (y_true >= lo) & (y_true < hi)
        n = int(m.sum())
        if n == 0:
            continue
        yt, yp = y_true[m], y_pred[m]
        label = f"[{lo:.1f},+inf)" if hi == float("inf") else f"[{lo:.1f},{hi:.1f})"
        print(f"  {label:<15s} {n:>7d} {yt.mean():>10.4f} {yp.mean():>10.4f} "
              f"{np.mean((yt-yp)**2):>10.6f} {yp.min():>10.4f} {yp.max():>10.4f}")

    return mse, r2, y_pred.min(), y_pred.max()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str,
                        default="outputs/data/srh_generated/srh_none")
    parser.add_argument("--n-train", type=int, default=50000)
    parser.add_argument("--n-val", type=int, default=10000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    splits = get_srh_splits(args.data_root, seed=42)
    tokenizer = CharacterTokenizer()

    logger.info("Building datasets...")
    train_ds = SRHDataset(args.data_root, splits["train"], tokenizer, max_seq_length=512)
    val_ds = SRHDataset(args.data_root, splits["val"], tokenizer, max_seq_length=512)

    logger.info(f"Extracting {args.n_train} train features (pairwise + path)...")
    pw_train, path_train, y_train = extract_features(train_ds, args.n_train, seed=42)
    logger.info(f"Extracting {args.n_val} val features (pairwise + path)...")
    pw_val, path_val, y_val = extract_features(val_ds, args.n_val, seed=123)

    # Path feature diagnostics
    path_names = [
        "shortest_1hop", "median_1hop", "std_1hop", "min_balanced",
        "n_good_intermediates", "shortest_2hop", "median_2hop",
        "path/direct_ratio", "max_1hop", "p25_1hop",
    ]
    logger.info("\nPath feature correlations with true distance:")
    for i, name in enumerate(path_names):
        corr = np.corrcoef(path_train[:, i], y_train)[0, 1]
        logger.info(f"  {name:>25s}: corr={corr:.4f}, "
                    f"range=[{path_train[:,i].min():.3f}, {path_train[:,i].max():.3f}]")

    # Key diagnostic: does shortest_1hop extend beyond JC saturation?
    jc_direct = pw_train[:, 5]
    shortest_1hop = path_train[:, 0]
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 10)]:
        mask = (y_train >= lo) & (y_train < hi)
        if mask.sum() < 10:
            continue
        logger.info(f"  d∈[{lo},{hi}): JC_direct={jc_direct[mask].mean():.3f}±{jc_direct[mask].std():.3f}, "
                    f"shortest_1hop={shortest_1hop[mask].mean():.3f}±{shortest_1hop[mask].std():.3f}")

    print("\n" + "#" * 80)
    print("# ORACLE TEST: PATH-BASED DISTANCE FEATURES")
    print("# Routing around saturation via intermediate MSA sequences")
    print("#" * 80)

    # Exp 1: Pairwise features only (baseline)
    run_experiment("Pairwise features only (8 features)",
                   pw_train, y_train, pw_val, y_val)

    # Exp 2: Path features only
    run_experiment("Path features only (10 features)",
                   path_train, y_train, path_val, y_val)

    # Exp 3: Pairwise + path (the key test)
    X_train_all = np.hstack([pw_train, path_train])
    X_val_all = np.hstack([pw_val, path_val])
    run_experiment("Pairwise + path features (18 features)",
                   X_train_all, y_train, X_val_all, y_val)

    # Exp 4: JC + path (compact)
    X_train_compact = np.hstack([pw_train[:, 5:6], path_train])
    X_val_compact = np.hstack([pw_val[:, 5:6], path_val])
    run_experiment("JC direct + path features (11 features)",
                   X_train_compact, y_train, X_val_compact, y_val)

    # Exp 5: Path + MSA stats (from the dataset)
    # Get MSA stats from the dataset's precomputed stats
    msa_train = []
    msa_val = []
    rng_train = np.random.RandomState(42)
    indices_train = rng_train.choice(len(train_ds), size=min(args.n_train, len(train_ds)), replace=False)
    for idx in indices_train:
        sample = train_ds[int(idx)]
        msa_train.append(sample["msa_stats"].numpy())
    msa_train = np.stack(msa_train)

    rng_val = np.random.RandomState(123)
    indices_val = rng_val.choice(len(val_ds), size=min(args.n_val, len(val_ds)), replace=False)
    for idx in indices_val:
        sample = val_ds[int(idx)]
        msa_val.append(sample["msa_stats"].numpy())
    msa_val = np.stack(msa_val)

    X_train_full = np.hstack([pw_train, path_train, msa_train])
    X_val_full = np.hstack([pw_val, path_val, msa_val])
    run_experiment("Pairwise + path + MSA stats (23 features)",
                   X_train_full, y_train, X_val_full, y_val)

    print("\n" + "#" * 80)
    print("# KEY QUESTION: Does routing through intermediate sequences break")
    print("# the ~2.2 prediction ceiling?")
    print("#")
    print("# If shortest_1hop correlates with true distance at d>2 better than")
    print("# JC_direct, then path-based features carry signal beyond saturation.")
    print("#" * 80)


if __name__ == "__main__":
    main()
