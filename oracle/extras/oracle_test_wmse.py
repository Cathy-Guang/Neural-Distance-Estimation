#!/usr/bin/env python3
"""Oracle test: weighted MSE loss comparison.

The transformer with weighted_mse achieves PredMax=2.53, exceeding the oracle's
PredMax=2.34 with MSE loss. This test checks if the difference is due to
the loss function or to the transformer extracting better features.

Usage:
    python oracle/extras/oracle_test_wmse.py \
        --data-root outputs/data/srh_generated/srh_none
"""
from __future__ import annotations

import argparse
import logging
import sys
from itertools import combinations
from pathlib import Path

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

TRANSITIONS = {(2, 4), (4, 2), (3, 5), (5, 3)}


def compute_pairwise_features(tokens_a: np.ndarray, tokens_b: np.ndarray) -> np.ndarray:
    """Compute pairwise features (8 features)."""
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


def compute_msa_stats(token_arrays: list[np.ndarray]) -> np.ndarray:
    """Compute MSA-level summary statistics (5 features)."""
    n_seqs = len(token_arrays)
    if n_seqs < 2:
        return np.zeros(5, dtype=np.float32)

    max_len = max(len(t) for t in token_arrays)
    mat = np.zeros((n_seqs, max_len), dtype=np.int32)
    for i, t in enumerate(token_arrays):
        mat[i, :len(t)] = t

    entropies = []
    n_invariant = 0
    for col in range(max_len):
        column = mat[:, col]
        nucs = column[(column >= 2) & (column <= 5)]
        if len(nucs) < 2:
            continue
        counts = np.bincount(nucs, minlength=6)[2:6]
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log2(probs))
        entropies.append(entropy)
        if entropy < 0.01:
            n_invariant += 1

    mean_entropy = np.mean(entropies) if entropies else 0.0
    frac_invariant = n_invariant / len(entropies) if entropies else 0.0

    jc_dists = []
    for i, j in combinations(range(n_seqs), 2):
        a, b = mat[i], mat[j]
        valid = (a >= 2) & (a <= 5) & (b >= 2) & (b <= 5)
        a_v, b_v = a[valid], b[valid]
        L_v = len(a_v)
        if L_v == 0:
            continue
        p = np.sum(a_v != b_v) / L_v
        p_clip = min(p, 0.749)
        jc = -0.75 * np.log(1.0 - 4.0 / 3.0 * p_clip) if p_clip > 0.001 else p_clip
        jc_dists.append(jc)

    avg_jc = np.mean(jc_dists) if jc_dists else 0.0
    std_jc = np.std(jc_dists) if jc_dists else 0.0

    return np.array([
        mean_entropy, frac_invariant, avg_jc, n_seqs / 20.0, std_jc,
    ], dtype=np.float32)


def extract_features(dataset: SRHDataset, n_samples: int, seed: int = 42):
    """Extract pairwise + MSA features."""
    rng = np.random.RandomState(seed)
    n_samples = min(n_samples, len(dataset))
    indices = rng.choice(len(dataset), size=n_samples, replace=False)

    msa_stats_cache: dict[tuple[int, int], np.ndarray] = {}
    pairwise_feats = []
    msa_feats = []
    distances = []

    for count, idx in enumerate(indices):
        sample = dataset[int(idx)]
        tokens_a = sample["tokens_a"].numpy()
        tokens_b = sample["tokens_b"].numpy()
        pw = compute_pairwise_features(tokens_a, tokens_b)
        pairwise_feats.append(pw)
        distances.append(sample["distance"])

        tree_id_str = sample["tree_id"]
        msa_id = sample["msa_id"]
        tree_id = int(tree_id_str.replace("tree_", ""))
        key = (tree_id, msa_id)

        if key not in msa_stats_cache:
            cache = dataset._fasta_cache[key]
            token_arrays = list(cache.values())
            msa_stats_cache[key] = compute_msa_stats(token_arrays)

        msa_feats.append(msa_stats_cache[key])

        if (count + 1) % 10000 == 0:
            logger.info(f"  Extracted {count + 1}/{n_samples}")

    return (np.stack(pairwise_feats), np.stack(msa_feats),
            np.array(distances, dtype=np.float32))


def weighted_mse_loss(pred, target):
    """Same weighted_mse as in DistanceLoss."""
    with torch.no_grad():
        d_max = target.max().clamp(min=1.0)
        weights = 1.0 + (target / d_max) ** 2
        weights = weights / weights.mean()
    return (weights * (pred - target) ** 2).mean()


def pearson_corr_loss(pred, target):
    """1 - Pearson correlation."""
    p = pred - pred.mean()
    t = target - target.mean()
    std_p = p.std()
    std_t = t.std()
    if std_t < 1e-8 or std_p < 1e-8:
        return pred.new_tensor(0.0)
    return 1.0 - (p * t).mean() / (std_p * std_t)


def run_experiment(name, X_train, y_train, X_val, y_val,
                   loss_fn_name="mse", corr_weight=0.0,
                   epochs=300, lr=1e-3, hidden_dims=None):
    """Train MLP with configurable loss and evaluate."""
    if hidden_dims is None:
        hidden_dims = [256, 128, 64]

    input_dim = X_train.shape[1]
    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=512, shuffle=True
    )
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=512
    )

    layers = []
    d_in = input_dim
    for d_out in hidden_dims:
        layers.extend([nn.Linear(d_in, d_out), nn.ReLU()])
        d_in = d_out
    layers.append(nn.Linear(d_in, 1))
    model = nn.Sequential(*layers)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_mse = float("inf")
    best_state = None
    patience = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for X_b, y_b in train_dl:
            pred = model(X_b).squeeze(-1)
            if loss_fn_name == "weighted_mse":
                loss = weighted_mse_loss(pred, y_b)
            elif loss_fn_name == "mse":
                loss = nn.functional.mse_loss(pred, y_b)
            else:
                loss = nn.functional.mse_loss(pred, y_b)

            if corr_weight > 0:
                loss = loss + corr_weight * pearson_corr_loss(pred, y_b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Always evaluate with MSE for fair comparison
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
        if patience >= 40:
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
    print(f"  Loss:       {loss_fn_name} (corr_weight={corr_weight})")
    print(f"  MSE:        {mse:.6f}")
    print(f"  R²:         {r2:.6f}")
    print(f"  Pred range: [{y_pred.min():.4f}, {y_pred.max():.4f}]")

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

    return {"mse": mse, "r2": r2, "pred_min": y_pred.min(), "pred_max": y_pred.max()}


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

    logger.info(f"Extracting {args.n_train} train features...")
    pw_train, msa_train, y_train = extract_features(train_ds, args.n_train, seed=42)
    logger.info(f"Extracting {args.n_val} val features...")
    pw_val, msa_val, y_val = extract_features(val_ds, args.n_val, seed=123)

    # Combine pairwise (8) + MSA (5) = 13 features
    X_train = np.hstack([pw_train, msa_train])
    X_val = np.hstack([pw_val, msa_val])

    # Also test with just pairwise (3 features: jc, p_diff, ti_tv_proxy)
    cols_3 = [5, 6, 2]  # jc_dist, p_diff, tv_frac
    X_train_3 = pw_train[:, cols_3]
    X_val_3 = pw_val[:, cols_3]

    print("\n" + "#" * 80)
    print("# ORACLE TEST: LOSS FUNCTION COMPARISON")
    print("# Does weighted_mse push the oracle's prediction range beyond 2.34?")
    print("#" * 80)

    results = {}

    # 1. 3 features + MSE (baseline)
    results["3feat_mse"] = run_experiment(
        "3 features + MSE", X_train_3, y_train, X_val_3, y_val,
        loss_fn_name="mse")

    # 2. 3 features + weighted_mse
    results["3feat_wmse"] = run_experiment(
        "3 features + weighted_mse", X_train_3, y_train, X_val_3, y_val,
        loss_fn_name="weighted_mse")

    # 3. 3 features + weighted_mse + corr=0.5
    results["3feat_wmse_corr"] = run_experiment(
        "3 features + weighted_mse + corr=0.5", X_train_3, y_train, X_val_3, y_val,
        loss_fn_name="weighted_mse", corr_weight=0.5)

    # 4. 13 features + MSE
    results["13feat_mse"] = run_experiment(
        "13 features + MSE", X_train, y_train, X_val, y_val,
        loss_fn_name="mse")

    # 5. 13 features + weighted_mse
    results["13feat_wmse"] = run_experiment(
        "13 features + weighted_mse", X_train, y_train, X_val, y_val,
        loss_fn_name="weighted_mse")

    # 6. 13 features + weighted_mse + corr=0.5
    results["13feat_wmse_corr"] = run_experiment(
        "13 features + weighted_mse + corr=0.5", X_train, y_train, X_val, y_val,
        loss_fn_name="weighted_mse", corr_weight=0.5)

    # Summary
    print("\n\n" + "=" * 100)
    print("SUMMARY: ORACLE LOSS FUNCTION COMPARISON")
    print("=" * 100)
    print(f"{'Config':<45s} {'Loss':>15s} {'MSE':>8s} {'R²':>8s} {'PredMax':>9s}")
    print("-" * 85)
    for name, r in results.items():
        print(f"  {name:<43s}  {r['mse']:>8.4f} {r['r2']:>8.4f} {r['pred_max']:>9.4f}")

    print("\n" + "=" * 100)
    print("COMPARISON WITH TRANSFORMER:")
    print(f"  Oracle best (13feat+wmse+corr): MSE={results.get('13feat_wmse_corr', {}).get('mse', 'N/A'):.4f}, "
          f"PredMax={results.get('13feat_wmse_corr', {}).get('pred_max', 'N/A'):.4f}")
    print(f"  Transformer a24b (wmse):        MSE=0.3800, PredMax=2.5302")
    print(f"  Transformer a24a (wmse+corr):   MSE=0.3866, PredMax=2.5351")

    oracle_best_max = max(r["pred_max"] for r in results.values())
    if oracle_best_max > 2.5:
        print(f"\n  >>> Oracle with weighted_mse MATCHES transformer range ({oracle_best_max:.4f})")
        print("  >>> The loss function explains the range expansion, not the architecture.")
    elif oracle_best_max > 2.35:
        print(f"\n  >>> Oracle with weighted_mse partially closes the gap ({oracle_best_max:.4f})")
        print("  >>> Both loss function AND architecture contribute to range expansion.")
    else:
        print(f"\n  >>> Oracle with weighted_mse still below transformer ({oracle_best_max:.4f})")
        print("  >>> The transformer extracts information beyond hand-crafted features.")
    print("=" * 100)


if __name__ == "__main__":
    main()
