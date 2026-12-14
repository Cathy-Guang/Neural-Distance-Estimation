#!/usr/bin/env python3
"""Oracle test: k-mer frequency divergence features.

K-mers capture multi-site correlations. Two sequences at d=2 vs d=4 may have
similar single-site match fractions but different k-mer composition. Jensen-Shannon
divergence and L1 distance of k-mer frequency vectors capture this.

Usage:
    python oracle/extras/oracle_test_kmer.py \
        --data-root outputs/data/srh_generated/srh_none
"""
from __future__ import annotations

import argparse
import logging
import sys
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

# Token IDs: PAD=0, UNK=1, A=2, C=3, G=4, T=5, gap=6
TRANSITIONS = {(2, 4), (4, 2), (3, 5), (5, 3)}


def _kmer_freq(seq_nuc, k):
    """Compute k-mer frequency vector from nucleotide-only sequence (values 0-3)."""
    n_kmers = 4 ** k
    freq = np.zeros(n_kmers, dtype=np.float64)
    L = len(seq_nuc)
    if L < k:
        return freq
    # Hash each k-mer: sum of nuc[i] * 4^(k-1-i) for i in range(k)
    for i in range(L - k + 1):
        idx = 0
        for j in range(k):
            idx = idx * 4 + seq_nuc[i + j]
        freq[idx] += 1
    total = L - k + 1
    if total > 0:
        freq /= total
    return freq


def _jensen_shannon_div(p, q):
    """Jensen-Shannon divergence between two distributions."""
    m = 0.5 * (p + q)
    # Avoid log(0)
    eps = 1e-12
    kl_pm = np.sum(p * np.log((p + eps) / (m + eps)))
    kl_qm = np.sum(q * np.log((q + eps) / (m + eps)))
    return 0.5 * (kl_pm + kl_qm)


def compute_features(tokens_a: np.ndarray, tokens_b: np.ndarray) -> np.ndarray:
    """Compute all features including k-mer divergence.

    Returns: [match_frac, ti_frac, tv_frac, gap_frac, seq_len,
              jc_dist, p_diff, log_match, p_tv, tv_jc_dist,
              jsd_k3, l1_k3, jsd_k4, l1_k4]
    """
    mask = (tokens_a > 0) & (tokens_b > 0)
    a = tokens_a[mask]
    b = tokens_b[mask]
    L = len(a)
    if L == 0:
        return np.zeros(14, dtype=np.float32)

    non_gap = (a >= 2) & (a <= 5) & (b >= 2) & (b <= 5)
    a_ng = a[non_gap]
    b_ng = b[non_gap]
    L_ng = len(a_ng)

    matches = np.sum(a == b)
    gaps = np.sum((a == 6) | (b == 6))
    match_frac = matches / L

    n_ti = 0
    n_tv = 0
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
    gap_frac = gaps / L
    p_diff = (n_ti + n_tv) / L_ng if L_ng > 0 else 0.0

    p_clipped = min(p_diff, 0.749)
    jc_dist = -0.75 * np.log(1.0 - 4.0 / 3.0 * p_clipped) if p_clipped > 0.001 else p_clipped
    log_match = np.log(max(match_frac, 0.001))

    p_tv = n_tv / L_ng if L_ng > 0 else 0.0
    p_tv_clipped = min(p_tv, 0.499)
    tv_jc_dist = -0.5 * np.log(1.0 - 2.0 * p_tv_clipped) if p_tv_clipped > 0.001 else p_tv_clipped

    # K-mer features: map nucleotides to 0-3 range
    a_nuc = (a_ng - 2).astype(np.int32)  # A=0, C=1, G=2, T=3
    b_nuc = (b_ng - 2).astype(np.int32)

    kmer_feats = []
    for k in [3, 4]:
        freq_a = _kmer_freq(a_nuc, k)
        freq_b = _kmer_freq(b_nuc, k)
        jsd = _jensen_shannon_div(freq_a, freq_b)
        l1 = np.sum(np.abs(freq_a - freq_b))
        kmer_feats.extend([jsd, l1])

    return np.array([
        match_frac, ti_frac, tv_frac, gap_frac,
        L / 1000.0, jc_dist, p_diff, log_match,
        p_tv, tv_jc_dist,
        *kmer_feats,  # jsd_k3, l1_k3, jsd_k4, l1_k4
    ], dtype=np.float32)


def extract_features(dataset, n_samples, seed=42):
    rng = np.random.RandomState(seed)
    n_samples = min(n_samples, len(dataset))
    indices = rng.choice(len(dataset), size=n_samples, replace=False)
    features, distances = [], []
    for count, idx in enumerate(indices):
        sample = dataset[int(idx)]
        stats = compute_features(sample["tokens_a"].numpy(), sample["tokens_b"].numpy())
        features.append(stats)
        distances.append(sample["distance"])
        if (count + 1) % 10000 == 0:
            logger.info(f"  Extracted {count + 1}/{n_samples}")
    return np.stack(features), np.array(distances, dtype=np.float32)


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
        nn.Linear(input_dim, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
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

    logger.info(f"Extracting {args.n_train} train features...")
    X_train, y_train = extract_features(train_ds, args.n_train, seed=42)
    logger.info(f"Extracting {args.n_val} val features...")
    X_val, y_val = extract_features(val_ds, args.n_val, seed=123)

    # Feature indices:
    # 0: match_frac, 1: ti_frac, 2: tv_frac, 3: gap_frac,
    # 4: seq_len, 5: jc_dist, 6: p_diff, 7: log_match,
    # 8: p_tv, 9: tv_jc_dist,
    # 10: jsd_k3, 11: l1_k3, 12: jsd_k4, 13: l1_k4

    # Signal analysis for k-mer features
    for i, name in [(10, "jsd_k3"), (11, "l1_k3"), (12, "jsd_k4"), (13, "l1_k4")]:
        corr = np.corrcoef(X_train[:, i], y_train)[0, 1]
        logger.info(f"  {name}: mean={X_train[:,i].mean():.6f}, std={X_train[:,i].std():.6f}, corr={corr:.4f}")

    # Signal at large distances
    high_d = y_train > 2.0
    if high_d.sum() > 100:
        for i, name in [(10, "jsd_k3"), (11, "l1_k3"), (12, "jsd_k4"), (13, "l1_k4")]:
            logger.info(f"  At d>2: {name} mean={X_train[high_d,i].mean():.6f}")

    print("\n" + "#" * 80)
    print("# ORACLE TEST: K-MER FREQUENCY DIVERGENCE")
    print("#" * 80)

    # Exp 1: Baseline (single-site + p_tv)
    run_experiment("Baseline: single-site + p_tv (10 features)",
                   X_train[:, :10], y_train, X_val[:, :10], y_val)

    # Exp 2: K-mer features only
    run_experiment("K-mer features only (jsd/l1 for k=3,4)",
                   X_train[:, 10:14], y_train, X_val[:, 10:14], y_val)

    # Exp 3: All features (single-site + p_tv + k-mer)
    run_experiment("All 14 features (single-site + p_tv + k-mer)",
                   X_train, y_train, X_val, y_val)

    # Exp 4: JC + k-mer (compact feature set)
    cols = [5, 9, 10, 11, 12, 13]  # jc_dist, tv_jc_dist, kmer features
    run_experiment("JC + tv_jc + k-mer (6 features)",
                   X_train[:, cols], y_train, X_val[:, cols], y_val)

    print("\n" + "#" * 80)
    print("# KEY QUESTION: Do k-mer features carry signal beyond single-site stats?")
    print("# If yes, k-mers capture multi-site correlations that survive saturation.")
    print("#" * 80)


if __name__ == "__main__":
    main()
