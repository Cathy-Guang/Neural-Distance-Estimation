#!/usr/bin/env python3
"""Oracle test with JC correction: Does the JC-corrected distance resolve compression?

Tests whether providing the Jukes-Cantor corrected distance as a feature
(or as the sole input) allows a simple model to predict the full range [0, 3.8].

Usage:
    python oracle/extras/oracle_test_jc.py \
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


def compute_jc_features(tokens_a: np.ndarray, tokens_b: np.ndarray) -> np.ndarray:
    """Compute features including JC-corrected distance.

    Returns: [match_frac, ti_frac, tv_frac, gap_frac, seq_len,
              jc_distance, p_diff, log_match_frac]
    """
    mask = (tokens_a > 0) & (tokens_b > 0)
    a = tokens_a[mask]
    b = tokens_b[mask]
    L = len(a)
    if L == 0:
        return np.zeros(8, dtype=np.float32)

    # Non-gap positions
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

    # Mismatch fraction among non-gap positions
    if L_ng > 0:
        p_diff = (n_ti + n_tv) / L_ng
    else:
        p_diff = 0.0

    # JC-corrected distance: d = -3/4 * ln(1 - 4/3 * p)
    # Clip p to avoid log(0): max p for JC is 0.75
    p_clipped = min(p_diff, 0.749)  # just under saturation
    if p_clipped < 0.001:
        jc_dist = p_clipped  # small p approximation
    else:
        jc_dist = -0.75 * np.log(1.0 - 4.0 / 3.0 * p_clipped)

    # Log match fraction (more linear relationship with distance)
    log_match = np.log(max(match_frac, 0.001))

    return np.array([
        match_frac, ti_frac, tv_frac, gap_frac,
        L / 1000.0, jc_dist, p_diff, log_match,
    ], dtype=np.float32)


class OracleMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int] = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 64, 32]
        layers = []
        d_in = input_dim
        for d_out in hidden_dims:
            layers.extend([nn.Linear(d_in, d_out), nn.ReLU()])
            d_in = d_out
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def extract_features(dataset: SRHDataset, n_samples: int, seed: int = 42):
    rng = np.random.RandomState(seed)
    total = len(dataset)
    n_samples = min(n_samples, total)
    indices = rng.choice(total, size=n_samples, replace=False)
    features = []
    distances = []
    for count, idx in enumerate(indices):
        sample = dataset[int(idx)]
        stats = compute_jc_features(sample["tokens_a"].numpy(), sample["tokens_b"].numpy())
        features.append(stats)
        distances.append(sample["distance"])
        if (count + 1) % 10000 == 0:
            logger.info(f"  Extracted {count + 1}/{n_samples}")
    return np.stack(features), np.array(distances, dtype=np.float32)


def run_experiment(name, X_train, y_train, X_val, y_val, epochs=200, lr=1e-3):
    """Train and evaluate a single oracle experiment."""
    input_dim = X_train.shape[1]
    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=512, shuffle=True
    )
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=512
    )

    model = OracleMLP(input_dim=input_dim, hidden_dims=[64, 64, 32])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    best_val_mse = float("inf")
    best_state = None
    patience = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for X_b, y_b in train_dl:
            pred = model(X_b)
            loss = criterion(pred, y_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for X_b, y_b in val_dl:
                preds.append(model(X_b).numpy())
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

    # Final eval with best model
    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X_b, y_b in val_dl:
            preds.append(model(X_b).numpy())
            trues.append(y_b.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)

    mse = float(np.mean((y_true - y_pred) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / ss_tot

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
        mask = (y_true >= lo) & (y_true < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        yt, yp = y_true[mask], y_pred[mask]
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
    # 4: seq_len, 5: jc_dist, 6: p_diff, 7: log_match

    logger.info(f"JC distance stats: mean={X_train[:,5].mean():.4f}, "
                f"std={X_train[:,5].std():.4f}, "
                f"min={X_train[:,5].min():.4f}, max={X_train[:,5].max():.4f}")
    corr_jc = np.corrcoef(X_train[:, 5], y_train)[0, 1]
    corr_match = np.corrcoef(X_train[:, 0], y_train)[0, 1]
    logger.info(f"Correlation with true distance: match_frac={corr_match:.4f}, jc_dist={corr_jc:.4f}")

    print("\n" + "#" * 80)
    print("# ORACLE TEST WITH JC CORRECTION")
    print("#" * 80)

    # Experiment 1: Original features (no JC) — baseline
    run_experiment("Baseline: match_frac + ti/tv/gap + len (no JC)",
                   X_train[:, :5], y_train, X_val[:, :5], y_val)

    # Experiment 2: JC distance only
    run_experiment("JC distance only",
                   X_train[:, 5:6], y_train, X_val[:, 5:6], y_val)

    # Experiment 3: All features including JC
    run_experiment("All features (match + ti/tv/gap + len + JC + p_diff + log_match)",
                   X_train, y_train, X_val, y_val)

    # Experiment 4: JC + ti/tv ratio (transition/transversion ratio carries
    # information about substitution model beyond simple divergence)
    ti_tv_ratio_train = np.where(X_train[:, 2] > 0, X_train[:, 1] / (X_train[:, 2] + 1e-8), 0.0)
    ti_tv_ratio_val = np.where(X_val[:, 2] > 0, X_val[:, 1] / (X_val[:, 2] + 1e-8), 0.0)
    X4_train = np.column_stack([X_train[:, 5:6], ti_tv_ratio_train[:, None]])
    X4_val = np.column_stack([X_val[:, 5:6], ti_tv_ratio_val[:, None]])
    run_experiment("JC distance + ti/tv ratio",
                   X4_train, y_train, X4_val, y_val)

    # Summary
    print("\n" + "#" * 80)
    print("# COMPARISON WITH TRANSFORMER")
    print("#" * 80)
    print(f"  Transformer (A9):  MSE=0.4100  R²=0.4725  range=[0.004, 2.117]")
    print(f"  Oracle (no JC):    MSE=0.4096  R²=0.4719  range=[0.008, 2.221]")
    print(f"  See above for JC-augmented results.")
    print()


if __name__ == "__main__":
    main()
