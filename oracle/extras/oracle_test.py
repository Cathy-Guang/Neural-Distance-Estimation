#!/usr/bin/env python3
"""Oracle test: Can explicit global statistics predict evolutionary distances?

Trains a small MLP on (match_fraction, transition_fraction, transversion_fraction)
to predict pairwise evolutionary distances. If this oracle achieves a wider
prediction range than the transformer ([0, 2.1]), the bottleneck is in the
transformer's aggregation, not in the information content of the sequences.

Usage:
    python oracle/extras/oracle_test.py \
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
# Transitions: A(2)<->G(4) (purines), C(3)<->T(5) (pyrimidines)
TRANSITIONS = {(2, 4), (4, 2), (3, 5), (5, 3)}


def compute_global_stats(tokens_a: np.ndarray, tokens_b: np.ndarray) -> np.ndarray:
    """Compute global statistics from a pair of tokenized sequences.

    Returns: [match_frac, transition_frac, transversion_frac, gap_frac, seq_len]
    """
    # Only consider non-pad positions
    mask = (tokens_a > 0) & (tokens_b > 0)
    a = tokens_a[mask]
    b = tokens_b[mask]
    L = len(a)
    if L == 0:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    matches = np.sum(a == b)
    gaps = np.sum((a == 6) | (b == 6))

    # Non-gap positions for transition/transversion
    non_gap = (a >= 2) & (a <= 5) & (b >= 2) & (b <= 5)
    a_ng = a[non_gap]
    b_ng = b[non_gap]
    L_ng = len(a_ng)

    n_transitions = 0
    n_transversions = 0
    if L_ng > 0:
        for ai, bi in zip(a_ng, b_ng):
            if ai == bi:
                continue
            if (int(ai), int(bi)) in TRANSITIONS:
                n_transitions += 1
            else:
                n_transversions += 1

    return np.array([
        matches / L,                                    # match_fraction
        n_transitions / L_ng if L_ng > 0 else 0.0,     # transition_fraction
        n_transversions / L_ng if L_ng > 0 else 0.0,   # transversion_fraction
        gaps / L,                                       # gap_fraction
        L / 1000.0,                                     # normalized seq length
    ], dtype=np.float32)


class OracleMLP(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dims: list[int] = None):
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
    """Extract global statistics and distances from dataset."""
    rng = np.random.RandomState(seed)
    total = len(dataset)
    n_samples = min(n_samples, total)
    indices = rng.choice(total, size=n_samples, replace=False)

    features = []
    distances = []

    for count, idx in enumerate(indices):
        sample = dataset[int(idx)]
        tokens_a = sample["tokens_a"].numpy()
        tokens_b = sample["tokens_b"].numpy()
        stats = compute_global_stats(tokens_a, tokens_b)
        features.append(stats)
        distances.append(sample["distance"])

        if (count + 1) % 10000 == 0:
            logger.info(f"  Extracted {count + 1}/{n_samples} features")

    return np.stack(features), np.array(distances, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Oracle test for range compression")
    parser.add_argument("--data-root", type=str,
                        default="outputs/data/srh_generated/srh_none")
    parser.add_argument("--n-train", type=int, default=50000,
                        help="Number of training samples")
    parser.add_argument("--n-val", type=int, default=10000,
                        help="Number of validation samples")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    # Load data splits
    splits = get_srh_splits(args.data_root, seed=42)
    tokenizer = CharacterTokenizer()

    logger.info("Building train dataset...")
    train_dataset = SRHDataset(args.data_root, splits["train"], tokenizer, max_seq_length=512)
    logger.info("Building val dataset...")
    val_dataset = SRHDataset(args.data_root, splits["val"], tokenizer, max_seq_length=512)

    # Extract features
    logger.info(f"Extracting {args.n_train} training features...")
    X_train, y_train = extract_features(train_dataset, args.n_train, seed=42)
    logger.info(f"Extracting {args.n_val} validation features...")
    X_val, y_val = extract_features(val_dataset, args.n_val, seed=123)

    logger.info(f"Feature stats (train): match_frac={X_train[:,0].mean():.4f}±{X_train[:,0].std():.4f}")
    logger.info(f"  transition_frac={X_train[:,1].mean():.4f}±{X_train[:,1].std():.4f}")
    logger.info(f"  transversion_frac={X_train[:,2].mean():.4f}±{X_train[:,2].std():.4f}")
    logger.info(f"Distance stats (train): mean={y_train.mean():.4f}, "
                f"min={y_train.min():.4f}, max={y_train.max():.4f}")

    # Correlation check
    corr = np.corrcoef(X_train[:, 0], y_train)[0, 1]
    logger.info(f"Pearson correlation (match_frac, distance) = {corr:.4f}")

    # Create dataloaders
    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size, shuffle=True
    )
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=args.batch_size
    )

    # Train oracle MLP
    model = OracleMLP(input_dim=5, hidden_dims=[64, 64, 32])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()

    logger.info(f"Oracle MLP: {sum(p.numel() for p in model.parameters())} parameters")

    best_val_mse = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        train_losses = []
        for X_batch, y_batch in train_dl:
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        scheduler.step()

        # Validate
        model.eval()
        all_pred = []
        all_true = []
        with torch.no_grad():
            for X_batch, y_batch in val_dl:
                pred = model(X_batch)
                all_pred.append(pred.numpy())
                all_true.append(y_batch.numpy())

        y_pred = np.concatenate(all_pred)
        y_true = np.concatenate(all_true)
        val_mse = float(np.mean((y_true - y_pred) ** 2))

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 20 == 0 or epoch == 1:
            pred_min, pred_max = float(y_pred.min()), float(y_pred.max())
            logger.info(
                f"Epoch {epoch}/{args.epochs} | "
                f"train_loss={np.mean(train_losses):.6f} | "
                f"val_mse={val_mse:.6f} | "
                f"pred_range=[{pred_min:.3f}, {pred_max:.3f}]"
            )

        if patience_counter >= 30:
            logger.info(f"Early stopping at epoch {epoch}")
            break

    # Load best model and do final evaluation
    model.load_state_dict(best_state)
    model.eval()
    all_pred = []
    all_true = []
    with torch.no_grad():
        for X_batch, y_batch in val_dl:
            all_pred.append(model(X_batch).numpy())
            all_true.append(y_batch.numpy())

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)

    # Overall metrics
    mse = float(np.mean((y_true - y_pred) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    print("\n" + "=" * 80)
    print("ORACLE TEST RESULTS")
    print("=" * 80)
    print(f"  Model: MLP(5 → 64 → 64 → 32 → 1)")
    print(f"  Input features: match_frac, transition_frac, transversion_frac, gap_frac, seq_len")
    print(f"  Train samples: {len(X_train)}")
    print(f"  Val samples:   {len(X_val)}")
    print(f"")
    print(f"  Overall MSE:    {mse:.6f}")
    print(f"  Overall R²:     {r2:.6f}")
    print(f"  Pred range:     [{y_pred.min():.4f}, {y_pred.max():.4f}]")
    print(f"  True range:     [{y_true.min():.4f}, {y_true.max():.4f}]")
    print(f"")

    # Per-bin analysis
    bins = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, float("inf"))]
    print(f"  {'Bin':<15s} {'Count':>7s} {'TrueMean':>10s} {'PredMean':>10s} {'MSE':>10s} {'PredMin':>10s} {'PredMax':>10s}")
    print("  " + "-" * 73)
    for lo, hi in bins:
        mask = (y_true >= lo) & (y_true < hi)
        n = int(mask.sum())
        if n == 0:
            label = f"[{lo:.1f},+inf)" if hi == float("inf") else f"[{lo:.1f},{hi:.1f})"
            print(f"  {label:<15s} {0:>7d}")
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        label = f"[{lo:.1f},+inf)" if hi == float("inf") else f"[{lo:.1f},{hi:.1f})"
        print(f"  {label:<15s} {n:>7d} {yt.mean():>10.4f} {yp.mean():>10.4f} "
              f"{np.mean((yt - yp)**2):>10.6f} {yp.min():>10.4f} {yp.max():>10.4f}")

    print("\n" + "=" * 80)

    # Comparison with transformer
    print("\nCOMPARISON WITH TRANSFORMER BASELINE (A9: mse+softplus):")
    print(f"  Transformer MSE:  0.4100    Oracle MSE:  {mse:.4f}")
    print(f"  Transformer R²:   0.4725    Oracle R²:   {r2:.4f}")
    print(f"  Transformer range: [0.004, 2.117]")
    print(f"  Oracle range:      [{y_pred.min():.4f}, {y_pred.max():.4f}]")
    print()
    if y_pred.max() > 2.5:
        print("  >>> VERDICT: Oracle significantly expands prediction range!")
        print("  >>> The bottleneck is AGGREGATION, not information content.")
        print("  >>> Recommendation: Add explicit global statistics to the transformer.")
    elif y_pred.max() > 2.2:
        print("  >>> VERDICT: Oracle slightly expands prediction range.")
        print("  >>> Mixed evidence — both aggregation and saturation may contribute.")
    else:
        print("  >>> VERDICT: Oracle does NOT expand prediction range.")
        print("  >>> The bottleneck is INFORMATION CONTENT (substitution saturation).")
        print("  >>> Recommendation: Longer sequences or auxiliary features needed.")


if __name__ == "__main__":
    main()
