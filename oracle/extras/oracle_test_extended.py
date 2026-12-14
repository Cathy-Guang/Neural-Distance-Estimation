#!/usr/bin/env python3
"""Extended oracle test: Evaluate new auxiliary features for distance prediction.

Trains small MLPs on various feature subsets to measure information content
of the new p_tv and k-mer divergence features before committing GPU time
to full transformer training.

Feature subsets tested:
  1. Original 3: jc, p_diff, ti_tv
  2. 4 features: + p_tv
  3. 8 features: + jsd_k3, l1_k3, jsd_k4, l1_k4

Usage:
    python oracle/extras/oracle_test_extended.py \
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

# Distance bins matching evaluate_range_fix.py
DISTANCE_BINS = [
    (0.0, 0.5),
    (0.5, 1.0),
    (1.0, 1.5),
    (1.5, 2.0),
    (2.0, 2.5),
    (2.5, 3.0),
    (3.0, float("inf")),
]


def compute_kmer_features(tokens: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """Compute k-mer frequency histogram for a single masked sequence.

    Args:
        tokens: (L,) array of token IDs
        mask: (L,) bool array, True = valid nucleotide position
        k: k-mer size

    Returns:
        (4^k,) normalized frequency vector
    """
    n_bins = 4 ** k
    hist = np.zeros(n_bins, dtype=np.float64)
    nuc = np.clip(tokens - 2, 0, 3)  # Map to 0-3
    L = len(tokens)
    if L < k:
        return hist

    for i in range(L - k + 1):
        # Check all k positions are valid nucleotides
        if not np.all(mask[i:i + k]):
            continue
        idx = 0
        for offset in range(k):
            idx += int(nuc[i + offset]) * (4 ** (k - 1 - offset))
        hist[idx] += 1

    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute JSD between two probability distributions."""
    eps = 1e-10
    m = (p + q) / 2
    kl_pm = np.sum(p * (np.log(p + eps) - np.log(m + eps)))
    kl_qm = np.sum(q * (np.log(q + eps) - np.log(m + eps)))
    return max(0.0, 0.5 * kl_pm + 0.5 * kl_qm)


def compute_extended_features(tokens_a: np.ndarray, tokens_b: np.ndarray) -> np.ndarray:
    """Compute all 8 pairwise features from a pair of tokenized sequences.

    Returns: [jc_dist, p_diff, ti_tv_ratio, p_tv, jsd_k3, l1_k3, jsd_k4, l1_k4]
    """
    # Nucleotide mask: both positions are A/C/G/T (tokens 2-5)
    nuc_mask = (tokens_a >= 2) & (tokens_a <= 5) & (tokens_b >= 2) & (tokens_b <= 5)
    a_nuc = tokens_a[nuc_mask]
    b_nuc = tokens_b[nuc_mask]
    n_valid = len(a_nuc)

    if n_valid == 0:
        return np.zeros(8, dtype=np.float32)

    # Mismatches
    mismatches = a_nuc != b_nuc
    n_mismatch = np.sum(mismatches)
    p_diff = n_mismatch / n_valid

    # Transitions: |a - b| == 2 among mismatches
    diff_abs = np.abs(a_nuc.astype(np.int32) - b_nuc.astype(np.int32))
    n_ti = np.sum(mismatches & (diff_abs == 2))
    n_tv = n_mismatch - n_ti
    ti_tv_ratio = n_ti / (n_tv + 1e-8)
    p_tv = n_tv / n_valid

    # JC correction
    p_clamped = min(p_diff, 0.7499)
    jc_dist = -0.75 * np.log(1.0 - (4.0 / 3.0) * p_clamped)

    # k-mer features
    # Use the full mask (non-pad, non-gap) for k-mer computation on each sequence
    mask_a = (tokens_a >= 2) & (tokens_a <= 5)
    mask_b = (tokens_b >= 2) & (tokens_b <= 5)
    # For paired k-mer comparison, use joint nucleotide mask
    joint_mask = nuc_mask

    kmer_features = []
    for k in (3, 4):
        hist_a = compute_kmer_features(tokens_a, joint_mask, k)
        hist_b = compute_kmer_features(tokens_b, joint_mask, k)
        jsd = jensen_shannon_divergence(hist_a, hist_b)
        l1 = np.sum(np.abs(hist_a - hist_b))
        kmer_features.extend([jsd, l1])

    return np.array([
        jc_dist, p_diff, ti_tv_ratio, p_tv,
        kmer_features[0], kmer_features[1],  # jsd_k3, l1_k3
        kmer_features[2], kmer_features[3],  # jsd_k4, l1_k4
    ], dtype=np.float32)


class OracleMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int] = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]
        layers = []
        d_in = input_dim
        for d_out in hidden_dims:
            layers.extend([nn.Linear(d_in, d_out), nn.GELU(), nn.Dropout(0.1)])
            d_in = d_out
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def extract_features(dataset: SRHDataset, n_samples: int, seed: int = 42):
    """Extract all 8 features and distances from dataset."""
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
        feat = compute_extended_features(tokens_a, tokens_b)
        features.append(feat)
        distances.append(sample["distance"])

        if (count + 1) % 10000 == 0:
            logger.info(f"  Extracted {count + 1}/{n_samples} features")

    return np.stack(features), np.array(distances, dtype=np.float32)


def train_and_evaluate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_indices: list[int],
    label: str,
    epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 512,
) -> dict:
    """Train an MLP on a feature subset and evaluate."""
    X_tr = X_train[:, feature_indices]
    X_va = X_val[:, feature_indices]
    n_feat = len(feature_indices)

    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_train)),
        batch_size=batch_size, shuffle=True,
    )
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_val)),
        batch_size=batch_size,
    )

    model = OracleMLP(input_dim=n_feat, hidden_dims=[256, 256, 256])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"[{label}] MLP({n_feat} -> 256 -> 256 -> 256 -> 1), {n_params} params")

    best_val_mse = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for X_batch, y_batch in train_dl:
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        all_pred, all_true = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_dl:
                all_pred.append(model(X_batch).numpy())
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

        if epoch % 50 == 0 or epoch == 1:
            logger.info(
                f"  [{label}] Epoch {epoch}/{epochs} | "
                f"val_mse={val_mse:.6f} | best={best_val_mse:.6f} | "
                f"pred=[{y_pred.min():.3f}, {y_pred.max():.3f}]"
            )

        if patience_counter >= 30:
            logger.info(f"  [{label}] Early stopping at epoch {epoch}")
            break

    # Final evaluation with best model
    model.load_state_dict(best_state)
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for X_batch, y_batch in val_dl:
            all_pred.append(model(X_batch).numpy())
            all_true.append(y_batch.numpy())

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)

    mse = float(np.mean((y_true - y_pred) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # Per-bin analysis
    bin_results = []
    for lo, hi in DISTANCE_BINS:
        bmask = (y_true >= lo) & (y_true < hi)
        n = int(bmask.sum())
        if n == 0:
            bin_results.append({
                "bin": f"[{lo:.1f},{hi:.1f})" if hi != float("inf") else f"[{lo:.1f},+inf)",
                "count": 0,
            })
            continue
        yt = y_true[bmask]
        yp = y_pred[bmask]
        bin_results.append({
            "bin": f"[{lo:.1f},{hi:.1f})" if hi != float("inf") else f"[{lo:.1f},+inf)",
            "count": n,
            "true_mean": float(yt.mean()),
            "pred_mean": float(yp.mean()),
            "mse": float(np.mean((yt - yp) ** 2)),
            "pred_min": float(yp.min()),
            "pred_max": float(yp.max()),
        })

    return {
        "label": label,
        "n_features": n_feat,
        "feature_indices": feature_indices,
        "mse": mse,
        "r2": r2,
        "pred_min": float(y_pred.min()),
        "pred_max": float(y_pred.max()),
        "true_min": float(y_true.min()),
        "true_max": float(y_true.max()),
        "bins": bin_results,
    }


def print_results(results: list[dict]):
    """Print comparison table of all feature subsets."""
    FEATURE_NAMES = [
        "jc", "p_diff", "ti_tv", "p_tv",
        "jsd_k3", "l1_k3", "jsd_k4", "l1_k4",
    ]

    print("\n" + "=" * 100)
    print("EXTENDED ORACLE TEST RESULTS")
    print("=" * 100)

    # Summary table
    print(f"\n{'Subset':<25s} {'#Feat':>5s} {'MSE':>10s} {'R2':>10s} {'PredMin':>10s} {'PredMax':>10s}")
    print("-" * 70)
    for r in results:
        feat_names = [FEATURE_NAMES[i] for i in r["feature_indices"]]
        print(f"  {r['label']:<23s} {r['n_features']:>5d} {r['mse']:>10.6f} {r['r2']:>10.6f} "
              f"{r['pred_min']:>10.4f} {r['pred_max']:>10.4f}")

    # Per-bin breakdown for each subset
    for r in results:
        print(f"\n--- {r['label']} ---")
        print(f"  {'Bin':<15s} {'Count':>7s} {'TrueMean':>10s} {'PredMean':>10s} "
              f"{'MSE':>10s} {'PredMin':>10s} {'PredMax':>10s}")
        print("  " + "-" * 73)
        for br in r["bins"]:
            if br["count"] == 0:
                print(f"  {br['bin']:<15s} {0:>7d}")
                continue
            print(f"  {br['bin']:<15s} {br['count']:>7d} {br['true_mean']:>10.4f} "
                  f"{br['pred_mean']:>10.4f} {br['mse']:>10.6f} "
                  f"{br['pred_min']:>10.4f} {br['pred_max']:>10.4f}")

    # Improvement analysis
    if len(results) >= 2:
        print(f"\n--- Improvement over baseline ({results[0]['label']}) ---")
        base_mse = results[0]["mse"]
        for r in results[1:]:
            delta = base_mse - r["mse"]
            pct = 100.0 * delta / base_mse if base_mse > 0 else 0.0
            print(f"  {r['label']}: MSE delta = {delta:+.6f} ({pct:+.2f}%)")

    print("\n" + "=" * 100)


def main():
    parser = argparse.ArgumentParser(description="Extended oracle test for new features")
    parser.add_argument("--data-root", type=str,
                        default="outputs/data/srh_generated/srh_none")
    parser.add_argument("--n-train", type=int, default=50000)
    parser.add_argument("--n-val", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    # Load data
    splits = get_srh_splits(args.data_root, seed=42)
    tokenizer = CharacterTokenizer()

    logger.info("Building train dataset...")
    train_dataset = SRHDataset(args.data_root, splits["train"], tokenizer, max_seq_length=512)
    logger.info("Building val dataset...")
    val_dataset = SRHDataset(args.data_root, splits["val"], tokenizer, max_seq_length=512)

    # Extract all 8 features
    logger.info(f"Extracting {args.n_train} training features...")
    X_train, y_train = extract_features(train_dataset, args.n_train, seed=42)
    logger.info(f"Extracting {args.n_val} validation features...")
    X_val, y_val = extract_features(val_dataset, args.n_val, seed=123)

    # Feature statistics
    FEATURE_NAMES = [
        "jc_dist", "p_diff", "ti_tv_ratio", "p_tv",
        "jsd_k3", "l1_k3", "jsd_k4", "l1_k4",
    ]
    logger.info("Feature statistics (train):")
    for i, name in enumerate(FEATURE_NAMES):
        logger.info(f"  {name}: mean={X_train[:, i].mean():.6f} "
                     f"std={X_train[:, i].std():.6f} "
                     f"min={X_train[:, i].min():.6f} "
                     f"max={X_train[:, i].max():.6f}")

    # Correlations with distance
    logger.info("Pearson correlations with distance:")
    for i, name in enumerate(FEATURE_NAMES):
        corr = np.corrcoef(X_train[:, i], y_train)[0, 1]
        logger.info(f"  {name}: r = {corr:.4f}")

    logger.info(f"Distance stats: mean={y_train.mean():.4f}, "
                f"min={y_train.min():.4f}, max={y_train.max():.4f}")

    # Define feature subsets
    subsets = [
        ("3feat_original", [0, 1, 2]),                      # jc, p_diff, ti_tv
        ("4feat_+ptv", [0, 1, 2, 3]),                       # + p_tv
        ("8feat_+kmer", [0, 1, 2, 3, 4, 5, 6, 7]),         # + all k-mer features
    ]

    # Train and evaluate each subset
    results = []
    for label, indices in subsets:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training: {label} (features: {[FEATURE_NAMES[i] for i in indices]})")
        logger.info(f"{'='*60}")
        result = train_and_evaluate(
            X_train, y_train, X_val, y_val,
            feature_indices=indices,
            label=label,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
        )
        results.append(result)

    print_results(results)


if __name__ == "__main__":
    main()
