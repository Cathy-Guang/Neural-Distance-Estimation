#!/usr/bin/env python3
"""Oracle test: Can an MLP predict distances from our 13 features?

Extracts the same 13 features (8 pairwise + 5 MSA) that the transformer
uses as auxiliary inputs, and trains a small MLP on them directly.
This tests the information content of the features independent of
the transformer architecture.

If the MLP also saturates at d≈2, the features are insufficient.
If the MLP predicts d>2 but the transformer doesn't, it's an architecture issue.

Usage:
    python oracle/oracle_test_all_features.py \
        --data-root outputs/data/master_dataset/srh_none \
        --n-train 200000 --n-val 50000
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


def extract_pairwise_features(tokens_a: np.ndarray, tokens_b: np.ndarray) -> np.ndarray:
    """Compute 8 pairwise features from two tokenized sequences.

    Same features as PairEncoderWrapper._compute_aux_features():
      [0] jc_distance
      [1] p_diff (mismatch fraction)
      [2] ti_tv_ratio
      [3] p_tv (transversion fraction)
      [4] jsd_k3 (3-mer Jensen-Shannon divergence)
      [5] l1_k3 (3-mer L1 distance)
      [6] jsd_k4 (4-mer Jensen-Shannon divergence)
      [7] l1_k4 (4-mer L1 distance)
    """
    a, b = tokens_a, tokens_b
    min_len = min(len(a), len(b))
    a, b = a[:min_len], b[:min_len]

    # Nucleotide mask
    valid = (a >= 2) & (a <= 5) & (b >= 2) & (b <= 5)
    n_valid = valid.sum()
    if n_valid < 10:
        return np.zeros(8, dtype=np.float32)

    a_v, b_v = a[valid], b[valid]

    # Mismatches
    mismatches = a_v != b_v
    n_mismatch = mismatches.sum()
    p_diff = n_mismatch / n_valid

    # Transitions: |a-b| == 2 (A=2↔G=4, C=3↔T=5)
    is_transition = mismatches & (np.abs(a_v.astype(int) - b_v.astype(int)) == 2)
    n_ti = is_transition.sum()
    n_tv = n_mismatch - n_ti
    ti_tv_ratio = n_ti / max(n_tv, 1e-8)
    p_tv = n_tv / n_valid

    # JC distance
    p_clamped = min(p_diff, 0.7499)
    jc_dist = -0.75 * np.log(1.0 - 4.0 / 3.0 * p_clamped) if p_clamped > 0.001 else p_clamped

    # K-mer features
    kmer_feats = []
    for k in (3, 4):
        n_bins = 4 ** k
        nuc_a = (a_v - 2).clip(0, 3)
        nuc_b = (b_v - 2).clip(0, 3)

        if len(nuc_a) < k:
            kmer_feats.extend([0.0, 0.0])
            continue

        # Compute k-mer indices
        idx_a = np.zeros(len(nuc_a) - k + 1, dtype=np.int64)
        idx_b = np.zeros(len(nuc_b) - k + 1, dtype=np.int64)
        for offset in range(k):
            power = 4 ** (k - 1 - offset)
            idx_a += nuc_a[offset:len(nuc_a) - k + 1 + offset] * power
            idx_b += nuc_b[offset:len(nuc_b) - k + 1 + offset] * power

        # Frequency histograms
        hist_a = np.bincount(idx_a, minlength=n_bins).astype(np.float64)
        hist_b = np.bincount(idx_b, minlength=n_bins).astype(np.float64)
        hist_a /= max(hist_a.sum(), 1)
        hist_b /= max(hist_b.sum(), 1)

        # JSD
        m = (hist_a + hist_b) / 2
        eps = 1e-10
        kl_pm = np.sum(hist_a * (np.log(hist_a + eps) - np.log(m + eps)))
        kl_qm = np.sum(hist_b * (np.log(hist_b + eps) - np.log(m + eps)))
        jsd = max(0.0, 0.5 * kl_pm + 0.5 * kl_qm)

        # L1
        l1 = np.abs(hist_a - hist_b).sum()

        kmer_feats.extend([jsd, l1])

    return np.array([jc_dist, p_diff, ti_tv_ratio, p_tv] + kmer_feats, dtype=np.float32)


def extract_features_from_dataset(
    dataset: SRHDataset, n_samples: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (features, distances) from dataset samples."""
    rng = np.random.RandomState(seed)
    total = len(dataset)
    n_samples = min(n_samples, total)
    indices = rng.choice(total, size=n_samples, replace=False)

    features_list = []
    distances_list = []

    for i, idx in enumerate(indices):
        item = dataset[int(idx)]
        tokens_a = item["tokens_a"].numpy()
        tokens_b = item["tokens_b"].numpy()
        distance = item["distance"]
        msa_stats = item["msa_stats"].numpy()

        pairwise = extract_pairwise_features(tokens_a, tokens_b)
        # Combine: 8 pairwise + 5 MSA = 13 features
        all_feats = np.concatenate([pairwise, msa_stats])
        features_list.append(all_feats)
        distances_list.append(distance)

        if (i + 1) % 50000 == 0:
            logger.info(f"  Extracted {i+1}/{n_samples}")

    return np.array(features_list), np.array(distances_list)


class OracleMLP(nn.Module):
    def __init__(self, n_features: int, hidden_dims: list[int] = [256, 128, 64]):
        super().__init__()
        layers = []
        in_dim = n_features
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(0.1)])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        layers.append(nn.Softplus())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_and_evaluate(
    X_train, y_train, X_val, y_val,
    feature_names: list[str],
    label: str,
    epochs: int = 200,
    lr: float = 1e-3,
):
    """Train MLP and report per-bin results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Normalize features
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std

    train_ds = TensorDataset(
        torch.from_numpy(X_train_n).float(),
        torch.from_numpy(y_train).float(),
    )
    train_loader = DataLoader(train_ds, batch_size=1024, shuffle=True)

    model = OracleMLP(X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

        # Validate
        model.eval()
        with torch.no_grad():
            X_val_t = torch.from_numpy(X_val_n).float().to(device)
            y_val_t = torch.from_numpy(y_val).float().to(device)
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 30:
                break

        if epoch % 20 == 0:
            logger.info(f"  [{label}] Epoch {epoch}: val_loss={val_loss:.6f}")

    model.load_state_dict(best_state)
    model.eval()

    # Evaluate per-bin
    with torch.no_grad():
        X_val_t = torch.from_numpy(X_val_n).float().to(device)
        y_pred = model(X_val_t).cpu().numpy()

    y_true = y_val
    overall_mse = float(np.mean((y_true - y_pred) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    overall_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    bins = [(0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, 4.0), (4.0, float("inf"))]

    print(f"\n{'='*80}")
    print(f"Oracle MLP: {label}")
    print(f"  Features: {feature_names}")
    print(f"  Overall MSE={overall_mse:.6f}  R2={overall_r2:.4f}  "
          f"pred_range=[{y_pred.min():.3f}, {y_pred.max():.3f}]")
    print(f"  {'Bin':<15s} {'Count':>7s} {'TrueMean':>10s} {'PredMean':>10s} "
          f"{'MSE':>10s} {'PredMin':>10s} {'PredMax':>10s}")
    print(f"  {'-'*73}")

    for low, high in bins:
        mask = (y_true >= low) & (y_true < high)
        count = mask.sum()
        if count == 0:
            print(f"  [{low:.1f},{high:.1f}){'':>6s} {0:>7d}")
            continue
        yt, yp = y_true[mask], y_pred[mask]
        print(f"  [{low:.1f},{high:.1f}){'':>6s} {count:>7d} {yt.mean():>10.4f} "
              f"{yp.mean():>10.4f} {np.mean((yt-yp)**2):>10.6f} "
              f"{yp.min():>10.4f} {yp.max():>10.4f}")

    print(f"{'='*80}\n")
    return overall_mse, overall_r2


def main():
    parser = argparse.ArgumentParser(description="Oracle test for all 13 features")
    parser.add_argument("--data-root", type=str,
                        default="outputs/data/master_dataset/srh_none")
    parser.add_argument("--n-train", type=int, default=200000)
    parser.add_argument("--n-val", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    tokenizer = CharacterTokenizer()
    splits = get_srh_splits(args.data_root, seed=args.seed)

    logger.info("Building train dataset...")
    train_dataset = SRHDataset(
        data_root=args.data_root,
        tree_ids=splits["train"],
        tokenizer=tokenizer,
        max_seq_length=512,
    )
    logger.info("Building val dataset...")
    val_dataset = SRHDataset(
        data_root=args.data_root,
        tree_ids=splits["val"],
        tokenizer=tokenizer,
        max_seq_length=512,
    )

    logger.info(f"Extracting train features ({args.n_train} samples)...")
    X_train, y_train = extract_features_from_dataset(train_dataset, args.n_train, seed=args.seed)
    logger.info(f"Extracting val features ({args.n_val} samples)...")
    X_val, y_val = extract_features_from_dataset(val_dataset, args.n_val, seed=args.seed + 1)

    feature_names_all = [
        "jc_dist", "p_diff", "ti_tv", "p_tv",
        "jsd_k3", "l1_k3", "jsd_k4", "l1_k4",
        "msa_entropy", "frac_invariant", "avg_jc", "n_seqs", "std_jc",
    ]

    # Test 1: Single-site features only (3 features)
    idx_single = [0, 1, 2]  # jc, p_diff, ti_tv
    train_and_evaluate(
        X_train[:, idx_single], y_train,
        X_val[:, idx_single], y_val,
        [feature_names_all[i] for i in idx_single],
        "Single-site (3 feats)",
    )

    # Test 2: Single-site + transversion (4 features)
    idx_tv = [0, 1, 2, 3]
    train_and_evaluate(
        X_train[:, idx_tv], y_train,
        X_val[:, idx_tv], y_val,
        [feature_names_all[i] for i in idx_tv],
        "Single-site + p_tv (4 feats)",
    )

    # Test 3: Pairwise only (8 features)
    idx_pair = list(range(8))
    train_and_evaluate(
        X_train[:, idx_pair], y_train,
        X_val[:, idx_pair], y_val,
        [feature_names_all[i] for i in idx_pair],
        "All pairwise (8 feats)",
    )

    # Test 4: All 13 features
    train_and_evaluate(
        X_train, y_train,
        X_val, y_val,
        feature_names_all,
        "All features (13 feats)",
    )

    # Test 5: K-mer features only
    idx_kmer = [4, 5, 6, 7]
    train_and_evaluate(
        X_train[:, idx_kmer], y_train,
        X_val[:, idx_kmer], y_val,
        [feature_names_all[i] for i in idx_kmer],
        "K-mer only (4 feats)",
    )

    # Test 6: MSA features only
    idx_msa = [8, 9, 10, 11, 12]
    train_and_evaluate(
        X_train[:, idx_msa], y_train,
        X_val[:, idx_msa], y_val,
        [feature_names_all[i] for i in idx_msa],
        "MSA only (5 feats)",
    )


if __name__ == "__main__":
    main()
