#!/usr/bin/env python3
"""Oracle test: MSA summary features (beyond pairwise).

The MSA contains information about evolutionary context that pairwise
comparisons cannot capture. This test checks whether MSA-level statistics
(column entropy, invariant fraction, average pairwise distance, etc.)
help predict distances at d>2 where single-site features saturate.

Usage:
    python oracle/extras/oracle_test_msa.py \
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


def compute_msa_stats(token_arrays: list[np.ndarray]) -> np.ndarray:
    """Compute MSA-level summary statistics.

    Args:
        token_arrays: List of tokenized sequences (all from the same MSA)

    Returns: 5 features:
        [mean_column_entropy, frac_invariant, avg_pairwise_jc,
         n_seqs_normalized, std_pairwise_dist]
    """
    n_seqs = len(token_arrays)
    if n_seqs < 2:
        return np.zeros(5, dtype=np.float32)

    # Pad to same length
    max_len = max(len(t) for t in token_arrays)
    mat = np.zeros((n_seqs, max_len), dtype=np.int32)
    for i, t in enumerate(token_arrays):
        mat[i, :len(t)] = t

    # 1. Mean per-column entropy (only over nucleotide positions)
    entropies = []
    n_invariant = 0
    for col in range(max_len):
        column = mat[:, col]
        # Only consider nucleotide tokens (2-5)
        nucs = column[(column >= 2) & (column <= 5)]
        if len(nucs) < 2:
            continue
        # Count frequencies of each nucleotide
        counts = np.bincount(nucs, minlength=6)[2:6]  # A, C, G, T counts
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log2(probs))
        entropies.append(entropy)
        if entropy < 0.01:  # effectively invariant
            n_invariant += 1

    mean_entropy = np.mean(entropies) if entropies else 0.0
    frac_invariant = n_invariant / len(entropies) if entropies else 0.0

    # 2-3. Average and std of pairwise JC distances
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
        mean_entropy,        # 0-2 bits (low = conserved = good signal)
        frac_invariant,      # 0-1 (high = many conserved columns)
        avg_jc,              # average tree depth proxy
        n_seqs / 20.0,       # normalized number of sequences
        std_jc,              # spread of distances
    ], dtype=np.float32)


def extract_features(dataset: SRHDataset, n_samples: int, seed: int = 42):
    """Extract pairwise + MSA features."""
    rng = np.random.RandomState(seed)
    n_samples = min(n_samples, len(dataset))
    indices = rng.choice(len(dataset), size=n_samples, replace=False)

    # Cache MSA stats per (tree_id, msa_id)
    msa_stats_cache: dict[tuple[int, int], np.ndarray] = {}

    pairwise_feats = []
    msa_feats = []
    distances = []

    for count, idx in enumerate(indices):
        sample = dataset[int(idx)]
        tokens_a = sample["tokens_a"].numpy()
        tokens_b = sample["tokens_b"].numpy()

        # Pairwise features
        pw = compute_pairwise_features(tokens_a, tokens_b)
        pairwise_feats.append(pw)
        distances.append(sample["distance"])

        # MSA stats (cached per MSA)
        # Extract tree_id and msa_id from the sample
        tree_id_str = sample["tree_id"]  # "tree_X"
        msa_id = sample["msa_id"]
        tree_id = int(tree_id_str.replace("tree_", ""))
        key = (tree_id, msa_id)

        if key not in msa_stats_cache:
            # Get all sequences from this MSA
            cache = dataset._fasta_cache[key]
            token_arrays = list(cache.values())
            msa_stats_cache[key] = compute_msa_stats(token_arrays)

        msa_feats.append(msa_stats_cache[key])

        if (count + 1) % 10000 == 0:
            logger.info(f"  Extracted {count + 1}/{n_samples} "
                        f"({len(msa_stats_cache)} unique MSAs)")

    logger.info(f"  Total unique MSAs accessed: {len(msa_stats_cache)}")
    return (np.stack(pairwise_feats), np.stack(msa_feats),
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

    logger.info(f"Extracting {args.n_train} train features (pairwise + MSA)...")
    pw_train, msa_train, y_train = extract_features(train_ds, args.n_train, seed=42)
    logger.info(f"Extracting {args.n_val} val features (pairwise + MSA)...")
    pw_val, msa_val, y_val = extract_features(val_ds, args.n_val, seed=123)

    # MSA feature stats
    feat_names = ["mean_entropy", "frac_invariant", "avg_pairwise_jc",
                  "n_seqs_norm", "std_pairwise_dist"]
    for i, name in enumerate(feat_names):
        corr = np.corrcoef(msa_train[:, i], y_train)[0, 1]
        logger.info(f"  MSA {name}: mean={msa_train[:,i].mean():.4f}, "
                    f"std={msa_train[:,i].std():.4f}, corr={corr:.4f}")

    # Check MSA feature variation at different distance ranges
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 10)]:
        mask = (y_train >= lo) & (y_train < hi)
        if mask.sum() < 10:
            continue
        logger.info(f"  d∈[{lo},{hi}): avg_jc={msa_train[mask,2].mean():.4f}, "
                    f"entropy={msa_train[mask,0].mean():.4f}, "
                    f"invariant={msa_train[mask,1].mean():.4f}")

    print("\n" + "#" * 80)
    print("# ORACLE TEST: MSA SUMMARY FEATURES")
    print("#" * 80)

    # Exp 1: Pairwise features only (baseline)
    run_experiment("Pairwise features only (8 features)",
                   pw_train, y_train, pw_val, y_val)

    # Exp 2: MSA features only
    run_experiment("MSA features only (5 features)",
                   msa_train, y_train, msa_val, y_val)

    # Exp 3: Pairwise + MSA (the key test)
    X_train_all = np.hstack([pw_train, msa_train])
    X_val_all = np.hstack([pw_val, msa_val])
    run_experiment("Pairwise + MSA features (13 features)",
                   X_train_all, y_train, X_val_all, y_val)

    # Exp 4: MSA features + JC only (compact set)
    cols_compact_train = np.hstack([pw_train[:, 5:6], msa_train])  # jc_dist + MSA
    cols_compact_val = np.hstack([pw_val[:, 5:6], msa_val])
    run_experiment("JC dist + MSA features (6 features)",
                   cols_compact_train, y_train, cols_compact_val, y_val)

    print("\n" + "#" * 80)
    print("# KEY QUESTION: Does MSA context help at d > 2?")
    print("# MSA features provide evolutionary context that pairwise stats cannot.")
    print("# If avg_pairwise_jc differs between MSAs with d=2 pairs vs d=4 pairs,")
    print("# the model can use this to disambiguate saturated signals.")
    print("#" * 80)


if __name__ == "__main__":
    main()
