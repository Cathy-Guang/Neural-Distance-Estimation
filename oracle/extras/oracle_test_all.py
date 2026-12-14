#!/usr/bin/env python3
"""Oracle test: ALL features combined (single-site + p_tv + k-mer + MSA).

Establishes the theoretical prediction ceiling when an MLP has access to
every hand-crafted feature we've designed. This is the upper bound for
what the transformer could achieve if it perfectly extracted all features.

Usage:
    python oracle/extras/oracle_test_all.py \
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

# Token IDs: PAD=0, UNK=1, A=2, C=3, G=4, T=5, gap=6
TRANSITIONS = {(2, 4), (4, 2), (3, 5), (5, 3)}


def _kmer_freq(seq_nuc, k):
    """Compute k-mer frequency vector from nucleotide-only sequence (values 0-3)."""
    n_kmers = 4 ** k
    freq = np.zeros(n_kmers, dtype=np.float64)
    L = len(seq_nuc)
    if L < k:
        return freq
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
    eps = 1e-12
    kl_pm = np.sum(p * np.log((p + eps) / (m + eps)))
    kl_qm = np.sum(q * np.log((q + eps) / (m + eps)))
    return 0.5 * (kl_pm + kl_qm)


def compute_pairwise_features(tokens_a: np.ndarray, tokens_b: np.ndarray) -> np.ndarray:
    """Compute ALL pairwise features (14 features).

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

    p_tv = n_tv / L_ng if L_ng > 0 else 0.0
    p_tv_clipped = min(p_tv, 0.499)
    tv_jc_dist = -0.5 * np.log(1.0 - 2.0 * p_tv_clipped) if p_tv_clipped > 0.001 else p_tv_clipped

    # K-mer features
    a_nuc = (a_ng - 2).astype(np.int32)
    b_nuc = (b_ng - 2).astype(np.int32)
    kmer_feats = []
    for k in [3, 4]:
        freq_a = _kmer_freq(a_nuc, k)
        freq_b = _kmer_freq(b_nuc, k)
        jsd = _jensen_shannon_div(freq_a, freq_b)
        l1 = np.sum(np.abs(freq_a - freq_b))
        kmer_feats.extend([jsd, l1])

    return np.array([
        match_frac, ti_frac, tv_frac, gaps / L, L / 1000.0,
        jc_dist, p_diff, log_match, p_tv, tv_jc_dist,
        *kmer_feats,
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
        mean_entropy, frac_invariant, avg_jc,
        n_seqs / 20.0, std_jc,
    ], dtype=np.float32)


def extract_features(dataset: SRHDataset, n_samples: int, seed: int = 42):
    """Extract ALL features (pairwise + MSA)."""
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
            logger.info(f"  Extracted {count + 1}/{n_samples} "
                        f"({len(msa_stats_cache)} unique MSAs)")

    return (np.stack(pairwise_feats), np.stack(msa_feats),
            np.array(distances, dtype=np.float32))


def run_experiment(name, X_train, y_train, X_val, y_val,
                   epochs=300, lr=1e-3, hidden_dims=None):
    """Train MLP and evaluate."""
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
        if patience >= 40:
            logger.info(f"  [{name}] Early stopping at epoch {epoch}")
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
    print(f"  Params:     {sum(p.numel() for p in model.parameters())}")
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

    logger.info(f"Extracting {args.n_train} train features (ALL)...")
    pw_train, msa_train, y_train = extract_features(train_ds, args.n_train, seed=42)
    logger.info(f"Extracting {args.n_val} val features (ALL)...")
    pw_val, msa_val, y_val = extract_features(val_ds, args.n_val, seed=123)

    # Feature layout:
    # pw[:, 0:8]  = single-site (match, ti, tv, gap, len, jc, p_diff, log_match)
    # pw[:, 8:10] = transversion (p_tv, tv_jc_dist)
    # pw[:, 10:14] = k-mer (jsd_k3, l1_k3, jsd_k4, l1_k4)
    # msa[:, 0:5] = MSA stats (entropy, invariant, avg_jc, n_seqs, std_jc)

    X_train_all = np.hstack([pw_train, msa_train])  # 19 features
    X_val_all = np.hstack([pw_val, msa_val])

    print("\n" + "#" * 80)
    print("# ORACLE TEST: ALL FEATURES COMBINED")
    print(f"# Total features: {X_train_all.shape[1]}")
    print("#" * 80)

    # Correlation analysis
    feat_names = [
        "match_frac", "ti_frac", "tv_frac", "gap_frac", "seq_len",
        "jc_dist", "p_diff", "log_match", "p_tv", "tv_jc_dist",
        "jsd_k3", "l1_k3", "jsd_k4", "l1_k4",
        "msa_entropy", "msa_invariant", "msa_avg_jc", "msa_n_seqs", "msa_std_jc",
    ]
    print("\nFeature correlations with distance:")
    for i, name in enumerate(feat_names):
        corr = np.corrcoef(X_train_all[:, i], y_train)[0, 1]
        print(f"  {name:<20s} r={corr:+.4f}")

    results = {}

    # 1. Original 3 features (what the transformer uses as aux)
    cols_orig = [5, 6, 2]  # jc_dist, p_diff, tv_frac (≈ ti_tv_ratio proxy)
    results["original_3"] = run_experiment(
        "Original 3 aux features (jc, p_diff, ti_tv proxy)",
        pw_train[:, cols_orig], y_train, pw_val[:, cols_orig], y_val)

    # 2. Single-site (8 features)
    results["single_site_8"] = run_experiment(
        "Single-site features (8)",
        pw_train[:, :8], y_train, pw_val[:, :8], y_val)

    # 3. + transversion features (10)
    results["plus_tv_10"] = run_experiment(
        "Single-site + transversion (10 features)",
        pw_train[:, :10], y_train, pw_val[:, :10], y_val)

    # 4. + k-mer features (14)
    results["plus_kmer_14"] = run_experiment(
        "Single-site + tv + k-mer (14 features)",
        pw_train, y_train, pw_val, y_val)

    # 5. + MSA features (19 = ALL)
    results["all_19"] = run_experiment(
        "ALL features (14 pairwise + 5 MSA = 19)",
        X_train_all, y_train, X_val_all, y_val)

    # 6. ALL features with larger MLP
    results["all_19_large"] = run_experiment(
        "ALL features + larger MLP (256→256→128→64)",
        X_train_all, y_train, X_val_all, y_val,
        hidden_dims=[256, 256, 128, 64])

    # Summary table
    print("\n\n" + "=" * 100)
    print("SUMMARY: ORACLE TEST — FEATURE ABLATION")
    print("=" * 100)
    print(f"{'Config':<50s} {'MSE':>8s} {'R²':>8s} {'PredMin':>9s} {'PredMax':>9s}")
    print("-" * 84)
    for name, r in results.items():
        print(f"  {name:<48s} {r['mse']:>8.4f} {r['r2']:>8.4f} "
              f"{r['pred_min']:>9.4f} {r['pred_max']:>9.4f}")

    print("\n" + "=" * 100)
    print("KEY FINDINGS:")
    print(f"  Baseline (3 features):  MSE={results['original_3']['mse']:.4f}, "
          f"PredMax={results['original_3']['pred_max']:.4f}")
    print(f"  All features (19):      MSE={results['all_19']['mse']:.4f}, "
          f"PredMax={results['all_19']['pred_max']:.4f}")

    delta_mse = results['original_3']['mse'] - results['all_19']['mse']
    delta_range = results['all_19']['pred_max'] - results['original_3']['pred_max']
    print(f"  Improvement:            MSE: -{delta_mse:.4f}, PredMax: +{delta_range:.4f}")

    if results['all_19']['pred_max'] > 3.0:
        print("\n  >>> VERDICT: Combined features break the 3.0 barrier!")
        print("  >>> Multi-site + MSA features carry substantial beyond-saturation signal.")
    elif results['all_19']['pred_max'] > 2.5:
        print("\n  >>> VERDICT: Combined features expand range beyond 2.5.")
        print("  >>> There IS additional signal, but saturation remains a fundamental limit.")
    else:
        print("\n  >>> VERDICT: Even with all features, range stays below 2.5.")
        print("  >>> The information-theoretic ceiling is real.")
    print("=" * 100)


if __name__ == "__main__":
    main()
