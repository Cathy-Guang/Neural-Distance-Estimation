#!/usr/bin/env python3
"""Oracle test: effect of sequence length on prediction range.

Compares oracle MLP performance at max_seq_length=512 vs 800 to determine
whether the additional sequence information resolves range compression.

Usage:
    python oracle/extras/oracle_test_seqlen.py \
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


def compute_features(tokens_a, tokens_b):
    mask = (tokens_a > 0) & (tokens_b > 0)
    a, b = tokens_a[mask], tokens_b[mask]
    L = len(a)
    if L == 0:
        return np.zeros(6, dtype=np.float32)

    non_gap = (a >= 2) & (a <= 5) & (b >= 2) & (b <= 5)
    a_ng, b_ng = a[non_gap], b[non_gap]
    L_ng = len(a_ng)

    matches = np.sum(a == b)
    match_frac = matches / L
    gaps = np.sum((a == 6) | (b == 6))

    n_ti = n_tv = 0
    if L_ng > 0:
        for ai, bi in zip(a_ng, b_ng):
            if ai == bi: continue
            if (int(ai), int(bi)) in TRANSITIONS: n_ti += 1
            else: n_tv += 1

    p_diff = (n_ti + n_tv) / L_ng if L_ng > 0 else 0.0
    p_clipped = min(p_diff, 0.749)
    jc_dist = -0.75 * np.log(1.0 - 4.0/3.0 * p_clipped) if p_clipped > 0.001 else p_clipped

    return np.array([
        match_frac,
        n_ti / L_ng if L_ng > 0 else 0.0,
        n_tv / L_ng if L_ng > 0 else 0.0,
        gaps / L,
        L / 1000.0,
        jc_dist,
    ], dtype=np.float32)


def extract(dataset, n, seed=42):
    rng = np.random.RandomState(seed)
    n = min(n, len(dataset))
    indices = rng.choice(len(dataset), size=n, replace=False)
    feats, dists = [], []
    for i, idx in enumerate(indices):
        s = dataset[int(idx)]
        feats.append(compute_features(s["tokens_a"].numpy(), s["tokens_b"].numpy()))
        dists.append(s["distance"])
        if (i+1) % 10000 == 0:
            logger.info(f"  {i+1}/{n}")
    return np.stack(feats), np.array(dists, dtype=np.float32)


def train_and_eval(name, X_tr, y_tr, X_va, y_va):
    dl_tr = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), 512, shuffle=True)
    dl_va = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), 512)

    layers = [nn.Linear(X_tr.shape[1], 64), nn.ReLU(),
              nn.Linear(64, 64), nn.ReLU(),
              nn.Linear(64, 32), nn.ReLU(),
              nn.Linear(32, 1)]
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 200)
    best_mse, best_state, pat = float("inf"), None, 0

    for ep in range(1, 201):
        model.train()
        for xb, yb in dl_tr:
            loss = nn.functional.mse_loss(model(xb).squeeze(-1), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        ps, ts = [], []
        with torch.no_grad():
            for xb, yb in dl_va:
                ps.append(model(xb).squeeze(-1).numpy())
                ts.append(yb.numpy())
        yp, yt = np.concatenate(ps), np.concatenate(ts)
        mse = float(np.mean((yt - yp)**2))
        if mse < best_mse:
            best_mse = mse; best_state = {k: v.clone() for k, v in model.state_dict().items()}; pat = 0
        else:
            pat += 1
        if pat >= 30: break

    model.load_state_dict(best_state); model.eval()
    ps, ts = [], []
    with torch.no_grad():
        for xb, yb in dl_va:
            ps.append(model(xb).squeeze(-1).numpy())
            ts.append(yb.numpy())
    yp, yt = np.concatenate(ps), np.concatenate(ts)
    mse = float(np.mean((yt - yp)**2))
    r2 = 1.0 - np.sum((yt-yp)**2) / np.sum((yt-np.mean(yt))**2)

    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")
    print(f"  MSE={mse:.6f}  R²={r2:.6f}  pred=[{yp.min():.4f}, {yp.max():.4f}]  true=[{yt.min():.4f}, {yt.max():.4f}]")
    print(f"  Seq len feature mean={X_va[:,4].mean()*1000:.0f}bp")

    bins = [(0,0.5),(0.5,1),(1,1.5),(1.5,2),(2,2.5),(2.5,3),(3,float("inf"))]
    print(f"  {'Bin':<12s} {'N':>5s} {'True':>8s} {'Pred':>8s} {'MSE':>10s} {'PMin':>8s} {'PMax':>8s}")
    for lo,hi in bins:
        m = (yt>=lo)&(yt<hi); n=int(m.sum())
        if n==0: continue
        label = f"[{lo},{hi})" if hi!=float("inf") else f"[{lo},+inf)"
        print(f"  {label:<12s} {n:>5d} {yt[m].mean():>8.4f} {yp[m].mean():>8.4f} "
              f"{np.mean((yt[m]-yp[m])**2):>10.6f} {yp[m].min():>8.4f} {yp[m].max():>8.4f}")
    return mse, r2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="outputs/data/srh_generated/srh_none")
    parser.add_argument("--n-train", type=int, default=50000)
    parser.add_argument("--n-val", type=int, default=10000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    splits = get_srh_splits(args.data_root, seed=42)
    tok = CharacterTokenizer()

    for max_len in [512, 800]:
        logger.info(f"\n=== max_seq_length={max_len} ===")
        tr_ds = SRHDataset(args.data_root, splits["train"], tok, max_seq_length=max_len)
        va_ds = SRHDataset(args.data_root, splits["val"], tok, max_seq_length=max_len)

        logger.info(f"Extracting {args.n_train} train features (max_len={max_len})...")
        X_tr, y_tr = extract(tr_ds, args.n_train, seed=42)
        logger.info(f"Extracting {args.n_val} val features (max_len={max_len})...")
        X_va, y_va = extract(va_ds, args.n_val, seed=123)

        logger.info(f"  match_frac: {X_tr[:,0].mean():.4f}±{X_tr[:,0].std():.4f}")
        logger.info(f"  seq_len:    {X_tr[:,4].mean()*1000:.0f}±{X_tr[:,4].std()*1000:.0f}bp")
        corr = np.corrcoef(X_tr[:,0], y_tr)[0,1]
        logger.info(f"  corr(match_frac, dist) = {corr:.4f}")

        train_and_eval(f"Oracle (max_len={max_len}, 6 features incl JC)", X_tr, y_tr, X_va, y_va)

    print("\n" + "#"*70)
    print("# COMPARISON: Does longer sequence length expand the prediction range?")
    print("#"*70)


if __name__ == "__main__":
    main()
