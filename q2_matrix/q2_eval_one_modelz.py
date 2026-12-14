#!/usr/bin/env python3
"""Q2 single-test eval — apply a trained Model Z (pair encoder) to one SRH
test corpus.

Loads a Model Z pair encoder, iterates over all (tree, msa) pairs in
``--test-data-root``, computes predictions per pair, and compares to the
GROUND-TRUTH distances stored in the per-MSA NPZ. Also computes JC per pair
from the same sequences. Writes a JSON with Pearson r, Spearman rho, MSE for
both neural and JC.

The model is built with ``build_pair_encoder`` and data is read with
``SRHDataset`` + ``collate_fn``.

The SRH simulator writes TRUE distances (we know the generating tree), so the
npz IS the ground truth — no IQ-TREE reference needed.

Usage:
    python q2_matrix/q2_eval_one_modelz.py \\
        --checkpoint outputs/.../best_model.pt \\
        --config training/configs/q2_modelz/q2_modelz_gamma_0.10.yaml \\
        --test-data-root outputs/data/q2_srh_gamma_sweep/gamma_0.10/test/nonreversibility \\
        --out outputs/.../eval_gtest_0.10.json --gpu 0
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
# Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
import os as _os, sys as _sys
_bundle = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
    _bundle = _os.path.dirname(_bundle)
for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from nde.tokenization.character import CharacterTokenizer
from nde.data.srh_dataset import SRHDataset
from nde.data.dataloader import collate_fn
from pair_model.architectures.pair_encoder import build_pair_encoder


def jc_distance_array(seq_a: str, seq_b: str, sat_clip: float = 5.0) -> float:
    """JC formula on ACGT sites; gaps + ambiguity codes excluded."""
    valid_chars = set("ACGT")
    valid = 0; mismatches = 0
    for a, b in zip(seq_a, seq_b):
        if a in valid_chars and b in valid_chars:
            valid += 1
            if a != b:
                mismatches += 1
    if valid == 0:
        return float("nan")
    p = mismatches / valid
    if p >= 0.749:
        return sat_clip
    return float(-0.75 * np.log(1.0 - (4.0 / 3.0) * p))


def metrics(est: np.ndarray, ref: np.ndarray) -> dict:
    from scipy.stats import pearsonr, spearmanr
    mask = np.isfinite(est) & np.isfinite(ref) & (ref > 0)
    if mask.sum() < 2:
        return {"n": int(mask.sum()), "pearson_r": None, "spearman_rho": None,
                "mse": None, "mae": None, "scale": None}
    e = est[mask]; r = ref[mask]
    out = {
        "n": int(mask.sum()),
        "pearson_r": float(pearsonr(e, r)[0]) if e.std() > 0 and r.std() > 0 else None,
        "spearman_rho": float(spearmanr(e, r)[0]) if e.std() > 0 and r.std() > 0 else None,
        "mse": float(((e - r) ** 2).mean()),
        "mae": float(np.abs(e - r).mean()),
        "scale": float(e.mean() / r.mean()) if r.mean() > 0 else None,
        "bias":  float((e - r).mean()),
    }
    if e.std() > 0:
        a = float(np.cov(e, r, ddof=0)[0, 1] / np.var(e, ddof=0))
        b = float(r.mean() - a * e.mean())
        out["mse_scale_corrected"] = float(((a * e + b - r) ** 2).mean())
        out["calibration_a"] = a
        out["calibration_b"] = b
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--test-data-root", required=True,
                    help="A SRH simulator output dir with sequences/ + distances/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--sat-clip", type=float, default=5.0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open(args.config))
    # Model Z = pair encoder. The exp1 config keys map onto build_pair_encoder
    # params: symmetry -> symmetry_strategy, aggregation -> aggregation,
    # max_seq_length -> max_seq_len. Mirror exp1_train.build_exp1_model so the
    # architecture matches the trained checkpoint exactly.
    model = build_pair_encoder(
        vocab_size=cfg.get("vocab_size", 7),
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        d_ff=cfg["d_ff"],
        dropout=cfg.get("dropout", 0.1),
        max_seq_len=cfg.get("max_seq_length", 1024),
        symmetry_strategy=cfg["symmetry"],
        aggregation=cfg["aggregation"],
        head_hidden_dims=cfg.get("head_hidden_dims", [256, 128]),
        wrap_for_compatibility=True,
        output_activation=cfg.get("output_activation", "softplus"),
        n_aux_features=cfg.get("n_aux_features", 0),
        use_column_features=cfg.get("use_column_features", False),
        use_positional_encoding=cfg.get("use_positional_encoding", True),
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    # Build a SRHDataset on the test corpus using ALL its tree_ids
    test_root = Path(args.test_data_root)
    dist_dir = test_root / "distances"
    if not dist_dir.exists():
        # Maybe the test_root is one level up
        dist_dir = test_root / "nonreversibility" / "distances"
        if dist_dir.exists():
            test_root = test_root / "nonreversibility"
    tree_ids = sorted({int(f.stem.split("_")[1])
                        for f in (test_root / "distances").iterdir()
                        if f.suffix == ".npz"})
    tokenizer = CharacterTokenizer()
    ds = SRHDataset(
        data_root=test_root, tree_ids=tree_ids, tokenizer=tokenizer,
        max_seq_length=cfg.get("max_seq_length", 1024),
        max_distance=cfg.get("max_distance", None),
    )

    # Eval loop: predict + collect (pred, true) pairs, also JC from raw sequences
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_fn, num_workers=0)
    all_pred, all_true, all_jc = [], [], []
    # Inverse vocab for decoding token IDs back to characters: token_id 0 = PAD;
    # 1+ map to <UNK>/A/C/G/T/-. Same approach as q2_eval_one.py.
    inv = {idx: tokenizer.vocab.idx_to_token(idx)
           for idx in range(len(tokenizer.vocab))}
    with torch.no_grad():
        for batch in loader:
            seq_a = batch["seq_a"].to(device)
            seq_b = batch["seq_b"].to(device)
            lengths_a = batch["lengths_a"].to(device)
            lengths_b = batch["lengths_b"].to(device)
            msa_stats = batch.get("msa_stats")
            if msa_stats is not None:
                msa_stats = msa_stats.to(device)
            col_cons = batch.get("column_conservation")
            if col_cons is not None:
                col_cons = col_cons.to(device)
            pred = model(seq_a, seq_b, lengths_a, lengths_b,
                         msa_stats=msa_stats, column_conservation=col_cons)
            tru = batch["distances"]
            all_pred.append(pred.cpu().numpy().reshape(-1))
            all_true.append(tru.numpy().reshape(-1))
            # JC: decode each pair's sequences from token IDs back to characters,
            # then apply the JC formula (gaps/PAD/UNK fall outside ACGT and are
            # excluded by jc_distance_array).
            B = seq_a.shape[0]
            sa_cpu = seq_a.cpu().tolist()
            sb_cpu = seq_b.cpu().tolist()
            for b in range(B):
                si = "".join(inv.get(t, "-") for t in sa_cpu[b])
                sj = "".join(inv.get(t, "-") for t in sb_cpu[b])
                all_jc.append(jc_distance_array(si, sj, sat_clip=args.sat_clip))

    pred = np.concatenate(all_pred)
    true = np.concatenate(all_true)
    jc   = np.array(all_jc)

    out = {
        "checkpoint": str(args.checkpoint),
        "config":     str(args.config),
        "test_data_root": str(test_root),
        "n_pairs":    int(len(true)),
        **metrics(pred, true),
        "jc":         metrics(jc, true),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")
    n_r = out.get("pearson_r")
    j_r = out["jc"].get("pearson_r")
    print(f"  neural r = {n_r:.3f}   JC r = {j_r:.3f}")


if __name__ == "__main__":
    main()
