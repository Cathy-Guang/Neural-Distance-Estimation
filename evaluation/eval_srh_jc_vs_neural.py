#!/usr/bin/env python3
"""Compare JC vs neural on SRH-violated simulated data.

For each SRH condition, compute both JC and neural Pearson r, MSE, nRF
against ground truth distances. This answers: does neural beat JC where
JC's assumptions are violated?
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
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
from training.train import build_exp1_model, load_exp1_config


def jc_distance(seq_a: str, seq_b: str) -> float:
    nuc = set("ACGT")
    valid = diff = 0
    for a, b in zip(seq_a, seq_b):
        if a in nuc and b in nuc:
            valid += 1
            if a != b:
                diff += 1
    if valid == 0:
        return 0.0
    p = diff / valid
    if p >= 0.75:
        return 5.0  # saturated; clip to match convergence_rate_study
    return -0.75 * math.log(1 - 4 * p / 3)


def evaluate_condition(cond_dir: Path, model, tokenizer, device, max_trees=100):
    """Evaluate JC vs neural on one SRH condition directory."""
    # Find sequences and distances
    seq_dir = dist_dir = None
    for subdir in cond_dir.iterdir():
        if subdir.is_dir():
            s = subdir / "sequences"
            d = subdir / "distances"
            if s.is_dir() and d.is_dir():
                seq_dir, dist_dir = s, d
                break
    if not seq_dir:
        # Direct structure
        seq_dir = cond_dir / "sequences"
        dist_dir = cond_dir / "distances"

    if not seq_dir.exists() or not dist_dir.exists():
        return None

    fasta_files = sorted(seq_dir.glob("*.fasta"))[:max_trees * 5]
    if not fasta_files:
        return None

    all_neural_preds = []
    all_jc_preds = []
    all_true = []

    model.eval()
    with torch.no_grad():
        for fpath in fasta_files:
            stem = fpath.stem
            npz_path = dist_dir / f"{stem}.npz"
            if not npz_path.exists():
                continue

            # Load ground truth
            npz = np.load(npz_path, allow_pickle=True)
            names = list(npz["leaf_names"])
            true_dist = npz["distances"]
            n = len(names)
            if n < 4:
                continue

            # Parse FASTA
            seqs = {}
            name = None
            parts = []
            with open(fpath) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith(">"):
                        if name is not None:
                            seqs[name] = "".join(parts)
                        name = line[1:].split()[0]
                        parts = []
                    else:
                        parts.append(line)
            if name is not None:
                seqs[name] = "".join(parts)

            # Keep only leaves present in distance matrix
            common = [nm for nm in names if nm in seqs]
            if len(common) < 4:
                continue

            idx = [names.index(nm) for nm in common]
            true_sub = true_dist[np.ix_(idx, idx)]
            triu = np.triu_indices(len(common), k=1)
            true_flat = true_sub[triu]

            # JC distances
            jc_flat = np.zeros(len(true_flat))
            k = 0
            for i in range(len(common)):
                for j in range(i + 1, len(common)):
                    jc_flat[k] = jc_distance(seqs[common[i]], seqs[common[j]])
                    k += 1

            # Neural distances
            neural_flat = np.zeros(len(true_flat))
            k = 0
            for i in range(len(common)):
                for j in range(i + 1, len(common)):
                    tok_a = tokenizer.encode(seqs[common[i]][:2000])
                    tok_b = tokenizer.encode(seqs[common[j]][:2000])
                    ta = torch.tensor(tok_a, dtype=torch.long).unsqueeze(0).to(device)
                    tb = torch.tensor(tok_b, dtype=torch.long).unsqueeze(0).to(device)
                    la = torch.tensor([len(tok_a)], dtype=torch.long).to(device)
                    lb = torch.tensor([len(tok_b)], dtype=torch.long).to(device)
                    pred = model(ta, tb, la, lb)
                    d = pred["distance"].item() if isinstance(pred, dict) else pred.item()
                    neural_flat[k] = d
                    k += 1

            all_true.extend(true_flat.tolist())
            all_jc_preds.extend(jc_flat.tolist())
            all_neural_preds.extend(neural_flat.tolist())

    if not all_true:
        return None

    true_arr = np.array(all_true)
    jc_arr = np.array(all_jc_preds)
    neural_arr = np.array(all_neural_preds)

    return {
        "n_pairs": len(true_arr),
        "jc_r": float(np.corrcoef(true_arr, jc_arr)[0, 1]),
        "neural_r": float(np.corrcoef(true_arr, neural_arr)[0, 1]),
        "jc_mse": float(((jc_arr - true_arr) ** 2).mean()),
        "neural_mse": float(((neural_arr - true_arr) ** 2).mean()),
        "jc_scale": float(jc_arr.mean() / true_arr.mean()) if true_arr.mean() > 0 else 1.0,
        "neural_scale": float(neural_arr.mean() / true_arr.mean()) if true_arr.mean() > 0 else 1.0,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--srh-data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-trees", type=int, default=50)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    cfg = load_exp1_config(args.config)
    tokenizer = CharacterTokenizer()
    model = build_exp1_model(cfg, vocab_size=tokenizer.vocab_size)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    print(f"Loaded model from {args.checkpoint}")

    data_dir = Path(args.srh_data_dir)
    results = {}

    for cond_dir in sorted(data_dir.iterdir()):
        if not cond_dir.is_dir():
            continue
        cond_name = cond_dir.name
        print(f"\nEvaluating: {cond_name}")
        result = evaluate_condition(cond_dir, model, tokenizer, device, args.max_trees)
        if result:
            results[cond_name] = result
            jc_wins = "JC" if result["jc_r"] > result["neural_r"] else "NEURAL"
            print(f"  JC r={result['jc_r']:.4f}  Neural r={result['neural_r']:.4f}  "
                  f"Winner: {jc_wins}  JC MSE={result['jc_mse']:.4f}  Neural MSE={result['neural_mse']:.4f}")
        else:
            print(f"  No data found")

    # Summary table
    print(f"\n{'='*80}")
    print(f"{'Condition':25s} {'JC r':>8s} {'Neural r':>10s} {'Winner':>8s} {'JC MSE':>10s} {'Neural MSE':>12s}")
    print(f"{'-'*80}")
    for cond, r in sorted(results.items()):
        winner = "JC" if r["jc_r"] > r["neural_r"] else "NEURAL"
        print(f"{cond:25s} {r['jc_r']:8.4f} {r['neural_r']:10.4f} {winner:>8s} {r['jc_mse']:10.4f} {r['neural_mse']:12.4f}")
    print(f"{'='*80}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
