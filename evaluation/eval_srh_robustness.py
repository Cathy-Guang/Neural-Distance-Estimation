#!/usr/bin/env python3
"""Evaluate model robustness to SRH violations.

For each SRH condition (clean, nonstationarity, nonhomogeneity, nonreversibility,
cpg_hyper, heterotachy, combined), evaluate a trained model and report:
  - Pearson correlation (r)
  - MSE, MAE, MRE
  - nRF tree reconstruction quality

Optionally applies JC-ratio calibration to fix scale.

Usage:
    python evaluation/eval_srh_robustness.py \
        --checkpoint <path/to/best_model.pt> \
        --config <path/to/config.yaml> \
        --srh-data-dir outputs/data/srh_focused \
        --output outputs/srh_robustness_eval.json \
        --gpu 0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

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

from nde.evaluation.tree_reconstruction import neighbor_joining
from nde.evaluation.tree_comparison import robinson_foulds
from nde.tokenization.character import CharacterTokenizer
from training.train import build_exp1_model, load_exp1_config
from nde.data.srh_dataset import (
    SRHDataset, _compute_msa_stats, _compute_column_conservation,
)

logger = logging.getLogger(__name__)


def compute_jc_distance(seq_a: str, seq_b: str) -> float:
    """Jukes-Cantor corrected distance between two aligned DNA sequences."""
    nuc_set = set("ACGT")
    valid = 0
    diff = 0
    for a, b in zip(seq_a, seq_b):
        if a in nuc_set and b in nuc_set:
            valid += 1
            if a != b:
                diff += 1
    if valid == 0:
        return 0.0
    p = diff / valid
    if p >= 0.75:
        return 3.0  # saturated
    return -0.75 * np.log(1 - 4 * p / 3)


def evaluate_condition(
    model: torch.nn.Module,
    tokenizer,
    condition_dir: str,
    device: torch.device,
    max_trees: int = 500,
    calibrate: bool = True,
    max_seq_length: int = 512,
) -> dict:
    """Evaluate model on a single SRH condition.

    Handles the SRH data layout:
      condition_dir/trees/tree_0.newick
      condition_dir/sequences/tree_0_msa_0.fasta
      condition_dir/distances/tree_0_msa_0.npz  (keys: leaf_names, distances)

    Returns dict with r, MSE, MAE, MRE, nRF, scale, n_pairs, n_trees.
    """
    condition_dir = Path(condition_dir)
    seqs_dir = condition_dir / "sequences"
    dists_dir = condition_dir / "distances"

    if not seqs_dir.exists() or not dists_dir.exists():
        logger.warning(f"No sequences/distances dirs in {condition_dir}")
        return {"error": "no data dirs"}

    # Discover all MSA files: tree_X_msa_Y.fasta
    fasta_files = sorted(f for f in os.listdir(seqs_dir) if f.endswith(".fasta"))
    if not fasta_files:
        return {"error": "no fasta files"}

    # Group by tree
    tree_msas = {}
    for f in fasta_files:
        # Parse tree_0_msa_0.fasta -> tree_id="tree_0", msa_idx=0
        parts = f.replace(".fasta", "").rsplit("_msa_", 1)
        if len(parts) == 2:
            tree_id, msa_idx = parts[0], int(parts[1])
            tree_msas.setdefault(tree_id, []).append((msa_idx, f))

    # Limit trees
    tree_ids = sorted(tree_msas.keys())[:max_trees]

    all_neural = []
    all_true = []
    all_jc = []
    nrf_scores = []
    n_trees_eval = 0

    model.eval()
    with torch.no_grad():
        for tree_id in tree_ids:
            for msa_idx, fasta_name in tree_msas[tree_id]:
                fasta_path = seqs_dir / fasta_name
                npz_name = fasta_name.replace(".fasta", ".npz")
                dist_path = dists_dir / npz_name

                if not dist_path.exists():
                    continue

                # Load sequences and truncate to match training
                seqs_raw = _parse_fasta(fasta_path)
                if len(seqs_raw) < 4:
                    continue
                # Truncate sequences to max_seq_length (same as training)
                seqs = {k: v[:max_seq_length] for k, v in seqs_raw.items()}

                # Load true distances from NPZ
                dist_data = np.load(dist_path, allow_pickle=True)
                npz_leaf_names = list(dist_data["leaf_names"])
                dist_matrix_true = dist_data["distances"]

                # Filter to leaves present in both FASTA and NPZ
                leaf_names = sorted(set(seqs.keys()) & set(npz_leaf_names))
                if len(leaf_names) < 4:
                    continue
                n_leaves = len(leaf_names)

                # Build name-to-index mapping for NPZ matrix
                npz_idx = {name: i for i, name in enumerate(npz_leaf_names)}

                # Compute MSA stats and column conservation using same functions as training
                msa_stats, col_cons_np, token_arrays_list = _compute_msa_features(
                    seqs, tokenizer, device
                )

                # Precompute tokenized sequences for all leaves (already truncated)
                leaf_tokens = {}
                for name in leaf_names:
                    tok = tokenizer.encode(seqs[name])
                    leaf_tokens[name] = tok[:max_seq_length]

                neural_vals_list = []
                true_vals_list = []
                jc_vals_list = []

                for i in range(n_leaves):
                    for j in range(i + 1, n_leaves):
                        name_a, name_b = leaf_names[i], leaf_names[j]

                        # True distance from NPZ matrix
                        d_true = float(dist_matrix_true[npz_idx[name_a], npz_idx[name_b]])

                        # JC distance
                        d_jc = compute_jc_distance(seqs[name_a], seqs[name_b])

                        # Neural distance
                        tok_a = leaf_tokens[name_a]
                        tok_b = leaf_tokens[name_b]
                        max_len = max(len(tok_a), len(tok_b))
                        tok_a_pad = tok_a + [0] * (max_len - len(tok_a))
                        tok_b_pad = tok_b + [0] * (max_len - len(tok_b))

                        t_a = torch.tensor([tok_a_pad], device=device)
                        t_b = torch.tensor([tok_b_pad], device=device)
                        l_a = torch.tensor([len(tok_a)], device=device)
                        l_b = torch.tensor([len(tok_b)], device=device)

                        # Column conservation: truncate/pad to sequence length
                        col_cons_padded = np.zeros(max_len, dtype=np.float32)
                        copy_len = min(len(col_cons_np), max_len)
                        col_cons_padded[:copy_len] = col_cons_np[:copy_len]
                        col_cons_t = torch.from_numpy(col_cons_padded).unsqueeze(0).to(device)

                        pred = model(
                            t_a, t_b, l_a, l_b,
                            msa_stats=msa_stats,
                            column_conservation=col_cons_t,
                        )

                        neural_vals_list.append(pred.item())
                        true_vals_list.append(d_true)
                        jc_vals_list.append(d_jc)

                if len(true_vals_list) < 3:
                    continue

                neural_vals = np.array(neural_vals_list)
                true_vals = np.array(true_vals_list)
                jc_vals = np.array(jc_vals_list)

                # Calibrate using JC ratio (per-MSA)
                if calibrate:
                    jc_pos = jc_vals[jc_vals > 0]
                    neural_pos = neural_vals[neural_vals > 0]
                    median_jc = np.median(jc_pos) if len(jc_pos) > 0 else 1.0
                    median_neural = np.median(neural_pos) if len(neural_pos) > 0 else 1.0
                    scale_factor = median_jc / max(median_neural, 1e-8)
                    calibrated = neural_vals * scale_factor
                else:
                    calibrated = neural_vals

                all_neural.extend(calibrated.tolist())
                all_true.extend(true_vals.tolist())
                all_jc.extend(jc_vals.tolist())

                # Tree reconstruction (nRF)
                if n_leaves >= 4:
                    try:
                        dm_neural = np.zeros((n_leaves, n_leaves))
                        dm_true = np.zeros((n_leaves, n_leaves))
                        idx = 0
                        for ii in range(n_leaves):
                            for jj in range(ii + 1, n_leaves):
                                dm_neural[ii, jj] = calibrated[idx]
                                dm_neural[jj, ii] = calibrated[idx]
                                dm_true[ii, jj] = true_vals[idx]
                                dm_true[jj, ii] = true_vals[idx]
                                idx += 1

                        neural_tree = neighbor_joining(dm_neural, leaf_names)
                        true_tree = neighbor_joining(dm_true, leaf_names)
                        nrf = robinson_foulds(neural_tree, true_tree)
                        nrf_scores.append(nrf)
                    except Exception:
                        pass

                n_trees_eval += 1

    if not all_neural:
        return {"error": "no valid pairs"}

    all_neural = np.array(all_neural)
    all_true = np.array(all_true)

    # Compute metrics
    r, _ = stats.pearsonr(all_neural, all_true)
    mse = float(np.mean((all_neural - all_true) ** 2))
    mae = float(np.mean(np.abs(all_neural - all_true)))
    eps = 1e-4
    mre = float(np.mean(np.abs(all_neural - all_true) / np.maximum(all_true, eps)))
    scale = float(np.mean(all_neural) / max(np.mean(all_true), eps))

    result = {
        "pearson_r": float(r),
        "mse": mse,
        "mae": mae,
        "mre": mre,
        "scale": scale,
        "n_pairs": len(all_neural),
        "n_trees": n_trees_eval,
    }
    if nrf_scores:
        result["mean_nrf"] = float(np.mean(nrf_scores))
        result["median_nrf"] = float(np.median(nrf_scores))
        result["n_trees_nrf"] = len(nrf_scores)

    return result


def _parse_fasta(path: Path) -> dict[str, str]:
    """Parse FASTA file, return {name: sequence} for leaf sequences only.

    Handles both 'taxonX' naming (master dataset) and alphabetic naming
    (SRH focused dataset). Excludes internal node sequences (names starting
    with 'Node' or 'internal').
    """
    seqs = {}
    name = None
    seq_parts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name is not None and not _is_internal_node(name):
                    seqs[name] = "".join(seq_parts)
                name = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
    if name is not None and not _is_internal_node(name):
        seqs[name] = "".join(seq_parts)
    return seqs


def _is_internal_node(name: str) -> bool:
    """Check if a sequence name represents an internal node (not a leaf)."""
    lower = name.lower()
    return lower.startswith("node") or lower.startswith("internal")


def _compute_msa_features(
    seqs: dict[str, str], tokenizer, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[np.ndarray]]:
    """Compute MSA stats and column conservation matching SRHDataset exactly.

    Returns:
        msa_stats: (1, 5) tensor
        col_conservation: np.ndarray of shape (seq_len,)
        token_arrays: list of np.ndarray (tokenized sequences, for reference)
    """
    names = sorted(seqs.keys())
    token_arrays = [np.array(tokenizer.encode(seqs[n]), dtype=np.int32) for n in names]

    msa_stats = _compute_msa_stats(token_arrays)
    col_cons = _compute_column_conservation(token_arrays)

    msa_stats_t = torch.from_numpy(msa_stats).float().unsqueeze(0).to(device)  # (1, 5)
    return msa_stats_t, col_cons, token_arrays


def main():
    parser = argparse.ArgumentParser(description="Evaluate SRH robustness")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--srh-data-dir", type=str, required=True,
                        help="Directory with SRH condition subdirs (srh_none, nonstationarity, ...)")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-trees", type=int, default=500,
                        help="Max trees per condition to evaluate")
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--conditions", type=str, nargs="*", default=None,
                        help="Specific conditions to evaluate (default: all found)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # Load model — build with original config, then extend PE buffer for longer seqs
    cfg = load_exp1_config(args.config)
    model = build_exp1_model(cfg)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict, strict=False)

    model = model.to(device)
    model.eval()

    tokenizer = CharacterTokenizer()

    # Find conditions — handle both flat (srh_none/) and nested (nonstationarity/gamma_0.5/) layouts
    srh_dir = Path(args.srh_data_dir)
    if args.conditions:
        conditions = args.conditions
    else:
        conditions = []
        for d in sorted(srh_dir.iterdir()):
            if not d.is_dir():
                continue
            if (d / "trees").exists():
                conditions.append(d.name)  # flat: srh_none/trees/
            elif (d / "gamma_0.5" / "trees").exists():
                conditions.append(d.name)  # nested: nonstationarity/gamma_0.5/trees/

    logger.info(f"Evaluating {len(conditions)} conditions: {conditions}")
    logger.info(f"Calibration: {'OFF' if args.no_calibrate else 'ON (JC ratio)'}")

    results = {}
    for cond in conditions:
        # Resolve actual data dir (flat or nested with gamma_0.5)
        cond_dir = srh_dir / cond
        if not (cond_dir / "trees").exists() and (cond_dir / "gamma_0.5" / "trees").exists():
            cond_dir = cond_dir / "gamma_0.5"
        logger.info(f"=== Evaluating: {cond} (dir: {cond_dir}) ===")

        max_seq_length = cfg.get("max_seq_length", 512)
        result = evaluate_condition(
            model=model,
            tokenizer=tokenizer,
            condition_dir=str(cond_dir),
            device=device,
            max_trees=args.max_trees,
            calibrate=not args.no_calibrate,
            max_seq_length=max_seq_length,
        )

        results[cond] = result
        if "error" not in result:
            logger.info(
                f"  r={result['pearson_r']:.4f}, MSE={result['mse']:.6f}, "
                f"MRE={result['mre']:.4f}, scale={result['scale']:.3f}, "
                f"nRF={result.get('mean_nrf', 'N/A')}, "
                f"pairs={result['n_pairs']}, trees={result['n_trees']}"
            )
        else:
            logger.warning(f"  {result['error']}")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved to {output_path}")

    # Print summary table
    logger.info("\n=== SUMMARY TABLE ===")
    logger.info(f"{'Condition':<20} {'r':>8} {'MSE':>10} {'MRE':>8} {'Scale':>8} {'nRF':>8}")
    logger.info("-" * 70)
    for cond, res in results.items():
        if "error" in res:
            logger.info(f"{cond:<20} {'ERROR':>8}")
        else:
            nrf_str = f"{res.get('mean_nrf', 'N/A'):>8.4f}" if 'mean_nrf' in res else f"{'N/A':>8}"
            logger.info(
                f"{cond:<20} {res['pearson_r']:>8.4f} {res['mse']:>10.6f} "
                f"{res['mre']:>8.4f} {res['scale']:>8.3f} {nrf_str}"
            )


if __name__ == "__main__":
    main()
