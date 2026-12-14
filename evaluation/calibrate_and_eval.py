#!/usr/bin/env python3
"""Post-hoc calibration of neural distance estimates.

Strategy: For each MSA, compute a per-MSA scale factor using JC distances
(available without IQ-TREE) and rescale neural predictions. This preserves
rank ordering (multiplicative rescaling) while fixing absolute scale.

Three calibration methods:
  1. jc_ratio: calibrated = neural * (median_jc / median_neural)
  2. regression: calibrated = a * neural + b, fitted on JC pairs per MSA
  3. global: calibrated = neural * global_scale (one scale for all MSAs)

Usage:
    python evaluation/calibrate_and_eval.py \
        --checkpoint <path/to/best_model.pt> \
        --config <path/to/config.yaml> \
        --iqtree iqtree2 --gpu 0 \
        --output-dir outputs/real_data_validation/calibrated
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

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
from scripts.validate_real_data import (
    _parse_fasta_file,
    _compute_msa_features,
    download_orthomam,
    load_custom_fastas,
    neural_pairwise_distances,
    run_iqtree_on_msa,
)

logger = logging.getLogger(__name__)


def compute_jc_distances(seqs: dict[str, str]) -> dict[tuple[str, str], float]:
    """Compute Jukes-Cantor corrected pairwise distances from aligned sequences."""
    nuc_set = set("ACGT")
    names = sorted(seqs.keys())
    distances = {}

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1, s2 = seqs[names[i]], seqs[names[j]]
            n_valid = 0
            n_diff = 0
            for c1, c2 in zip(s1, s2):
                if c1 in nuc_set and c2 in nuc_set:
                    n_valid += 1
                    if c1 != c2:
                        n_diff += 1
            if n_valid == 0:
                continue
            p = n_diff / n_valid
            if p < 0.7499:
                jc = -0.75 * np.log(1 - 4 * p / 3)
            else:
                jc = 5.0  # saturated
            key = tuple(sorted([names[i], names[j]]))
            distances[key] = jc

    return distances


def calibrate_jc_ratio(
    neural_dists: dict[tuple[str, str], float],
    jc_dists: dict[tuple[str, str], float],
) -> dict[tuple[str, str], float]:
    """Calibrate via per-MSA JC ratio: calibrated = neural * (median_jc / median_neural)."""
    common = set(neural_dists.keys()) & set(jc_dists.keys())
    if len(common) < 2:
        return neural_dists  # Can't calibrate

    neural_vals = np.array([neural_dists[k] for k in common])
    jc_vals = np.array([jc_dists[k] for k in common])

    # Use median to be robust to outliers (saturated JC pairs)
    med_neural = np.median(neural_vals)
    med_jc = np.median(jc_vals)

    if med_neural < 1e-8:
        return neural_dists  # Neural predicting near-zero, can't calibrate

    scale = med_jc / med_neural
    return {k: v * scale for k, v in neural_dists.items()}


def calibrate_regression(
    neural_dists: dict[tuple[str, str], float],
    jc_dists: dict[tuple[str, str], float],
) -> dict[tuple[str, str], float]:
    """Calibrate via per-MSA linear regression: calibrated = a * neural + b."""
    common = set(neural_dists.keys()) & set(jc_dists.keys())
    if len(common) < 3:
        return neural_dists

    neural_vals = np.array([neural_dists[k] for k in common])
    jc_vals = np.array([jc_dists[k] for k in common])

    # Fit: jc = a * neural + b
    A = np.vstack([neural_vals, np.ones(len(neural_vals))]).T
    result = np.linalg.lstsq(A, jc_vals, rcond=None)
    a, b = result[0]

    # Ensure non-negative predictions
    return {k: max(0, a * v + b) for k, v in neural_dists.items()}


def evaluate_calibrated(
    fasta_paths: list[Path],
    model: torch.nn.Module,
    tokenizer: CharacterTokenizer,
    device: torch.device,
    iqtree_bin: str,
    max_seq_length: int = 512,
    calibration: str = "jc_ratio",
    source_name: str = "unknown",
) -> dict:
    """Evaluate with post-hoc calibration."""

    results = {
        "source": source_name,
        "calibration": calibration,
        "n_input": len(fasta_paths),
        "per_msa": [],
    }

    # Collect metrics for raw and calibrated
    all_raw_neural = []
    all_calibrated = []
    all_iqtree = []
    all_jc = []

    raw_nrf_list = []
    cal_nrf_list = []
    iqnj_nrf_list = []

    raw_corr_list = []
    cal_corr_list = []

    n_success = 0

    for idx, fpath in enumerate(fasta_paths):
        if (idx + 1) % 20 == 0:
            logger.info(f"  [{source_name}] {idx + 1}/{len(fasta_paths)}...")

        seqs = _parse_fasta_file(fpath)
        if len(seqs) < 4:
            continue

        # Neural distances
        neural_dists = neural_pairwise_distances(
            fpath, model, tokenizer, device, max_seq_length
        )
        if neural_dists is None or len(neural_dists) == 0:
            continue

        # JC distances (no IQ-TREE needed)
        jc_dists = compute_jc_distances(seqs)

        # Calibrate
        if calibration == "jc_ratio":
            cal_dists = calibrate_jc_ratio(neural_dists, jc_dists)
        elif calibration == "regression":
            cal_dists = calibrate_regression(neural_dists, jc_dists)
        else:
            cal_dists = neural_dists  # no calibration

        # IQ-TREE distances + tree (for comparison)
        with tempfile.TemporaryDirectory() as tmpdir:
            iq_dists = run_iqtree_on_msa(fpath, iqtree_bin, tmpdir)
            iq_treefile = Path(tmpdir) / "iq.treefile"
            iq_tree_newick = None
            if iq_treefile.exists():
                iq_tree_newick = iq_treefile.read_text().strip()

        if iq_dists is None or len(iq_dists) == 0:
            continue

        # Match pairs
        common = set(neural_dists.keys()) & set(iq_dists.keys()) & set(jc_dists.keys())
        if len(common) < 3:
            continue

        raw_vals = np.array([neural_dists[k] for k in common])
        cal_vals = np.array([cal_dists[k] for k in common])
        iq_vals = np.array([iq_dists[k] for k in common])
        jc_vals = np.array([jc_dists[k] for k in common])

        all_raw_neural.extend(raw_vals)
        all_calibrated.extend(cal_vals)
        all_iqtree.extend(iq_vals)
        all_jc.extend(jc_vals)

        # Per-MSA correlations
        raw_r = float(np.corrcoef(raw_vals, iq_vals)[0, 1]) if len(raw_vals) > 2 else 0
        cal_r = float(np.corrcoef(cal_vals, iq_vals)[0, 1]) if len(cal_vals) > 2 else 0
        raw_corr_list.append(raw_r)
        cal_corr_list.append(cal_r)

        # Scale metrics
        raw_scale = float(np.mean(raw_vals) / np.mean(iq_vals)) if np.mean(iq_vals) > 0 else 0
        cal_scale = float(np.mean(cal_vals) / np.mean(iq_vals)) if np.mean(iq_vals) > 0 else 0

        # NJ tree reconstruction
        leaf_names = sorted(set(n for pair in common for n in pair))
        n_leaves = len(leaf_names)

        raw_nrf = cal_nrf = iq_nj_nrf = None
        if n_leaves >= 4 and iq_tree_newick:
            # Build distance matrices
            raw_dm = np.zeros((n_leaves, n_leaves))
            cal_dm = np.zeros((n_leaves, n_leaves))
            iq_dm = np.zeros((n_leaves, n_leaves))
            for i in range(n_leaves):
                for j in range(i + 1, n_leaves):
                    key = tuple(sorted([leaf_names[i], leaf_names[j]]))
                    if key in neural_dists:
                        raw_dm[i, j] = raw_dm[j, i] = max(0, neural_dists[key])
                    if key in cal_dists:
                        cal_dm[i, j] = cal_dm[j, i] = max(0, cal_dists[key])
                    if key in iq_dists:
                        iq_dm[i, j] = iq_dm[j, i] = max(0, iq_dists[key])

            try:
                raw_nj = neighbor_joining(leaf_names, raw_dm)
                cal_nj = neighbor_joining(leaf_names, cal_dm)
                iq_nj = neighbor_joining(leaf_names, iq_dm)

                raw_rf = robinson_foulds(raw_nj, iq_tree_newick)
                cal_rf = robinson_foulds(cal_nj, iq_tree_newick)
                iq_rf = robinson_foulds(iq_nj, iq_tree_newick)

                raw_nrf = raw_rf["normalized_rf"]
                cal_nrf = cal_rf["normalized_rf"]
                iq_nj_nrf = iq_rf["normalized_rf"]

                raw_nrf_list.append(raw_nrf)
                cal_nrf_list.append(cal_nrf)
                iqnj_nrf_list.append(iq_nj_nrf)
            except Exception as e:
                logger.debug(f"NJ/RF failed for {fpath.name}: {e}")

        results["per_msa"].append({
            "file": fpath.name,
            "n_leaves": n_leaves,
            "n_pairs": len(common),
            "raw_corr": raw_r,
            "cal_corr": cal_r,
            "raw_scale": raw_scale,
            "cal_scale": cal_scale,
            "raw_nrf": raw_nrf,
            "cal_nrf": cal_nrf,
            "iqnj_nrf": iq_nj_nrf,
        })
        n_success += 1

    # Aggregate results
    results["n_success"] = n_success

    if all_raw_neural:
        y_raw = np.array(all_raw_neural)
        y_cal = np.array(all_calibrated)
        y_iq = np.array(all_iqtree)
        y_jc = np.array(all_jc)

        results["distance_comparison"] = {
            "n_pairs": len(y_raw),
            "raw_neural": {
                "mean": float(y_raw.mean()),
                "mse_vs_iqtree": float(np.mean((y_raw - y_iq) ** 2)),
                "correlation": float(np.corrcoef(y_raw, y_iq)[0, 1]),
                "scale": float(y_raw.mean() / y_iq.mean()),
            },
            "calibrated": {
                "mean": float(y_cal.mean()),
                "mse_vs_iqtree": float(np.mean((y_cal - y_iq) ** 2)),
                "correlation": float(np.corrcoef(y_cal, y_iq)[0, 1]),
                "scale": float(y_cal.mean() / y_iq.mean()),
            },
            "jc": {
                "mean": float(y_jc.mean()),
                "mse_vs_iqtree": float(np.mean((y_jc - y_iq) ** 2)),
                "correlation": float(np.corrcoef(y_jc, y_iq)[0, 1]),
                "scale": float(y_jc.mean() / y_iq.mean()),
            },
            "iqtree": {
                "mean": float(y_iq.mean()),
            },
        }

    if raw_nrf_list:
        results["tree_comparison"] = {
            "n_trees": len(raw_nrf_list),
            "raw_neural_nj": {
                "mean_nrf": float(np.mean(raw_nrf_list)),
                "median_nrf": float(np.median(raw_nrf_list)),
            },
            "calibrated_nj": {
                "mean_nrf": float(np.mean(cal_nrf_list)),
                "median_nrf": float(np.median(cal_nrf_list)),
            },
            "iqtree_nj": {
                "mean_nrf": float(np.mean(iqnj_nrf_list)),
                "median_nrf": float(np.median(iqnj_nrf_list)),
            },
            "head_to_head_cal_vs_iq": {
                "cal_wins": sum(1 for c, i in zip(cal_nrf_list, iqnj_nrf_list) if c < i),
                "ties": sum(1 for c, i in zip(cal_nrf_list, iqnj_nrf_list) if c == i),
                "iq_wins": sum(1 for c, i in zip(cal_nrf_list, iqnj_nrf_list) if c > i),
            },
        }

    if raw_corr_list:
        results["per_msa_correlation"] = {
            "raw_median_r": float(np.median(raw_corr_list)),
            "cal_median_r": float(np.median(cal_corr_list)),
            "raw_mean_r": float(np.mean(raw_corr_list)),
            "cal_mean_r": float(np.mean(cal_corr_list)),
        }

    return results


def print_calibration_results(results: dict) -> None:
    """Pretty-print calibration comparison."""
    print("\n" + "=" * 80)
    print(f"CALIBRATION RESULTS: {results['source']} (method={results['calibration']})")
    print(f"  MSAs: {results['n_success']}/{results['n_input']}")
    print("=" * 80)

    dc = results.get("distance_comparison")
    if dc:
        print(f"\n  DISTANCE COMPARISON ({dc['n_pairs']} pairs)")
        print(f"  {'Method':<20s} {'Mean':>8s} {'Scale':>8s} {'MSE':>10s} {'Corr':>8s}")
        print(f"  {'-' * 54}")
        for label, key in [("Raw Neural", "raw_neural"), ("Calibrated", "calibrated"),
                           ("JC Distance", "jc")]:
            d = dc[key]
            print(f"  {label:<20s} {d['mean']:>8.4f} {d['scale']:>8.2f}x "
                  f"{d['mse_vs_iqtree']:>10.4f} {d['correlation']:>8.4f}")
        print(f"  {'IQ-TREE (ref)':<20s} {dc['iqtree']['mean']:>8.4f} {'1.00':>8s}")

    tc = results.get("tree_comparison")
    if tc:
        print(f"\n  TREE RECONSTRUCTION ({tc['n_trees']} trees)")
        print(f"  {'Method':<25s} {'Mean nRF':>10s} {'Median nRF':>12s}")
        print(f"  {'-' * 47}")
        for label, key in [("NJ(raw neural)", "raw_neural_nj"),
                           ("NJ(calibrated)", "calibrated_nj"),
                           ("NJ(IQ-TREE dists)", "iqtree_nj")]:
            d = tc[key]
            print(f"  {label:<25s} {d['mean_nrf']:>10.4f} {d['median_nrf']:>12.4f}")
        hh = tc.get("head_to_head_cal_vs_iq", {})
        if hh:
            print(f"\n  Calibrated vs IQ-TREE NJ: wins={hh['cal_wins']}, "
                  f"ties={hh['ties']}, losses={hh['iq_wins']}")

    pc = results.get("per_msa_correlation")
    if pc:
        print(f"\n  PER-MSA RANK CORRELATION")
        print(f"    Raw neural:  median r = {pc['raw_median_r']:.4f}")
        print(f"    Calibrated:  median r = {pc['cal_median_r']:.4f}")
        print(f"    (Calibration should NOT change rank correlation)")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Post-hoc calibration of neural distances")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--iqtree", type=str, default="iqtree2")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-msas", type=int, default=200)
    parser.add_argument("--fasta-dir", type=str, default=None)
    parser.add_argument("--calibration", type=str, default="jc_ratio",
                        choices=["jc_ratio", "regression", "none"])
    parser.add_argument("--output-dir", type=str,
                        default="outputs/real_data_validation/calibrated")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    cfg = load_exp1_config(args.config)
    tokenizer = CharacterTokenizer()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    model = build_exp1_model(cfg, vocab_size=tokenizer.vocab_size)
    model.to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info(f"Loaded model from {args.checkpoint}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.fasta_dir:
        fasta_paths = load_custom_fastas(Path(args.fasta_dir), args.max_msas)
        source_name = f"custom ({Path(args.fasta_dir).name})"
    else:
        fasta_paths = download_orthomam(output_dir, max_files=args.max_msas)
        source_name = "OrthoMaM v12"

    if not fasta_paths:
        logger.error("No FASTA files found. Exiting.")
        sys.exit(1)

    logger.info(f"Evaluating on {len(fasta_paths)} MSAs, calibration={args.calibration}")

    results = evaluate_calibrated(
        fasta_paths, model, tokenizer, device,
        iqtree_bin=args.iqtree,
        max_seq_length=cfg.get("max_seq_length", 512),
        calibration=args.calibration,
        source_name=source_name,
    )

    print_calibration_results(results)

    out_path = output_dir / "calibration_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
