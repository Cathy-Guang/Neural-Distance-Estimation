#!/usr/bin/env python3
# ruff: noqa: UP007
"""Evaluate a trained Exp1 pair-encoder (or Siamese) model on the test
split AND/OR the srh_hard conditions.

Produces a JSON with the same schema as
``outputs/realistic_baselines_test_v2.json``, so the neural
results drop straight into the existing comparison tables.

Output schema (per data root):
    {
        "neural": {mean_per_tree_r, std_per_tree_r, mean_mse, std_mse,
                   mean_nrf, std_nrf, n_trees, n_trees_with_nrf,
                   per_bin_mse: {label: {mse, rmse, bias, count}}},
        "metadata": {...},
        "per_tree": {"neural": [...]}
    }

Usage
-----
    # shared test split
    python evaluation/eval_exp1.py \
        --checkpoint checkpoints/wt_avg_v3/best_model.pt \
        --config     training/configs/wt_avg_v3.yaml \
        --data-dir   data/simulation_data \
        --cache-dir  data/cache_filtered_2.0 \
        --splits     data/cache_filtered_2.0/splits.json \
        --split      test \
        --output     outputs/exp1_test_neural.json

    # srh_hard test split (same layout as simulated, but per-condition)
    python evaluation/eval_exp1.py \
        --checkpoint ... \
        --config     ... \
        --srh-hard-root outputs/data/srh_hard \
        --output     outputs/exp1_on_srh_hard.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import stats

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "src"))
# Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
import os as _os, sys as _sys
_bundle = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
    _bundle = _os.path.dirname(_bundle)
for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

# Reuse the existing realistic-baseline helpers (entry discovery, FASTA
# parser that tolerates empty headers, true-tree pruning, NRF).
from realistic_baseline_eval import (  # noqa: E402
    DISTANCE_BINS,
    discover_entries,
    parse_fasta,
    load_pruned_newick,
)
from comprehensive_baseline_eval import compute_nrf_for_tree, jc_distance  # noqa: E402

from nde.tokenization.character import CharacterTokenizer  # noqa: E402
from training.train import build_exp1_model  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_from_checkpoint(
    checkpoint_path: Path, config_path: Path, device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    tokenizer = CharacterTokenizer()
    model = build_exp1_model(cfg, vocab_size=tokenizer.vocab_size)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    target = model.module if hasattr(model, "module") else model
    missing, unexpected = target.load_state_dict(state, strict=False)
    if missing:
        logger.info(f"  missing keys: {len(missing)} (first 3: {missing[:3]})")
    if unexpected:
        logger.info(f"  unexpected keys: {len(unexpected)} (first 3: {unexpected[:3]})")
    model.eval().to(device)
    return model, cfg


# ---------------------------------------------------------------------------
# Per-group neural inference
# ---------------------------------------------------------------------------

def predict_group_distances(
    model: torch.nn.Module,
    tokenizer: CharacterTokenizer,
    seqs: dict[str, str],
    leaves: list[str],
    max_seq_length: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Return an ``n × n`` predicted distance matrix for ``leaves``."""
    n = len(leaves)
    dm = np.zeros((n, n), dtype=np.float64)

    # Pre-tokenize each leaf once (truncate to max_seq_length).
    tok: dict[str, np.ndarray] = {}
    for name in leaves:
        t = tokenizer.encode(seqs[name])
        if max_seq_length is not None:
            t = t[:max_seq_length]
        tok[name] = np.asarray(t, dtype=np.int64)

    # Build all upper-triangle pair indices.
    idx_i, idx_j = np.triu_indices(n, k=1)
    n_pairs = len(idx_i)
    if n_pairs == 0:
        return dm

    with torch.inference_mode():
        for start in range(0, n_pairs, batch_size):
            stop = min(start + batch_size, n_pairs)
            batch_i = idx_i[start:stop]
            batch_j = idx_j[start:stop]
            seqs_a = [tok[leaves[int(i)]] for i in batch_i]
            seqs_b = [tok[leaves[int(j)]] for j in batch_j]
            # Pad to max length in batch.
            max_la = max(len(s) for s in seqs_a)
            max_lb = max(len(s) for s in seqs_b)
            # For aligned pair encoders we expect len_a == len_b (same MSA);
            # use the true max so pad-tokens don't trip the model.
            L = max(max_la, max_lb)
            tensor_a = torch.zeros((len(seqs_a), L), dtype=torch.long)
            tensor_b = torch.zeros((len(seqs_b), L), dtype=torch.long)
            lens_a = torch.zeros(len(seqs_a), dtype=torch.long)
            lens_b = torch.zeros(len(seqs_b), dtype=torch.long)
            for k, (sa, sb) in enumerate(zip(seqs_a, seqs_b)):
                tensor_a[k, : len(sa)] = torch.from_numpy(sa)
                tensor_b[k, : len(sb)] = torch.from_numpy(sb)
                lens_a[k] = len(sa)
                lens_b[k] = len(sb)

            tensor_a = tensor_a.to(device)
            tensor_b = tensor_b.to(device)
            lens_a = lens_a.to(device)
            lens_b = lens_b.to(device)

            preds = model(tensor_a, tensor_b, lens_a, lens_b)
            if isinstance(preds, dict):
                preds = preds.get("distance", next(iter(preds.values())))
            preds_np = preds.detach().cpu().numpy().reshape(-1)

            for k, (i, j) in enumerate(zip(batch_i, batch_j)):
                dm[int(i), int(j)] = preds_np[k]
                dm[int(j), int(i)] = preds_np[k]
    return dm


# ---------------------------------------------------------------------------
# Per-tree / per-bin aggregation (same semantics as realistic_baseline_eval)
# ---------------------------------------------------------------------------

def _per_tree_metrics(pairs, nrfs):
    if len(pairs) < 6:
        return None
    preds = np.asarray([p[0] for p in pairs], dtype=np.float64)
    trues = np.asarray([p[1] for p in pairs], dtype=np.float64)
    r, _ = stats.pearsonr(preds, trues)
    mse = float(np.mean((preds - trues) ** 2))
    bin_mse: dict[str, dict] = {}
    for lo, hi, label in DISTANCE_BINS:
        mask = (trues >= lo) & (trues < hi)
        if mask.sum() == 0:
            continue
        bin_mse[label] = {
            "mse": float(np.mean((preds[mask] - trues[mask]) ** 2)),
            "count": int(mask.sum()),
            "mean_true": float(np.mean(trues[mask])),
            "mean_pred": float(np.mean(preds[mask])),
            "bias": float(np.mean(preds[mask] - trues[mask])),
        }
    return {
        "r": float(r),
        "mse": mse,
        "nrf": float(np.mean(nrfs)) if nrfs else None,
        "bin_mse": bin_mse,
        "n_pairs": len(pairs),
        "n_nrf": len(nrfs),
    }


def _aggregate(per_tree_list):
    if not per_tree_list:
        return {}
    rs = [t["r"] for t in per_tree_list]
    mses = [t["mse"] for t in per_tree_list]
    nrfs = [t["nrf"] for t in per_tree_list if t["nrf"] is not None]
    agg_bins: dict[str, dict] = {}
    for _, _, label in DISTANCE_BINS:
        bucket = [t["bin_mse"][label] for t in per_tree_list if label in t["bin_mse"]]
        if not bucket:
            continue
        tot = sum(b["count"] for b in bucket)
        wmse = sum(b["mse"] * b["count"] for b in bucket) / tot
        wbias = sum(b["bias"] * b["count"] for b in bucket) / tot
        agg_bins[label] = {
            "mse": wmse,
            "rmse": math.sqrt(wmse),
            "bias": wbias,
            "count": tot,
        }
    return {
        "mean_per_tree_r": float(np.mean(rs)),
        "std_per_tree_r": float(np.std(rs)),
        "mean_mse": float(np.mean(mses)),
        "std_mse": float(np.std(mses)),
        "mean_nrf": float(np.mean(nrfs)) if nrfs else None,
        "std_nrf": float(np.std(nrfs)) if nrfs else None,
        "n_trees": len(per_tree_list),
        "n_trees_with_nrf": len(nrfs),
        "per_bin_mse": agg_bins,
    }


# ---------------------------------------------------------------------------
# Main eval over a (data_dir, cache_dir, tree_ids) triple
# ---------------------------------------------------------------------------

def eval_like(
    data_dir: Path,
    cache_dir: Path,
    tree_ids: list[str],
    model: torch.nn.Module,
    tokenizer: CharacterTokenizer,
    max_seq_length: int,
    device: torch.device,
    batch_size: int,
    inference_batch_size: int,
    max_taxa: int | None = None,
    subsample: bool = False,
) -> dict:
    """Run neural eval on a base-style (simulation_data + cache) layout.

    ``inference_batch_size`` is the GPU pair batch size (distinct from
    training batch size). Typically 512–2048 on a big GPU.
    """
    entries = discover_entries(cache_dir, tree_ids)
    logger.info(f"discovered {len(entries)} entries over {len(tree_ids)} trees")

    pairs_by_tree: dict[str, list] = defaultdict(list)
    nrfs_by_tree: dict[str, list] = defaultdict(list)

    # Cache FASTAs per (tree_id, source_msa_id) so we don't reparse.
    fasta_cache: dict[tuple[str, int], dict[str, str]] = {}

    for ent_idx, ent in enumerate(entries):
        tid = ent["tree_id"]
        sid = ent["source_msa_id"]
        key = (tid, sid)
        if key not in fasta_cache:
            fpath = data_dir / tid / f"msa_{sid}" / "msa.fasta"
            fasta_cache[key] = parse_fasta(fpath)
        seqs = fasta_cache[key]

        d = np.load(ent["npz"], allow_pickle=True)
        npz_leaves = [str(x) for x in d["leaf_names"]]
        true_dm_full = d["distances"]

        if max_taxa is not None and len(npz_leaves) > max_taxa:
            if subsample:
                rng = np.random.default_rng(42 + ent_idx)
                chosen = sorted(rng.choice(npz_leaves, size=max_taxa, replace=False).tolist())
                sub_idx = [npz_leaves.index(nm) for nm in chosen]
                true_dm_full = true_dm_full[np.ix_(sub_idx, sub_idx)]
                npz_leaves = chosen
            else:
                continue

        name_to_idx_full = {n: i for i, n in enumerate(npz_leaves)}

        common = sorted(set(npz_leaves) & set(seqs.keys()))
        if len(common) < 2:
            continue
        n = len(common)
        true_dm = np.zeros((n, n), dtype=np.float64)
        for i, na in enumerate(common):
            ia = name_to_idx_full[na]
            for j in range(i + 1, n):
                nb = common[j]
                ib = name_to_idx_full[nb]
                true_dm[i, j] = true_dm[j, i] = float(true_dm_full[ia, ib])

        pred_dm = predict_group_distances(
            model, tokenizer, seqs, common, max_seq_length,
            device, inference_batch_size,
        )

        # Drop pairs where JC saturates/fails — same mask as JC baseline for fair comparison
        iu_rows, iu_cols = np.triu_indices(n, k=1)
        jc_valid = np.array([
            not math.isnan(jc_distance(seqs[common[i]], seqs[common[j]]))
            for i, j in zip(iu_rows, iu_cols)
        ], dtype=bool)
        iu = (iu_rows, iu_cols)
        pair_list = [
            (float(pred_dm[i, j]), float(true_dm[i, j]))
            for k, (i, j) in enumerate(zip(*iu)) if jc_valid[k]
        ]
        pairs_by_tree[tid].extend(pair_list)

        # NRF: prune the true tree to the group's leaves, then NJ the pred_dm
        if n >= 4:
            treefile = data_dir / tid / f"msa_{sid}" / "msa.full.treefile"
            if treefile.exists():
                true_newick = load_pruned_newick(treefile, common)
                if true_newick is not None:
                    try:
                        pred_safe = pred_dm.copy()
                        # NJ hates exactly-zero off-diagonal entries.
                        off = ~np.eye(n, dtype=bool)
                        pred_safe[off] = np.maximum(pred_safe[off], 1e-9)
                        nrf = compute_nrf_for_tree(true_newick, common, pred_safe)
                        if nrf is not None:
                            nrfs_by_tree[tid].append(nrf)
                    except Exception as e:
                        logger.debug(f"nrf failed on {tid}/msa_{sid}: {e}")

        if (ent_idx + 1) % 25 == 0:
            logger.info(f"  processed {ent_idx + 1}/{len(entries)} entries")

    per_tree: list[dict] = []
    for tid in sorted(pairs_by_tree.keys()):
        m = _per_tree_metrics(pairs_by_tree[tid], nrfs_by_tree.get(tid, []))
        if m is not None:
            m["tree_id"] = tid
            per_tree.append(m)

    return {
        "neural": _aggregate(per_tree),
        "per_tree": {"neural": per_tree},
        "metadata": {
            "n_trees_in_split": len(tree_ids),
            "n_entries": len(entries),
            "n_trees_with_predictions": len(per_tree),
        },
    }


_SRH_FILE_PATTERN = re.compile(r"^tree_(\d+)_msa_(\d+)\.(?:npz|fasta)$")


def eval_srh_hard_condition(
    data_dir: Path,
    test_tree_ids: set[int] | None,
    model: torch.nn.Module,
    tokenizer: CharacterTokenizer,
    max_seq_length: int,
    device: torch.device,
    inference_batch_size: int,
) -> dict:
    """Evaluate a neural model on one srh_hard condition (flat layout).

    ``data_dir`` should be the parent of ``sequences/`` and ``distances/``.
    """
    dist_dir = data_dir / "distances"
    seq_dir = data_dir / "sequences"
    if not dist_dir.exists() or not seq_dir.exists():
        return {"error": f"missing distances/ or sequences/ under {data_dir}"}

    # Discover (tree_id, msa_id) entries from distance files
    entries: list[tuple[int, int, Path]] = []
    for npz_path in sorted(dist_dir.iterdir()):
        m = _SRH_FILE_PATTERN.match(npz_path.name)
        if m is None:
            continue
        tree_id, msa_id = int(m.group(1)), int(m.group(2))
        if test_tree_ids is not None and tree_id not in test_tree_ids:
            continue
        entries.append((tree_id, msa_id, npz_path))

    logger.info(f"  {len(entries)} entries in {data_dir.name}")
    if not entries:
        return {"error": "no matching entries"}

    pairs_by_tree: dict[str, list] = defaultdict(list)
    nrfs_by_tree: dict[str, list] = defaultdict(list)

    for ent_idx, (tree_id, msa_id, npz_path) in enumerate(entries):
        tid = f"tree_{tree_id}"

        # Load distances
        data = np.load(npz_path, allow_pickle=True)
        leaf_names = [str(x) for x in data["leaf_names"]]
        dist_matrix = data["distances"]

        # Load FASTA
        fasta_path = seq_dir / f"tree_{tree_id}_msa_{msa_id}.fasta"
        if not fasta_path.exists():
            logger.warning(f"  missing FASTA: {fasta_path.name}")
            continue
        seqs = parse_fasta(fasta_path)

        common = sorted(set(leaf_names) & set(seqs.keys()))
        if len(common) < 2:
            continue
        n = len(common)
        name_to_idx = {name: i for i, name in enumerate(leaf_names)}

        # Build true distance matrix for common leaves
        true_dm = np.zeros((n, n), dtype=np.float64)
        for i, na in enumerate(common):
            ia = name_to_idx[na]
            for j in range(i + 1, n):
                nb = common[j]
                ib = name_to_idx[nb]
                true_dm[i, j] = true_dm[j, i] = float(dist_matrix[ia, ib])

        # Neural inference
        pred_dm = predict_group_distances(
            model, tokenizer, seqs, common, max_seq_length,
            device, inference_batch_size,
        )

        iu = np.triu_indices(n, k=1)
        pair_list = list(zip(pred_dm[iu].tolist(), true_dm[iu].tolist()))
        pairs_by_tree[tid].extend(pair_list)

        # NRF: SRH data doesn't have .treefile, but we can still try NJ
        # on the true distances for topology comparison
        if n >= 4:
            try:
                pred_safe = pred_dm.copy()
                off = ~np.eye(n, dtype=bool)
                pred_safe[off] = np.maximum(pred_safe[off], 1e-9)
                # Build true tree from true distances via NJ, compare topologies
                true_safe = true_dm.copy()
                true_safe[off] = np.maximum(true_safe[off], 1e-9)
                nrf = _compute_nrf_from_matrices(common, true_safe, pred_safe)
                if nrf is not None:
                    nrfs_by_tree[tid].append(nrf)
            except Exception as e:
                logger.debug(f"nrf failed on {tid}/msa_{msa_id}: {e}")

        if (ent_idx + 1) % 25 == 0:
            logger.info(f"  processed {ent_idx + 1}/{len(entries)} entries")

    per_tree: list[dict] = []
    for tid in sorted(pairs_by_tree.keys()):
        m = _per_tree_metrics(pairs_by_tree[tid], nrfs_by_tree.get(tid, []))
        if m is not None:
            m["tree_id"] = tid
            per_tree.append(m)

    return {
        "neural": _aggregate(per_tree),
        "per_tree": {"neural": per_tree},
        "metadata": {
            "data_dir": str(data_dir),
            "n_entries": len(entries),
            "n_trees_with_predictions": len(per_tree),
        },
    }


def _compute_nrf_from_matrices(
    leaves: list[str],
    true_dm: np.ndarray,
    pred_dm: np.ndarray,
) -> float | None:
    """Compute NRF by building NJ trees from both matrices and comparing."""
    try:
        from Bio.Phylo.TreeConstruction import DistanceTreeConstructor, DistanceMatrix
        import io
        from Bio import Phylo

        n = len(leaves)
        # Build lower-triangle matrices for Biopython
        true_lower = [[true_dm[i, j] for j in range(i + 1)] for i in range(n)]
        pred_lower = [[pred_dm[i, j] for j in range(i + 1)] for i in range(n)]
        true_bm = DistanceMatrix(leaves, true_lower)
        pred_bm = DistanceMatrix(leaves, pred_lower)

        constructor = DistanceTreeConstructor()
        true_tree = constructor.nj(true_bm)
        pred_tree = constructor.nj(pred_bm)

        # Convert to Newick strings, then use ete3 for RF
        buf_t = io.StringIO()
        buf_p = io.StringIO()
        Phylo.write(true_tree, buf_t, "newick")
        Phylo.write(pred_tree, buf_p, "newick")

        from ete3 import Tree as EteTree
        t1 = EteTree(buf_t.getvalue())
        t2 = EteTree(buf_p.getvalue())
        rf_result = t1.robinson_foulds(t2, unrooted_trees=True)
        rf_dist = rf_result[0]
        max_rf = rf_result[1]
        if max_rf == 0:
            return 0.0
        return float(rf_dist / max_rf)
    except Exception:
        return None


def find_srh_hard_data_dir(label_dir: Path) -> Path | None:
    """Locate the actual data dir (parent of sequences/) under a condition."""
    matches = list(label_dir.rglob("sequences"))
    if not matches:
        return None
    matches.sort(key=lambda p: len(p.parts))
    return matches[0].parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Neural eval for Exp1 pair-encoder on shared / srh_hard layouts.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True,
                        help="YAML config used to build the model architecture.")

    # shared mode
    parser.add_argument("--data-dir", type=str, default=None,
                        help="simulation_data/ (shared layout).")
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="cache_filtered_2.0/ (shared layout).")
    parser.add_argument("--splits", type=str, default=None,
                        help="splits.json (shared layout).")
    parser.add_argument("--split", type=str, default="test",
                        choices=("train", "val", "test"))

    # srh_hard mode
    parser.add_argument("--srh-hard-root", type=str, default=None,
                        help="Root directory produced by generate_srh_hard.py.")
    parser.add_argument("--srh-hard-splits", type=str, default=None,
                        help="splits JSON for srh_hard (e.g. splits_subsample20.json). "
                             "Uses the 'test' key to select tree IDs.")
    parser.add_argument("--srh-hard-conditions", type=str, nargs="*", default=None)

    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--inference-batch-size", type=int, default=1024)
    parser.add_argument("--max-taxa", type=int, default=None,
                        help="Cap taxa per MSA; skip if exceeded (or subsample with --subsample)")
    parser.add_argument("--subsample", action="store_true",
                        help="Subsample to --max-taxa leaves instead of skipping")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    device = torch.device(args.device if torch.cuda.is_available()
                          else "cpu")
    model, cfg = load_model_from_checkpoint(
        Path(args.checkpoint), Path(args.config), device,
    )
    max_sl = cfg.get("max_seq_length", 2000)
    tokenizer = CharacterTokenizer()
    logger.info(f"model loaded on {device}, max_seq_length={max_sl}")

    all_results: dict = {}

    if args.data_dir is not None:
        if args.cache_dir is None or args.splits is None:
            raise SystemExit("--data-dir requires --cache-dir and --splits")
        with open(args.splits) as f:
            splits = json.load(f)
        tree_ids = splits[args.split]
        logger.info(f"shared {args.split} split: {len(tree_ids)} trees")
        res = eval_like(
            Path(args.data_dir), Path(args.cache_dir), tree_ids,
            model, tokenizer, max_sl, device,
            batch_size=0, inference_batch_size=args.inference_batch_size,
            max_taxa=args.max_taxa, subsample=args.subsample,
        )
        all_results[f"{args.split}"] = res

    if args.srh_hard_root is not None:
        root = Path(args.srh_hard_root)

        # Load test tree IDs from splits JSON
        srh_test_ids: set[int] | None = None
        if args.srh_hard_splits:
            with open(args.srh_hard_splits) as f:
                srh_splits = json.load(f)
            srh_test_ids = set(srh_splits.get("test", []))
            logger.info(f"srh_hard splits: {len(srh_test_ids)} test tree IDs")
        else:
            logger.info("No --srh-hard-splits provided; using all available trees")

        labels = sorted([d for d in root.iterdir() if d.is_dir()])
        if args.srh_hard_conditions:
            wanted = set(args.srh_hard_conditions)
            labels = [d for d in labels if d.name in wanted]

        for label_dir in labels:
            data_dir = find_srh_hard_data_dir(label_dir)
            if data_dir is None:
                logger.warning(f"  {label_dir.name}: no sequences/ subdir")
                continue
            logger.info(f"Evaluating condition: {label_dir.name}")
            res = eval_srh_hard_condition(
                data_dir, srh_test_ids,
                model, tokenizer, max_sl, device, args.inference_batch_size,
            )
            all_results[label_dir.name] = res

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"wrote {out}")

    # Compact printout
    for split_label, res in all_results.items():
        if not isinstance(res, dict) or "error" in res:
            continue
        neu = res.get("neural", {})
        if not neu:
            continue
        print(f"\n=== {split_label} ===")
        print(f"  n_trees = {neu.get('n_trees', 0)}")
        print(f"  mean_per_tree_r = {neu.get('mean_per_tree_r', float('nan')):.4f}")
        print(f"  mean_mse       = {neu.get('mean_mse', float('nan')):.4f}")
        if neu.get("mean_nrf") is not None:
            print(f"  mean_nrf       = {neu['mean_nrf']:.4f}")
        print(f"  per_bin_rmse:")
        for _, _, label in DISTANCE_BINS:
            b = neu.get("per_bin_mse", {}).get(label)
            if b is None:
                print(f"    {label:>12}  n/a")
            else:
                print(f"    {label:>12}  rmse={b['rmse']:.4f}  bias={b['bias']:+.4f}  n={b['count']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
