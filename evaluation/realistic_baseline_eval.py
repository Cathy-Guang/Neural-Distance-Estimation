#!/usr/bin/env python3
"""Realistic baseline evaluation on the nested simulation data.

Consumes the structure:
    simulation_data/tree_{ID}/msa_{0..4}/msa.fasta
    simulation_data/tree_{ID}/msa_{0..4}/msa.full.treefile
    cache_filtered_2.0/tree_{ID}/msa_{N}_g{K}.npz   (leaf_names, distances, source_msa_id)
    cache_filtered_2.0/splits.json                  (train/val/test tree_id lists)

Runs JC + IQ-TREE baselines and reports Pearson r, MSE, per-bin MSE,
and normalized Robinson-Foulds (NRF) per group.

Key design decisions
--------------------
1. IQ-TREE is run ONCE per unique (tree_id, source_msa_id) FASTA — groups
   share the same FASTA but cover different leaf subsets.
2. For NRF, we prune the true tree (``msa.full.treefile``) down to the
   leaves of the current group before computing RF against the NJ tree.
3. Distance bins are [0, 0.2), [0.2, 0.5), [0.5, 1.0), [1.0, 2.0).
4. NRF is skipped for groups with fewer than 4 leaves but such groups
   are still included in the pair-level metrics.

Usage
-----
    python evaluation/realistic_baseline_eval.py \
        --sim-dir   data/simulation_data \
        --cache-dir data/cache_filtered_2.0 \
        --splits    data/cache_filtered_2.0/splits.json \
        --split     test \
        --iqtree-bin iqtree2 \
        --output    outputs/realistic_baselines_test.json \
        --n-workers 32 --iqtree-timeout 300
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import stats

# Add project root so we can import comprehensive_baseline_eval helpers.
# The `nde` package lives at <repo>/lib/nde; make both `src/` and the scripts
# dir importable so we can reuse helpers.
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

from comprehensive_baseline_eval import (  # noqa: E402
    jc_distance,
    parse_phylip_dist,
    compute_nrf_for_tree,
)


def parse_fasta(path) -> dict[str, str]:
    """Robust FASTA parser that tolerates empty headers and blank lines.

    Drop-in replacement for ``comprehensive_baseline_eval.parse_fasta`` — that
    version crashes on lines like ``">"`` (empty header). We encountered such
    lines in some simulation_data FASTAs.
    """
    seqs: dict[str, str] = {}
    name: str | None = None
    parts: list[str] = []
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None and not name.lower().startswith(("node", "internal")):
                    seqs[name] = "".join(parts)
                header = line[1:].split()
                name = header[0] if header else None
                parts = []
            else:
                if name is not None:
                    parts.append(line)
    if name is not None and not name.lower().startswith(("node", "internal")):
        seqs[name] = "".join(parts)
    return seqs

logger = logging.getLogger(__name__)

# All distances in the filtered cache are < 2.0, so four bins suffice.
DISTANCE_BINS = [
    (0.0, 0.2, "[0, 0.2)"),
    (0.2, 0.5, "[0.2, 0.5)"),
    (0.5, 1.0, "[0.5, 1.0)"),
    (1.0, 2.0, "[1.0, 2.0)"),
]


# ---------------------------------------------------------------------------
# Entry discovery  (mirrors lib/nde/data/dataset.py:_discover_cache_entries)
# ---------------------------------------------------------------------------

def discover_entries(cache_dir: Path, tree_ids: list[str]) -> list[dict]:
    """Return one dict per NPZ group: tree_id, source_msa_id, group_id, npz_path."""
    entries: list[dict] = []
    for tid in tree_ids:
        td = cache_dir / tid
        if not td.exists():
            continue
        for p in sorted(td.glob("msa_*_g*.npz")):
            stem_parts = p.stem.split("_")
            # msa_{N}_g{K}  -> parts = ["msa", "N", "gK"]
            try:
                source_msa_id = int(stem_parts[1])
                group_id = int(stem_parts[2][1:])
            except (ValueError, IndexError):
                continue
            entries.append({
                "tree_id": tid,
                "source_msa_id": source_msa_id,
                "group_id": group_id,
                "npz": p,
            })
    return entries


# ---------------------------------------------------------------------------
# IQ-TREE worker (parameterised timeout + return key = (tree_id, source_msa_id))
# ---------------------------------------------------------------------------

def run_iqtree(fasta_path: str, iqtree_bin: str, timeout: int) -> dict | None:
    with tempfile.TemporaryDirectory() as tmpdir:
        prefix = os.path.join(tmpdir, "iq")
        cmd = [
            iqtree_bin, "-s", fasta_path, "-m", "GTR+G",
            "--prefix", prefix, "-nt", "1", "--quiet", "-redo",
        ]
        try:
            subprocess.run(cmd, capture_output=True, timeout=timeout, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None
        mldist_path = prefix + ".mldist"
        if not os.path.exists(mldist_path):
            return None
        return parse_phylip_dist(mldist_path)


def _iqtree_worker(args: tuple) -> tuple:
    key, fasta_path, iqtree_bin, timeout = args
    result = run_iqtree(fasta_path, iqtree_bin, timeout)
    return key, result


# ---------------------------------------------------------------------------
# NRF helper — prune the full treefile down to the group's leaves
# ---------------------------------------------------------------------------

def load_pruned_newick(treefile: Path, leaves: list[str]) -> str | None:
    """Return a Newick string representing the true tree pruned to ``leaves``.

    Uses ete3. Returns None on any failure.
    """
    try:
        from ete3 import Tree
        t = Tree(str(treefile))
        tree_leaves = {lf.name for lf in t.get_leaves()}
        keep = [str(l) for l in leaves if str(l) in tree_leaves]
        if len(keep) < 4:
            return None
        t.prune(keep, preserve_branch_length=True)
        return t.write(format=5)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Per-group pair collection
# ---------------------------------------------------------------------------

def build_group_jc_and_iq_matrices(
    entry: dict,
    fasta_seqs: dict[str, str],
    iq_dists: dict[tuple[str, str], float] | None,
    max_taxa: int | None = None,
    subsample: bool = False,
    rng_seed: int = 0,
) -> dict | None:
    """Compute JC/IQ-TREE distances for one NPZ group.

    Returns a dict with
        leaves: list[str] (sorted, intersection of npz leaves and fasta keys)
        true_dm: ndarray[n, n]
        jc_dm:   ndarray[n, n]
        jc_pairs: list[(pred, true)]
        iq_dm:   ndarray[n, n] | None
        iq_pairs: list[(pred, true)]
    """
    d = np.load(entry["npz"], allow_pickle=True)
    npz_leaves = [str(x) for x in d["leaf_names"]]
    true_dm_full = d["distances"]

    if max_taxa is not None and len(npz_leaves) > max_taxa:
        if subsample:
            rng = np.random.default_rng(42 + rng_seed)
            chosen = sorted(rng.choice(npz_leaves, size=max_taxa, replace=False).tolist())
            sub_idx = [npz_leaves.index(nm) for nm in chosen]
            true_dm_full = true_dm_full[np.ix_(sub_idx, sub_idx)]
            npz_leaves = chosen
        else:
            return None

    name_to_idx_full = {n: i for i, n in enumerate(npz_leaves)}

    common = sorted(set(npz_leaves) & set(fasta_seqs.keys()))
    if len(common) < 2:
        return None

    n = len(common)
    true_dm = np.zeros((n, n), dtype=np.float64)
    jc_dm = np.full((n, n), np.nan, dtype=np.float64)
    jc_nan = np.zeros((n, n), dtype=bool)  # True where JC is invalid (saturated or all-gap)
    for i, na in enumerate(common):
        ia = name_to_idx_full[na]
        for j in range(i + 1, n):
            nb = common[j]
            ib = name_to_idx_full[nb]
            true_dm[i, j] = true_dm[j, i] = float(true_dm_full[ia, ib])
            jc_d = jc_distance(fasta_seqs[na], fasta_seqs[nb])
            if math.isnan(jc_d):
                jc_nan[i, j] = jc_nan[j, i] = True
            else:
                jc_dm[i, j] = jc_dm[j, i] = jc_d

    iu = np.triu_indices(n, k=1)
    valid = ~jc_nan[iu]  # shared mask: all methods evaluated on these pairs only
    jc_pairs = list(zip(jc_dm[iu][valid].tolist(), true_dm[iu][valid].tolist()))

    iq_dm = None
    iq_pairs: list[tuple[float, float]] = []
    if iq_dists is not None:
        iq_dm = np.zeros((n, n), dtype=np.float64)
        idx_of = {n_: i_ for i_, n_ in enumerate(common)}
        for (na, nb), v in iq_dists.items():
            if na in idx_of and nb in idx_of:
                i, j = idx_of[na], idx_of[nb]
                iq_dm[i, j] = iq_dm[j, i] = v
        iq_pairs = list(zip(iq_dm[iu][valid].tolist(), true_dm[iu][valid].tolist()))

    return {
        "leaves": common,
        "true_dm": true_dm,
        "jc_dm": jc_dm,
        "jc_nan": jc_nan,
        "jc_pairs": jc_pairs,
        "iq_dm": iq_dm,
        "iq_pairs": iq_pairs,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _per_tree_metrics(pairs: list[tuple[float, float]], nrfs: list[float]) -> dict | None:
    if len(pairs) < 6:
        return None
    preds = np.array([p[0] for p in pairs], dtype=np.float64)
    trues = np.array([p[1] for p in pairs], dtype=np.float64)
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
    mean_nrf = float(np.mean(nrfs)) if nrfs else None
    return {
        "r": float(r),
        "mse": mse,
        "nrf": mean_nrf,
        "bin_mse": bin_mse,
        "n_pairs": len(pairs),
        "n_nrf": len(nrfs),
    }


def _aggregate(per_tree_list: list[dict]) -> dict:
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
# Sanity checks (--sanity-only mode; anti-cognitive-surrender)
# ---------------------------------------------------------------------------

def run_sanity_checks(
    sim_dir: Path,
    cache_dir: Path,
    splits: dict,
    split_name: str,
    iqtree_bin: str | None,
    iqtree_timeout: int,
    output: Path,
) -> dict:
    """Run all 6 sanity checks and return a JSON-serialisable report."""
    import random
    rng = random.Random(0)
    report: dict = {"split": split_name}

    tree_ids = splits[split_name]
    entries = discover_entries(cache_dir, tree_ids)
    report["n_trees_in_split"] = len(tree_ids)
    report["n_trees_in_cache"] = len({e["tree_id"] for e in entries})
    report["n_groups"] = len(entries)

    # --- Check 6: splits counts ----------------------------------------
    report["check6_splits"] = {
        k: len(v) for k, v in splits.items()
    }
    trees_missing_from_cache = [
        tid for tid in tree_ids if not (cache_dir / tid).exists()
    ]
    report["trees_missing_from_cache"] = trees_missing_from_cache

    # --- Check 1: cached-distance vs pruned treefile for 5 random NPZs ---
    c1 = []
    sample = rng.sample(entries, min(5, len(entries)))
    for entry in sample:
        d = np.load(entry["npz"], allow_pickle=True)
        leaves = [str(x) for x in d["leaf_names"]]
        dm_cache = d["distances"]
        treefile = sim_dir / entry["tree_id"] / f"msa_{entry['source_msa_id']}" / "msa.full.treefile"
        if not treefile.exists():
            c1.append({"entry": str(entry["npz"]), "status": "treefile_missing"})
            continue
        try:
            from ete3 import Tree
            t = Tree(str(treefile))
            tree_leaves = {lf.name for lf in t.get_leaves()}
            keep = [l for l in leaves if l in tree_leaves]
            t.prune(keep, preserve_branch_length=True)
            pruned = sorted(t.get_leaves(), key=lambda n: n.name)
            pruned_names = [l.name for l in pruned]
            name_idx = {n: i for i, n in enumerate(leaves)}
            max_err = 0.0
            for i in range(len(pruned_names)):
                for j in range(i + 1, len(pruned_names)):
                    na, nb = pruned_names[i], pruned_names[j]
                    d_tree = pruned[i].get_distance(pruned[j])
                    d_cache = float(dm_cache[name_idx[na], name_idx[nb]])
                    err = abs(d_tree - d_cache)
                    if err > max_err:
                        max_err = err
            c1.append({
                "npz": str(entry["npz"].relative_to(cache_dir.parent)),
                "n_leaves_cache": len(leaves),
                "n_leaves_pruned": len(pruned_names),
                "max_abs_err": max_err,
                "pass": max_err < 1e-5,
            })
        except Exception as e:
            c1.append({"entry": str(entry["npz"]), "error": repr(e)})
    report["check1_cache_vs_tree"] = c1

    # --- Check 2: tree-size histogram + count of n<4 --------------------
    sizes = [np.load(e["npz"], allow_pickle=True)["leaf_names"].shape[0] for e in entries]
    size_hist, bin_edges = np.histogram(
        sizes, bins=[0, 4, 10, 20, 50, 100, 200, 1000]
    )
    report["check2_sizes"] = {
        "min": int(min(sizes)),
        "median": int(np.median(sizes)),
        "max": int(max(sizes)),
        "mean": float(np.mean(sizes)),
        "n_groups_lt_4": int(sum(1 for s in sizes if s < 4)),
        "histogram_edges": bin_edges.tolist(),
        "histogram_counts": size_hist.tolist(),
    }

    # --- Check 3: distance distribution ---------------------------------
    all_trues = []
    for e in entries:
        d = np.load(e["npz"], allow_pickle=True)
        dm = d["distances"]
        n = dm.shape[0]
        iu = np.triu_indices(n, k=1)
        all_trues.append(dm[iu])
    all_trues = np.concatenate(all_trues) if all_trues else np.array([])
    bins_counts = {}
    for lo, hi, label in DISTANCE_BINS:
        mask = (all_trues >= lo) & (all_trues < hi)
        bins_counts[label] = {
            "count": int(mask.sum()),
            "fraction": float(mask.sum() / len(all_trues)) if len(all_trues) else 0.0,
        }
    report["check3_distances"] = {
        "n_pairs": int(len(all_trues)),
        "min": float(all_trues.min()) if len(all_trues) else None,
        "max": float(all_trues.max()) if len(all_trues) else None,
        "bins": bins_counts,
    }

    # --- Check 4: JC gap-handling spot check on 10 pairs ----------------
    spot_entry = entries[0] if entries else None
    c4 = []
    if spot_entry is not None:
        fasta = sim_dir / spot_entry["tree_id"] / f"msa_{spot_entry['source_msa_id']}" / "msa.fasta"
        seqs = parse_fasta(fasta)
        d = np.load(spot_entry["npz"], allow_pickle=True)
        leaves = [str(x) for x in d["leaf_names"] if str(x) in seqs]
        dm = d["distances"]
        name_idx = {n: i for i, n in enumerate([str(x) for x in d["leaf_names"]])}
        pairs_done = 0
        for i in range(len(leaves)):
            for j in range(i + 1, len(leaves)):
                if pairs_done >= 10:
                    break
                a, b = leaves[i], leaves[j]
                s1, s2 = seqs[a], seqs[b]
                matches = valid = 0
                for x, y in zip(s1, s2):
                    if x == '-' or y == '-':
                        continue
                    valid += 1
                    if x == y:
                        matches += 1
                p = 1.0 - matches / valid if valid else float("nan")
                jc = jc_distance(s1, s2)
                td = float(dm[name_idx[a], name_idx[b]])
                c4.append({
                    "a": a, "b": b,
                    "matches": matches, "valid": valid,
                    "total_len": len(s1),
                    "p": p, "jc": jc, "true_d": td,
                })
                pairs_done += 1
            if pairs_done >= 10:
                break
    report["check4_jc_gap_spot"] = c4

    # --- Check 5: IQ-TREE manual cross-check on 3 MSAs -------------------
    c5 = []
    if iqtree_bin and entries:
        seen_fastas: set[tuple[str, int]] = set()
        for e in entries:
            key = (e["tree_id"], e["source_msa_id"])
            if key in seen_fastas:
                continue
            seen_fastas.add(key)
            if len(c5) >= 3:
                break
            fasta = sim_dir / e["tree_id"] / f"msa_{e['source_msa_id']}" / "msa.fasta"
            if not fasta.exists():
                continue
            iq = run_iqtree(str(fasta), iqtree_bin, iqtree_timeout)
            if iq is None:
                c5.append({"fasta": str(fasta), "status": "failed"})
                continue
            seqs = parse_fasta(fasta)
            d = np.load(e["npz"], allow_pickle=True)
            leaves = [str(x) for x in d["leaf_names"] if str(x) in seqs]
            dm = d["distances"]
            name_idx = {n: i for i, n in enumerate([str(x) for x in d["leaf_names"]])}
            iq_vals = []
            tr_vals = []
            for i in range(len(leaves)):
                for j in range(i + 1, len(leaves)):
                    a, b = leaves[i], leaves[j]
                    key_ij = (a, b) if (a, b) in iq else ((b, a) if (b, a) in iq else None)
                    if key_ij is None:
                        continue
                    iq_vals.append(iq[key_ij])
                    tr_vals.append(float(dm[name_idx[a], name_idx[b]]))
            if len(iq_vals) >= 10:
                r, _ = stats.pearsonr(iq_vals, tr_vals)
                c5.append({
                    "fasta": str(fasta.relative_to(sim_dir.parent)),
                    "n_pairs": len(iq_vals),
                    "r_vs_true": float(r),
                    "mse_vs_true": float(np.mean(
                        (np.array(iq_vals) - np.array(tr_vals)) ** 2)),
                })
    report["check5_iqtree_crosscheck"] = c5

    # --- Save ------------------------------------------------------------
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Sanity report saved to {output}")
    return report


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_split(
    sim_dir: Path,
    cache_dir: Path,
    tree_ids: list[str],
    iqtree_bin: str | None,
    iqtree_timeout: int,
    n_workers: int,
    max_trees: int | None,
    max_taxa: int | None = None,
    subsample: bool = False,
) -> dict:
    if max_trees is not None:
        tree_ids = tree_ids[:max_trees]
    entries = discover_entries(cache_dir, tree_ids)
    logger.info(
        f"Evaluating split: {len(tree_ids)} trees, {len(entries)} groups "
        f"({len({(e['tree_id'], e['source_msa_id']) for e in entries})} unique MSAs)"
    )

    # ---- Phase 1: Load FASTAs (one per unique MSA) ---------------------
    unique_msa_keys = sorted({(e["tree_id"], e["source_msa_id"]) for e in entries})
    fasta_by_key: dict[tuple[str, int], dict[str, str]] = {}
    for key in unique_msa_keys:
        tid, sid = key
        fasta = sim_dir / tid / f"msa_{sid}" / "msa.fasta"
        if not fasta.exists():
            continue
        fasta_by_key[key] = parse_fasta(fasta)
    logger.info(f"Loaded {len(fasta_by_key)} FASTAs")

    # ---- Phase 2: IQ-TREE per unique MSA (parallel) --------------------
    iq_by_key: dict[tuple[str, int], dict[tuple[str, str], float]] = {}
    n_iqtree_failed = 0
    if iqtree_bin:
        args_list = []
        for key in unique_msa_keys:
            tid, sid = key
            fasta = sim_dir / tid / f"msa_{sid}" / "msa.fasta"
            if fasta.exists():
                args_list.append((key, str(fasta), iqtree_bin, iqtree_timeout))
        logger.info(f"Phase 2: IQ-TREE on {len(args_list)} MSAs, {n_workers} workers")
        completed = 0
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_iqtree_worker, a) for a in args_list]
            for fut in as_completed(futures):
                key, result = fut.result()
                if result is None:
                    n_iqtree_failed += 1
                else:
                    iq_by_key[key] = result
                completed += 1
                if completed % 25 == 0:
                    logger.info(
                        f"  IQ-TREE [{completed}/{len(args_list)}] "
                        f"ok={len(iq_by_key)} failed={n_iqtree_failed}"
                    )
        logger.info(
            f"IQ-TREE done: {len(iq_by_key)}/{len(args_list)} succeeded, "
            f"{n_iqtree_failed} failed"
        )

    # ---- Phase 3: Per-group pair collection ----------------------------
    # Accumulate JC/IQ per tree_id for per-tree aggregation.
    # jc_*  : all groups (the unmatched view)
    # jc_m_*: only groups whose underlying MSA had a successful IQ-TREE run
    #         (the matched-subset view — apples-to-apples with iq_*)
    jc_pairs_by_tree: dict[str, list] = defaultdict(list)
    jc_nrfs_by_tree: dict[str, list] = defaultdict(list)
    jc_m_pairs_by_tree: dict[str, list] = defaultdict(list)
    jc_m_nrfs_by_tree: dict[str, list] = defaultdict(list)
    iq_pairs_by_tree: dict[str, list] = defaultdict(list)
    iq_nrfs_by_tree: dict[str, list] = defaultdict(list)

    logger.info("Phase 3: Collecting per-group pairs and NRFs...")
    for idx, entry in enumerate(entries):
        key = (entry["tree_id"], entry["source_msa_id"])
        fasta_seqs = fasta_by_key.get(key)
        if fasta_seqs is None:
            continue
        iq_dists = iq_by_key.get(key)
        grp = build_group_jc_and_iq_matrices(entry, fasta_seqs, iq_dists,
                                              max_taxa=max_taxa, subsample=subsample,
                                              rng_seed=idx)
        if grp is None:
            continue

        # JC — all groups
        jc_pairs_by_tree[entry["tree_id"]].extend(grp["jc_pairs"])
        # JC — matched subset (only when IQ-TREE ran on this MSA)
        # AND IQ-TREE: use pairs where both methods have a distance for the pair
        if iq_dists is not None:
            iq_pairs_by_tree[entry["tree_id"]].extend(grp["iq_pairs"])
            # For the matched JC we re-emit only the pairs IQ-TREE also scored.
            # Because build_group_jc_and_iq_matrices uses the same leaf set for
            # both jc_dm and iq_dm, jc_pairs and iq_pairs cover identical pairs
            # when iq_dm is not None. So matched JC == grp["jc_pairs"] in this
            # branch — the subset comes from skipping the else branch.
            jc_m_pairs_by_tree[entry["tree_id"]].extend(grp["jc_pairs"])

        # NRF — needs the pruned true tree for this group
        if len(grp["leaves"]) >= 4:
            treefile = sim_dir / entry["tree_id"] / f"msa_{entry['source_msa_id']}" / "msa.full.treefile"
            true_newick = load_pruned_newick(treefile, grp["leaves"])
            if true_newick is not None:
                # NaN positions (saturated pairs) → 5.0 so NJ doesn't crash
                jc_dm_safe = grp["jc_dm"].copy()
                jc_dm_safe[np.isnan(jc_dm_safe)] = 5.0
                jc_nrf = compute_nrf_for_tree(true_newick, grp["leaves"], jc_dm_safe)
                if jc_nrf is not None:
                    jc_nrfs_by_tree[entry["tree_id"]].append(jc_nrf)
                if grp["iq_dm"] is not None:
                    iq_nrf = compute_nrf_for_tree(true_newick, grp["leaves"], grp["iq_dm"])
                    if iq_nrf is not None:
                        iq_nrfs_by_tree[entry["tree_id"]].append(iq_nrf)
                        # Matched JC NRF == JC NRF on this group
                        if jc_nrf is not None:
                            jc_m_nrfs_by_tree[entry["tree_id"]].append(jc_nrf)

        if (idx + 1) % 100 == 0:
            logger.info(f"  [{idx + 1}/{len(entries)}] groups processed")

    # ---- Phase 4: Per-tree metrics + aggregation -----------------------
    jc_per_tree: list[dict] = []
    jc_m_per_tree: list[dict] = []
    iq_per_tree: list[dict] = []
    all_tids = (
        set(jc_pairs_by_tree.keys())
        | set(iq_pairs_by_tree.keys())
        | set(jc_m_pairs_by_tree.keys())
    )
    for tid in sorted(all_tids):
        m_jc = _per_tree_metrics(jc_pairs_by_tree.get(tid, []), jc_nrfs_by_tree.get(tid, []))
        if m_jc is not None:
            m_jc["tree_id"] = tid
            jc_per_tree.append(m_jc)
        m_jcm = _per_tree_metrics(
            jc_m_pairs_by_tree.get(tid, []), jc_m_nrfs_by_tree.get(tid, [])
        )
        if m_jcm is not None:
            m_jcm["tree_id"] = tid
            jc_m_per_tree.append(m_jcm)
        m_iq = _per_tree_metrics(iq_pairs_by_tree.get(tid, []), iq_nrfs_by_tree.get(tid, []))
        if m_iq is not None:
            m_iq["tree_id"] = tid
            iq_per_tree.append(m_iq)

    return {
        "jc": _aggregate(jc_per_tree),
        "jc_matched": _aggregate(jc_m_per_tree),
        "iqtree": _aggregate(iq_per_tree),
        "metadata": {
            "n_trees_in_split": len(tree_ids),
            "n_groups": len(entries),
            "n_unique_msas": len(unique_msa_keys),
            "n_iqtree_failed": n_iqtree_failed,
            "iqtree_bin": iqtree_bin,
            "iqtree_timeout": iqtree_timeout,
        },
        "per_tree": {
            "jc": jc_per_tree,
            "jc_matched": jc_m_per_tree,
            "iqtree": iq_per_tree,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline evaluation on the simulated GTR corpus")
    parser.add_argument("--sim-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--iqtree-bin", type=str, default=None)
    parser.add_argument("--iqtree-timeout", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument("--max-trees", type=int, default=None)
    parser.add_argument("--max-taxa", type=int, default=None,
                        help="Cap taxa per MSA; skip if exceeded (or subsample with --subsample)")
    parser.add_argument("--subsample", action="store_true",
                        help="Subsample to --max-taxa leaves instead of skipping")
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--skip-iqtree", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    with open(args.splits) as f:
        splits = json.load(f)

    iqtree_bin = None if args.skip_iqtree else args.iqtree_bin

    if args.sanity_only:
        sanity_out = args.output.with_name(args.output.stem + ".sanity.json")
        run_sanity_checks(
            args.sim_dir, args.cache_dir, splits, args.split,
            iqtree_bin, args.iqtree_timeout, sanity_out,
        )
        print(f"\nSanity report: {sanity_out}")
        return

    results = evaluate_split(
        sim_dir=args.sim_dir,
        cache_dir=args.cache_dir,
        tree_ids=splits[args.split],
        iqtree_bin=iqtree_bin,
        iqtree_timeout=args.iqtree_timeout,
        n_workers=args.n_workers,
        max_trees=args.max_trees,
        max_taxa=args.max_taxa,
        subsample=args.subsample,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {args.output}")

    # ------- Pretty print top-line numbers -----------------------------
    print("\n" + "=" * 80)
    print("REALISTIC BASELINE EVAL — SUMMARY")
    print("=" * 80)
    meta = results["metadata"]
    print(f"Trees: {meta['n_trees_in_split']}   Groups: {meta['n_groups']}   "
          f"Unique MSAs: {meta['n_unique_msas']}   IQ-TREE failed: {meta['n_iqtree_failed']}")

    print(f"\n{'Method':<12} {'Trees':>6} {'Pearson r':>12} {'MSE':>10} "
          f"{'RMSE':>10} {'NRF':>10}")
    print("-" * 64)
    for method in ["jc", "jc_matched", "iqtree"]:
        r = results[method]
        if not r:
            continue
        nrf = f"{r['mean_nrf']:.4f}" if r.get("mean_nrf") is not None else "N/A"
        print(f"{method.upper():<12} {r['n_trees']:>6d} "
              f"{r['mean_per_tree_r']:>12.4f} "
              f"{r['mean_mse']:>10.4f} "
              f"{math.sqrt(r['mean_mse']):>10.4f} "
              f"{nrf:>10}")

    print(f"\n{'Method':<12}", end="")
    for _, _, label in DISTANCE_BINS:
        print(f" {label:>14}", end="")
    print("  (RMSE per bin)")
    print("-" * 80)
    for method in ["jc", "jc_matched", "iqtree"]:
        r = results[method]
        if not r or "per_bin_mse" not in r:
            continue
        print(f"{method.upper():<12}", end="")
        for _, _, label in DISTANCE_BINS:
            b = r["per_bin_mse"].get(label)
            if b:
                print(f" {b['rmse']:>14.4f}", end="")
            else:
                print(f" {'N/A':>14}", end="")
        print()

    print(f"\n{'Method':<12}", end="")
    for _, _, label in DISTANCE_BINS:
        print(f" {label:>14}", end="")
    print("  (BIAS = pred - true)")
    print("-" * 80)
    for method in ["jc", "jc_matched", "iqtree"]:
        r = results[method]
        if not r or "per_bin_mse" not in r:
            continue
        print(f"{method.upper():<12}", end="")
        for _, _, label in DISTANCE_BINS:
            b = r["per_bin_mse"].get(label)
            if b:
                print(f" {b['bias']:>+14.4f}", end="")
            else:
                print(f" {'N/A':>14}", end="")
        print()


if __name__ == "__main__":
    main()
