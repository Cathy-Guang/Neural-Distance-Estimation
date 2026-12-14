#!/usr/bin/env python3
"""LogDet / paralinear distance baselines.

Implements:
  * `paralinear_distance(seq_a, seq_b)`   — Lake (1994).
  * `logdet_distance(seq_a, seq_b)`       — Lockhart, Steel, Hendy & Penny (1994).
  * `jc_distance(seq_a, seq_b)`           — Jukes & Cantor (1969); reproduced here
    only so the validation block does not depend on project imports.

Two evaluation modes (selected by `--mode`):

  1. `validate` — simulate JC-evolving DNA pairs at known true t = 0.1, 0.5,
                  1.0, 2.0 over L sites and 100 seeds; report mean and std of
                  paralinear, log-det, and JC estimates per t.
  2. ``      — evaluate on the locally available shared test set
                  (`data/simulation_data/<tree_id>/msa_<k>/msa.fasta`
                  paired with the true-tree pairwise distance matrices cached at
                  `data/cache_filtered_2.0/<tree_id>/msa_<k>_g0.npz`).
                  Computes paralinear / log-det / JC estimates for every leaf
                  pair on the requested number of (tree, msa) pairs and writes
                  per-pair JSONL plus aggregate metrics (Pearson r, Spearman rho,
                  MSE, saturation rate).

All reported numbers are computed from the data this script reads and the
seeds it sets; the script is deterministic given the seed.

Smoke commands (mirrored in the report):
  python3 logdet_eval.py --mode validate --out_dir <dir>
  python3 logdet_eval.py --mode gtr --num_trees 5 --num_msas 1 --out_dir <dir>
  python3 logdet_eval.py --mode gtr --num_trees 75 --num_msas 5 --out_dir <dir>
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger("logdet_eval")

# Canonical DNA alphabet ordering used everywhere below.
DNA_BASES = ("A", "C", "G", "T")
BASE_TO_IDX = {b: i for i, b in enumerate(DNA_BASES)}


# ---------------------------------------------------------------------------
# Core estimators
# ---------------------------------------------------------------------------


def site_freq_matrix(seq_a: str, seq_b: str) -> tuple[np.ndarray, int]:
    """Return (F, L_valid) where F[a,b] = count{positions with s_a=a, s_b=b}/L_valid.

    Positions with any non-ACGT character on either side are skipped (this
    excludes ``-``, ``N``, ``R``, ``Y``, etc.). The matrix is *normalised by
    the number of valid sites*, so F is the empirical joint distribution.

    Args:
        seq_a, seq_b: aligned uppercase DNA strings of equal length.

    Returns:
        F        — float64 4x4 joint-frequency matrix (rows sum to row-marginals
                   over the valid sites, total sum == 1.0 if L_valid > 0).
        L_valid  — number of sites contributing to F.
    """
    if len(seq_a) != len(seq_b):
        raise ValueError(f"length mismatch: {len(seq_a)} vs {len(seq_b)}")

    # Use np.frombuffer for speed.
    a = np.frombuffer(seq_a.upper().encode("ascii"), dtype=np.uint8)
    b = np.frombuffer(seq_b.upper().encode("ascii"), dtype=np.uint8)

    # ASCII codes for ACGT.
    ord_a, ord_c, ord_g, ord_t = ord("A"), ord("C"), ord("G"), ord("T")
    mask_a = (a == ord_a) | (a == ord_c) | (a == ord_g) | (a == ord_t)
    mask_b = (b == ord_a) | (b == ord_c) | (b == ord_g) | (b == ord_t)
    mask = mask_a & mask_b

    L_valid = int(mask.sum())
    F = np.zeros((4, 4), dtype=np.float64)
    if L_valid == 0:
        return F, 0

    a_v = a[mask]
    b_v = b[mask]
    # Map ASCII to 0..3.
    lut = np.full(256, -1, dtype=np.int64)
    lut[ord_a] = 0
    lut[ord_c] = 1
    lut[ord_g] = 2
    lut[ord_t] = 3
    ai = lut[a_v]
    bi = lut[b_v]

    flat = ai * 4 + bi
    counts = np.bincount(flat, minlength=16).reshape(4, 4).astype(np.float64)
    F = counts / float(L_valid)
    return F, L_valid


def logdet_distance(seq_a: str, seq_b: str) -> tuple[float, bool, int]:
    """Lockhart-Steel-Hendy-Penny (1994) log-det distance.

        d_LD = -(1/4) * ln |det(F)|

    Returns (d, saturated_flag, L_valid). If det(F) <= 0 the estimator is
    undefined and we return (NaN, True, L_valid). Sequences with L_valid==0
    return (NaN, True, 0).
    """
    F, L_valid = site_freq_matrix(seq_a, seq_b)
    if L_valid == 0:
        return float("nan"), True, 0
    det_F = float(np.linalg.det(F))
    if det_F <= 0.0:
        return 5.0, True, L_valid  # saturated; clip (was NaN — biased eval)
    d = -0.25 * math.log(det_F)
    return d, False, L_valid


def paralinear_distance(seq_a: str, seq_b: str) -> tuple[float, bool, int]:
    """Lake (1994) paralinear distance.

        d_P = -(1/4) * ln( |det(F)| / sqrt( det(diag(pi_marg)) * det(diag(psi_marg)) ) )
            = -(1/4) * ln |det(F)| + (1/8) * ln( prod(pi_marg) * prod(psi_marg) )

    where pi_marg = F @ 1 (row marginals) and psi_marg = 1 @ F (column
    marginals). If any marginal entry is zero, the estimator is undefined ->
    (NaN, True, L_valid). If det(F) <= 0 -> (NaN, True, L_valid).
    """
    F, L_valid = site_freq_matrix(seq_a, seq_b)
    if L_valid == 0:
        return float("nan"), True, 0

    pi = F.sum(axis=1)  # row marginals.
    psi = F.sum(axis=0)  # column marginals.

    if (pi <= 0).any() or (psi <= 0).any():
        return 5.0, True, L_valid  # marginal saturated; clip

    det_F = float(np.linalg.det(F))
    if det_F <= 0.0:
        return 5.0, True, L_valid  # det saturated; clip

    # Numerically stable: sum of logs rather than log of products.
    log_det_pi = float(np.log(pi).sum())
    log_det_psi = float(np.log(psi).sum())

    d = -0.25 * math.log(det_F) + 0.125 * (log_det_pi + log_det_psi)
    return d, False, L_valid


def jc_distance(seq_a: str, seq_b: str) -> tuple[float, bool, int]:
    """Jukes-Cantor (1969) corrected distance for ACGT-only sites.

    Returns (d, saturated_flag, L_valid). Saturation = ``1 - 4p/3 <= 0``.
    """
    if len(seq_a) != len(seq_b):
        raise ValueError(f"length mismatch: {len(seq_a)} vs {len(seq_b)}")
    a = np.frombuffer(seq_a.upper().encode("ascii"), dtype=np.uint8)
    b = np.frombuffer(seq_b.upper().encode("ascii"), dtype=np.uint8)
    valid_chars = np.array([ord(c) for c in "ACGT"], dtype=np.uint8)
    mask = np.isin(a, valid_chars) & np.isin(b, valid_chars)
    L_valid = int(mask.sum())
    if L_valid == 0:
        return float("nan"), True, 0
    matches = int((a[mask] == b[mask]).sum())
    p = 1.0 - matches / L_valid
    arg = 1.0 - 4.0 * p / 3.0
    if arg <= 0.0:
        return float("nan"), True, L_valid
    d = -0.75 * math.log(arg)
    return d, False, L_valid


# ---------------------------------------------------------------------------
# Synthetic JC simulator (used only by --mode validate)
# ---------------------------------------------------------------------------


def simulate_jc_pair(t: float, L: int, rng: np.random.Generator) -> tuple[str, str]:
    """Simulate two DNA sequences related by a JC branch of length t.

    Under JC the per-site mismatch probability after total elapsed branch t
    (i.e., the pair is separated by patristic distance ``t``) is

        p = 3/4 * (1 - exp(-4t/3)).

    We draw seq_a uniformly over ACGT, then independently flip each site
    with probability p (and on a flip, redraw the new base uniformly over
    the three non-original bases).

    Sanity: this is the exact 2-leaf JC marginal, so log-det / paralinear /
    JC should all recover t with the same sampling-error envelope.
    """
    if not 0.0 <= t:
        raise ValueError(f"t must be >= 0, got {t}")
    p = 0.75 * (1.0 - math.exp(-4.0 * t / 3.0))
    seq_a_idx = rng.integers(0, 4, size=L)
    flip = rng.random(size=L) < p
    # For flipped positions, choose one of the three non-original bases.
    offset = rng.integers(1, 4, size=L)
    seq_b_idx = np.where(flip, (seq_a_idx + offset) % 4, seq_a_idx)
    table = np.array(list("ACGT"))
    seq_a = "".join(table[seq_a_idx].tolist())
    seq_b = "".join(table[seq_b_idx].tolist())
    return seq_a, seq_b


# ---------------------------------------------------------------------------
# Synthetic validation: do log-det / paralinear recover the true t under JC?
# ---------------------------------------------------------------------------


def run_validate(out_dir: Path, L: int, n_seeds: int) -> dict:
    true_ts = [0.1, 0.5, 1.0, 2.0]
    table_rows = []
    raw_rows = []
    for t_true in true_ts:
        ld_vals, pa_vals, jc_vals = [], [], []
        ld_sat, pa_sat, jc_sat = 0, 0, 0
        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 * seed + int(t_true * 1000))
            s_a, s_b = simulate_jc_pair(t_true, L, rng)
            d_ld, sat_ld, _ = logdet_distance(s_a, s_b)
            d_pa, sat_pa, _ = paralinear_distance(s_a, s_b)
            d_jc, sat_jc, _ = jc_distance(s_a, s_b)
            if sat_ld:
                ld_sat += 1
            else:
                ld_vals.append(d_ld)
            if sat_pa:
                pa_sat += 1
            else:
                pa_vals.append(d_pa)
            if sat_jc:
                jc_sat += 1
            else:
                jc_vals.append(d_jc)
            raw_rows.append({
                "true_t": t_true,
                "seed": seed,
                "L": L,
                "logdet": d_ld if not sat_ld else None,
                "paralinear": d_pa if not sat_pa else None,
                "jc": d_jc if not sat_jc else None,
                "logdet_saturated": sat_ld,
                "paralinear_saturated": sat_pa,
                "jc_saturated": sat_jc,
            })
        row = {
            "true_t": t_true,
            "L": L,
            "n_seeds": n_seeds,
            "logdet_mean": float(np.mean(ld_vals)) if ld_vals else None,
            "logdet_std": float(np.std(ld_vals, ddof=1)) if len(ld_vals) > 1 else None,
            "paralinear_mean": float(np.mean(pa_vals)) if pa_vals else None,
            "paralinear_std": float(np.std(pa_vals, ddof=1)) if len(pa_vals) > 1 else None,
            "jc_mean": float(np.mean(jc_vals)) if jc_vals else None,
            "jc_std": float(np.std(jc_vals, ddof=1)) if len(jc_vals) > 1 else None,
            "logdet_saturated": ld_sat,
            "paralinear_saturated": pa_sat,
            "jc_saturated": jc_sat,
        }
        table_rows.append(row)
        logger.info(
            "t=%.2f L=%d  LD=%.4f +/- %.4f  PARA=%.4f +/- %.4f  JC=%.4f +/- %.4f  (sat: LD=%d PA=%d JC=%d)",
            t_true, L,
            row["logdet_mean"] if row["logdet_mean"] is not None else float("nan"),
            row["logdet_std"] if row["logdet_std"] is not None else float("nan"),
            row["paralinear_mean"] if row["paralinear_mean"] is not None else float("nan"),
            row["paralinear_std"] if row["paralinear_std"] is not None else float("nan"),
            row["jc_mean"] if row["jc_mean"] is not None else float("nan"),
            row["jc_std"] if row["jc_std"] is not None else float("nan"),
            ld_sat, pa_sat, jc_sat,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "validate_summary.json", "w") as f:
        json.dump({"L": L, "n_seeds": n_seeds, "rows": table_rows}, f, indent=2)
    with open(out_dir / "validate_raw.jsonl", "w") as f:
        for r in raw_rows:
            f.write(json.dumps(r) + "\n")
    return {"L": L, "n_seeds": n_seeds, "rows": table_rows}


# ---------------------------------------------------------------------------
# shared test mode
# ---------------------------------------------------------------------------


def parse_fasta(path: Path, filter_consistent_length: bool = True) -> dict[str, str]:
    """Parse a FASTA file.

    The shared simulation MSAs occasionally contain a small fraction of
    sequences with inconsistent alignment lengths (~0.1%, documented in
    `nde.data.dataset`). With ``filter_consistent_length=True`` we keep
    only the sequences whose length matches the mode of all sequences in
    the file, matching the project's own ingestion behavior. Empty header
    lines are skipped silently.
    """
    seqs: dict[str, str] = {}
    name: str | None = None
    parts: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(parts)
                header_body = line[1:].strip()
                if not header_body:
                    # Skip an empty '>' header — drop the partial entry.
                    name = None
                    parts = []
                    continue
                name = header_body.split()[0]
                parts = []
            else:
                if name is not None:
                    parts.append(line.upper())
    if name is not None:
        seqs[name] = "".join(parts)

    if filter_consistent_length and seqs:
        lengths = [len(v) for v in seqs.values()]
        # Mode = most common length.
        from collections import Counter
        mode_L, _ = Counter(lengths).most_common(1)[0]
        seqs = {k: v for k, v in seqs.items() if len(v) == mode_L}
    return seqs


def load_reference_matrix(npz_path: Path) -> tuple[list[str], np.ndarray]:
    data = np.load(npz_path, allow_pickle=False)
    return data["leaf_names"].tolist(), np.asarray(data["distances"], dtype=np.float64)


def run_gtr(
    out_dir: Path,
    sim_dir: Path,
    cache_dir: Path,
    splits_path: Path,
    num_trees: int,
    num_msas: int,
    max_pairs_per_msa: int | None,
) -> dict:
    splits = json.loads(splits_path.read_text())
    test_trees = splits["test"][:num_trees]
    logger.info("gtr: %d test trees, %d msas each", len(test_trees), num_msas)

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "pairs.jsonl"

    n_pairs_total = 0
    n_pairs_logdet_sat = 0
    n_pairs_para_sat = 0
    n_pairs_jc_sat = 0
    n_msa_seen = 0
    n_msa_failed = 0
    t_start = time.time()

    # Per-method arrays for aggregate metrics (Pearson r, Spearman rho, MSE).
    refs: list[float] = []
    ld_arr: list[float] = []
    pa_arr: list[float] = []
    jc_arr: list[float] = []
    is_ld_finite: list[bool] = []
    is_pa_finite: list[bool] = []
    is_jc_finite: list[bool] = []

    with open(jsonl_path, "w") as fout:
        for tree_id in test_trees:
            for msa_idx in range(num_msas):
                fasta_path = sim_dir / tree_id / f"msa_{msa_idx}" / "msa.fasta"
                # Cache filename used by cache_filtered_2.0 is f"msa_{idx}_g0.npz".
                npz_path = cache_dir / tree_id / f"msa_{msa_idx}_g0.npz"
                if not fasta_path.exists() or not npz_path.exists():
                    n_msa_failed += 1
                    continue
                try:
                    seqs = parse_fasta(fasta_path)
                    leaves, D = load_reference_matrix(npz_path)
                except Exception as exc:
                    logger.warning("failed %s/msa_%d: %s", tree_id, msa_idx, exc)
                    n_msa_failed += 1
                    continue
                # Use only leaves common to FASTA and cache.
                common = [n for n in leaves if n in seqs]
                if len(common) < 2:
                    n_msa_failed += 1
                    continue
                idx_in_cache = [leaves.index(n) for n in common]
                D_common = D[np.ix_(idx_in_cache, idx_in_cache)]
                n_taxa = len(common)
                # If max_pairs_per_msa is set, choose a random subset of pairs.
                all_pairs = [(i, j) for i in range(n_taxa) for j in range(i + 1, n_taxa)]
                if max_pairs_per_msa is not None and len(all_pairs) > max_pairs_per_msa:
                    rng = np.random.default_rng(hash(tree_id) % (2**32) + msa_idx)
                    sel = rng.choice(len(all_pairs), size=max_pairs_per_msa, replace=False)
                    pairs = [all_pairs[k] for k in sel]
                else:
                    pairs = all_pairs

                for (i, j) in pairs:
                    s_a = seqs[common[i]]
                    s_b = seqs[common[j]]
                    d_ld, sat_ld, L_v = logdet_distance(s_a, s_b)
                    d_pa, sat_pa, _ = paralinear_distance(s_a, s_b)
                    d_jc, sat_jc, _ = jc_distance(s_a, s_b)
                    ref = float(D_common[i, j])
                    refs.append(ref)
                    ld_arr.append(d_ld if not sat_ld else float("nan"))
                    pa_arr.append(d_pa if not sat_pa else float("nan"))
                    jc_arr.append(d_jc if not sat_jc else float("nan"))
                    is_ld_finite.append(not sat_ld)
                    is_pa_finite.append(not sat_pa)
                    is_jc_finite.append(not sat_jc)
                    n_pairs_total += 1
                    if sat_ld:
                        n_pairs_logdet_sat += 1
                    if sat_pa:
                        n_pairs_para_sat += 1
                    if sat_jc:
                        n_pairs_jc_sat += 1
                    fout.write(json.dumps({
                        "tree_id": tree_id,
                        "msa_id": msa_idx,
                        "leaf_a": common[i],
                        "leaf_b": common[j],
                        "L_valid": L_v,
                        "ref": ref,
                        "logdet": d_ld if not sat_ld else None,
                        "paralinear": d_pa if not sat_pa else None,
                        "jc": d_jc if not sat_jc else None,
                        "logdet_saturated": sat_ld,
                        "paralinear_saturated": sat_pa,
                        "jc_saturated": sat_jc,
                    }) + "\n")
                n_msa_seen += 1
        elapsed = time.time() - t_start
        logger.info(
            "gtr: %d msas evaluated, %d failed, %d pairs in %.1fs",
            n_msa_seen, n_msa_failed, n_pairs_total, elapsed,
        )

    # Aggregate metrics. We compute Pearson r and Spearman rho and MSE on the
    # finite-pair intersection per method vs reference. We also compute a
    # *common-support* version (intersection of all three methods finite) so
    # the three numbers are strictly comparable.
    refs_np = np.asarray(refs, dtype=np.float64)
    ld_np = np.asarray(ld_arr, dtype=np.float64)
    pa_np = np.asarray(pa_arr, dtype=np.float64)
    jc_np = np.asarray(jc_arr, dtype=np.float64)

    def _agg(name: str, est: np.ndarray, ref: np.ndarray) -> dict:
        m = np.isfinite(est) & np.isfinite(ref)
        if m.sum() < 2:
            return {
                "method": name, "n_finite": int(m.sum()),
                "pearson_r": None, "spearman_rho": None,
                "mse": None, "mean_est": None, "mean_ref": None,
                "scale_ratio": None,
            }
        x = est[m]
        y = ref[m]
        # Pearson.
        x_c = x - x.mean()
        y_c = y - y.mean()
        denom = math.sqrt(float((x_c * x_c).sum() * (y_c * y_c).sum()))
        r = float((x_c * y_c).sum() / denom) if denom > 0 else None
        # Spearman: rank then Pearson.
        xr = _rankdata(x)
        yr = _rankdata(y)
        xr_c = xr - xr.mean()
        yr_c = yr - yr.mean()
        denom_s = math.sqrt(float((xr_c * xr_c).sum() * (yr_c * yr_c).sum()))
        rho = float((xr_c * yr_c).sum() / denom_s) if denom_s > 0 else None
        mse = float(((x - y) ** 2).mean())
        return {
            "method": name, "n_finite": int(m.sum()),
            "pearson_r": r, "spearman_rho": rho,
            "mse": mse, "mean_est": float(x.mean()), "mean_ref": float(y.mean()),
            "scale_ratio": float(x.mean() / y.mean()) if y.mean() != 0 else None,
        }

    per_method = [
        _agg("logdet", ld_np, refs_np),
        _agg("paralinear", pa_np, refs_np),
        _agg("jc", jc_np, refs_np),
    ]

    # Common-support: only pairs where all 3 methods are finite.
    cs_mask = (
        np.isfinite(ld_np) & np.isfinite(pa_np) & np.isfinite(jc_np) & np.isfinite(refs_np)
    )
    common_metrics = {
        "logdet": _agg("logdet_cs", ld_np[cs_mask], refs_np[cs_mask]),
        "paralinear": _agg("paralinear_cs", pa_np[cs_mask], refs_np[cs_mask]),
        "jc": _agg("jc_cs", jc_np[cs_mask], refs_np[cs_mask]),
    }
    summary = {
        "num_trees": len(test_trees),
        "num_msas_per_tree": num_msas,
        "n_msa_seen": n_msa_seen,
        "n_msa_failed": n_msa_failed,
        "n_pairs_total": n_pairs_total,
        "saturation_counts": {
            "logdet": n_pairs_logdet_sat,
            "paralinear": n_pairs_para_sat,
            "jc": n_pairs_jc_sat,
        },
        "elapsed_sec": time.time() - t_start,
        "per_method": per_method,
        "common_support_n": int(cs_mask.sum()),
        "per_method_common_support": list(common_metrics.values()),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("gtr summary written to %s", out_dir / "summary.json")
    return summary


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-rank tie-breaking, same convention as scipy.stats.rankdata."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    # Handle ties: assign each tie group its average rank.
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i + 1
        while j < len(sx) and sx[j] == sx[i]:
            j += 1
        if j - i > 1:
            avg = ranks[order[i:j]].mean()
            ranks[order[i:j]] = avg
        i = j
    return ranks


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("validate", "gtr"), required=True)
    ap.add_argument("--out_dir", required=True, type=Path)
    # validate
    ap.add_argument("--L", type=int, default=1000, help="(validate) alignment length")
    ap.add_argument("--n_seeds", type=int, default=100, help="(validate) seeds per t")
    # 
    ap.add_argument(
        "--sim_dir",
        type=Path,
        default=Path(
            "data/simulation_data"
        ),
    )
    ap.add_argument(
        "--cache_dir",
        type=Path,
        default=Path(
            "data/cache_filtered_2.0"
        ),
    )
    ap.add_argument(
        "--splits",
        type=Path,
        default=Path(
            "data/cache_filtered_2.0/splits.json"
        ),
    )
    ap.add_argument("--num_trees", type=int, default=10)
    ap.add_argument("--num_msas", type=int, default=1)
    ap.add_argument("--max_pairs_per_msa", type=int, default=None)
    ap.add_argument("--log_level", default="INFO")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "validate":
        run_validate(args.out_dir, L=args.L, n_seeds=args.n_seeds)
    elif args.mode == "gtr":
        run_gtr(
            args.out_dir,
            sim_dir=args.sim_dir,
            cache_dir=args.cache_dir,
            splits_path=args.splits,
            num_trees=args.num_trees,
            num_msas=args.num_msas,
            max_pairs_per_msa=args.max_pairs_per_msa,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
