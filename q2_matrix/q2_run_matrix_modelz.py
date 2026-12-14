#!/usr/bin/env python3
"""Q2 driver (Model Z) — train one Model Z pair encoder per gamma, then
evaluate the gamma_train x gamma_test matrix.

Two phases:

  Phase 1 (per-gamma training).
    For each gamma in --gammas, train a Model Z pair encoder using the
    pre-written config at
    ``training/configs/q2_modelz/q2_modelz_gamma_<g>.yaml``. Configs are
    read from disk, not generated. Training is launched via the training
    entry point (``training/train.py`` in this bundle).

  Phase 2 (cross-evaluation).
    For each (gamma_train, gamma_test) pair, run q2_matrix/q2_eval_one_modelz.py
    on the gamma_train model's best_model.pt against the gamma_test test
    split. Aggregate into a matrix CSV.

Usage:
    python q2_matrix/q2_run_matrix_modelz.py \\
        --data-root outputs/data/q2_srh_gamma_sweep \\
        --out-root outputs/exp_q2_gamma_matrix_modelz \\
        --gpu 0 \\
        [--gammas 0.05 0.10 0.20 0.23] [--skip-train] [--skip-eval]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directory holding the four pre-written Model Z configs (one per gamma).
CONFIG_DIR = PROJECT_ROOT / "training" / "configs" / "q2_modelz"


def run_cmd(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    print(f"[log] {log_path}", flush=True)
    t0 = time.time()
    # Put the bundle root and lib/ on PYTHONPATH for the subprocesses.
    env = dict(os.environ)
    # Library path first, so the bundled nde package is the one imported.
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(PROJECT_ROOT / "lib"), str(PROJECT_ROOT),
                    env.get("PYTHONPATH", "")) if p
    )
    with open(log_path, "w") as f:
        f.write(f"# cmd: {' '.join(shlex.quote(c) for c in cmd)}\n# t0: {time.ctime()}\n\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        f.write(f"\n# exit: {rc}  elapsed: {time.time() - t0:.1f}s\n")
    print(f"[done] rc={rc}  ({time.time() - t0:.1f}s)", flush=True)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--gammas", type=float, nargs="+",
                    default=[0.05, 0.10, 0.20, 0.23])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_root  = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    log_dir = out_root / "logs"
    log_dir.mkdir(exist_ok=True)

    # Phase 1: per-gamma training (read pre-written configs, do NOT materialize)
    cfg_paths: dict[float, Path] = {}
    ckpt_paths: dict[float, Path] = {}
    for gamma in args.gammas:
        # Pre-written config name follows q2_modelz_gamma_<g:.2f>.yaml,
        # whose cfg["name"] is q2_modelz_gamma_<g:.2f>.
        cfg_path = CONFIG_DIR / f"q2_modelz_gamma_{gamma:.2f}.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"expected Model Z config not found: {cfg_path}")
        cfg_paths[gamma] = cfg_path
        cfg = yaml.safe_load(open(cfg_path))
        # We pass --output-dir <out_root> to the training script, so the checkpoint lands
        # at <out_root>/<cfg["name"]>/best_model.pt (it nests under name).
        ckpt_paths[gamma] = out_root / cfg["name"] / "best_model.pt"

        if args.skip_train:
            continue
        if ckpt_paths[gamma].exists():
            print(f"[skip] {gamma}: checkpoint exists at {ckpt_paths[gamma]}")
            continue

        log_path = log_dir / f"train_gamma_{gamma:.2f}.log"
        rc = run_cmd(
            [sys.executable, "-u", str(PROJECT_ROOT / "training" / "train.py"),
             "--config", str(cfg_path),
             "--output-dir", str(out_root),
             "--gpu", str(args.gpu)],
            log_path,
        )
        if rc != 0:
            print(f"[FAIL] train γ={gamma} rc={rc}; continuing")

    # Phase 2: cross-evaluation γ_train × γ_test
    if args.skip_eval:
        return

    rows = []
    for gt in args.gammas:        # gamma_train
        for ge in args.gammas:    # gamma_eval
            ckpt = ckpt_paths[gt]
            if not ckpt.exists():
                print(f"[skip-eval] γ_train={gt}: no checkpoint")
                continue
            # OUTER dirs use our f"{ge:.2f}" convention — e.g. gamma_0.10
            # INNER dirs use the SRH generator's str(float) format — e.g.
            # gamma_0.1 for 0.10. 
            test_split = (data_root / f"gamma_{ge:.2f}" / "test"
                          / "nonreversibility" / f"gamma_{str(ge)}")
            if not test_split.exists():
                print(f"[skip-eval] γ_test={ge}: test dir missing")
                continue
            eval_out = out_root / f"q2_modelz_gamma_{gt:.2f}" / f"eval_gtest_{ge:.2f}.json"
            log_path = log_dir / f"eval_{gt:.2f}_at_{ge:.2f}.log"
            rc = run_cmd(
                [sys.executable, "-u", str(PROJECT_ROOT / "q2_matrix" / "q2_eval_one_modelz.py"),
                 "--checkpoint", str(ckpt),
                 "--config", str(cfg_paths[gt]),
                 "--test-data-root", str(test_split),
                 "--out", str(eval_out),
                 "--gpu", str(args.gpu)],
                log_path,
            )
            if rc == 0 and eval_out.exists():
                with open(eval_out) as f:
                    res = json.load(f)
                rows.append({
                    "gamma_train": gt, "gamma_test": ge,
                    "pearson_r":   res.get("pearson_r"),
                    "spearman_rho": res.get("spearman_rho"),
                    "mse":         res.get("mse"),
                    "scale":       res.get("scale"),
                    "jc_pearson_r":   res.get("jc", {}).get("pearson_r"),
                    "jc_spearman_rho": res.get("jc", {}).get("spearman_rho"),
                    "jc_mse":         res.get("jc", {}).get("mse"),
                    "n_pairs":     res.get("n"),
                })

    # Write matrix CSV
    matrix_csv = out_root / "q2_matrix_modelz.csv"
    if rows:
        with open(matrix_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n=== MATRIX → {matrix_csv} ===")
        # Pretty-print
        print(f"{'γ_tr':>6} {'γ_te':>6} {'r_NN':>7} {'rho_NN':>7} {'mse_NN':>9} {'r_JC':>7} {'rho_JC':>7} {'mse_JC':>9}")
        for r in rows:
            print(f"{r['gamma_train']:>6.2f} {r['gamma_test']:>6.2f} "
                  f"{r['pearson_r']:>7.3f} {r['spearman_rho']:>7.3f} "
                  f"{r['mse']:>9.4f} "
                  f"{r['jc_pearson_r']:>7.3f} {r['jc_spearman_rho']:>7.3f} "
                  f"{r['jc_mse']:>9.4f}")


if __name__ == "__main__":
    main()
