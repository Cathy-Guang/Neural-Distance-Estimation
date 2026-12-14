#!/usr/bin/env python3
"""Compute IQ-TREE2 GTR+G4 ML pairwise distances for real-data FASTAs.

Matches the paper's reference exactly: IQ-TREE2 -m GTR+G4 -fast -T 1 -quiet,
distances read from the .mldist file (direct ML pairwise distances under the
fitted GTR+G4 model — NOT patristic/tree-path distances).

Output format:
    distances/{stem}.npz   →   keys: leaf_names (N,), distances (N,N)

Usage:
    python data_prep/run_iqtree_ref.py \
        --seq-dir outputs/real_data/orthomam/sequences \
        --out-dir outputs/real_data/orthomam/distances_iqtree \
        --workers 16
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
IQTREE_BIN = str(REPO_ROOT.parent / "toolbins" / "iqtree2")


def _parse_mldist(mldist_path: Path) -> tuple[list[str], np.ndarray]:
    """Parse IQ-TREE .mldist file → (sorted leaf_names, N×N distance matrix).

    Format:
        N
        name1  0.0  d12  d13 ...
        name2  d21  0.0  d23 ...
        ...
    """
    with open(mldist_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    n = int(lines[0])
    names, rows = [], []
    for line in lines[1:n + 1]:
        parts = line.split()
        names.append(parts[0])
        rows.append([float(x) for x in parts[1:]])
    dist_raw = np.array(rows, dtype=np.float32)

    # Sort by name so NPZs match across scripts
    order = sorted(range(n), key=lambda i: names[i])
    sorted_names = [names[i] for i in order]
    dist = dist_raw[np.ix_(order, order)]
    np.fill_diagonal(dist, 0.0)
    return sorted_names, dist


def iqtree_mldist(fasta_path: Path) -> tuple[list[str], np.ndarray] | None:
    """Run IQ-TREE2 GTR+G4 -fast → (leaf_names, N×N ML pairwise distances)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        prefix = Path(tmp_dir) / "aln"
        try:
            result = subprocess.run(
                [
                    IQTREE_BIN,
                    "-s", str(fasta_path),
                    "-m", "GTR+G4",
                    "-fast",             # match paper flags
                    "-T", "1",
                    "--quiet",
                    "--prefix", str(prefix),
                    "-redo",
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            mldist_file = Path(str(prefix) + ".mldist")
            if not mldist_file.exists():
                logger.warning(f"IQ-TREE failed for {fasta_path.name}: {result.stderr[:300]}")
                return None

            return _parse_mldist(mldist_file)

        except Exception as e:
            logger.warning(f"Error on {fasta_path.name}: {e}")
            return None


def process_one(args):
    fasta_path, out_path = args
    if out_path.exists():
        return fasta_path.name, "cached"
    result = iqtree_mldist(fasta_path)
    if result is None:
        return fasta_path.name, "failed"
    leaf_names, dist = result
    np.savez_compressed(str(out_path), leaf_names=np.array(leaf_names), distances=dist)
    return fasta_path.name, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    seq_dir = Path(args.seq_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fastas = sorted(seq_dir.glob("*.fasta"))
    logger.info(f"Running IQ-TREE2 GTR+G4 on {len(fastas)} FASTAs → {out_dir}")

    tasks = [(f, out_dir / (f.stem + ".npz")) for f in fastas]
    ok = cached = failed = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, status in pool.map(process_one, tasks, chunksize=2):
            if status == "ok":
                ok += 1
            elif status == "cached":
                cached += 1
            else:
                failed += 1
            done = ok + cached + failed
            if done % 50 == 0:
                logger.info(f"  {done}/{len(fastas)} — ok={ok} cached={cached} failed={failed}")

    logger.info(f"Done: ok={ok}, cached={cached}, failed={failed}")


if __name__ == "__main__":
    main()
