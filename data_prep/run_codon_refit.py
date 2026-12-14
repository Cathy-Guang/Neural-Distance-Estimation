#!/usr/bin/env python3
"""Re-fit OrthoMaM MSAs with a codon model (GY+F3X4+G4) and write per-MSA
pairwise-distance caches in the same JSON format as the existing GTR cache.

This lets the existing eval pipeline plug the codon distances in as the
reference (just point --orthomam-iqtree-cache at the new dir).

Codon-model distances are in units of "nucleotide substitutions per CODON
site"; the existing GTR cache is in units of "substitutions per NT site".
That makes the absolute distance values incomparable (different units), but
the rank-based metrics (Pearson r, Spearman rho) we care about for the
paper are scale-invariant, so the comparison is well-posed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


IQTREE = os.environ.get("IQTREE_BIN", "iqtree2")


def parse_mldist(mldist_path: Path) -> dict[tuple[str, str], float]:
    """Parse IQ-TREE .mldist file → dict of (taxon_a, taxon_b) -> distance."""
    text = mldist_path.read_text().strip().split("\n")
    n = int(text[0].strip())
    matrix = []
    names = []
    for line in text[1:n + 1]:
        parts = line.split()
        names.append(parts[0])
        matrix.append([float(x) for x in parts[1:]])
    out: dict[tuple[str, str], float] = {}
    for i, ai in enumerate(names):
        for j in range(i + 1, n):
            aj = names[j]
            key = (ai, aj) if ai < aj else (aj, ai)
            out[key] = float(matrix[i][j])
    return out


def fit_one(fasta_path: Path, work_dir: Path, model: str = "GY+F3X4+G4",
            force: bool = False) -> dict:
    name = fasta_path.stem
    prefix = work_dir / name
    out_cache = work_dir / f"{name}.json"
    iqtree_file = prefix.with_suffix(".iqtree")
    mldist_file = prefix.with_suffix(".mldist")
    treefile = prefix.with_suffix(".treefile")

    if not force and out_cache.exists():
        return {"name": name, "status": "cached"}

    prefix.parent.mkdir(parents=True, exist_ok=True)
    # Clean stale partial files
    for ext in [".iqtree", ".treefile", ".log", ".ckp.gz", ".mldist", ".bionj",
                ".uniqueseq.phy", ".model.gz", ".parstree"]:
        p = prefix.with_suffix(ext)
        if p.exists():
            p.unlink()

    t0 = time.time()
    cmd = [
        IQTREE,
        "-s", str(fasta_path),
        "-m", model,
        "-st", "CODON",
        "-fast", "-T", "1", "-quiet",
        "--prefix", str(prefix),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return {"name": name, "status": "timeout"}

    if res.returncode != 0 or not mldist_file.exists():
        return {"name": name, "status": "iqtree_failed",
                "stderr": res.stderr[:300]}

    try:
        distances = parse_mldist(mldist_file)
        tree_newick = treefile.read_text().strip() if treefile.exists() else ""
    except Exception as e:
        return {"name": name, "status": f"parse_failed: {e}"}

    cache_obj = {
        "fasta": fasta_path.name,
        "distances": {f"{a}|||{b}": d for (a, b), d in distances.items()},
        "tree_newick": tree_newick,
        "_meta": {
            "source": "codon_refit",
            "model": model,
            "units": "nt_substitutions_per_codon_site",
            "fit_time_sec": round(time.time() - t0, 2),
        },
    }
    with open(out_cache, "w") as f:
        json.dump(cache_obj, f)
    return {"name": name, "status": "ok", "n_pairs": len(distances),
            "fit_time_sec": round(time.time() - t0, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fasta-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--model", default="GY+F3X4+G4")
    p.add_argument("--max-msas", type=int, default=None)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    fasta_dir = Path(args.fasta_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    fastas = sorted(fasta_dir.glob("*.fasta"))
    if args.max_msas:
        fastas = fastas[:args.max_msas]

    print(f"Codon-refit {len(fastas)} MSAs from {fasta_dir} → {work_dir}")
    print(f"Model: {args.model}, workers: {args.n_workers}")

    summary = {"ok": 0, "cached": 0, "failed": 0}
    with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
        futs = {ex.submit(fit_one, f, work_dir, args.model, args.force): f for f in fastas}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            s = r.get("status", "?")
            if s == "ok":
                summary["ok"] += 1
            elif s == "cached":
                summary["cached"] += 1
            else:
                summary["failed"] += 1
                print(f"  FAIL {r.get('name')}: {s}")
            if i % 20 == 0 or i == len(fastas):
                print(f"  [{i}/{len(fastas)}] ok={summary['ok']} cached={summary['cached']} failed={summary['failed']}")

    print(f"\nDone. ok={summary['ok']}, cached={summary['cached']}, failed={summary['failed']}")
    with open(work_dir / "_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
