#!/usr/bin/env python
"""Score the Pythia difficulty of a set of multiple sequence alignments (MSAs).

Pythia (Haag et al. 2022; Pythia 2.0, Haag & Stamatakis 2025) predicts, on a
scale from 0 (easy) to 1 (difficult), the ruggedness of the maximum-likelihood
tree space for an alignment. It is a per-alignment property, so every MSA is
scored as a whole file. This script runs Pythia on every FASTA/PHYLIP file that
matches a glob and records, per alignment, the full 13-feature vector Pythia
computes plus the predicted difficulty.

Determinism: RAxML-NG parsimony inference uses a fixed seed (default 0) and a
single thread, so scores are reproducible given the pinned tool versions
(pythiaphylopredictor 2.0.0, raxml-ng 2.0.2; see environment.yml).

Usage:
  python score_pythia.py --glob 'DATA/*.fasta' --label NAME --out OUT.csv \
      [--raxmlng PATH] [--workers N] [--seed 0] [--timeout 900]

Output CSV columns:
  file, label, n_taxa, n_sites, n_patterns, sites_over_taxa, patterns_over_taxa,
  patterns_over_sites, proportion_gaps, proportion_invariant, entropy, bollback,
  pattern_entropy, parsimony_rf, unique_topologies, difficulty, error

Notes on robustness (each learned the hard way on large corpora):
  * All BLAS/OpenMP/numba thread pools are pinned to 1. Pythia pulls in lightgbm
    and numba, and RAxML-NG uses OpenMP; with many workers each spawning a pool
    sized to all cores, one blows past `ulimit -u` and thread creation starts
    failing, which can wedge the run. One thread per library keeps it tiny.
  * Results are written incrementally, so a crash never loses completed work.
  * Re-running resumes: alignments already scored in the output CSV are skipped.
  * A per-MSA timeout stops a single pathological alignment from hanging the pool.
  * Malformed inputs (ragged/empty alignments, or alignments that collapse below
    4 sequences after Pythia removes duplicate/all-gap sequences) are recorded in
    the `error` column with an empty `difficulty`, not silently dropped.
"""
import os

# Must be set before numpy / lightgbm / numba are imported inside pypythia, and
# is inherited by the RAxML-NG subprocess.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import pathlib  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from multiprocessing import Pool  # noqa: E402

_RAXMLNG = None
_SEED = 0
_LABEL = ""
_TIMEOUT = 0

FIELDS = ["file", "label", "n_taxa", "n_sites", "n_patterns",
          "sites_over_taxa", "patterns_over_taxa", "patterns_over_sites",
          "proportion_gaps", "proportion_invariant", "entropy", "bollback",
          "pattern_entropy", "parsimony_rf", "unique_topologies",
          "difficulty", "error"]

# Pythia's own feature-CSV column name -> our canonical column name.
PMAP = {
    "num_taxa": "n_taxa", "num_sites": "n_sites", "num_patterns": "n_patterns",
    "num_sites/num_taxa": "sites_over_taxa",
    "num_patterns/num_taxa": "patterns_over_taxa",
    "num_patterns/num_sites": "patterns_over_sites",
    "proportion_gaps": "proportion_gaps",
    "proportion_invariant": "proportion_invariant",
    "entropy": "entropy", "bollback": "bollback",
    "pattern_entropy": "pattern_entropy",
    "avg_rfdist_parsimony": "parsimony_rf",
    # proportion in [0,1] -> stored as a percentage.
    "proportion_unique_topos_parsimony": "unique_topologies",
}


class _Timeout(Exception):
    pass


def _init(raxmlng, seed, label, timeout):
    global _RAXMLNG, _SEED, _LABEL, _TIMEOUT
    _RAXMLNG = pathlib.Path(raxmlng) if raxmlng else None
    _SEED, _LABEL, _TIMEOUT = seed, label, timeout
    if timeout > 0:
        signal.signal(signal.SIGALRM,
                      lambda *_: (_ for _ in ()).throw(_Timeout()))


def _score_one(f):
    import pandas as pd
    from pypythia.prediction import predict_difficulty
    p = pathlib.Path(f)
    row = {k: "" for k in FIELDS}
    row["file"], row["label"] = str(p), _LABEL
    try:
        if _TIMEOUT > 0:
            signal.alarm(_TIMEOUT)
        with tempfile.TemporaryDirectory() as td:
            prefix = pathlib.Path(td) / "r"
            kwargs = dict(msa_file=p, seed=_SEED, threads=1,
                          store_results=True, result_prefix=prefix,
                          log_info=False, plot_shap=False)
            if _RAXMLNG is not None:
                kwargs["raxmlng"] = _RAXMLNG
            predict_difficulty(**kwargs)
            fr = pd.read_csv(f"{prefix}.pythia.csv").iloc[0].to_dict()
        for src, dst in PMAP.items():
            if src in fr:
                val = fr[src]
                if dst == "unique_topologies":
                    val = float(val) * 100.0
                row[dst] = val
        row["difficulty"] = float(fr["difficulty"])
    except _Timeout:
        row["error"] = f"Timeout: >{_TIMEOUT}s"
    except Exception as e:  # noqa: BLE001 - record and continue
        row["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    finally:
        if _TIMEOUT > 0:
            signal.alarm(0)
    return row


def _already_done(out_path):
    done = set()
    if out_path.exists():
        with open(out_path, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("difficulty", "").strip():
                    done.add(r["file"])
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", required=True, help="glob for input MSA files")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--label", default="", help="corpus label written per row")
    ap.add_argument("--raxmlng", default=None,
                    help="path to the raxml-ng binary (default: found on $PATH)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes")
    ap.add_argument("--seed", type=int, default=0,
                    help="RAxML-NG parsimony seed (fixed for reproducibility)")
    ap.add_argument("--timeout", type=int, default=900,
                    help="per-MSA timeout in seconds (0 = none)")
    ap.add_argument("--maxtasksperchild", type=int, default=25)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_files = sorted(glob.glob(args.glob, recursive=True))
    if not all_files:
        sys.exit(f"No files matched: {args.glob}")
    done = _already_done(out_path)
    files = [f for f in all_files if f not in done]
    print(f"{len(all_files)} MSAs matched; {len(done)} already scored; "
          f"{len(files)} to do with {args.workers} worker(s).", flush=True)
    if not files:
        print("Nothing to do."); return

    new_file = not out_path.exists()
    fh = open(out_path, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    workers = max(1, min(args.workers, len(files)))
    done_n = n_err = 0
    with Pool(workers, initializer=_init,
              initargs=(args.raxmlng, args.seed, args.label, args.timeout),
              maxtasksperchild=args.maxtasksperchild) as pool:
        for row in pool.imap_unordered(_score_one, files, chunksize=2):
            writer.writerow(row)
            done_n += 1
            n_err += 1 if row["error"] else 0
            if done_n % 50 == 0 or done_n == len(files):
                fh.flush(); os.fsync(fh.fileno())
                print(f"  {done_n}/{len(files)}  (errors: {n_err})", flush=True)
    fh.close()
    print(f"Done. {done_n} processed, {n_err} errors. -> {out_path}")


if __name__ == "__main__":
    main()
