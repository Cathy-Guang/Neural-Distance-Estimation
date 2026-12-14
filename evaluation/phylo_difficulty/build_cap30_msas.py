#!/usr/bin/env python
"""Reconstruct the size-matched (<=30-taxon) simulated test alignments.

Pythia difficulty rises with the number of taxa, so a fair comparison between
the (large) simulated test trees and the (<=30-taxon) real alignments requires
scoring the simulated data under the same >=30-taxon subsampling protocol used
for the Phyloformer-matched distance evaluation in the main paper.

This script rebuilds each subsampled alignment deterministically from the
published cap-30 pair list: for every (tree_id, msa_id) it selects exactly the
taxa that appear in that unit's pairs, extracts their rows from the full
simulated alignment, and drops columns that became all-gap as a result of
subsampling (so the sub-alignment is comparable to the natively-small real
alignments, not padded with subsampling-artifact invariant/gap columns).

Inputs
  --pairs   sim_test_pairs_cap30_131k.csv.gz  (columns: tree_id, msa_id,
            leaf_i, leaf_j, true_distance, n_taxa_used, n_taxa_full)
  --sim-root  root of the full simulated corpus, laid out as
              <sim-root>/<tree_id>/msa_<msa_id>/msa.fasta
Output
  --out     directory receiving one FASTA per unit: <tree_id>_msa_<msa_id>.fasta
"""
import argparse
import os
import pathlib

import pandas as pd

GAP_CHARS = "-.?"


def read_fasta(path):
    names, seqs, cur = [], [], []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur)); cur = []
                names.append(line[1:].strip())
            else:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return names, seqs


def drop_allgap_columns(rows):
    if not rows:
        return rows
    if len({len(r) for r in rows}) != 1:
        raise ValueError("ragged alignment (unequal sequence lengths)")
    L = len(rows[0])
    keep = [i for i in range(L) if any(r[i] not in GAP_CHARS for r in rows)]
    if len(keep) == L:
        return rows
    return ["".join(r[i] for i in keep) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--sim-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.pairs)
    n_written = n_small = n_ragged = n_missing = 0
    for (tid, mid), grp in df.groupby(["tree_id", "msa_id"]):
        leaves = set(grp.leaf_i) | set(grp.leaf_j)
        src = pathlib.Path(args.sim_root) / str(tid) / f"msa_{mid}" / "msa.fasta"
        if not src.exists():
            n_missing += 1; continue
        names, seqs = read_fasta(src)
        sel = [(nm, sq) for nm, sq in zip(names, seqs) if nm in leaves]
        if len(sel) < 4:                       # too few taxa to be meaningful
            n_small += 1; continue
        try:
            cols = drop_allgap_columns([sq for _, sq in sel])
        except ValueError:                     # corrupt/ragged source alignment
            n_ragged += 1; continue
        out = pathlib.Path(args.out) / f"{tid}_msa_{mid}.fasta"
        with open(out, "w") as fh:
            for (nm, _), sq in zip(sel, cols):
                fh.write(f">{nm}\n{sq}\n")
        n_written += 1

    print(f"wrote {n_written} cap-30 FASTAs to {args.out}/ "
          f"(skipped {n_small} with <4 taxa, {n_ragged} ragged/corrupt source, "
          f"{n_missing} missing source)")


if __name__ == "__main__":
    main()
