#!/usr/bin/env python3
"""Subsample 1KITE insect alignments for neural distance evaluation.

1KITE alignments have ~137 taxa each. We subsample to 8-20 taxa
to match the model's training distribution.
"""
import os
import sys
import numpy as np
from pathlib import Path


def parse_fasta(fpath):
    seqs = {}
    name = None
    parts = []
    with open(fpath) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(parts)
                # Header format: >EOG5W0VW7|DPULE_2010beta3|Anurida_maritima|s6802_L_38427_0-179
                raw = line[1:].split("|")
                if len(raw) >= 3:
                    name = raw[2].replace(" ", "_")  # Species name
                else:
                    name = line[1:].split()[0]
                parts = []
            elif name is not None:
                parts.append(line.upper())
    if name is not None:
        seqs[name] = "".join(parts)
    return seqs


def main():
    input_dir = Path(os.path.expanduser(
        "~/neural-distance-estimation/outputs/real_data_validation/"
        "onekite_raw/Supplementary_Archive_2/nt_final_alignments"
    ))
    output_dir = Path(os.path.expanduser(
        "~/neural-distance-estimation/outputs/real_data_validation/"
        "onekite_subsampled"
    ))
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(42)
    fas_files = sorted(input_dir.glob("*.fas"))
    print(f"Found {len(fas_files)} .fas files")

    # Randomly pick 50 genes
    chosen_idx = rng.choice(len(fas_files), size=min(50, len(fas_files)), replace=False)
    chosen_files = [fas_files[i] for i in sorted(chosen_idx)]

    valid_chars = set("ACGTN-")
    subsample_sizes = [8, 12, 16, 20]
    n_written = 0

    for fpath in chosen_files:
        seqs = parse_fasta(fpath)
        if len(seqs) < 8:
            continue

        # Check alignment
        lengths = set(len(s) for s in seqs.values())
        if len(lengths) != 1:
            continue
        aln_len = lengths.pop()
        if aln_len < 100 or aln_len > 5000:
            continue

        # Filter sequences: DNA, not too gappy
        good_names = []
        for name, seq in seqs.items():
            if not set(seq).issubset(valid_chars):
                continue
            gap_frac = seq.count("-") / len(seq)
            n_frac = seq.count("N") / len(seq)
            if gap_frac < 0.3 and n_frac < 0.1:
                good_names.append(name)

        if len(good_names) < 8:
            continue

        gene_id = fpath.stem.split(".")[0]  # e.g., EOG5W0VW7

        for sz in subsample_sizes:
            if len(good_names) < sz:
                continue
            chosen = rng.choice(good_names, size=sz, replace=False)
            out_path = output_dir / f"{gene_id}_n{sz}.fasta"
            with open(out_path, "w") as f:
                for nm in chosen:
                    f.write(f">{nm}\n{seqs[nm]}\n")
            n_written += 1

    print(f"Wrote {n_written} subsampled alignments to {output_dir}")


if __name__ == "__main__":
    main()
