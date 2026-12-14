#!/usr/bin/env python3
"""Codon-model counterpart of the existing nucleotide "shared corpus" simulation.

Reuses the true tree topologies in data/simulation_data/tree_<ID>/
tree_best.newick (originally simulated under a per-tree-random nucleotide
GTR+F+I+G4 model via AliSim) and simulates a parallel MSA under a codon model
(GY+F3X4+G4) instead, using the same IQ-TREE AliSim tool.

Key AliSim gotchas this script works around (see the plan doc for citations):
  - --seqtype CODON must be given explicitly.
  - -m GY{omega,kappa}+... takes params in that order (omega first), the
    opposite of what you'd guess.
  - --length is a NUCLEOTIDE count and must be divisible by 3 (not a codon
    count) -- each replicate's original --length (read from its msa.log) is
    rounded to the nearest multiple of 3.
  - Codon-model branch lengths are substitutions per CODON site, ~3x
    nucleotide-model branch lengths for the same divergence (documented at
    https://iqtree.github.io/doc/Substitution-Models) -- tree_best.newick is
    scaled by --branch-scale (default 3.0) before simulation, not reused as-is.

Output layout mirrors the existing corpus, under new parallel directories so
nothing existing is touched:
  data/simulation_data_codon/tree_<ID>/
      tree_best.codon_scaled.newick
      msa_<N>/msa.fasta
  data/cache_filtered_2.0_codon/tree_<ID>/msa_<N>_g0.npz
      (leaf_names, distances, source_msa_id -- same keys as the existing cache)

Usage:
    python simulation/simulate_codon_alisim.py \
        --data-dir data/simulation_data \
        --splits-json data/cache_filtered_2.0/splits.json \
        --split test \
        --out-dir data/simulation_data_codon \
        --cache-out-dir data/cache_filtered_2.0_codon \
        --n-workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

IQTREE_DEFAULT = os.environ.get(
    "IQTREE_BIN",
    str(Path(__file__).resolve().parents[3] / "toolbins"
        / "iqtree-2.3.6-Linux-intel" / "bin" / "iqtree2"),
)

BRANCH_LEN_RE = re.compile(r":([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
LENGTH_RE = re.compile(r"--length\s+(\d+)")


def scale_newick(newick: str, scale: float) -> str:
    def _scale(m: re.Match) -> str:
        return f":{float(m.group(1)) * scale:.10f}"
    return BRANCH_LEN_RE.sub(_scale, newick)


def round_to_multiple_of_3(n: int) -> int:
    r = n % 3
    if r == 0:
        return n
    # round to the nearest multiple of 3, never down to 0
    down, up = n - r, n - r + 3
    return down if (n - down) <= (up - n) and down > 0 else up


def read_original_length(msa_log_path: Path) -> int:
    text = msa_log_path.read_text()
    m = LENGTH_RE.search(text)
    if not m:
        raise ValueError(f"could not find --length in {msa_log_path}")
    return int(m.group(1))


def tree_path_distances(newick: str):
    """Sorted leaf names + (n x n) tree-path distance matrix.

    Pure-Python, no ete3/dendropy dependency: parses the Newick string into
    a minimal node tree and sums branch lengths along each leaf-to-root path.
    """
    class Node:
        __slots__ = ("name", "dist", "children", "parent")

        def __init__(self):
            self.name = None
            self.dist = 0.0
            self.children = []
            self.parent = None

    s = newick.strip().rstrip(";")
    pos = 0

    def parse_node(parent):
        nonlocal pos
        node = Node()
        node.parent = parent
        if s[pos] == "(":
            pos += 1
            while True:
                child = parse_node(node)
                node.children.append(child)
                if s[pos] == ",":
                    pos += 1
                    continue
                if s[pos] == ")":
                    pos += 1
                    break
            # optional internal node label right after ')'
            m = re.match(r"[^:,();]*", s[pos:])
            pos += m.end()
        else:
            m = re.match(r"[^:,();]*", s[pos:])
            node.name = m.group(0)
            pos += m.end()
        if pos < len(s) and s[pos] == ":":
            pos += 1
            m = re.match(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s[pos:])
            node.dist = float(m.group(0))
            pos += m.end()
        return node

    root = parse_node(None)

    leaves = []

    def collect(node):
        if not node.children:
            leaves.append(node)
        for c in node.children:
            collect(c)

    collect(root)
    leaves.sort(key=lambda n: n.name)
    names = [n.name for n in leaves]

    def path_to_root(node):
        d = {}
        dist = 0.0
        cur = node
        while cur is not None:
            d[id(cur)] = dist
            dist += cur.dist
            cur = cur.parent
        return d

    paths = [path_to_root(n) for n in leaves]
    n = len(leaves)
    import numpy as np
    D = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            common = set(paths[i]) & set(paths[j])
            d = min(paths[i][k] + paths[j][k] for k in common)
            D[i, j] = D[j, i] = d
    return names, D


def draw_omega_kappa(rng: random.Random, omega_range, kappa_range):
    omega = rng.uniform(*omega_range)
    kappa = rng.uniform(*kappa_range)
    return omega, kappa


def run_one_tree(args_tuple) -> dict:
    (tree_id, data_dir, out_dir, cache_out_dir, iqtree_bin, branch_scale,
     omega_range, kappa_range, base_seed, force) = args_tuple

    tree_dir = data_dir / tree_id
    orig_newick_path = tree_dir / "tree_best.newick"
    if not orig_newick_path.exists():
        return {"tree_id": tree_id, "status": "missing_tree"}

    out_tree_dir = out_dir / tree_id
    out_tree_dir.mkdir(parents=True, exist_ok=True)
    cache_tree_dir = cache_out_dir / tree_id
    cache_tree_dir.mkdir(parents=True, exist_ok=True)

    orig_newick = orig_newick_path.read_text().strip()
    scaled_newick = scale_newick(orig_newick, branch_scale)
    scaled_tree_path = out_tree_dir / "tree_best.codon_scaled.newick"
    scaled_tree_path.write_text(scaled_newick + "\n")

    rng = random.Random(f"{base_seed}:{tree_id}")
    omega, kappa = draw_omega_kappa(rng, omega_range, kappa_range)
    leaf_names, dist_matrix = tree_path_distances(scaled_newick)

    replicate_results = []
    for rep in range(5):
        msa_dir = tree_dir / f"msa_{rep}"
        msa_log = msa_dir / "msa.log"
        out_msa_dir = out_tree_dir / f"msa_{rep}"
        out_prefix = out_msa_dir / "msa"
        out_fasta = out_msa_dir / "msa.fasta"
        cache_npz = cache_tree_dir / f"msa_{rep}_g0.npz"

        if not force and out_fasta.exists() and cache_npz.exists():
            replicate_results.append({"rep": rep, "status": "cached"})
            continue

        if not msa_log.exists():
            replicate_results.append({"rep": rep, "status": "missing_msa_log"})
            continue

        orig_length = read_original_length(msa_log)
        length = round_to_multiple_of_3(orig_length)
        seed = rng.randint(1, 2**31 - 1)

        out_msa_dir.mkdir(parents=True, exist_ok=True)
        for f in out_msa_dir.glob("msa.*"):
            f.unlink()

        cmd = [
            iqtree_bin, "--alisim", str(out_prefix),
            "-t", str(scaled_tree_path),
            "-m", f"GY{{{omega},{kappa}}}+F3X4+G4",
            "--seqtype", "CODON",
            "--length", str(length),
            "--seed", str(seed),
            "-af", "fasta",
            "--write-all",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        alisim_fa = out_msa_dir / "msa.fa"
        if res.returncode != 0 or not alisim_fa.exists():
            replicate_results.append({
                "rep": rep, "status": "alisim_failed",
                "stderr": res.stderr[-300:],
            })
            continue
        alisim_fa.rename(out_fasta)

        import numpy as np
        np.savez(cache_npz, leaf_names=np.array(leaf_names, dtype=object),
                 distances=dist_matrix, source_msa_id=rep)
        replicate_results.append({
            "rep": rep, "status": "ok", "length_nt": length,
            "seed": seed,
        })

    return {
        "tree_id": tree_id, "status": "done",
        "omega": omega, "kappa": kappa, "branch_scale": branch_scale,
        "replicates": replicate_results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True,
                   help="existing simulation_data dir (source tree_best.newick + msa.log files)")
    p.add_argument("--splits-json", default=None,
                   help="cache_filtered_2.0/splits.json; used with --split to pick trees")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--tree-ids", nargs="*", default=None,
                   help="explicit tree_<ID> list, overrides --splits-json/--split")
    p.add_argument("--exclude-tree-ids", nargs="*", default=(),
                   help="tree_<ID>s to skip -- e.g. source trees with known-corrupt "
                        "original msa.fasta/msa.log (missing taxa, empty headers)")
    p.add_argument("--out-dir", required=True, help="output simulation_data_codon dir")
    p.add_argument("--cache-out-dir", required=True, help="output cache_filtered_2.0_codon dir")
    p.add_argument("--iqtree-bin", default=IQTREE_DEFAULT)
    p.add_argument("--branch-scale", type=float, default=3.0,
                   help="DNA->codon branch-length conversion factor (see plan doc)")
    p.add_argument("--omega-range", type=float, nargs=2, default=(0.05, 0.5),
                   metavar=("LOW", "HIGH"))
    p.add_argument("--kappa-range", type=float, nargs=2, default=(2.0, 5.0),
                   metavar=("LOW", "HIGH"))
    p.add_argument("--seed", type=int, default=42, help="base seed for per-tree RNG draws")
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    cache_out_dir = Path(args.cache_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_out_dir.mkdir(parents=True, exist_ok=True)

    if args.tree_ids:
        tree_ids = args.tree_ids
    else:
        if not args.splits_json:
            raise SystemExit("need --tree-ids or --splits-json")
        with open(args.splits_json) as f:
            splits = json.load(f)
        tree_ids = splits[args.split]

    if args.exclude_tree_ids:
        before = len(tree_ids)
        tree_ids = [t for t in tree_ids if t not in set(args.exclude_tree_ids)]
        print(f"Excluded {before - len(tree_ids)}/{before} trees: {args.exclude_tree_ids}")

    print(f"Simulating codon-model MSAs for {len(tree_ids)} trees "
          f"({args.split if not args.tree_ids else 'explicit list'}) -> {out_dir}")
    print(f"iqtree: {args.iqtree_bin}")
    print(f"branch-scale={args.branch_scale} omega~U{tuple(args.omega_range)} "
          f"kappa~U{tuple(args.kappa_range)}")

    tasks = [
        (tid, data_dir, out_dir, cache_out_dir, args.iqtree_bin, args.branch_scale,
         tuple(args.omega_range), tuple(args.kappa_range), args.seed, args.force)
        for tid in tree_ids
    ]

    manifest = {}
    n_ok = n_fail = 0
    with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
        futs = {ex.submit(run_one_tree, t): t[0] for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            tree_id = futs[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"tree_id": tree_id, "status": f"exception: {e}"}
            manifest[tree_id] = r
            reps = r.get("replicates", [])
            ok_reps = sum(1 for x in reps if x.get("status") in ("ok", "cached"))
            if r.get("status") == "done" and ok_reps == len(reps) and reps:
                n_ok += 1
            else:
                n_fail += 1
                print(f"  ISSUE {tree_id}: {r.get('status')} "
                      f"({ok_reps}/{len(reps)} replicates ok)")
            if i % 10 == 0 or i == len(tasks):
                print(f"  [{i}/{len(tasks)}] trees_ok={n_ok} trees_with_issues={n_fail}")

    manifest_path = out_dir / "_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDone. trees_ok={n_ok}, trees_with_issues={n_fail}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
