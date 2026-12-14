#!/usr/bin/env python3
"""Create a mixed dataset by symlinking baseline + long-branch data.

Supports multiple long-branch sources. V2: handles the double-nested
srh_none/srh_none path from cluster generation.

Usage:
    python simulation/create_mixed_dataset_v2.py \
        --baseline outputs/data/srh_generated/srh_none \
        --long-branch outputs/data/long_branches_5k/srh_none/srh_none \
        --output outputs/data/mixed_10k_5klb/srh_none \
        --n-baseline 10000 --seed 42
"""
from __future__ import annotations

import argparse
import os
import random
import re
from pathlib import Path

_FILE_PATTERN = re.compile(r"^tree_(\d+)_(msa_\d+\..+)$")


def get_tree_ids(data_root: Path) -> list[int]:
    dist_dir = data_root / "distances"
    tree_ids = set()
    for p in dist_dir.iterdir():
        m = _FILE_PATTERN.match(p.name)
        if m:
            tree_ids.add(int(m.group(1)))
    return sorted(tree_ids)


def symlink_trees(
    src_root: Path,
    dst_root: Path,
    src_tree_ids: set[int],
    dst_offset: int = 0,
) -> int:
    n_linked = 0
    for subdir in ["distances", "sequences", "trees", "ancestors"]:
        src_dir = src_root / subdir
        dst_dir = dst_root / subdir
        if not src_dir.exists():
            continue
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in src_dir.iterdir():
            m = _FILE_PATTERN.match(f.name)
            if m is None:
                continue
            tree_id = int(m.group(1))
            if tree_id not in src_tree_ids:
                continue
            suffix = m.group(2)
            new_tree_id = tree_id + dst_offset
            new_name = f"tree_{new_tree_id}_{suffix}"
            dst_path = dst_dir / new_name
            if not dst_path.exists():
                os.symlink(f.resolve(), dst_path)
                n_linked += 1
    return n_linked


def main():
    parser = argparse.ArgumentParser(description="Create mixed dataset via symlinks (v2)")
    parser.add_argument("--baseline", type=str, required=True)
    parser.add_argument("--long-branch", type=str, required=True,
                        help="Can be comma-separated for multiple sources")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--n-baseline", type=int, default=2500)
    parser.add_argument("--n-long-branch", type=int, default=0,
                        help="Max LB trees per source (0 = use all)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    baseline_root = Path(args.baseline)
    out_root = Path(args.output)
    lb_roots = [Path(p.strip()) for p in args.long_branch.split(",")]

    # Get baseline tree IDs
    baseline_ids = get_tree_ids(baseline_root)
    print(f"Baseline: {len(baseline_ids)} trees")

    # Sample baseline
    rng = random.Random(args.seed)
    sampled = sorted(rng.sample(baseline_ids, min(args.n_baseline, len(baseline_ids))))
    sampled_set = set(sampled)
    print(f"Sampled {len(sampled)} baseline trees")

    out_root.mkdir(parents=True, exist_ok=True)

    # Link baseline
    print("Linking baseline trees...")
    n1 = symlink_trees(baseline_root, out_root, sampled_set, dst_offset=0)
    print(f"Linked {n1} baseline files")

    # Link each long-branch source with increasing offsets
    offset = max(baseline_ids) + 1
    total_lb = 0
    for lb_root in lb_roots:
        lb_ids = get_tree_ids(lb_root)
        if args.n_long_branch > 0 and len(lb_ids) > args.n_long_branch:
            lb_ids = sorted(rng.sample(lb_ids, args.n_long_branch))
        lb_set = set(lb_ids)
        print(f"Linking {len(lb_ids)} long-branch trees from {lb_root} (offset={offset})...")
        n = symlink_trees(lb_root, out_root, lb_set, dst_offset=offset)
        print(f"  Linked {n} files")
        total_lb += n
        offset += max(lb_ids) + 1

    print(f"\nTotal: {n1 + total_lb} files in {out_root}")


if __name__ == "__main__":
    main()
