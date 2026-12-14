from __future__ import annotations

"""Distance matrix caching to .npz files."""

import logging
from pathlib import Path

import numpy as np

from nde.data.tree import parse_tree, compute_pairwise_distances

logger = logging.getLogger(__name__)


def cache_distances(data_dir: str | Path, cache_dir: str | Path) -> None:
    """Pre-compute and cache pairwise distances for all trees and MSAs.

    Reads each msa.full.treefile, computes pairwise leaf distances,
    and saves as .npz files.
    """
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    tree_dirs = sorted(d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("tree_"))
    logger.info(f"Caching distances for {len(tree_dirs)} trees")

    for tree_dir in tree_dirs:
        tree_id = tree_dir.name
        for msa_idx in range(5):
            msa_dir = tree_dir / f"msa_{msa_idx}"
            treefile = msa_dir / "msa.full.treefile"
            if not treefile.exists():
                logger.warning(f"Missing treefile: {treefile}")
                continue

            out_path = cache_dir / tree_id / f"msa_{msa_idx}.npz"
            if out_path.exists():
                continue

            out_path.parent.mkdir(parents=True, exist_ok=True)
            tree = parse_tree(treefile)
            leaf_names, dist_matrix = compute_pairwise_distances(tree)
            np.savez_compressed(
                out_path,
                leaf_names=np.array(leaf_names),
                distances=dist_matrix,
            )

        logger.debug(f"Cached {tree_id}")


def load_distances(cache_dir: str | Path, tree_id: str, msa_id: int | str) -> tuple[list[str], np.ndarray]:
    """Load cached pairwise distances.

    Args:
        cache_dir: Root cache directory.
        tree_id: Tree identifier.
        msa_id: MSA identifier. An int is interpreted as ``msa_{N}.npz``;
            a string is used directly as the file stem (e.g. ``msa_0_g1``).

    Returns:
        Tuple of (leaf_names, distance_matrix).
    """
    stem = f"msa_{msa_id}" if isinstance(msa_id, int) else str(msa_id)
    path = Path(cache_dir) / tree_id / f"{stem}.npz"
    data = np.load(path)
    return data["leaf_names"].tolist(), data["distances"]
