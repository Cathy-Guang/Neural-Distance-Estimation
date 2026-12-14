from __future__ import annotations

"""Newick tree parsing and pairwise distance extraction."""

from pathlib import Path

import numpy as np
from ete3 import Tree


def parse_tree(path: str | Path) -> Tree:
    """Parse a Newick tree file."""
    return Tree(str(path))


def compute_pairwise_distances(tree: Tree) -> tuple[list[str], np.ndarray]:
    """Compute pairwise distances between all leaf nodes.

    Args:
        tree: An ete3 Tree object.

    Returns:
        Tuple of (leaf_names, distance_matrix) where distance_matrix[i][j]
        is the tree path distance between leaf_names[i] and leaf_names[j].
    """
    leaves = sorted(tree.get_leaves(), key=lambda n: n.name)
    leaf_names = [leaf.name for leaf in leaves]
    n = len(leaves)
    dist_matrix = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        for j in range(i + 1, n):
            d = leaves[i].get_distance(leaves[j])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    return leaf_names, dist_matrix
