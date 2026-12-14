from __future__ import annotations

"""Neighbor-joining tree reconstruction from distance matrices."""

import numpy as np
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
from Bio import Phylo
import io


def neighbor_joining(leaf_names: list[str], dist_matrix: np.ndarray) -> str:
    """Reconstruct a tree using neighbor-joining.

    Args:
        leaf_names: Names of the leaves.
        dist_matrix: Symmetric distance matrix [N, N].

    Returns:
        Newick string of the reconstructed tree.
    """
    n = len(leaf_names)
    # BioPython expects a lower-triangular matrix as list of lists
    lower_tri = []
    for i in range(n):
        row = [float(dist_matrix[i, j]) for j in range(i + 1)]
        lower_tri.append(row)

    dm = DistanceMatrix(names=leaf_names, matrix=lower_tri)
    constructor = DistanceTreeConstructor()
    tree = constructor.nj(dm)

    # Convert to Newick string
    buf = io.StringIO()
    Phylo.write(tree, buf, "newick")
    return buf.getvalue().strip()
