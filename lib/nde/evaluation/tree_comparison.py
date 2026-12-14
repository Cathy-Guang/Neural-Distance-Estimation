"""Tree comparison using Robinson-Foulds distance."""

from ete3 import Tree


def robinson_foulds(tree1_newick: str, tree2_newick: str) -> dict:
    """Compute Robinson-Foulds distance between two trees.

    Args:
        tree1_newick: Newick string for first tree.
        tree2_newick: Newick string for second tree.

    Returns:
        Dict with rf (raw RF distance), max_rf, and normalized_rf.
    """
    # format=1 supports internal node names with branch lengths,
    # which both NJ trees (Inner*) and ground truth treefiles use.
    t1 = Tree(tree1_newick, format=1)
    t2 = Tree(tree2_newick, format=1)

    # Unroot if rooted to make comparison fair
    if len(t1.children) == 2:
        t1.unroot()
    if len(t2.children) == 2:
        t2.unroot()

    result = t1.robinson_foulds(t2, unrooted_trees=True)
    rf, max_rf = result[0], result[1]

    normalized = rf / max_rf if max_rf > 0 else 0.0

    return {
        "rf": int(rf),
        "max_rf": int(max_rf),
        "normalized_rf": float(normalized),
    }
