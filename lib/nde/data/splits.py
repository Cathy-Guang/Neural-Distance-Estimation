from __future__ import annotations

"""Deterministic train/val/test splits by tree ID."""

import json
import random
from pathlib import Path


def get_split_tree_ids(
    data_dir: str | Path,
    seed: int = 42,
    train_ratio: float = 4 / 6,
    val_ratio: float = 1 / 6,
) -> dict[str, list[str]]:
    """Split tree IDs into train/val/test sets.

    Uses 4000/1000/1000 split by default (for 6000 trees).
    Falls back to ratio-based split for other sizes.
    """
    data_dir = Path(data_dir)
    tree_ids = sorted(
        d.name for d in data_dir.iterdir()
        if d.is_dir() and d.name.startswith("tree_")
    )

    rng = random.Random(seed)
    rng.shuffle(tree_ids)

    n = len(tree_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    return {
        "train": tree_ids[:n_train],
        "val": tree_ids[n_train:n_train + n_val],
        "test": tree_ids[n_train + n_val:],
    }


def save_splits(splits: dict[str, list[str]], path: str | Path) -> None:
    """Save splits to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits, f, indent=2)


def load_splits(path: str | Path) -> dict[str, list[str]]:
    """Load splits from JSON."""
    with open(path) as f:
        return json.load(f)
