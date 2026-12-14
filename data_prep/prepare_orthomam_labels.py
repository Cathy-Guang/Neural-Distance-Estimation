#!/usr/bin/env python3
"""Prepare OrthoMaM IQ-TREE pseudo-labels for fine-tuning.

One-time preprocessing script that:
  1. Finds OrthoMaM subsampled FASTAs (from validate_real_data.py)
  2. Loads cached IQ-TREE distances (JSON) or runs IQ-TREE for uncached genes
  3. Converts distances to NPZ format (leaf_names + symmetric distance matrix)
  4. Creates 5-fold gene-level CV splits (deterministic, seed=42)
  5. Creates gene_manifest.json with per-gene metadata

Output directory structure:
    orthomam_finetune/
      iqtree_distances/    # NPZ files: leaf_names + distances (symmetric matrix)
      fold_splits.json     # 5-fold gene-level CV
      gene_manifest.json   # Per-gene metadata

Usage:
    python data_prep/prepare_orthomam_labels.py \
        --fasta-dir outputs/real_data_validation/orthomam_subsampled \
        --cache-dir outputs/real_data_validation/iqtree_cache/orthomam \
        --output-dir outputs/orthomam_finetune \
        --iqtree iqtree2 \
        --workers 16
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Pattern to extract gene_id and taxa count from filenames like "10042_n16.fasta"
_FILENAME_PATTERN = re.compile(r"^(\d+)_n(\d+)\.fasta$")


# ──────────────────────────────────────────────────────────────────────
# IQ-TREE distance parsing (self-contained to support ProcessPoolExecutor)
# ──────────────────────────────────────────────────────────────────────


def _parse_iqtree_mldist(mldist_path: Path) -> dict[tuple[str, str], float]:
    """Parse IQ-TREE .mldist file into sorted-key pairwise distance dict."""
    lines = mldist_path.read_text().strip().split("\n")
    n = int(lines[0].strip())
    names: list[str] = []
    matrix: list[list[float]] = []
    for line in lines[1 : n + 1]:
        parts = line.strip().split()
        names.append(parts[0])
        matrix.append([float(x) for x in parts[1:]])

    distances: dict[tuple[str, str], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            key = tuple(sorted([names[i], names[j]]))
            distances[key] = matrix[i][j]
    return distances


def _load_iqtree_cache_json(cache_file: Path) -> dict[tuple[str, str], float] | None:
    """Load cached IQ-TREE distances from JSON.

    Cache format (written by eval_real_data_multi.py):
        {"distances": {"name_a|||name_b": float, ...}, "tree_newick": str}
    """
    if not cache_file.exists():
        return None
    with open(cache_file) as f:
        data = json.load(f)
    distances: dict[tuple[str, str], float] = {}
    for key_str, d in data["distances"].items():
        a, b = key_str.split("|||")
        distances[tuple(sorted([a, b]))] = d
    return distances


def _run_iqtree_single(
    fasta_path: Path,
    iqtree_bin: str,
) -> dict[tuple[str, str], float] | None:
    """Run IQ-TREE on a single FASTA file and return pairwise distances.

    This function is designed to be called from ProcessPoolExecutor.
    It creates its own temp directory and cleans up after itself.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_fasta = Path(tmpdir) / "alignment.fasta"
        # Copy FASTA to tmpdir to avoid polluting the source directory
        tmp_fasta.write_text(fasta_path.read_text())

        try:
            subprocess.run(
                [
                    iqtree_bin,
                    "-s", str(tmp_fasta),
                    "-m", "GTR+G4",
                    "-fast",
                    "-T", "1",
                    "-quiet",
                    "--prefix", str(Path(tmpdir) / "iq"),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            mldist = Path(tmpdir) / "iq.mldist"
            if mldist.exists():
                return _parse_iqtree_mldist(mldist)
            return None
        except subprocess.TimeoutExpired:
            return None
        except Exception:
            return None


# ──────────────────────────────────────────────────────────────────────
# Distance dict -> NPZ conversion
# ──────────────────────────────────────────────────────────────────────


def _distances_to_npz(
    distances: dict[tuple[str, str], float],
    output_path: Path,
) -> int:
    """Convert pairwise distance dict to NPZ with symmetric matrix.

    Args:
        distances: Dict mapping (sorted name_a, name_b) -> float distance.
        output_path: Where to save the .npz file.

    Returns:
        Number of taxa (matrix dimension).
    """
    # Collect all unique leaf names and sort them for determinism
    name_set: set[str] = set()
    for a, b in distances:
        name_set.add(a)
        name_set.add(b)
    names = sorted(name_set)
    n = len(names)
    name_to_idx = {name: i for i, name in enumerate(names)}

    # Build symmetric distance matrix
    dist_matrix = np.zeros((n, n), dtype=np.float64)
    for (a, b), d in distances.items():
        i, j = name_to_idx[a], name_to_idx[b]
        dist_matrix[i, j] = d
        dist_matrix[j, i] = d

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        leaf_names=np.array(names),
        distances=dist_matrix,
    )
    return n


# ──────────────────────────────────────────────────────────────────────
# Fold splitting
# ──────────────────────────────────────────────────────────────────────


def _create_fold_splits(
    gene_ids: list[str],
    n_folds: int = 5,
    seed: int = 42,
) -> list[list[str]]:
    """Create deterministic gene-level CV splits.

    Sorts gene IDs, then distributes them round-robin into folds.
    This ensures deterministic assignment regardless of discovery order.

    Args:
        gene_ids: List of unique gene ID strings.
        n_folds: Number of CV folds.
        seed: Random seed (used for shuffling before assignment).

    Returns:
        List of n_folds lists, each containing gene IDs for that fold.
    """
    import random

    sorted_ids = sorted(gene_ids)
    rng = random.Random(seed)
    rng.shuffle(sorted_ids)

    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for i, gene_id in enumerate(sorted_ids):
        folds[i % n_folds].append(gene_id)

    # Sort within each fold for readability
    for fold in folds:
        fold.sort()

    return folds


# ──────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────


def prepare_labels(
    fasta_dir: Path,
    cache_dir: Path | None,
    output_dir: Path,
    iqtree_bin: str,
    max_workers: int = 16,
) -> None:
    """Main entry point: convert OrthoMaM FASTAs + IQ-TREE distances to NPZ.

    Args:
        fasta_dir: Directory containing subsampled FASTAs ({gene_id}_n{size}.fasta).
        cache_dir: Directory with cached IQ-TREE JSON files ({stem}.json).
            If None, all genes will be run through IQ-TREE.
        output_dir: Root output directory for the fine-tuning data.
        iqtree_bin: Path to iqtree2 binary.
        max_workers: Number of parallel IQ-TREE processes for uncached genes.
    """
    # Discover all FASTA files and parse their metadata
    fastas = sorted(fasta_dir.glob("*.fasta"))
    if not fastas:
        logger.error(f"No FASTA files found in {fasta_dir}")
        sys.exit(1)
    logger.info(f"Found {len(fastas)} FASTA files in {fasta_dir}")

    npz_dir = output_dir / "iqtree_distances"
    npz_dir.mkdir(parents=True, exist_ok=True)

    # Track metadata per gene file
    gene_manifest: list[dict] = []
    gene_ids_seen: set[str] = set()
    n_from_cache = 0
    n_from_iqtree = 0
    n_failed = 0

    # ── Phase A: Process cached genes ──
    uncached_fastas: list[Path] = []

    for fasta_path in fastas:
        m = _FILENAME_PATTERN.match(fasta_path.name)
        if m is None:
            logger.warning(f"Skipping non-matching filename: {fasta_path.name}")
            continue

        gene_id = m.group(1)
        n_taxa = int(m.group(2))
        stem = fasta_path.stem  # e.g., "10042_n16"
        npz_path = npz_dir / f"{stem}.npz"

        # Already processed in a previous run?
        if npz_path.exists():
            data = np.load(npz_path, allow_pickle=True)
            n = len(data["leaf_names"])
            n_pairs = n * (n - 1) // 2
            gene_manifest.append({
                "gene_id": gene_id,
                "n_taxa": n_taxa,
                "stem": stem,
                "n_pairs": n_pairs,
                "source": "existing_npz",
            })
            gene_ids_seen.add(gene_id)
            n_from_cache += 1
            continue

        # Try loading from IQ-TREE JSON cache
        distances = None
        if cache_dir is not None:
            cache_file = cache_dir / f"{stem}.json"
            distances = _load_iqtree_cache_json(cache_file)

        if distances is not None:
            n = _distances_to_npz(distances, npz_path)
            n_pairs = n * (n - 1) // 2
            gene_manifest.append({
                "gene_id": gene_id,
                "n_taxa": n_taxa,
                "stem": stem,
                "n_pairs": n_pairs,
                "source": "iqtree_cache",
            })
            gene_ids_seen.add(gene_id)
            n_from_cache += 1
            logger.debug(f"Converted cache -> NPZ: {stem} ({n} taxa, {n_pairs} pairs)")
        else:
            uncached_fastas.append(fasta_path)

    logger.info(
        f"Phase A complete: {n_from_cache} from cache/existing, "
        f"{len(uncached_fastas)} need IQ-TREE"
    )

    # ── Phase B: Run IQ-TREE on uncached genes (parallelized) ──
    if uncached_fastas:
        logger.info(
            f"Running IQ-TREE on {len(uncached_fastas)} files "
            f"with {max_workers} workers..."
        )

        # Map futures back to their fasta paths
        future_to_path: dict = {}
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for fasta_path in uncached_fastas:
                future = executor.submit(
                    _run_iqtree_single, fasta_path, iqtree_bin
                )
                future_to_path[future] = fasta_path

            done_count = 0
            for future in as_completed(future_to_path):
                fasta_path = future_to_path[future]
                m = _FILENAME_PATTERN.match(fasta_path.name)
                gene_id = m.group(1)
                n_taxa = int(m.group(2))
                stem = fasta_path.stem

                done_count += 1
                if done_count % 50 == 0:
                    logger.info(
                        f"  IQ-TREE progress: {done_count}/{len(uncached_fastas)}"
                    )

                try:
                    distances = future.result()
                except Exception as e:
                    logger.warning(f"IQ-TREE failed for {stem}: {e}")
                    n_failed += 1
                    continue

                if distances is None:
                    logger.warning(f"IQ-TREE returned no distances for {stem}")
                    n_failed += 1
                    continue

                npz_path = npz_dir / f"{stem}.npz"
                n = _distances_to_npz(distances, npz_path)
                n_pairs = n * (n - 1) // 2
                gene_manifest.append({
                    "gene_id": gene_id,
                    "n_taxa": n_taxa,
                    "stem": stem,
                    "n_pairs": n_pairs,
                    "source": "iqtree_run",
                })
                gene_ids_seen.add(gene_id)
                n_from_iqtree += 1

        logger.info(
            f"Phase B complete: {n_from_iqtree} from IQ-TREE, {n_failed} failed"
        )

    # ── Phase C: Create fold splits ──
    unique_gene_ids = sorted(gene_ids_seen)
    logger.info(f"Total unique genes: {len(unique_gene_ids)}")

    folds = _create_fold_splits(unique_gene_ids, n_folds=5, seed=42)

    fold_splits_path = output_dir / "fold_splits.json"
    with open(fold_splits_path, "w") as f:
        json.dump(folds, f, indent=2)
    logger.info(f"Wrote 5-fold splits to {fold_splits_path}")

    for i, fold in enumerate(folds):
        logger.info(f"  Fold {i}: {len(fold)} genes")

    # ── Phase D: Create gene manifest ──
    # Sort manifest by stem for deterministic output
    gene_manifest.sort(key=lambda x: x["stem"])

    # Add fold assignment to each entry
    gene_to_fold: dict[str, int] = {}
    for fold_idx, fold_genes in enumerate(folds):
        for gene_id in fold_genes:
            gene_to_fold[gene_id] = fold_idx
    for entry in gene_manifest:
        entry["fold"] = gene_to_fold.get(entry["gene_id"], -1)

    manifest_path = output_dir / "gene_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(gene_manifest, f, indent=2)

    total_pairs = sum(e["n_pairs"] for e in gene_manifest)
    logger.info(
        f"Wrote gene manifest to {manifest_path}: "
        f"{len(gene_manifest)} entries, {total_pairs} total pairs"
    )

    # ── Summary ──
    logger.info("=" * 60)
    logger.info("PREPARATION SUMMARY")
    logger.info(f"  FASTA source:      {fasta_dir}")
    logger.info(f"  Output:            {output_dir}")
    logger.info(f"  NPZ files:         {len(gene_manifest)}")
    logger.info(f"  Unique genes:      {len(unique_gene_ids)}")
    logger.info(f"  Total pairs:       {total_pairs}")
    logger.info(f"  From cache:        {n_from_cache}")
    logger.info(f"  From IQ-TREE:      {n_from_iqtree}")
    logger.info(f"  Failed:            {n_failed}")
    logger.info(f"  Fold splits:       {[len(f) for f in folds]}")
    logger.info("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare OrthoMaM IQ-TREE pseudo-labels for fine-tuning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--fasta-dir",
        type=Path,
        required=True,
        help=(
            "Directory with subsampled OrthoMaM FASTAs "
            "(e.g., outputs/real_data_validation/orthomam_subsampled)"
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            "Directory with cached IQ-TREE JSON files "
            "(e.g., outputs/real_data_validation/iqtree_cache/orthomam). "
            "If provided, cached distances are converted directly to NPZ "
            "without re-running IQ-TREE."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/orthomam_finetune"),
        help="Root output directory (default: outputs/orthomam_finetune)",
    )
    parser.add_argument(
        "--iqtree",
        type=str,
        default="iqtree2",
        help="Path to iqtree2 binary (default: iqtree2)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of parallel IQ-TREE processes (default: 16)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    prepare_labels(
        fasta_dir=args.fasta_dir,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        iqtree_bin=args.iqtree,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
