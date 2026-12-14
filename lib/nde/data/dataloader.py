from __future__ import annotations

"""Collate function and DataLoader factory."""

import logging

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler
from torch.utils.data.distributed import DistributedSampler

logger = logging.getLogger(__name__)


def collate_fn(batch: list[dict]) -> dict:
    """Pad sequences to batch max length and stack into tensors.

    Returns a dict with:
        seq_a: [B, L_max] padded token indices
        seq_b: [B, L_max] padded token indices
        lengths_a: [B] original lengths
        lengths_b: [B] original lengths
        distances: [B] target distances
        metadata: list of dicts with tree_id, msa_id, name_a, name_b
    """
    tokens_a = [item["tokens_a"] for item in batch]
    tokens_b = [item["tokens_b"] for item in batch]

    # Pad to max length in batch (pad_value=0 corresponds to <PAD>)
    seq_a = pad_sequence(tokens_a, batch_first=True, padding_value=0)
    seq_b = pad_sequence(tokens_b, batch_first=True, padding_value=0)

    lengths_a = torch.tensor([item["length_a"] for item in batch], dtype=torch.long)
    lengths_b = torch.tensor([item["length_b"] for item in batch], dtype=torch.long)
    distances = torch.tensor([item["distance"] for item in batch], dtype=torch.float32)

    metadata = [
        {
            "tree_id": item["tree_id"],
            "msa_id": item["msa_id"],
            "cache_stem": item.get("cache_stem", f"msa_{item['msa_id']}"),
            "name_a": item["name_a"],
            "name_b": item["name_b"],
        }
        for item in batch
    ]

    result = {
        "seq_a": seq_a,
        "seq_b": seq_b,
        "lengths_a": lengths_a,
        "lengths_b": lengths_b,
        "distances": distances,
        "metadata": metadata,
    }

    # Stack MSA stats if present
    if "msa_stats" in batch[0]:
        result["msa_stats"] = torch.stack([item["msa_stats"] for item in batch])

    # Pad column conservation to max seq length (pad with 0.0 = max entropy)
    if "column_conservation" in batch[0]:
        col_cons = [item["column_conservation"] for item in batch]
        result["column_conservation"] = pad_sequence(
            col_cons, batch_first=True, padding_value=0.0
        )

    return result


class TreeBatchSampler(Sampler):
    """Yields batches where each batch contains all C(n,2) pairs from one MSA entry.

    This ensures the correlation loss operates within-tree, enforcing
    rank consistency among distances from the same evolutionary tree.

    Args:
        cum_pairs: Cumulative pair counts from ``SequencePairDataset._cum_pairs``.
        epoch_size: Stop after approximately this many total pairs per epoch.
            If None, iterate all MSA entries.
        min_pairs: Skip entries with fewer pairs (correlation over <3 points
            is meaningless).
        max_pairs: Skip entries with more pairs than this to avoid GPU OOM.
            None means no upper limit.
    """

    def __init__(
        self,
        cum_pairs: np.ndarray,
        epoch_size: int | None = None,
        min_pairs: int = 3,
        max_pairs: int | None = 200,
    ) -> None:
        # Compute per-entry pair counts from cumulative array
        if len(cum_pairs) == 0:
            self._entry_ranges: list[tuple[int, int]] = []
        else:
            starts = np.concatenate([[0], cum_pairs[:-1]])
            ends = cum_pairs
            self._entry_ranges = [
                (int(s), int(e))
                for s, e in zip(starts, ends)
                if (e - s) >= min_pairs
                and (max_pairs is None or (e - s) <= max_pairs)
            ]
        self._epoch_size = epoch_size

    def __iter__(self):
        order = np.random.permutation(len(self._entry_ranges))
        emitted = 0
        for idx in order:
            start, end = self._entry_ranges[idx]
            batch_indices = list(range(start, end))
            yield batch_indices
            emitted += len(batch_indices)
            if self._epoch_size is not None and emitted >= self._epoch_size:
                break

    def __len__(self) -> int:
        if self._epoch_size is None:
            return len(self._entry_ranges)
        # Approximate: count entries until epoch_size pairs
        total = 0
        count = 0
        for start, end in self._entry_ranges:
            total += end - start
            count += 1
            if total >= self._epoch_size:
                break
        return count


class StratifiedDistanceSampler(Sampler):
    """Sampler that balances training across distance bins.

    Divides all pairs into distance bins and samples equally from each bin,
    ensuring the model sees underrepresented large-distance pairs as often
    as common short-distance pairs.

    Args:
        dataset: Dataset with ``_msa_entries`` attribute containing
            (tree_id, msa_id, leaf_names, dist_matrix) tuples and
            ``_cum_pairs`` for index resolution.
        bin_edges: Boundaries for distance bins. Default covers [0, 4+].
        num_samples: Total samples per epoch. If None, uses len(dataset).
        strategy: 'uniform' samples equal count per bin.
            'sqrt' samples proportional to sqrt(bin_count) — softer rebalancing.
    """

    def __init__(
        self,
        dataset: Dataset,
        bin_edges: list[float] | None = None,
        num_samples: int | None = None,
        strategy: str = "uniform",
    ) -> None:
        if bin_edges is None:
            bin_edges = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
        self.bin_edges = bin_edges
        self.num_samples = num_samples or len(dataset)
        self.strategy = strategy

        # Build bin -> list of flat indices
        self.bins: list[list[int]] = [[] for _ in range(len(bin_edges))]
        # bin_edges define boundaries: [0, 0.5), [0.5, 1.0), ..., [3.0, inf)
        flat_idx = 0
        for entry in dataset._msa_entries:
            # SRHDataset: (tree_id, msa_id, leaf_names, dist_matrix) — 4 elements
            # SequencePairDataset: (tree_id, msa_id, cache_stem, leaf_names, dist_matrix) — 5 elements
            leaf_names = entry[-2]
            dist_matrix = entry[-1]
            n = len(leaf_names)
            for i in range(n):
                for j in range(i + 1, n):
                    d = float(dist_matrix[i, j])
                    b = np.searchsorted(bin_edges, d, side="right") - 1
                    b = max(0, min(b, len(bin_edges) - 1))
                    self.bins[b].append(flat_idx)
                    flat_idx += 1

        # Remove empty bins
        self.bins = [b for b in self.bins if len(b) > 0]
        n_bins = len(self.bins)

        # Compute per-bin sample counts
        if strategy == "sqrt":
            raw = np.array([np.sqrt(len(b)) for b in self.bins])
            weights = raw / raw.sum()
            self._per_bin = (weights * self.num_samples).astype(int)
            # Distribute remainder
            remainder = self.num_samples - self._per_bin.sum()
            for i in range(int(remainder)):
                self._per_bin[i % n_bins] += 1
        else:  # uniform
            base = self.num_samples // n_bins
            self._per_bin = np.array([base] * n_bins)
            remainder = self.num_samples - base * n_bins
            for i in range(int(remainder)):
                self._per_bin[i] += 1

        bin_sizes = [len(b) for b in self.bins]
        logger.info(
            f"StratifiedDistanceSampler: {n_bins} bins, "
            f"bin_sizes={bin_sizes}, per_bin_samples={self._per_bin.tolist()}, "
            f"total={self.num_samples}, strategy={strategy}"
        )

    def __iter__(self):
        indices = []
        for bin_indices, count in zip(self.bins, self._per_bin):
            count = int(count)
            if count <= len(bin_indices):
                chosen = np.random.choice(bin_indices, size=count, replace=False)
            else:
                # Oversample with replacement for small bins
                chosen = np.random.choice(bin_indices, size=count, replace=True)
            indices.extend(chosen.tolist())
        np.random.shuffle(indices)
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    epoch_size: int | None = None,
    tree_aware: bool = False,
    tree_batch_max_pairs: int = 500,
    stratified: str | None = None,
    stratified_bins: list[float] | None = None,
    distributed: bool = False,
) -> DataLoader:
    """Create a DataLoader with the custom collate function.

    Args:
        epoch_size: If set, randomly sample this many examples per epoch
            instead of iterating the full dataset. Useful when the dataset
            has millions of pairs.
        tree_aware: If True, use TreeBatchSampler so each batch contains
            all C(n,2) pairs from a single MSA entry. This makes the
            correlation loss operate within-tree. Replaces batch_size,
            shuffle, and sampler arguments.
        tree_batch_max_pairs: Maximum pairs per tree batch. Entries with
            more pairs are skipped to avoid GPU OOM.
        stratified: If set, use StratifiedDistanceSampler. Value is the
            strategy: 'uniform' or 'sqrt'. Requires dataset to have
            ``_msa_entries`` attribute (e.g. SRHDataset).
        distributed: If True, use DistributedSampler for DDP training.
    """
    if tree_aware:
        batch_sampler = TreeBatchSampler(
            cum_pairs=dataset._cum_pairs,
            epoch_size=epoch_size,
            max_pairs=tree_batch_max_pairs,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
        )

    if stratified is not None:
        # epoch_size = total samples per epoch across all ranks
        num_samples = epoch_size if epoch_size else len(dataset)
        if distributed:
            world_size = dist.get_world_size()
            rank = dist.get_rank()
            # Each rank gets an equal share of stratified samples
            num_samples_per_rank = num_samples // world_size
            sampler = StratifiedDistanceSampler(
                dataset, bin_edges=stratified_bins,
                num_samples=num_samples_per_rank, strategy=stratified,
            )
        else:
            sampler = StratifiedDistanceSampler(
                dataset, bin_edges=stratified_bins,
                num_samples=num_samples, strategy=stratified,
            )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            drop_last=False,
        )

    if distributed:
        # DistributedSampler shards the dataset across ranks
        sampler = DistributedSampler(
            dataset,
            shuffle=shuffle,
        )
        if epoch_size is not None:
            # Wrap: DistributedSampler gives each rank len(dataset)//world_size
            # But we want each rank to see epoch_size//world_size samples
            # Use a SubsetRandomSampler on top, or just limit via RandomSampler
            world_size = dist.get_world_size()
            per_rank = epoch_size // world_size
            # Create a distributed sampler that limits samples
            sampler = _DistributedEpochSampler(
                dataset, num_samples=per_rank, shuffle=shuffle,
            )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            drop_last=False,
        )

    sampler = None
    if epoch_size is not None and epoch_size < len(dataset):
        sampler = RandomSampler(dataset, replacement=False, num_samples=epoch_size)
        shuffle = False  # mutually exclusive with sampler

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        drop_last=False,
    )


class _DistributedEpochSampler(DistributedSampler):
    """DistributedSampler that limits each rank to num_samples indices."""

    def __init__(self, dataset, num_samples: int, shuffle: bool = True, **kwargs):
        super().__init__(dataset, shuffle=shuffle, **kwargs)
        self._num_samples = num_samples

    def __iter__(self):
        # Get the full distributed indices for this rank
        indices = list(super().__iter__())
        # Subsample to num_samples
        if self._num_samples < len(indices):
            g = torch.Generator()
            g.manual_seed(self.epoch + self.rank)
            perm = torch.randperm(len(indices), generator=g)[:self._num_samples]
            indices = [indices[i] for i in perm.tolist()]
        return iter(indices)

    def __len__(self):
        return min(self._num_samples, super().__len__())
