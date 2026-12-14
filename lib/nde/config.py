from __future__ import annotations

"""Dataclass-based configuration with YAML loading."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from dacite import from_dict, Config as DaciteConfig


@dataclass
class DataConfig:
    data_dir: str = "simulation_data"
    cache_dir: str = "cache"
    input_type: str = "aligned"  # "aligned", "unaligned", or "pairwise_aligned"
    num_msa: int = 5
    max_seq_length: Optional[int] = None  # None = no truncation
    lru_cache_size: int = 500


@dataclass
class TokenizerConfig:
    type: str = "character"  # "character" or "kmer"
    k: int = 3
    overlapping: bool = False


@dataclass
class EncoderConfig:
    type: str = "cnn"  # "cnn", "lstm", "gru", "transformer"
    embed_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 3
    dropout: float = 0.1
    # Transformer-specific
    num_heads: int = 4
    pooling: str = "mean"  # "mean", "cls", or "attention"
    # RNN-specific
    bidirectional: bool = True
    # CNN-specific
    kernel_size: int = 7
    positional_encoding: str = "none"  # "none", "sinusoidal", "learned"


@dataclass
class MergeConfig:
    type: str = "abs_diff_concat"  # "abs_diff_concat" or "abs_diff"


@dataclass
class HeadConfig:
    hidden_dims: list[int] = field(default_factory=lambda: [256, 128])
    dropout: float = 0.1


@dataclass
class HyperbolicConfig:
    hyperbolic_dim: int = 32
    learnable_curvature: bool = True
    initial_curvature: float = 1.0


@dataclass
class TrainingConfig:
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 100
    patience: int = 10
    grad_clip: float = 1.0
    loss: str = "mse"  # "mse", "l1", "huber", "combined"
    corr_weight: float = 0.0  # weight for batch Pearson correlation loss term
    four_point_weight: float = 0.0  # weight for four-point condition regularization
    n_quadruples: int = 100  # number of random 4-leaf subsets to sample per batch
    scheduler: str = "cosine"  # "cosine", "plateau", "step", "none"
    step_size: int = 50  # epochs between LR drops (for step scheduler)
    step_gamma: float = 0.1  # LR multiplier at each step (for step scheduler)
    num_workers: int = 4
    seed: int = 42
    epoch_size: Optional[int] = 500_000  # samples per training epoch (None = full dataset)
    val_epoch_size: Optional[int] = None  # samples per validation epoch (None = full dataset)
    warmup_epochs: int = 0  # linear warmup epochs before main scheduler
    tree_aware_batching: bool = False  # batch all pairs from one tree for within-tree correlation
    tree_batch_max_pairs: int = 200  # max pairs per tree batch (larger trees skipped to avoid OOM)


@dataclass
class ExperimentConfig:
    name: str = "default"
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    merge: MergeConfig = field(default_factory=MergeConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    head_type: str = "mlp"  # "mlp" or "hyperbolic"
    hyperbolic: HyperbolicConfig = field(default_factory=HyperbolicConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output_dir: str = "outputs"


def load_config(path: str | Path, overrides: Optional[dict] = None) -> ExperimentConfig:
    """Load config from YAML, optionally applying overrides."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if overrides:
        _deep_update(raw, overrides)
    return from_dict(
        data_class=ExperimentConfig,
        data=raw,
        config=DaciteConfig(strict=True),
    )


def _deep_update(base: dict, updates: dict) -> dict:
    """Recursively update a nested dict."""
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base
