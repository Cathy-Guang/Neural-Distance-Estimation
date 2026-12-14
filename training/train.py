#!/usr/bin/env python3
from __future__ import annotations

"""Training script for the pair encoder.

Trains one model variant per YAML config (see training/configs/).

Usage:
    python training/train.py --config training/configs/wt_avg_v3.yaml
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

# Make the bundle importable: lib/ holds the nde framework and pair_encoder model
BUNDLE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BUNDLE_ROOT / "lib"))
sys.path.insert(0, str(BUNDLE_ROOT))
# Bundle layout: make lib/ and sibling scripts importable without PYTHONPATH.
import os as _os, sys as _sys
_bundle = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_bundle, "lib", "nde")) and _os.path.dirname(_bundle) != _bundle:
    _bundle = _os.path.dirname(_bundle)
for _p in (_os.path.join(_bundle, "evaluation"), _bundle, _os.path.join(_bundle, "lib")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from nde.config import ExperimentConfig, TrainingConfig, DataConfig, TokenizerConfig, EncoderConfig, MergeConfig, HeadConfig
from nde.data.dataloader import build_dataloader, collate_fn
from nde.data.dataset import SequencePairDataset
from nde.tokenization.character import CharacterTokenizer
from nde.training.trainer import Trainer
from nde.utils import get_device, set_seed, setup_logging

from torch.utils.data import ConcatDataset

from pair_model import build_pair_encoder
from nde.data.srh_dataset import SRHDataset, get_srh_splits

logger = logging.getLogger(__name__)


def load_exp1_config(config_path: str) -> dict:
    """Load YAML config for Experiment 1."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_experiment_config(cfg: dict) -> ExperimentConfig:
    """Convert exp1 YAML config dict into an ExperimentConfig.

    The exp1 configs have extra fields (model_type, symmetry, aggregation)
    that aren't in ExperimentConfig. We extract what the Trainer needs.
    """
    tc = cfg.get("training", {})
    return ExperimentConfig(
        name=cfg["name"],
        data=DataConfig(
            input_type="aligned",
            max_seq_length=cfg.get("max_seq_length", 2000),
        ),
        tokenizer=TokenizerConfig(type="character"),
        encoder=EncoderConfig(
            type="transformer",
            embed_dim=cfg.get("d_model", 128),
            hidden_dim=cfg.get("d_ff", 512),
            num_layers=cfg.get("n_layers", 3),
            num_heads=cfg.get("n_heads", 4),
            dropout=cfg.get("dropout", 0.1),
        ),
        head=HeadConfig(
            hidden_dims=cfg.get("head_hidden_dims", [256, 128]),
            dropout=cfg.get("dropout", 0.1),
        ),
        training=TrainingConfig(
            batch_size=tc.get("batch_size", 256),
            lr=tc.get("lr", 1e-3),
            weight_decay=tc.get("weight_decay", 1e-5),
            epochs=tc.get("epochs", 50),
            patience=tc.get("patience", 10),
            grad_clip=tc.get("grad_clip", 1.0),
            loss=tc.get("loss", "mse"),
            corr_weight=tc.get("corr_weight", 0.0),
            four_point_weight=tc.get("four_point_weight", 0.0),
            n_quadruples=tc.get("n_quadruples", 100),
            scheduler=tc.get("scheduler", "cosine"),
            num_workers=tc.get("num_workers", 4),
            seed=tc.get("seed", 42),
            epoch_size=tc.get("epoch_size", None),
            val_epoch_size=tc.get("val_epoch_size", None),
            warmup_epochs=tc.get("warmup_epochs", 0),
        ),
        output_dir=cfg.get("output_dir", "outputs/exp1"),
    )


def build_exp1_model(cfg: dict, vocab_size: int = 7) -> torch.nn.Module:
    """Build the pair-encoder model from an exp1 config."""
    return build_pair_encoder(
        vocab_size=vocab_size,
        d_model=cfg.get("d_model", 128),
        n_heads=cfg.get("n_heads", 4),
        n_layers=cfg.get("n_layers", 3),
        d_ff=cfg.get("d_ff", 512),
        dropout=cfg.get("dropout", 0.1),
        max_seq_len=cfg.get("max_seq_length", 2000),
        symmetry_strategy=cfg["symmetry"],
        aggregation=cfg["aggregation"],
        head_hidden_dims=cfg.get("head_hidden_dims", [256, 128]),
        wrap_for_compatibility=True,
        output_activation=cfg.get("output_activation", "softplus"),
        n_aux_features=cfg.get("n_aux_features", 0),
        use_column_features=cfg.get("use_column_features", False),
        use_positional_encoding=cfg.get("use_positional_encoding", True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp1: Pair Encoding Ablation")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--data-root", type=str, default=None,
                        help="Override data_root (path to srh_none directory)")
    parser.add_argument("--gpu", type=int, default=None, help="GPU index to use")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint (best_model.pt) to resume/fine-tune from")
    args = parser.parse_args()

    # Detect DDP: torchrun sets LOCAL_RANK env var
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    ddp = local_rank >= 0
    is_main = not ddp or local_rank == 0

    if ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        world_size = dist.get_world_size()
    else:
        world_size = 1

    cfg = load_exp1_config(args.config)

    # Override data root and output dir if provided
    if args.data_root:
        cfg["data_root"] = args.data_root
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    # Build ExperimentConfig for Trainer
    exp_config = build_experiment_config(cfg)

    # Set up output directory
    output_dir = Path(exp_config.output_dir) / exp_config.name
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    if ddp:
        dist.barrier()  # wait for rank 0 to create dir
    setup_logging(log_dir=str(output_dir))
    set_seed(exp_config.training.seed)

    if is_main:
        logger.info(f"Experiment: {exp_config.name}")
        logger.info(f"Config: {cfg}")
        if ddp:
            logger.info(f"DDP: {world_size} GPUs")

    # Device selection
    if not ddp:
        if args.gpu is not None:
            device = torch.device(f"cuda:{args.gpu}")
        else:
            device = get_device()
    if is_main:
        logger.info(f"Device: {device}")

    # Tokenizer
    tokenizer = CharacterTokenizer()
    if is_main:
        logger.info(f"Tokenizer: character, vocab_size={tokenizer.vocab_size}")

    # ------------------------------------------------------------------
    # Dataset selection: srh (default) vs the main GTR corpus (cache_filtered_2.0).
    # ------------------------------------------------------------------
    dataset_type = cfg.get("dataset_type", "srh")
    max_sl = cfg.get("max_seq_length", 2000)

    if dataset_type == "gtr":
        # Main GTR corpus: nested simulation_data/tree_{ID}/msa_{0..4}/
        # + pre-computed distances in cache_filtered_2.0/{tree_id}/msa_N_gK.npz.
        # Splits are stored explicitly in splits.json, not sampled per run.
        data_dir = cfg.get("data_dir", "data/simulation_data")
        cache_dir = cfg.get("cache_dir", "data/cache_filtered_2.0")
        splits_path_in = cfg.get("splits_json",
                                 str(Path(cache_dir) / "splits.json"))
        with open(splits_path_in) as f:
            raw_splits = json.load(f)
        splits = {
            "train": raw_splits["train"],
            "val":   raw_splits["val"],
            "test":  raw_splits.get("test", []),
        }
        if is_main:
            logger.info(
                f"shared splits from {splits_path_in}: "
                f"train={len(splits['train'])}, val={len(splits['val'])}, "
                f"test={len(splits['test'])}"
            )
            logger.info(f"data_dir={data_dir}  cache_dir={cache_dir}")
            splits_out_path = output_dir / "splits.json"
            with open(splits_out_path, "w") as f:
                json.dump({"splits": splits, "data_dir": data_dir,
                           "cache_dir": cache_dir}, f, indent=2)

        train_dataset = SequencePairDataset(
            data_dir=data_dir, cache_dir=cache_dir,
            tree_ids=splits["train"], tokenizer=tokenizer,
            input_type="aligned", max_seq_length=max_sl,
            compute_column_features=cfg.get("use_column_features", False),
        )
        val_dataset = SequencePairDataset(
            data_dir=data_dir, cache_dir=cache_dir,
            tree_ids=splits["val"], tokenizer=tokenizer,
            input_type="aligned", max_seq_length=max_sl,
            compute_column_features=cfg.get("use_column_features", False),
        )

    elif dataset_type == "srh":
        # SRH path: supports multiple data_roots (ConcatDataset) and
        # optional splits_json for pre-computed splits (e.g. subsample).
        max_dist = cfg.get("max_distance", None)
        data_roots = cfg.get("data_roots", None)
        if data_roots is None:
            data_roots = [cfg.get("data_root", "outputs/data/srh_generated/srh_none")]

        srh_splits_path = cfg.get("splits_json", None)
        if srh_splits_path is not None:
            with open(srh_splits_path) as f:
                raw = json.load(f)
            splits = {
                "train": raw["train"],
                "val": raw["val"],
                "test": raw.get("test", []),
            }
        else:
            split_kwargs: dict = {"seed": exp_config.training.seed}
            if "train_ratio" in cfg:
                split_kwargs["train_ratio"] = cfg["train_ratio"]
            if "val_ratio" in cfg:
                split_kwargs["val_ratio"] = cfg["val_ratio"]
            splits = get_srh_splits(data_roots[0], **split_kwargs)
        if is_main:
            logger.info(
                f"Splits: train={len(splits['train'])}, "
                f"val={len(splits['val'])}, test={len(splits['test'])}"
            )
            logger.info(f"Data roots ({len(data_roots)}): {data_roots}")

        # Save splits for reproducibility (rank 0 only)
        if is_main:
            splits_path = output_dir / "splits.json"
            with open(splits_path, "w") as f:
                json.dump({"splits": splits, "data_roots": data_roots}, f, indent=2)

        # Build datasets — concatenate across all data roots
        train_datasets = []
        val_datasets = []
        for dr in data_roots:
            dr_path = Path(dr)
            if not (dr_path / "distances").exists():
                if is_main:
                    logger.warning(f"Skipping {dr} — no distances/ directory")
                continue
            train_datasets.append(SRHDataset(
                data_root=dr, tree_ids=splits["train"],
                tokenizer=tokenizer, max_seq_length=max_sl,
                max_distance=max_dist,
            ))
            val_datasets.append(SRHDataset(
                data_root=dr, tree_ids=splits["val"],
                tokenizer=tokenizer, max_seq_length=max_sl,
                max_distance=max_dist,
            ))

        if len(train_datasets) == 1:
            train_dataset = train_datasets[0]
            val_dataset = val_datasets[0]
        else:
            train_dataset = ConcatDataset(train_datasets)
            val_dataset = ConcatDataset(val_datasets)
            if is_main:
                logger.info(
                    f"ConcatDataset: {len(train_datasets)} conditions, "
                    f"{len(train_dataset)} train pairs, {len(val_dataset)} val pairs"
                )

    elif dataset_type == "mixed":
        # Mixed mode: ConcatDataset of shared (SequencePairDataset) + SRH
        # (ConcatDataset across conditions). Tests whether combining
        # realistic and synthetic data improves generalization.

        # --- shared component ---
        data_dir = cfg.get("data_dir", "data/simulation_data")
        cache_dir = cfg.get("cache_dir", "data/cache_filtered_2.0")
        splits_path = cfg.get("splits_json",
                                  str(Path(cache_dir) / "splits.json"))
        with open(splits_path) as f:
            raw = json.load(f)
        splits = {
            "train": raw["train"],
            "val": raw["val"],
        }
        if is_main:
            logger.info(f"shared component: train={len(splits['train'])}, "
                        f"val={len(splits['val'])}")

        train = SequencePairDataset(
            data_dir=data_dir, cache_dir=cache_dir,
            tree_ids=splits["train"], tokenizer=tokenizer,
            input_type="aligned", max_seq_length=max_sl,
            compute_column_features=cfg.get("use_column_features", False),
        )
        val = SequencePairDataset(
            data_dir=data_dir, cache_dir=cache_dir,
            tree_ids=splits["val"], tokenizer=tokenizer,
            input_type="aligned", max_seq_length=max_sl,
            compute_column_features=cfg.get("use_column_features", False),
        )

        # --- SRH component ---
        srh_data_roots = cfg.get("srh_data_roots", [])
        srh_splits_path = cfg.get("srh_splits_json", None)
        if srh_splits_path is not None:
            with open(srh_splits_path) as f:
                srh_raw = json.load(f)
            srh_splits = {
                "train": srh_raw["train"],
                "val": srh_raw["val"],
            }
        else:
            srh_splits = get_srh_splits(srh_data_roots[0],
                                        seed=exp_config.training.seed)

        srh_train_datasets = []
        srh_val_datasets = []
        for dr in srh_data_roots:
            dr_path = Path(dr)
            if not (dr_path / "distances").exists():
                if is_main:
                    logger.warning(f"Skipping SRH root {dr} — no distances/")
                continue
            srh_max_dist = cfg.get("max_distance", None)
            srh_train_datasets.append(SRHDataset(
                data_root=dr, tree_ids=srh_splits["train"],
                tokenizer=tokenizer, max_seq_length=max_sl,
                max_distance=srh_max_dist,
            ))
            srh_val_datasets.append(SRHDataset(
                data_root=dr, tree_ids=srh_splits["val"],
                tokenizer=tokenizer, max_seq_length=max_sl,
                max_distance=srh_max_dist,
            ))

        # Combine: [train] + srh_train_datasets
        all_train = [train] + srh_train_datasets
        all_val = [val] + srh_val_datasets
        train_dataset = ConcatDataset(all_train)
        val_dataset = ConcatDataset(all_val)

        if is_main:
            logger.info(
                f"Mixed dataset: shared ({len(train)} train) + "
                f"SRH ({len(srh_train_datasets)} conditions, "
                f"{sum(len(d) for d in srh_train_datasets)} train) = "
                f"{len(train_dataset)} total train pairs"
            )
            # Save splits for reproducibility
            splits_out = output_dir / "splits.json"
            with open(splits_out, "w") as f:
                json.dump({
                    "splits": splits,
                    "srh_splits": {k: v for k, v in srh_splits.items()
                                   if k != "test"},
                    "srh_data_roots": srh_data_roots,
                    "data_dir": data_dir,
                    "cache_dir": cache_dir,
                }, f, indent=2)

    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type!r}. "
                         f"Expected 'gtr', 'srh', or 'mixed'.")

    # Build dataloaders
    stratified = cfg.get("training", {}).get("stratified", None)
    stratified_bins = cfg.get("training", {}).get("stratified_bins", None)
    train_loader = build_dataloader(
        train_dataset,
        batch_size=exp_config.training.batch_size,
        shuffle=True,
        num_workers=exp_config.training.num_workers,
        epoch_size=exp_config.training.epoch_size,
        stratified=stratified,
        stratified_bins=stratified_bins,
        distributed=ddp,
    )
    val_loader = build_dataloader(
        val_dataset,
        batch_size=exp_config.training.batch_size,
        shuffle=False,
        num_workers=exp_config.training.num_workers,
        epoch_size=exp_config.training.val_epoch_size,
        distributed=ddp,
    )

    # Build model
    model = build_exp1_model(cfg, vocab_size=tokenizer.vocab_size)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main:
        logger.info(f"Model: {cfg.get('model_type', 'pair_encoder')}, params={n_params:,}")

    # Load checkpoint for fine-tuning if requested
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        # Handle wrapped models (DDP, CompatibilityWrapper)
        target = model.module if hasattr(model, "module") else model
        missing, unexpected = target.load_state_dict(state_dict, strict=False)
        if is_main:
            logger.info(f"Loaded checkpoint from {args.resume} for fine-tuning")
            if missing:
                logger.info(f"  Missing keys: {missing}")
            if unexpected:
                logger.info(f"  Unexpected keys: {unexpected}")

    # Wrap in DDP
    if ddp:
        model = model.to(device)
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank],
        )

    # Train
    trainer = Trainer(model, exp_config, train_loader, val_loader, device)
    results = trainer.train()
    if is_main:
        logger.info(f"Training complete. Best val loss: {results['best_val_loss']:.6f}")

        # Save final metrics
        metrics = {
            "name": exp_config.name,
            "model_type": cfg.get("model_type", "pair_encoder"),
            "symmetry": cfg.get("symmetry", "siamese"),
            "aggregation": cfg.get("aggregation", "attention"),
            "best_val_loss": results["best_val_loss"],
            "n_params": n_params,
            "n_train_pairs": len(train_dataset),
            "n_val_pairs": len(val_dataset),
            "world_size": world_size,
        }
        metrics_path = output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved to {metrics_path}")

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
