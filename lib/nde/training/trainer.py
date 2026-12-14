"""Training loop with gradient clipping, LR scheduling, and TensorBoard logging."""

import logging
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from nde.config import ExperimentConfig
from nde.training.callbacks import EarlyStopping, ModelCheckpoint
from nde.training.losses import DistanceLoss

logger = logging.getLogger(__name__)


def _is_main_rank() -> bool:
    """Return True if this is rank 0 or non-distributed."""
    return not dist.is_initialized() or dist.get_rank() == 0


class Trainer:
    """Training loop for the Siamese distance model."""

    def __init__(
        self,
        model: nn.Module,
        config: ExperimentConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.is_main = _is_main_rank()
        tc = config.training

        self.criterion = DistanceLoss(
            tc.loss,
            corr_weight=tc.corr_weight,
            four_point_weight=tc.four_point_weight,
            n_quadruples=tc.n_quadruples,
        )
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay
        )

        self.scheduler = self._build_scheduler(tc)
        self.grad_clip = tc.grad_clip
        self.epochs = tc.epochs

        output_dir = Path(config.output_dir) / config.name
        self.output_dir = output_dir
        self.early_stopping = EarlyStopping(patience=tc.patience)
        if self.is_main:
            self.checkpoint = ModelCheckpoint(output_dir)
            self.writer = SummaryWriter(log_dir=str(output_dir / "tb_logs"))
        else:
            self.checkpoint = None
            self.writer = None

    def _build_scheduler(self, tc):
        if tc.scheduler == "cosine":
            main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=tc.epochs - getattr(tc, "warmup_epochs", 0)
            )
        elif tc.scheduler == "step":
            step_size = getattr(tc, "step_size", 50)
            step_gamma = getattr(tc, "step_gamma", 0.1)
            main_scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=step_size, gamma=step_gamma
            )
        elif tc.scheduler == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=5
            )
        else:
            return None

        warmup_epochs = getattr(tc, "warmup_epochs", 0)
        if warmup_epochs > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_epochs
            )
            return torch.optim.lr_scheduler.SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, main_scheduler],
                milestones=[warmup_epochs],
            )
        return main_scheduler

    def _get_save_model(self) -> nn.Module:
        """Unwrap DDP to get the underlying model for saving."""
        if isinstance(self.model, nn.parallel.DistributedDataParallel):
            return self.model.module
        return self.model

    def train(self) -> dict:
        """Run the full training loop. Returns dict with best val loss."""
        best_val_loss = float("inf")

        for epoch in range(1, self.epochs + 1):
            # Set epoch for DistributedSampler reproducibility
            if hasattr(self.train_loader, "sampler") and hasattr(
                self.train_loader.sampler, "set_epoch"
            ):
                self.train_loader.sampler.set_epoch(epoch)

            t0 = time.time()
            train_loss = self._train_epoch(epoch)
            val_loss = self._validate(epoch)
            elapsed = time.time() - t0

            lr = self.optimizer.param_groups[0]["lr"]
            if self.is_main:
                logger.info(
                    f"Epoch {epoch}/{self.epochs} | "
                    f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
                    f"lr={lr:.2e} | time={elapsed:.1f}s"
                )

                self.writer.add_scalar("loss/train", train_loss, epoch)
                self.writer.add_scalar("loss/val", val_loss, epoch)
                self.writer.add_scalar("lr", lr, epoch)

                self.checkpoint.step(
                    val_loss, self._get_save_model(),
                    extra={"epoch": epoch, "config_name": self.config.name},
                )

                # Always save last-iterate checkpoint (with optimizer + scheduler
                # state) so training can be resumed past the configured epoch
                # budget if val loss is still improving.
                last_state = {
                    "model_state_dict": self._get_save_model().state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": (
                        self.scheduler.state_dict() if self.scheduler is not None else None
                    ),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                    "lr": lr,
                    "wall_time": elapsed,
                    "config_name": self.config.name,
                }
                torch.save(last_state, self.output_dir / "last_model.pt")

                # Periodic checkpoint every 5 epochs for resume from
                # any intermediate point.
                if epoch % 5 == 0 or epoch == self.epochs:
                    torch.save(last_state, self.output_dir / f"checkpoint_epoch_{epoch}.pt")

            if val_loss < best_val_loss:
                best_val_loss = val_loss

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            if self.early_stopping.step(val_loss):
                break

        if self.is_main:
            self.writer.close()
        return {"best_val_loss": best_val_loss}

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in tqdm(self.train_loader, desc=f"Train {epoch}", leave=False):
            seq_a = batch["seq_a"].to(self.device)
            seq_b = batch["seq_b"].to(self.device)
            lengths_a = batch["lengths_a"].to(self.device)
            lengths_b = batch["lengths_b"].to(self.device)
            targets = batch["distances"].to(self.device)

            msa_stats = batch.get("msa_stats")
            if msa_stats is not None:
                msa_stats = msa_stats.to(self.device)

            column_conservation = batch.get("column_conservation")
            if column_conservation is not None:
                column_conservation = column_conservation.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(seq_a, seq_b, lengths_a, lengths_b, msa_stats=msa_stats, column_conservation=column_conservation)
            loss = self.criterion(predictions, targets, metadata=batch.get("metadata"))
            loss.backward()

            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _validate(self, epoch: int) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in tqdm(self.val_loader, desc=f"Val {epoch}", leave=False):
            seq_a = batch["seq_a"].to(self.device)
            seq_b = batch["seq_b"].to(self.device)
            lengths_a = batch["lengths_a"].to(self.device)
            lengths_b = batch["lengths_b"].to(self.device)
            targets = batch["distances"].to(self.device)

            msa_stats = batch.get("msa_stats")
            if msa_stats is not None:
                msa_stats = msa_stats.to(self.device)

            column_conservation = batch.get("column_conservation")
            if column_conservation is not None:
                column_conservation = column_conservation.to(self.device)

            predictions = self.model(seq_a, seq_b, lengths_a, lengths_b, msa_stats=msa_stats, column_conservation=column_conservation)
            loss = self.criterion(predictions, targets, metadata=batch.get("metadata"))
            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)
