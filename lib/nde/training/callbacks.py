from __future__ import annotations

"""Training callbacks: early stopping and model checkpointing."""

import logging
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Stop training when a metric stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_value: float | None = None
        self.should_stop = False

    def step(self, value: float) -> bool:
        """Check if training should stop.

        Args:
            value: Metric value (lower is better).

        Returns:
            True if training should stop.
        """
        if self.best_value is None or value < self.best_value - self.min_delta:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(f"Early stopping triggered (patience={self.patience})")
        return self.should_stop


class ModelCheckpoint:
    """Save model when a metric improves."""

    def __init__(self, save_dir: str | Path, filename: str = "best_model.pt") -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.filename = filename
        self.best_value: float | None = None

    def step(self, value: float, model: nn.Module, extra: dict | None = None) -> bool:
        """Save model if metric improved.

        Returns:
            True if model was saved.
        """
        if self.best_value is None or value < self.best_value:
            self.best_value = value
            save_path = self.save_dir / self.filename
            state = {"model_state_dict": model.state_dict()}
            if extra:
                state.update(extra)
            torch.save(state, save_path)
            logger.info(f"Saved checkpoint: {save_path} (val_loss={value:.6f})")
            return True
        return False
