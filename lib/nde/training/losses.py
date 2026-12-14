from __future__ import annotations

"""Loss functions for distance estimation."""

import random

import torch
import torch.nn as nn


def four_point_condition_loss(
    predictions: torch.Tensor,
    metadata: list[dict],
    n_quadruples: int = 100,
) -> torch.Tensor:
    """Penalize violations of the four-point condition on predicted distances.

    For any 4 leaves i,j,k,l in a tree metric, among the three sums
      S1 = d(i,j)+d(k,l),  S2 = d(i,k)+d(j,l),  S3 = d(i,l)+d(j,k),
    the two largest must be equal.  We penalize mean(max - second_largest).

    Args:
        predictions: 1-D tensor of predicted distances (one per pair in the batch).
        metadata: List of dicts with keys ``name_a`` and ``name_b`` identifying leaves.
        n_quadruples: Number of random 4-leaf subsets to sample.

    Returns:
        Scalar loss (0 when all sampled quadruples satisfy the condition).
    """
    # Build leaf list and index mapping
    leaf_set: set[str] = set()
    for m in metadata:
        leaf_set.add(m["name_a"])
        leaf_set.add(m["name_b"])
    leaves = sorted(leaf_set)

    if len(leaves) < 4:
        return predictions.new_tensor(0.0)

    leaf_to_idx = {name: i for i, name in enumerate(leaves)}
    n_leaves = len(leaves)

    # Build predicted distance matrix (symmetric, diagonal 0)
    pred_mat = predictions.new_zeros(n_leaves, n_leaves)
    for k, m in enumerate(metadata):
        i = leaf_to_idx[m["name_a"]]
        j = leaf_to_idx[m["name_b"]]
        pred_mat[i, j] = predictions[k]
        pred_mat[j, i] = predictions[k]

    # Sample random quadruples
    leaf_indices = list(range(n_leaves))
    quads = []
    for _ in range(n_quadruples):
        quads.append(random.sample(leaf_indices, 4))

    # Compute three sums per quadruple
    losses = []
    for a, b, c, d in quads:
        s1 = pred_mat[a, b] + pred_mat[c, d]
        s2 = pred_mat[a, c] + pred_mat[b, d]
        s3 = pred_mat[a, d] + pred_mat[b, c]
        sums = torch.stack([s1, s2, s3])
        sorted_sums, _ = torch.sort(sums)
        # Penalize gap between the two largest (should be 0 for tree metric)
        losses.append(sorted_sums[2] - sorted_sums[1])

    return torch.stack(losses).mean()


def pearson_correlation_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute 1 - Pearson correlation between predictions and targets.

    Returns a value in [0, 2]: 0 = perfect correlation, 1 = no correlation,
    2 = perfect anti-correlation. Differentiable w.r.t. predictions.

    If the batch has fewer than 2 elements or zero variance, returns 0
    (no gradient signal) to avoid numerical issues.
    """
    if predictions.numel() < 2:
        return predictions.new_tensor(0.0)

    p = predictions - predictions.mean()
    t = targets - targets.mean()
    cov = (p * t).mean()
    std_p = p.std()
    std_t = t.std()

    # Guard against zero-variance batches (e.g. all same distance)
    if std_t < 1e-8 or std_p < 1e-8:
        return predictions.new_tensor(0.0)

    r = cov / (std_p * std_t)
    return 1.0 - r


class DistanceLoss(nn.Module):
    """Configurable loss for distance estimation.

    Supports: mse, l1, huber, combined (mse + l1), weighted_mse, log_mse.

    Optionally adds a batch-level Pearson correlation loss term weighted
    by ``corr_weight``.  When ``corr_weight > 0`` the total loss becomes
    ``base_loss + corr_weight * (1 - pearson_r(pred, target))``.
    """

    def __init__(
        self,
        loss_type: str = "mse",
        huber_delta: float = 1.0,
        corr_weight: float = 0.0,
        four_point_weight: float = 0.0,
        n_quadruples: int = 100,
    ) -> None:
        super().__init__()
        self.loss_type = loss_type
        self.corr_weight = corr_weight
        self.four_point_weight = four_point_weight
        self.n_quadruples = n_quadruples

        if loss_type == "mse":
            self.loss_fn = nn.MSELoss()
        elif loss_type == "l1":
            self.loss_fn = nn.L1Loss()
        elif loss_type == "huber":
            self.loss_fn = nn.HuberLoss(delta=huber_delta)
        elif loss_type == "combined":
            self.mse = nn.MSELoss()
            self.l1 = nn.L1Loss()
        elif loss_type in ("weighted_mse", "log_mse", "log1p_mse", "blended_mse", "mre"):
            pass  # handled in forward
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        metadata: list[dict] | None = None,
    ) -> torch.Tensor:
        if self.loss_type == "combined":
            base = self.mse(predictions, targets) + self.l1(predictions, targets)
        elif self.loss_type == "weighted_mse":
            # Upweight large-distance samples: w = 1 + (d/d_max)^2
            with torch.no_grad():
                d_max = targets.max().clamp(min=1.0)
                weights = 1.0 + (targets / d_max) ** 2
                weights = weights / weights.mean()  # normalize to mean=1
            base = (weights * (predictions - targets) ** 2).mean()
        elif self.loss_type == "log_mse":
            # MSE in log-space: log(pred+eps) vs log(target+eps)
            eps = 1e-4
            log_pred = torch.log(predictions + eps)
            log_targ = torch.log(targets + eps)
            base = ((log_pred - log_targ) ** 2).mean()
        elif self.loss_type == "log1p_mse":
            # MSE in log(1+d) space: better behaved near d=0 than log_mse
            base = ((torch.log1p(predictions) - torch.log1p(targets)) ** 2).mean()
        elif self.loss_type == "blended_mse":
            # 50/50 blend: MSE preserves high-d accuracy, log1p improves low-d
            mse_part = ((predictions - targets) ** 2).mean()
            log1p_part = ((torch.log1p(predictions) - torch.log1p(targets)) ** 2).mean()
            base = 0.5 * mse_part + 0.5 * log1p_part
        elif self.loss_type == "mre":
            # Mean Relative Error: |pred - target| / target
            # Upweights small distances (dividing by small target amplifies error)
            # Following Phyloformer's MRE fine-tuning strategy.
            # eps = 1e-2: with a smaller eps, distances below 1e-3 dominate the
            # gradient and training can collapse to pred = 0.
            eps = 1e-2
            base = (torch.abs(predictions - targets) / targets.clamp(min=eps)).mean()
        else:
            base = self.loss_fn(predictions, targets)

        if self.corr_weight > 0:
            base = base + self.corr_weight * pearson_correlation_loss(predictions, targets)

        if self.four_point_weight > 0 and metadata is not None:
            base = base + self.four_point_weight * four_point_condition_loss(
                predictions, metadata, self.n_quadruples
            )

        return base
