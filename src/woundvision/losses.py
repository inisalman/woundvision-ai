"""Phase A safe loss functions and ModelEMA helper for WoundVision AI V6.1."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchDiceLoss(nn.Module):
    """Binary soft-Dice loss computed across the full mini-batch.

    Unlike per-image SMP DiceLoss (which skips empty targets and yields zero loss/gradient
    on hard negatives even when predicting 100% false positives), batch-level aggregation
    with normalized smoothing penalizes false positives on empty masks directly.
    """

    def __init__(self, smooth_ratio: float = 0.01) -> None:
        super().__init__()
        self.smooth_ratio = float(smooth_ratio)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets_f = targets.float()
        inter = (probs * targets_f).mean()
        denom = probs.mean() + targets_f.mean()
        dice = (2.0 * inter + self.smooth_ratio) / (denom + self.smooth_ratio)
        return 1.0 - dice


class BatchAwareBinaryLoss(nn.Module):
    """Combined BCEWithLogitsLoss + BatchDiceLoss with active gradients on empty masks."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth_ratio: float = 0.01,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = BatchDiceLoss(smooth_ratio=smooth_ratio)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.float()
        return self.bce_weight * self.bce(logits, targets_f) + self.dice_weight * self.dice(
            logits, targets_f
        )


def _soft_multiclass_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_classes: int,
    ignore_index: int = 255,
    class_ids: tuple[int, ...] | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Batch-level multiclass soft Dice loss over specified present classes."""
    valid = (targets != ignore_index) & (targets >= 0) & (targets < num_classes)
    if not torch.any(valid):
        return logits.sum() * 0.0

    probs = F.softmax(logits, dim=1)  # (B, C, H, W)
    # Flatten valid pixels -> (N_valid, C)
    probs_v = probs.permute(0, 2, 3, 1)[valid]
    targets_v = targets[valid]

    selected = class_ids if class_ids is not None else tuple(range(num_classes))
    losses: list[torch.Tensor] = []
    for c in selected:
        t_c = (targets_v == c).float()
        p_c = probs_v[:, c]
        if t_c.sum() == 0 and p_c.sum() == 0:
            continue
        inter = (p_c * t_c).sum()
        denom = p_c.sum() + t_c.sum()
        if t_c.sum() > 0:
            losses.append(1.0 - (2.0 * inter + eps) / (denom + eps))

    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


class HybridTissueLoss(nn.Module):
    """Multi-class tissue loss supporting ignore_other and Mode-C-aligned masked supervision.

    Args:
        mode:
          - "hybrid_mode_c": Combines masked 4-class tissue loss inside GT wound (channels 1..4,
            matching Mode C inference) with auxiliary full-ROI 5-class loss (channels 0..4).
          - "ce_dice": Standard weighted CE + multiclass Dice over active classes.
        ignore_other: Maps rare class 5 ('other', 0.05% wound px) to ignore_index=255.
    """

    def __init__(
        self,
        mode: str = "hybrid_mode_c",
        ignore_other: bool = True,
        masked_weight: float = 0.7,
        full_weight: float = 0.3,
        class_weights: tuple[float, ...] = (0.35, 1.1, 1.8, 1.0, 2.5, 0.2),
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        if mode not in {"hybrid_mode_c", "ce_dice"}:
            raise ValueError(f"Unsupported HybridTissueLoss mode: {mode!r}")
        self.mode = mode
        self.ignore_other = ignore_other
        self.masked_weight = float(masked_weight)
        self.full_weight = float(full_weight)
        self.ignore_index = int(ignore_index)

        w_full = list(class_weights)
        if ignore_other and len(w_full) > 5:
            w_full[5] = 0.0
        self.register_buffer("full_ce_weights", torch.tensor(w_full, dtype=torch.float32))
        # Weights for classes 1..4 (epithelial, slough, granulation, necrotic)
        self.register_buffer(
            "tissue_ce_weights",
            torch.tensor(list(class_weights[1:5]), dtype=torch.float32),
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        clean_targets = targets
        if self.ignore_other:
            clean_targets = torch.where(
                targets == 5,
                torch.full_like(targets, self.ignore_index),
                targets,
            )

        active_classes = (0, 1, 2, 3, 4) if self.ignore_other else (0, 1, 2, 3, 4, 5)
        full_ce = F.cross_entropy(
            logits,
            clean_targets,
            weight=self.full_ce_weights,
            ignore_index=self.ignore_index,
        )
        full_dice = _soft_multiclass_dice_loss(
            logits,
            clean_targets,
            num_classes=logits.shape[1],
            ignore_index=self.ignore_index,
            class_ids=active_classes,
        )
        full_loss = full_ce + full_dice

        if self.mode == "ce_dice":
            return full_loss

        # Mode-C-aligned masked loss on channels 1..4 inside GT wound pixels (1 <= y <= 4)
        wound_mask = (clean_targets >= 1) & (clean_targets <= 4)
        if not torch.any(wound_mask):
            return full_loss

        tissue_logits = logits[:, 1:5]  # (B, 4, H, W)
        tissue_targets = torch.where(
            wound_mask,
            clean_targets - 1,
            torch.full_like(clean_targets, self.ignore_index),
        )
        masked_ce = F.cross_entropy(
            tissue_logits,
            tissue_targets,
            weight=self.tissue_ce_weights,
            ignore_index=self.ignore_index,
        )
        masked_dice = _soft_multiclass_dice_loss(
            tissue_logits,
            tissue_targets,
            num_classes=4,
            ignore_index=self.ignore_index,
            class_ids=(0, 1, 2, 3),
        )
        masked_loss = masked_ce + masked_dice
        return self.masked_weight * masked_loss + self.full_weight * full_loss


class ModelEMA:
    """Exponential Moving Average tracker for stabilizing small-dataset segmentation models."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        # Warm-up effective decay so early steps track quickly
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        ema_state = self.module.state_dict()
        model_state = model.state_dict()
        for key, ema_val in ema_state.items():
            src_val = model_state[key]
            if ema_val.is_floating_point():
                ema_val.mul_(d).add_(src_val.detach(), alpha=1.0 - d)
            else:
                ema_val.copy_(src_val)
