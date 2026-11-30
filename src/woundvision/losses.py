"""Safe loss functions, 4-channel prior perturbation, and ModelEMA for WoundVision AI V6.1/V6.5."""

from __future__ import annotations

import copy
import random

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


class BatchFocalTverskyLoss(nn.Module):
    """Batch-level Focal Tversky Loss emphasizing boundary recall while penalizing FP on empty masks.

    With alpha=0.35, beta=0.65, false negatives (missed epithelial rims / dark necrotic edges)
    are penalized more heavily than false positives, while smooth_ratio keeps gradients active
    when targets are empty.
    """

    def __init__(
        self,
        alpha: float = 0.35,
        beta: float = 0.65,
        gamma: float = 1.33,
        smooth_ratio: float = 0.01,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.smooth_ratio = float(smooth_ratio)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        t = targets.float()
        tp = (probs * t).mean()
        fp = (probs * (1.0 - t)).mean()
        fn = ((1.0 - probs) * t).mean()
        tversky = (tp + self.smooth_ratio) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth_ratio
        )
        return torch.pow((1.0 - tversky).clamp(min=1e-6), self.gamma)


class BinaryBCETverskyLoss(nn.Module):
    """Combined BCEWithLogitsLoss + BatchFocalTverskyLoss for V6.5 Two-Phase Stage 1."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        tversky_weight: float = 0.5,
        alpha: float = 0.35,
        beta: float = 0.65,
        gamma: float = 1.33,
        smooth_ratio: float = 0.01,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.tversky_weight = float(tversky_weight)
        self.bce = nn.BCEWithLogitsLoss()
        self.tversky = BatchFocalTverskyLoss(
            alpha=alpha, beta=beta, gamma=gamma, smooth_ratio=smooth_ratio
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        t = targets.float()
        return self.bce_weight * self.bce(logits, t) + self.tversky_weight * self.tversky(logits, t)


def _focal_or_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    ignore_index: int = 255,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    if focal_gamma <= 0.0:
        return F.cross_entropy(logits, targets, weight=weight, ignore_index=ignore_index)

    valid = (targets != ignore_index) & (targets >= 0) & (targets < logits.shape[1])
    if not torch.any(valid):
        return logits.sum() * 0.0

    # Compute per-pixel unweighted CE to obtain pt = exp(-ce), then apply focal factor & class weights
    ce_raw = F.cross_entropy(logits, targets, reduction="none", ignore_index=ignore_index)
    pt = torch.exp(-ce_raw.clamp(max=30.0))
    focal = torch.pow((1.0 - pt).clamp(min=0.0), focal_gamma) * ce_raw

    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    w_map = weight[safe_t] * valid.float()
    return (focal * w_map).sum() / w_map.sum().clamp_min(1e-6)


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
    probs_v = probs.permute(0, 2, 3, 1)[valid]
    targets_v = targets[valid]

    selected = class_ids if class_ids is not None else tuple(range(num_classes))
    losses: list[torch.Tensor] = []
    for c in selected:
        t_c = (targets_v == c).float()
        p_c = probs_v[:, c]
        if t_c.sum() > 0:
            inter = (p_c * t_c).sum()
            denom = p_c.sum() + t_c.sum()
            losses.append(1.0 - (2.0 * inter + eps) / (denom + eps))

    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


class HybridTissueLoss(nn.Module):
    """Multi-class tissue loss supporting ignore_other, focal weighting, and Mode-C alignment."""

    def __init__(
        self,
        mode: str = "hybrid_mode_c",
        ignore_other: bool = True,
        masked_weight: float = 0.7,
        full_weight: float = 0.3,
        class_weights: tuple[float, ...] = (0.35, 1.1, 1.8, 1.0, 2.5, 0.2),
        focal_gamma: float = 0.0,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        if mode not in {"hybrid_mode_c", "ce_dice"}:
            raise ValueError(f"Unsupported HybridTissueLoss mode: {mode!r}")
        self.mode = mode
        self.ignore_other = ignore_other
        self.masked_weight = float(masked_weight)
        self.full_weight = float(full_weight)
        self.focal_gamma = float(focal_gamma)
        self.ignore_index = int(ignore_index)

        w_full = list(class_weights)
        if ignore_other and len(w_full) > 5:
            w_full[5] = 0.0
        self.register_buffer("full_ce_weights", torch.tensor(w_full, dtype=torch.float32))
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
        full_ce = _focal_or_ce_loss(
            logits,
            clean_targets,
            weight=self.full_ce_weights,
            ignore_index=self.ignore_index,
            focal_gamma=self.focal_gamma,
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

        wound_mask = (clean_targets >= 1) & (clean_targets <= 4)
        if not torch.any(wound_mask):
            return full_loss

        tissue_logits = logits[:, 1:5]
        tissue_targets = torch.where(
            wound_mask,
            clean_targets - 1,
            torch.full_like(clean_targets, self.ignore_index),
        )
        masked_ce = _focal_or_ce_loss(
            tissue_logits,
            tissue_targets,
            weight=self.tissue_ce_weights,
            ignore_index=self.ignore_index,
            focal_gamma=self.focal_gamma,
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


def perturb_wound_prior(prior_01: torch.Tensor, training: bool = True) -> torch.Tensor:
    """Apply realistic Stage 1 boundary perturbation to GT binary wound masks during training.

    Accepts (1, H, W) or (B, 1, H, W) float tensor in [0, 1] and returns the same shape in [0, 1].
    """
    squeeze_batch = False
    x = prior_01.float()
    if x.ndim == 3:
        x = x.unsqueeze(0)
        squeeze_batch = True
    if not training:
        out = x.clamp(0.0, 1.0)
        return out.squeeze(0) if squeeze_batch else out

    # Occasional neutral prior dropout so Stage 2 remains robust under low Stage 1 confidence
    if random.random() < 0.08:
        out = torch.full_like(x, 0.5)
        return out.squeeze(0) if squeeze_batch else out

    # Random morphological dilation or erosion simulating Stage 1 over/under-segmentation
    r = random.random()
    if r < 0.35:
        k = random.choice([3, 5, 7, 9])
        x = F.max_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
    elif r < 0.70:
        k = random.choice([3, 5, 7])
        x = -F.max_pool2d(-x, kernel_size=k, stride=1, padding=k // 2)

    # Soften sharp binary edges to resemble continuous Stage 1 sigmoid probabilities
    if random.random() < 0.65:
        k = random.choice([3, 5, 7])
        x = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2)

    # Mild confidence scaling
    if random.random() < 0.5:
        scale = random.uniform(0.65, 1.0)
        x = x * scale

    out = x.clamp(0.0, 1.0)
    return out.squeeze(0) if squeeze_batch else out


def encode_wound_prior_tensor(prior_01: torch.Tensor) -> torch.Tensor:
    """Normalize [0, 1] wound prior channel to [-1, +1] consistently across train & inference."""
    return (prior_01.float().clamp(0.0, 1.0) - 0.5) * 2.0


class ModelEMA:
    """Exponential Moving Average tracker for stabilizing small-dataset segmentation models.

    Note: On small datasets (~20-30 steps/epoch), prefer decay=0.92-0.95 rather than 0.99
    so EMA does not lag ~9 epochs behind an adapting decoder.
    """

    def __init__(self, model: nn.Module, decay: float = 0.92) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        ema_state = self.module.state_dict()
        model_state = model.state_dict()
        for key, ema_val in ema_state.items():
            src_val = model_state[key]
            if ema_val.is_floating_point():
                ema_val.mul_(d).add_(src_val.detach(), alpha=1.0 - d)
            else:
                ema_val.copy_(src_val)
