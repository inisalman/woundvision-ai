"""Unified segmentation evaluation, per-patient aggregation, and calibration metrics."""

from __future__ import annotations

import numpy as np
import torch


NUM_CLASSES = 6
CLASS_NAMES = ["background", "epithelial", "slough", "granulation", "necrotic", "other"]

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def update_confusion_matrix(
    cm: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = 255,
) -> torch.Tensor:
    """Accumulate confusion matrix in-place (rows=GT, cols=Pred)."""
    valid = (targets != ignore_index) & (targets >= 0) & (targets < num_classes)
    if torch.any(valid):
        indices = targets[valid].long() * num_classes + predictions[valid].long()
        cm += torch.bincount(
            indices,
            minlength=num_classes**2,
        ).reshape(num_classes, num_classes)
    return cm


def evaluate_model(model, val_loader, device):
    """Evaluate all validation images."""
    model.eval()

    cm = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=torch.long,
    )

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    with torch.inference_mode():
        for images, masks in val_loader:
            images = images.to(device)
            images = (images - mean) / std

            logits = model(images)
            predictions = logits.argmax(dim=1).cpu()
            masks = masks.cpu()

            update_confusion_matrix(cm, masks, predictions, num_classes=NUM_CLASSES)

    return cm


def calculate_metrics(cm: torch.Tensor) -> dict:
    """Calculate global segmentation metrics including Clinical-3, Clinical-4, and confusion matrix."""
    cm_f = cm.float()

    tp = cm_f.diag()
    true_pixels = cm_f.sum(dim=1)
    pred_pixels = cm_f.sum(dim=0)

    dice = 2.0 * tp / (true_pixels + pred_pixels).clamp_min(1.0)
    pixel_accuracy = tp.sum() / cm_f.sum().clamp_min(1.0)

    # Five tissue classes (1..5), excluding Background — preserved for V5/V6 comparability
    macro_tissue_dice = dice[1:6].mean()
    # Clinical-3: Slough (2), Granulation (3), Necrotic (4)
    clinical_3_dice = (dice[2] + dice[3] + dice[4]) / 3.0
    # Clinical-4: Epithelial (1), Slough (2), Granulation (3), Necrotic (4) — excludes rare Other (5)
    clinical_4_dice = (dice[1] + dice[2] + dice[3] + dice[4]) / 4.0

    # Binary wound segmentation: 0 vs 1-5
    wound_tp = cm_f[1:6, 1:6].sum()
    wound_fn = cm_f[1:6, 0].sum()
    wound_fp = cm_f[0, 1:6].sum()

    wound_dice = 2.0 * wound_tp / (2.0 * wound_tp + wound_fn + wound_fp).clamp_min(1.0)

    # Row-normalized confusion matrix (%) for direct error attribution
    row_sums = true_pixels.unsqueeze(1).clamp_min(1.0)
    cm_row_pct = (cm_f / row_sums * 100.0).tolist()
    cm_row_pct_rounded = [[round(v, 2) for v in row] for row in cm_row_pct]

    return {
        "pixel_accuracy": pixel_accuracy.item(),
        "macro_tissue_dice": macro_tissue_dice.item(),
        "clinical_3_dice": clinical_3_dice.item(),
        "clinical_4_dice": clinical_4_dice.item(),
        "wound_dice": wound_dice.item(),
        "dice_per_class": dice.tolist(),
        "confusion_matrix_row_pct": cm_row_pct_rounded,
    }


def calculate_per_patient_metrics(patient_cms: dict[str, torch.Tensor]) -> dict:
    """Aggregate mean & std of key Dice metrics across patients to prevent large-wound dominance."""
    if not patient_cms:
        return {"num_patients": 0, "per_patient": {}}

    wound_scores: list[float] = []
    c3_scores: list[float] = []
    c4_scores: list[float] = []
    per_patient: dict[str, dict] = {}

    for pat_id, cm in sorted(patient_cms.items()):
        m = calculate_metrics(cm)
        cm_f = cm.float()
        true_px = cm_f.sum(dim=1)
        pred_px = cm_f.sum(dim=0)

        # Compute present-class Clinical-3 / Clinical-4 so absent classes don't artificially zero a patient
        present_c3 = [
            m["dice_per_class"][c]
            for c in (2, 3, 4)
            if (true_px[c] + pred_px[c]) > 0
        ]
        present_c4 = [
            m["dice_per_class"][c]
            for c in (1, 2, 3, 4)
            if (true_px[c] + pred_px[c]) > 0
        ]
        pat_c3 = float(np.mean(present_c3)) if present_c3 else 1.0
        pat_c4 = float(np.mean(present_c4)) if present_c4 else 1.0

        wound_scores.append(m["wound_dice"])
        c3_scores.append(pat_c3)
        c4_scores.append(pat_c4)
        per_patient[pat_id] = {
            "wound_dice": round(m["wound_dice"], 5),
            "clinical_3_present_dice": round(pat_c3, 5),
            "clinical_4_present_dice": round(pat_c4, 5),
        }

    return {
        "num_patients": len(patient_cms),
        "wound_dice_mean": round(float(np.mean(wound_scores)), 5),
        "wound_dice_std": round(float(np.std(wound_scores)), 5),
        "clinical_3_present_mean": round(float(np.mean(c3_scores)), 5),
        "clinical_3_present_std": round(float(np.std(c3_scores)), 5),
        "clinical_4_present_mean": round(float(np.mean(c4_scores)), 5),
        "clinical_4_present_std": round(float(np.std(c4_scores)), 5),
        "per_patient": per_patient,
    }


def compute_binary_calibration(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute binary NLL, Brier score, and 10-bin ECE on flattened pixel probabilities."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return {"nll": 0.0, "brier": 0.0, "ece": 0.0, "n_pixels": 0}

    p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
    nll = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    brier = float(np.mean((p - y) ** 2))

    # Confidence = max(p, 1-p); correctness = ((p >= 0.5) == (y >= 0.5))
    conf = np.where(p >= 0.5, p, 1.0 - p)
    acc = ((p >= 0.5) == (y >= 0.5)).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[in_bin].mean()) - float(conf[in_bin].mean()))

    return {
        "nll": round(nll, 6),
        "brier": round(brier, 6),
        "ece": round(float(ece), 6),
        "n_pixels": int(p.size),
    }


def compute_multiclass_calibration(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute multiclass NLL and 10-bin ECE.

    Args:
        probs: shape (N, C) probabilities summing to 1 along axis=-1.
        targets: shape (N,) integer class IDs in [0, C-1].
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    if p.ndim != 2 or p.shape[0] == 0:
        return {"nll": 0.0, "ece": 0.0, "accuracy": 0.0, "n_pixels": 0}

    n, c = p.shape
    valid = (y >= 0) & (y < c)
    p = p[valid]
    y = y[valid]
    if p.shape[0] == 0:
        return {"nll": 0.0, "ece": 0.0, "accuracy": 0.0, "n_pixels": 0}

    p_clip = np.clip(p, 1e-7, 1.0)
    nll = float(-np.mean(np.log(p_clip[np.arange(len(y)), y])))

    conf = p.max(axis=1)
    preds = p.argmax(axis=1)
    acc = (preds == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / total) * abs(float(acc[in_bin].mean()) - float(conf[in_bin].mean()))

    return {
        "nll": round(nll, 6),
        "ece": round(float(ece), 6),
        "accuracy": round(float(acc.mean()), 6),
        "n_pixels": int(len(y)),
    }
