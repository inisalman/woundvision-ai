"""Post-hoc Temperature Scaling calibration (T1, T2) on 5-fold OOF logits.

Optimizes scalar temperatures via L-BFGS to minimize NLL on out-of-fold validation logits,
preserving exact class argmax/Dice while improving ECE, Stage 1 post-T1 threshold parity,
and calibrated Stage 2 low-confidence monitoring thresholds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from woundvision.evaluate import compute_binary_calibration, compute_multiclass_calibration


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.clip(np.sum(exp, axis=axis, keepdims=True), 1e-12, None)


def fit_binary_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    max_samples: int = 250_000,
    seed: int = 42,
) -> dict:
    """Fit scalar temperature T1 > 0 minimizing binary cross-entropy on flattened OOF logits."""
    lg = np.asarray(logits, dtype=np.float32).reshape(-1)
    gt = np.asarray(targets, dtype=np.float32).reshape(-1)
    if lg.size == 0:
        raise ValueError("Empty logits passed to fit_binary_temperature")

    if lg.size > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(lg.size, size=max_samples, replace=False)
        lg = lg[idx]
        gt = gt[idx]

    before = compute_binary_calibration(_sigmoid_np(lg), gt)
    preds_before = lg >= 0.0

    lg_t = torch.from_numpy(lg)
    gt_t = torch.from_numpy(gt)
    log_temp = torch.zeros(1, dtype=torch.float32, requires_grad=True)

    optimizer = torch.optim.LBFGS([log_temp], lr=0.25, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.05, 20.0)
        loss = F.binary_cross_entropy_with_logits(lg_t / temp, gt_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    temp_val = float(torch.exp(log_temp).clamp(0.05, 20.0).item())

    scaled_lg = lg / temp_val
    scaled_probs = _sigmoid_np(scaled_lg)
    after = compute_binary_calibration(scaled_probs, gt)
    preds_after = scaled_lg >= 0.0

    # Sweep optimal binary threshold AFTER applying T1 so inference threshold matches T1 scale
    best_cal_th, best_cal_dice = 0.5, -1.0
    for th in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        pred = (scaled_probs >= th).astype(np.float64)
        tp = float((pred * gt).sum())
        fp = float((pred * (1.0 - gt)).sum())
        fn = float(((1.0 - pred) * gt).sum())
        wd = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        if wd > best_cal_dice:
            best_cal_th, best_cal_dice = th, wd

    ece_before = before["ece"]
    ece_red = ((ece_before - after["ece"]) / ece_before * 100.0) if ece_before > 1e-9 else 0.0
    return {
        "temperature": round(temp_val, 5),
        "before": before,
        "after": after,
        "ece_reduction_pct": round(float(ece_red), 2),
        "sign_preserved": bool(np.array_equal(preds_before, preds_after)),
        "calibrated_best_threshold": round(float(best_cal_th), 2),
        "calibrated_oof_wound_dice": round(float(best_cal_dice), 5),
    }


def fit_multiclass_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    max_samples: int = 250_000,
    seed: int = 42,
) -> dict:
    """Fit scalar temperature T2 > 0 minimizing multiclass NLL on (N, C) OOF tissue logits."""
    lg = np.asarray(logits, dtype=np.float32)
    gt = np.asarray(targets, dtype=np.int64).reshape(-1)
    if lg.ndim != 2 or lg.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty logits, got shape {lg.shape}")

    valid = (gt >= 0) & (gt < lg.shape[1])
    lg = lg[valid]
    gt = gt[valid]
    if lg.shape[0] == 0:
        raise ValueError("No valid targets in fit_multiclass_temperature")

    if lg.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(lg.shape[0], size=max_samples, replace=False)
        lg = lg[idx]
        gt = gt[idx]

    before = compute_multiclass_calibration(_softmax_np(lg, axis=1), gt)
    argmax_before = lg.argmax(axis=1)

    lg_t = torch.from_numpy(lg)
    gt_t = torch.from_numpy(gt)
    log_temp = torch.zeros(1, dtype=torch.float32, requires_grad=True)

    optimizer = torch.optim.LBFGS([log_temp], lr=0.25, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.05, 20.0)
        loss = F.cross_entropy(lg_t / temp, gt_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    temp_val = float(torch.exp(log_temp).clamp(0.05, 20.0).item())

    scaled_lg = lg / temp_val
    after = compute_multiclass_calibration(_softmax_np(scaled_lg, axis=1), gt)
    argmax_after = scaled_lg.argmax(axis=1)

    ece_before = before["ece"]
    ece_red = ((ece_before - after["ece"]) / ece_before * 100.0) if ece_before > 1e-9 else 0.0
    return {
        "temperature": round(temp_val, 5),
        "before": before,
        "after": after,
        "ece_reduction_pct": round(float(ece_red), 2),
        "argmax_preserved": bool(np.array_equal(argmax_before, argmax_after)),
    }


def recommend_low_confidence_threshold(
    records: list[dict],
    *,
    score_key: str = "clinical_3_present_dice",
    failure_cutoff: float = 0.50,
    conf_key: str = "confidence",
    temperature: float | None = None,
) -> dict:
    """Sweep alert thresholds to maximize F1 for catching real failure cases.

    Prefers `clinical_3_present_dice` (only averaging present clinical classes per image)
    so images without Necrotic are not falsely flagged as failures.
    """
    # Fallback cleanly if older OOF files only have clinical_3_dice
    effective_score_key = score_key
    if records and score_key not in records[0] and "clinical_3_dice" in records[0]:
        effective_score_key = "clinical_3_dice"

    clean = []
    for r in records:
        if r.get(effective_score_key) is None:
            continue
        c_val = r.get(conf_key)
        if c_val is None:
            continue
        c_f = float(c_val)
        # Approximate calibrated per-image confidence shift when raw confidence was recorded at T=1
        if temperature is not None and temperature != 1.0 and r.get("calibrated") is not True:
            # Convert max_prob p in (0.25, 1) approximately via logit dampening toward uniform 0.25
            p_cl = min(max(c_f, 0.251), 0.9999)
            odds = (p_cl - 0.25) / (1.0 - p_cl)
            scaled_odds = odds ** (1.0 / max(float(temperature), 0.1))
            c_f = (0.25 + scaled_odds) / (1.0 + scaled_odds)
        clean.append((c_f, float(r[effective_score_key])))

    if not clean:
        return {"recommended_threshold": None, "best_f1": 0.0, "n_images": 0, "n_failures": 0}

    confs = np.array([c for c, _ in clean], dtype=np.float64)
    is_fail = np.array([s < failure_cutoff for _, s in clean], dtype=bool)
    n_fail = int(is_fail.sum())
    if n_fail == 0:
        return {
            "recommended_threshold": round(float(np.percentile(confs, 10)), 3),
            "best_f1": 0.0,
            "n_images": len(clean),
            "n_failures": 0,
            "failure_definition": f"{effective_score_key} < {failure_cutoff}",
        }

    best = {"recommended_threshold": 0.60, "best_f1": -1.0, "precision": 0.0, "recall": 0.0}
    for th in np.linspace(0.35, 0.85, 51):
        flagged = confs < th
        tp = int((flagged & is_fail).sum())
        fp = int((flagged & ~is_fail).sum())
        fn = int((~flagged & is_fail).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best["best_f1"]:
            best = {
                "recommended_threshold": round(float(th), 3),
                "best_f1": round(float(f1), 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
            }

    best["n_images"] = len(clean)
    best["n_failures"] = n_fail
    best["failure_definition"] = f"{effective_score_key} < {failure_cutoff}"
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Stage 1 & Stage 2 Temperature Scaling on OOF logits.")
    parser.add_argument("--stage1-oof", type=Path, default=None, help="Path to oof_stage1_combined.npz")
    parser.add_argument("--stage2-oof", type=Path, default=None, help="Path to oof_stage2_combined.npz")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "reports" / "v6_5_calibration.json")
    args = parser.parse_args()

    if args.stage1_oof is None and args.stage2_oof is None:
        parser.error("Provide at least one of --stage1-oof or --stage2-oof")

    report: dict = {}

    if args.stage1_oof is not None:
        data = np.load(args.stage1_oof, allow_pickle=False)
        res1 = fit_binary_temperature(data["logits"], data["targets"])
        report["stage1"] = res1
        print(
            f"Stage 1 Calibration | T1={res1['temperature']:.4f} | "
            f"ECE: {res1['before']['ece']:.5f} -> {res1['after']['ece']:.5f} ({res1['ece_reduction_pct']:+.1f}%) | "
            f"NLL: {res1['before']['nll']:.5f} -> {res1['after']['nll']:.5f} | "
            f"cal_th={res1['calibrated_best_threshold']} (OOF W={res1['calibrated_oof_wound_dice']*100:.2f}%)"
        )

    if args.stage2_oof is not None:
        data = np.load(args.stage2_oof, allow_pickle=False)
        res2 = fit_multiclass_temperature(data["logits"], data["targets"])
        if "per_image_json" in data:
            raw_records = json.loads(str(data["per_image_json"].item()))
            res2["low_confidence_threshold_guide"] = recommend_low_confidence_threshold(
                raw_records,
                score_key="clinical_3_present_dice",
                failure_cutoff=0.50,
                temperature=res2["temperature"],
            )
        report["stage2"] = res2
        print(
            f"Stage 2 Calibration | T2={res2['temperature']:.4f} | "
            f"ECE: {res2['before']['ece']:.5f} -> {res2['after']['ece']:.5f} ({res2['ece_reduction_pct']:+.1f}%) | "
            f"NLL: {res2['before']['nll']:.5f} -> {res2['after']['nll']:.5f} | "
            f"argmax_preserved={res2['argmax_preserved']}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved calibration report to {args.out}")


if __name__ == "__main__":
    main()
