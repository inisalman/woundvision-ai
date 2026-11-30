"""Benchmark Ablation A1 (Single-ROI vs Per-Component Multi-ROI) on LUTSeg/val.txt & normal_skin_val."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))

import inference as inf
from woundvision.evaluate import (
    NUM_CLASSES,
    calculate_metrics,
    calculate_per_patient_metrics,
    update_confusion_matrix,
)

LUTSEG_DIR = PROJECT_DIR / "data" / "LUTSeg"
VAL_MANIFEST = PROJECT_DIR / "data" / "stage1_val.csv"


def run_eval(models: inf.TwoStageModel, label: str, **kwargs) -> dict:
    val_lines = [l.strip() for l in (LUTSEG_DIR / "val.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
    patient_cms: dict[str, torch.Tensor] = {}
    latencies: list[float] = []
    roi_counts: list[int] = []
    p5_p6_details: list[dict] = []

    for line in val_lines:
        img_rel, mask_rel = line.split()
        pat = Path(img_rel).parent.name
        orig = ImageOps.exif_transpose(Image.open(LUTSEG_DIR / img_rel)).convert("RGB")
        gt_320 = np.array(Image.open(LUTSEG_DIR / mask_rel).resize((320, 320), Image.Resampling.NEAREST), dtype=np.int64)

        res = inf.predict_with_telemetry(models, orig, **kwargs)
        latencies.append(res.inference_ms)
        roi_counts.append(res.roi_count)

        pred_320 = np.array(Image.fromarray(res.mask).resize((320, 320), Image.Resampling.NEAREST), dtype=np.int64)
        gt_t = torch.from_numpy(gt_320)
        pr_t = torch.from_numpy(pred_320)
        update_confusion_matrix(cm, gt_t, pr_t, num_classes=NUM_CLASSES)

        pcm = patient_cms.setdefault(pat, torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long))
        update_confusion_matrix(pcm, gt_t, pr_t, num_classes=NUM_CLASSES)

        if pat in {"Patient_5", "Patient_6"}:
            icm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
            update_confusion_matrix(icm, gt_t, pr_t)
            im = calculate_metrics(icm)
            p5_p6_details.append(
                {
                    "image": Path(img_rel).name,
                    "rois": res.roi_count,
                    "ms": res.inference_ms,
                    "wound_dice": round(im["wound_dice"] * 100, 2),
                    "c3": round(im["clinical_3_dice"] * 100, 2),
                }
            )

    # Normal skin FPR check
    norm_total = 0
    norm_fp = 0
    if VAL_MANIFEST.exists():
        for row in csv.DictReader(open(VAL_MANIFEST, encoding="utf-8")):
            if row["source"] != "normal_skin_val":
                continue
            norm_total += 1
            im = ImageOps.exif_transpose(Image.open(PROJECT_DIR / row["image_path"])).convert("RGB")
            res = inf.predict_with_telemetry(models, im, **kwargs)
            cov = float((res.mask > 0).mean()) * 100.0
            if cov > 1.0:
                norm_fp += 1

    m = calculate_metrics(cm)
    pp = calculate_per_patient_metrics(patient_cms)
    d = m["dice_per_class"]
    lat_sorted = sorted(latencies)
    p50 = float(np.percentile(lat_sorted, 50))
    p95 = float(np.percentile(lat_sorted, 95))

    summary = {
        "label": label,
        "kwargs": kwargs,
        "pixel_accuracy": round(m["pixel_accuracy"] * 100, 2),
        "wound_dice": round(m["wound_dice"] * 100, 2),
        "clinical_3_dice": round(m["clinical_3_dice"] * 100, 2),
        "clinical_4_dice": round(m["clinical_4_dice"] * 100, 2),
        "macro_5_dice": round(m["macro_tissue_dice"] * 100, 2),
        "dice_per_class_pct": {
            "epithelial": round(d[1] * 100, 2),
            "slough": round(d[2] * 100, 2),
            "granulation": round(d[3] * 100, 2),
            "necrotic": round(d[4] * 100, 2),
            "other": round(d[5] * 100, 2),
        },
        "per_patient": pp,
        "normal_skin_fpr_pct": round(norm_fp / max(norm_total, 1) * 100, 2),
        "latency_ms": {"avg": round(float(np.mean(latencies)), 1), "p50": round(p50, 1), "p95": round(p95, 1)},
        "avg_roi_count": round(float(np.mean(roi_counts)), 2),
        "multi_roi_images": sum(1 for c in roi_counts if c > 1),
        "p5_p6_details": p5_p6_details,
    }
    print(
        f"{label:38s} | W={summary['wound_dice']:5.2f}% | C3={summary['clinical_3_dice']:5.2f}% | "
        f"C4={summary['clinical_4_dice']:5.2f}% | [E={d[1]*100:4.1f} S={d[2]*100:4.1f} G={d[3]*100:4.1f} N={d[4]*100:4.1f}] | "
        f"FPR={summary['normal_skin_fpr_pct']:.1f}% | p50={p50:.0f}ms p95={p95:.0f}ms | multi={summary['multi_roi_images']}/30",
        flush=True,
    )
    return summary


def main() -> None:
    models = inf.load_model()
    # Warmup ONNX sessions
    _ = inf.predict_with_telemetry(models, Image.new("RGB", (320, 320), (120, 100, 90)))

    results = [
        run_eval(
            models,
            "A0-Legacy Single-ROI (V6 exact)",
            multi_roi=False,
            stage1_prob_upsample=False,
            stage1_letterbox=False,
            roi_pad_mode="black",
        ),
        run_eval(
            models,
            "A1a-NoiseFilter Only (single ROI)",
            multi_roi=True,
            max_rois=3,
            min_component_ratio=0.025,
            roi_split_area_ratio=999.0,
            stage1_prob_upsample=False,
            stage1_letterbox=False,
            roi_pad_mode="black",
        ),
        run_eval(
            models,
            "A1b-Smart Multi-ROI (split>=1.8x)",
            multi_roi=True,
            max_rois=3,
            min_component_ratio=0.025,
            roi_merge_iou=0.10,
            roi_split_area_ratio=1.8,
            stage1_prob_upsample=False,
            stage1_letterbox=False,
            roi_pad_mode="black",
        ),
    ]

    out_path = PROJECT_DIR / "reports" / "v6_1_ablation_results.json"
    out_path.write_text(json.dumps({"ablation_a1": results}, indent=2), encoding="utf-8")
    print(f"\nSaved A1 benchmark results to {out_path}")


if __name__ == "__main__":
    main()
