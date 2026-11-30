"""Unit and regression tests for V6.1 Phase A: CV folds, Multi-ROI, safe losses, calibration, and ONNX parity."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np
from PIL import Image
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))

from roi_utils import (
    IMAGENET_MEAN_RGB,
    connected_components_8,
    crop_and_pad_square,
    extract_filtered_multi_rois,
    letterbox_image,
    letterbox_mask,
    unletterbox_array,
)
from scripts.build_lutseg_folds import build_folds
from scripts.calibrate_v6 import (
    fit_binary_temperature,
    fit_multiclass_temperature,
    recommend_low_confidence_threshold,
)
from woundvision.evaluate import (
    NUM_CLASSES,
    calculate_metrics,
    calculate_per_patient_metrics,
    compute_binary_calibration,
    compute_multiclass_calibration,
    update_confusion_matrix,
)
from woundvision.losses import BatchAwareBinaryLoss, BatchDiceLoss, HybridTissueLoss, ModelEMA
import inference as inf


class TestFoldsAndEvaluation(unittest.TestCase):
    @unittest.skipUnless(
        (PROJECT_DIR / "data" / "LUTSeg" / "folds_5.json").exists(),
        "data/LUTSeg/folds_5.json is required",
    )
    def test_folds_zero_patient_and_holdout_leakage(self) -> None:
        folds_path = PROJECT_DIR / "data" / "LUTSeg" / "folds_5.json"
        data = json.loads(folds_path.read_text(encoding="utf-8"))
        val_lines = [
            l.strip().split()[0]
            for l in (PROJECT_DIR / "data" / "LUTSeg" / "val.txt").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        holdout_imgs = set(val_lines)
        holdout_pats = {Path(p).parent.name for p in holdout_imgs}

        seen_val_imgs: set[str] = set()
        seen_val_pats: set[str] = set()

        self.assertEqual(data["n_folds"], 5)
        for fold in data["folds"]:
            tr_pats = set(fold["train_patients"])
            va_pats = set(fold["val_patients"])
            tr_imgs = {s["image"] for s in fold["train"]}
            va_imgs = {s["image"] for s in fold["val"]}

            self.assertEqual(len(tr_pats & va_pats), 0)
            self.assertEqual(len(tr_imgs & va_imgs), 0)
            self.assertEqual(len(va_pats & holdout_pats), 0)
            self.assertEqual(len(va_imgs & holdout_imgs), 0)
            self.assertEqual(len(tr_imgs & holdout_imgs), 0)
            # Stratified necrotic presence in every fold
            self.assertGreaterEqual(fold["val_necrotic_patients"], 2)

            self.assertEqual(len(seen_val_imgs & va_imgs), 0)
            self.assertEqual(len(seen_val_pats & va_pats), 0)
            seen_val_imgs.update(va_imgs)
            seen_val_pats.update(va_pats)

        self.assertEqual(len(seen_val_imgs), data["total_train_pool_images"])
        self.assertEqual(len(seen_val_pats), data["total_train_pool_patients"])

        # Determinism check
        rebuilt = build_folds(PROJECT_DIR / "data" / "LUTSeg", n_folds=5, seed=42)
        self.assertEqual(
            [f["val_patients"] for f in rebuilt["folds"]],
            [f["val_patients"] for f in data["folds"]],
        )

    def test_evaluate_clinical4_per_patient_and_calibration(self) -> None:
        cm1 = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
        gt1 = torch.tensor([[0, 1, 2], [3, 4, 0]])
        pr1 = torch.tensor([[0, 1, 2], [3, 4, 0]])
        update_confusion_matrix(cm1, gt1, pr1)
        m = calculate_metrics(cm1)
        self.assertAlmostEqual(m["clinical_3_dice"], 1.0, places=5)
        self.assertAlmostEqual(m["clinical_4_dice"], 1.0, places=5)
        self.assertAlmostEqual(m["wound_dice"], 1.0, places=5)
        self.assertEqual(len(m["confusion_matrix_row_pct"]), NUM_CLASSES)

        cm2 = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
        gt2 = torch.tensor([[0, 2, 2], [3, 3, 0]])
        pr2 = torch.tensor([[0, 3, 2], [3, 3, 0]])
        update_confusion_matrix(cm2, gt2, pr2)
        pp = calculate_per_patient_metrics({"Patient_A": cm1, "Patient_B": cm2})
        self.assertEqual(pp["num_patients"], 2)
        self.assertGreater(pp["clinical_3_present_mean"], 0.8)

        cal_bin = compute_binary_calibration(np.array([0.9, 0.1, 0.8, 0.2]), np.array([1, 0, 1, 0]))
        self.assertGreaterEqual(cal_bin["ece"], 0.0)
        self.assertLessEqual(cal_bin["ece"], 1.0)

        cal_mc = compute_multiclass_calibration(
            np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]),
            np.array([0, 1, 2]),
        )
        self.assertAlmostEqual(cal_mc["accuracy"], 1.0, places=5)


class TestROIUtilsAndGeometry(unittest.TestCase):
    def test_letterbox_roundtrip_all_aspect_ratios(self) -> None:
        for orig_w, orig_h in [(288, 640), (640, 1422), (512, 512), (640, 480)]:
            img = Image.new("RGB", (orig_w, orig_h), (200, 100, 50))
            mask = Image.new("L", (orig_w, orig_h), 0)
            mask_arr = np.zeros((orig_h, orig_w), dtype=np.uint8)
            y0, y1 = orig_h // 4, (3 * orig_h) // 4
            x0, x1 = orig_w // 4, (3 * orig_w) // 4
            mask_arr[y0:y1, x0:x1] = 255
            mask = Image.fromarray(mask_arr, mode="L")

            lb_img, meta = letterbox_image(img, 320, fill_rgb=IMAGENET_MEAN_RGB)
            lb_mask = letterbox_mask(mask, meta, fill_value=0)
            self.assertEqual(lb_img.size, (320, 320))
            self.assertEqual(lb_mask.size, (320, 320))

            restored = unletterbox_array(np.asarray(lb_mask, dtype=np.float32) / 255.0, meta, is_label=False)
            self.assertEqual(restored.shape, (orig_h, orig_w))
            restored_bin = restored >= 0.5
            gt_bin = mask_arr > 127
            iou = float((restored_bin & gt_bin).sum()) / float((restored_bin | gt_bin).sum())
            self.assertGreater(iou, 0.96, f"Roundtrip IoU too low for {orig_w}x{orig_h}: {iou}")

    def test_connected_components_and_multi_roi_speed_and_behavior(self) -> None:
        # Case A: Single wound
        m1 = np.zeros((320, 320), dtype=bool)
        m1[100:160, 110:170] = True
        _, comps1 = connected_components_8(m1)
        self.assertEqual(len(comps1), 1)
        self.assertEqual(comps1[0].area, 3600)

        # Case B: Dual separated wounds (simulating Patient_5)
        m2 = np.zeros((320, 320), dtype=bool)
        m2[20:70, 20:70] = True     # 2500 px top-left
        m2[240:290, 240:290] = True  # 2500 px bottom-right
        t0 = time.perf_counter()
        cleaned2, rois2 = extract_filtered_multi_rois(m2, (640, 853), margin=0.18, max_rois=3)
        cc_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(len(rois2), 2, "Separated wounds should yield 2 tight ROIs")
        self.assertLess(cc_ms, 25.0, f"Pure-NumPy CC took too long: {cc_ms:.2f}ms")
        # Total ROI area should be much smaller than a single global bounding box (which covers ~100%)
        total_roi_area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in rois2)
        self.assertLess(total_roi_area / (640 * 853), 0.35)
        self.assertTrue(np.array_equal(cleaned2, m2))

        # Case C: Main wound + tiny stray noise blob (simulating P6T_7)
        m3 = np.zeros((320, 320), dtype=bool)
        m3[100:150, 100:150] = True  # 2500 px main wound
        m3[5:7, 300:302] = True      # 4 px noise blob (0.16% of main -> must be dropped!)
        cleaned3, rois3 = extract_filtered_multi_rois(
            m3, (640, 853), margin=0.18, min_component_ratio=0.015, max_rois=3
        )
        self.assertEqual(len(rois3), 1)
        self.assertFalse(np.any(cleaned3[5:7, 300:302]), "Stray noise blob must be removed from cleaned mask")
        x1, y1, x2, y2 = rois3[0]
        self.assertLess(((x2 - x1) * (y2 - y1)) / (640 * 853), 0.20)

        # Case D: Cap at MAX_ROIS when 5 distant wounds exist (all pixels still covered)
        m4 = np.zeros((320, 320), dtype=bool)
        for idx, (r, c) in enumerate([(10, 10), (10, 280), (150, 150), (280, 10), (280, 280)]):
            sz = 20 + idx * 2
            m4[r : r + sz, c : c + sz] = True
        _, rois4 = extract_filtered_multi_rois(m4, (640, 640), margin=0.10, max_rois=3)
        self.assertEqual(len(rois4), 3)

    def test_crop_and_pad_square_modes(self) -> None:
        # Skinny tall crop to verify extreme aspect ratio padding works for all pad modes
        img = Image.new("RGB", (200, 400), (180, 70, 60))
        box = (90, 20, 110, 380)  # cw=20, ch=360
        for mode in ("mean", "reflect", "black"):
            sq, _, meta = crop_and_pad_square(img, box, mask=None, pad_mode=mode)
            self.assertEqual(sq.size, (360, 360))
            self.assertEqual(meta.side, 360)
            if mode == "mean":
                self.assertEqual(sq.getpixel((0, 0)), IMAGENET_MEAN_RGB)
            elif mode == "black":
                self.assertEqual(sq.getpixel((0, 0)), (0, 0, 0))


class TestSafeLossesAndEMA(unittest.TestCase):
    def test_safe_binary_loss_nonzero_grad_on_empty_mask(self) -> None:
        # Standalone BatchDiceLoss on all-zero mask with false-positive logits (+5.0)
        logits_bad = torch.full((2, 1, 32, 32), 5.0, requires_grad=True)
        empty_target = torch.zeros_like(logits_bad)
        dice_only = BatchDiceLoss(smooth_ratio=0.01)
        loss_d = dice_only(logits_bad, empty_target)
        loss_d.backward()
        self.assertGreater(loss_d.item(), 0.9)
        assert logits_bad.grad is not None
        self.assertGreater(logits_bad.grad.abs().max().item(), 0.0)

        # Combined BatchAwareBinaryLoss on all-zero mask
        logits_bad2 = torch.full((2, 1, 32, 32), 5.0, requires_grad=True)
        crit = BatchAwareBinaryLoss()
        loss_c = crit(logits_bad2, empty_target)
        loss_c.backward()
        self.assertGreater(loss_c.item(), 2.0)
        assert logits_bad2.grad is not None
        self.assertGreater(logits_bad2.grad.abs().max().item(), 1e-4)

        # Good prediction (-6.0) on empty mask should yield near-zero loss
        logits_good = torch.full((2, 1, 32, 32), -6.0)
        self.assertLess(crit(logits_good, empty_target).item(), 0.15)

    def test_hybrid_tissue_loss_and_ignore_other(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(2, 6, 32, 32, requires_grad=True)
        targets = torch.randint(0, 6, (2, 32, 32))
        targets[0, :4, :4] = 5  # rare 'other' pixels

        crit = HybridTissueLoss(mode="hybrid_mode_c", ignore_other=True)
        loss = crit(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        assert logits.grad is not None
        self.assertGreater(logits.grad.abs().max().item(), 0.0)

    def test_model_ema_updates_weights(self) -> None:
        layer = torch.nn.Conv2d(3, 1, kernel_size=1)
        ema = ModelEMA(layer, decay=0.9)
        orig_w = ema.module.weight.detach().clone()
        with torch.no_grad():
            layer.weight.add_(1.0)
        ema.update(layer)
        self.assertGreater((ema.module.weight - orig_w).abs().max().item(), 0.0)


class TestCalibration(unittest.TestCase):
    def test_temperature_scaling_reduces_overconfidence_and_preserves_argmax(self) -> None:
        rng = np.random.default_rng(7)
        # Synthesize overconfident logits (true scale 1.0, scaled up by 4x)
        n = 5000
        raw_logits = rng.normal(0.0, 1.0, size=(n, 4)).astype(np.float32)
        true_probs = np.exp(raw_logits - raw_logits.max(axis=1, keepdims=True))
        true_probs /= true_probs.sum(axis=1, keepdims=True)
        targets = np.array([rng.choice(4, p=p) for p in true_probs], dtype=np.int64)

        overconf_logits = raw_logits * 4.0
        res = fit_multiclass_temperature(overconf_logits, targets)
        self.assertTrue(res["argmax_preserved"])
        self.assertGreater(res["temperature"], 2.0)
        self.assertLess(res["after"]["nll"], res["before"]["nll"])
        self.assertLess(res["after"]["ece"], res["before"]["ece"])

        # Binary calibration
        b_logits = rng.normal(0.0, 1.0, size=n).astype(np.float32)
        b_probs = 1.0 / (1.0 + np.exp(-b_logits))
        b_targets = (rng.random(n) < b_probs).astype(np.float32)
        bres = fit_binary_temperature(b_logits * 3.5, b_targets)
        self.assertTrue(bres["sign_preserved"])
        self.assertGreater(bres["temperature"], 2.0)
        self.assertLess(bres["after"]["nll"], bres["before"]["nll"])

        # Threshold recommender
        recs = [
            {"confidence": 0.42, "clinical_3_dice": 0.30},
            {"confidence": 0.48, "clinical_3_dice": 0.35},
            {"confidence": 0.78, "clinical_3_dice": 0.80},
            {"confidence": 0.85, "clinical_3_dice": 0.88},
        ]
        guide = recommend_low_confidence_threshold(recs, score_key="clinical_3_dice", failure_cutoff=0.50)
        self.assertGreaterEqual(guide["best_f1"], 0.99)
        self.assertTrue(0.49 <= guide["recommended_threshold"] <= 0.78)


@unittest.skipUnless(
    inf.STAGE1_MODEL_PATH.exists() and inf.STAGE2_MODEL_PATH.exists(),
    "Local V6 ONNX models required for runtime parity test",
)
class TestRuntimeV61Integration(unittest.TestCase):
    def test_temperature_scaling_preserves_runtime_mask(self) -> None:
        val_txt = PROJECT_DIR / "data" / "LUTSeg" / "val.txt"
        if not val_txt.exists():
            self.skipTest("LUTSeg/val.txt not present")
        img_rel = val_txt.read_text(encoding="utf-8").splitlines()[0].split()[0]
        img = Image.open(PROJECT_DIR / "data" / "LUTSeg" / img_rel).convert("RGB")
        models = inf.load_model()

        r1 = inf.predict_with_telemetry(models, img, stage2_temperature=1.0)
        r2 = inf.predict_with_telemetry(models, img, stage2_temperature=2.0)
        np.testing.assert_array_equal(r1.mask, r2.mask)
        assert r1.stage2_confidence is not None and r2.stage2_confidence is not None
        self.assertLess(r2.stage2_confidence, r1.stage2_confidence)
        self.assertGreaterEqual(r1.roi_count, 1)


if __name__ == "__main__":
    unittest.main()
