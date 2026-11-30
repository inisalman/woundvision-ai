"""Unit and integration tests for V6.5 Phase B: modern backbones, 4-channel prior, Two-Phase Stage 1, and KD."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))

import inference as inf
from scripts.calibrate_v6 import fit_binary_temperature, recommend_low_confidence_threshold
from scripts.distill_v6_5 import binary_kd_loss, multiclass_kd_loss
from scripts.export_v6_onnx import export_model, verify_model
from scripts.train_v6_stage1 import _crop_background_hard_negative
from woundvision.losses import (
    BatchFocalTverskyLoss,
    BinaryBCETverskyLoss,
    HybridTissueLoss,
    encode_wound_prior_tensor,
    perturb_wound_prior,
)
from woundvision.model import (
    build_optimizer_with_discriminative_lr,
    build_seg_model,
    build_warmup_cosine_scheduler,
    split_encoder_decoder_params,
)


class TestPhaseBModelsAndLosses(unittest.TestCase):
    def test_modern_model_factory_and_discriminative_lr(self) -> None:
        specs = [
            ("FPN", "mit_b1", 3, 1),
            ("FPN", "mit_b2", 4, 6),
            ("Unet", "tu-convnext_atto", 3, 1),
            ("Unet", "efficientnet-b2", 4, 6),
        ]
        for arch, enc, ch, cls in specs:
            model = build_seg_model(arch=arch, encoder=enc, in_channels=ch, classes=cls, pretrained=False).eval()
            x = torch.randn(1, ch, 128, 128)
            with torch.inference_mode():
                out = model(x)
            self.assertEqual(tuple(out.shape), (1, cls, 128, 128))

            enc_p, dec_p = split_encoder_decoder_params(model)
            self.assertGreater(len(enc_p), 0)
            self.assertGreater(len(dec_p), 0)

        opt = build_optimizer_with_discriminative_lr(model, lr=5e-4, encoder_lr_mult=0.2)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-4, places=7)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], 5e-4, places=7)

        sched = build_warmup_cosine_scheduler(opt, total_epochs=20, warmup_epochs=3)
        lrs = []
        for _ in range(20):
            lrs.append(opt.param_groups[1]["lr"])
            opt.step()
            sched.step()
        # Warmup increases LR, then cosine decreases LR
        self.assertLess(lrs[0], lrs[3])
        self.assertGreater(lrs[3], lrs[-1])

    def test_focal_tversky_nonzero_grad_on_empty_mask(self) -> None:
        logits_bad = torch.full((2, 1, 32, 32), 4.5, requires_grad=True)
        empty_t = torch.zeros_like(logits_bad)
        ft = BatchFocalTverskyLoss()
        loss_ft = ft(logits_bad, empty_t)
        loss_ft.backward()
        self.assertGreater(loss_ft.item(), 0.8)
        assert logits_bad.grad is not None
        self.assertGreater(logits_bad.grad.abs().max().item(), 0.0)

        logits_bad2 = torch.full((2, 1, 32, 32), 4.5, requires_grad=True)
        comb = BinaryBCETverskyLoss()
        loss_c = comb(logits_bad2, empty_t)
        loss_c.backward()
        self.assertGreater(loss_c.item(), 2.0)
        assert logits_bad2.grad is not None
        self.assertGreater(logits_bad2.grad.abs().max().item(), 1e-4)

        # Focal HybridTissueLoss
        t_lg = torch.randn(2, 6, 32, 32, requires_grad=True)
        t_gt = torch.randint(0, 6, (2, 32, 32))
        t_crit = HybridTissueLoss(mode="hybrid_mode_c", ignore_other=True, focal_gamma=1.5)
        t_loss = t_crit(t_lg, t_gt)
        self.assertTrue(torch.isfinite(t_loss))
        t_loss.backward()
        assert t_lg.grad is not None
        self.assertGreater(t_lg.grad.abs().max().item(), 0.0)

    def test_wound_prior_perturbation_and_synthetic_hard_neg_crop(self) -> None:
        m = torch.zeros((1, 64, 64), dtype=torch.float32)
        m[:, 20:44, 20:44] = 1.0
        for _ in range(10):
            p = perturb_wound_prior(m, training=True)
            self.assertEqual(tuple(p.shape), (1, 64, 64))
            self.assertGreaterEqual(float(p.min()), 0.0)
            self.assertLessEqual(float(p.max()), 1.0)
            enc = encode_wound_prior_tensor(p)
            self.assertGreaterEqual(float(enc.min()), -1.0)
            self.assertLessEqual(float(enc.max()), 1.0)

        img = Image.new("RGB", (320, 480), (190, 140, 120))
        bin_m = np.zeros((480, 320), dtype=bool)
        bin_m[200:260, 100:220] = True
        crop = _crop_background_hard_negative(img, bin_m)
        self.assertIsNotNone(crop)
        assert crop is not None
        self.assertGreaterEqual(min(crop.size), 64)

    def test_kd_losses_and_calibration_present_dice_fix(self) -> None:
        s1_lg = torch.randn(2, 1, 32, 32, requires_grad=True)
        t1_p = torch.sigmoid(torch.randn(2, 1, 32, 32))
        l1 = binary_kd_loss(s1_lg, t1_p, temperature=2.0)
        self.assertTrue(torch.isfinite(l1))
        l1.backward()
        assert s1_lg.grad is not None
        self.assertGreater(s1_lg.grad.abs().max().item(), 0.0)

        s2_lg = torch.randn(2, 6, 32, 32, requires_grad=True)
        t2_lg = torch.randn(2, 6, 32, 32)
        pmask = torch.ones((2, 32, 32), dtype=torch.bool)
        pmask[:, :16, :] = False
        l2 = multiclass_kd_loss(s2_lg, t2_lg, temperature=2.0, active_end=5, pixel_mask=pmask)
        self.assertTrue(torch.isfinite(l2))
        l2.backward()
        assert s2_lg.grad is not None
        self.assertGreater(s2_lg.grad.abs().max().item(), 0.0)

        # Verify calibration uses clinical_3_present_dice instead of raw clinical_3_dice
        recs = [
            {"confidence": 0.45, "clinical_3_dice": 0.20, "clinical_3_present_dice": 0.30},
            {"confidence": 0.80, "clinical_3_dice": 0.40, "clinical_3_present_dice": 0.85},
            {"confidence": 0.82, "clinical_3_dice": 0.42, "clinical_3_present_dice": 0.88},
        ]
        guide = recommend_low_confidence_threshold(recs, score_key="clinical_3_present_dice", failure_cutoff=0.50)
        self.assertEqual(guide["n_failures"], 1)
        self.assertEqual(guide["failure_definition"], "clinical_3_present_dice < 0.5")

        # Verify binary calibration returns post-T1 calibrated_best_threshold
        rng = np.random.default_rng(1)
        lg = rng.normal(0.0, 1.5, size=2000).astype(np.float32)
        gt = (rng.random(2000) < (1.0 / (1.0 + np.exp(-lg)))).astype(np.float32)
        bres = fit_binary_temperature(lg * 3.0, gt)
        self.assertIn("calibrated_best_threshold", bres)
        self.assertTrue(0.3 <= bres["calibrated_best_threshold"] <= 0.6)

    def test_4channel_onnx_export_and_inference_autodetect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1_path = tmp_dir / "s1_fpn_mitb1.onnx"
            s2_path = tmp_dir / "s2_effb2_4ch.onnx"

            s1 = build_seg_model("FPN", "mit_b1", in_channels=3, classes=1, pretrained=False).eval()
            # Bias Stage 1 logits positive so synthetic image triggers Stage 2 4-channel path
            with torch.no_grad():
                for p in s1.segmentation_head.parameters():
                    if p.ndim == 1:
                        p.fill_(2.5)

            s2 = build_seg_model("Unet", "efficientnet-b2", in_channels=4, classes=6, pretrained=False).eval()

            export_model(s1, s1_path, size=128, in_channels=3)
            verify_model(s1, s1_path, size=128, in_channels=3, batch_size=1)

            export_model(s2, s2_path, size=128, in_channels=4)
            verify_model(s2, s2_path, size=128, in_channels=4, batch_size=1)

            bundle = inf.TwoStageModel(
                stage1=inf._create_session(s1_path),
                stage2=inf._create_session(s2_path),
            )
            self.assertEqual(inf._infer_session_in_channels(bundle.stage2), 4)
            self.assertEqual(inf._infer_session_size(bundle.stage2, 320), 128)

            img = Image.new("RGB", (240, 320), (180, 90, 80))
            res = inf.predict_with_telemetry(
                bundle,
                img,
                stage1_threshold=0.3,
                stage1_letterbox=True,
                stage1_prob_upsample=True,
                roi_pad_mode="mean",
                ignore_other_class=True,
                stage2_temperature=1.5,
            )
            self.assertEqual(res.mask.shape, (320, 240))
            self.assertTrue(res.stage2_ran)
            self.assertGreaterEqual(res.roi_count, 1)
            self.assertIsNotNone(res.stage2_confidence)
            self.assertIsNotNone(res.stage2_entropy)


if __name__ == "__main__":
    unittest.main()
