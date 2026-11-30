"""Train V6/V6.1 Stage 2 (ROI Multi-Class Tissue Segmenter) with 5-Fold Patient-Level CV & EMA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))

from roi_utils import (
    IMAGENET_MEAN_RGB,
    compute_single_square_roi,
    crop_and_pad_square,
    extract_filtered_multi_rois,
    letterbox_image,
    unletterbox_array,
)
from woundvision.evaluate import (
    CLASS_NAMES,
    NUM_CLASSES,
    calculate_metrics,
    calculate_per_patient_metrics,
    compute_multiclass_calibration,
    update_confusion_matrix,
)
from woundvision.losses import HybridTissueLoss, ModelEMA

LUTSEG_DIR = PROJECT_DIR / "data" / "LUTSeg"
RUNS_DIR = PROJECT_DIR / "runs"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_split_samples(split_file: str) -> list[dict]:
    lines = [l.strip() for l in (LUTSEG_DIR / split_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    samples = []
    for line in lines:
        img_rel, mask_rel = line.split()
        samples.append(
            {
                "image": img_rel,
                "mask": mask_rel,
                "patient_id": Path(img_rel).parent.name,
            }
        )
    return samples


class ROITissueDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        image_size: int = 320,
        augment: bool = False,
        pad_mode: str = "mean",
    ):
        self.image_size = image_size
        self.augment = augment
        self.pad_mode = pad_mode
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def _color_preserving_augment(self, img: Image.Image, mask: Image.Image):
        fill_rgb = list(IMAGENET_MEAN_RGB) if self.pad_mode != "black" else 0
        if random.random() < 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)
        if random.random() < 0.5:
            img = TF.vflip(img)
            mask = TF.vflip(mask)
        if random.random() < 0.5:
            k = random.choice([90, 180, 270])
            img = TF.rotate(img, k, fill=fill_rgb)
            mask = TF.rotate(mask, k, fill=0)
        if random.random() < 0.6:
            angle = random.uniform(-20.0, 20.0)
            img = TF.rotate(img, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=fill_rgb)
            mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)
        # Color-preserving: gentle brightness/contrast ONLY (NO hue shift!)
        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.90, 1.10))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.90, 1.10))
        return img, mask

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        with Image.open(LUTSEG_DIR / sample["image"]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        with Image.open(LUTSEG_DIR / sample["mask"]) as mk:
            mask = mk.copy()

        mask_np = np.array(mask)
        bin_mask = ((mask_np > 0) & (mask_np < NUM_CLASSES)).astype(np.uint8)

        margin = random.uniform(0.10, 0.28) if self.augment else 0.18
        jitter = 0.08 if self.augment else 0.0
        box = compute_single_square_roi(bin_mask, margin=margin, min_pixels=1, jitter_shift=jitter)
        if box is None:
            box = (0, 0, img.width, img.height)

        sq_img, sq_mask, _ = crop_and_pad_square(img, box, mask=mask, pad_mode=self.pad_mode)
        assert sq_mask is not None
        sq_img = sq_img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        sq_mask = sq_mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        if self.augment:
            sq_img, sq_mask = self._color_preserving_augment(sq_img, sq_mask)

        img_t = torch.from_numpy(np.array(sq_img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        mask_t = torch.from_numpy(np.array(sq_mask, dtype=np.int64))
        return img_t, mask_t, sample["patient_id"], sample["image"]


def evaluate_oracle_roi(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    mode_c: bool = True,
    collect_oof: bool = False,
    max_oof_pixels_per_img: int = 4096,
) -> tuple[dict, dict | None]:
    model.eval()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
    patient_cms: dict[str, torch.Tensor] = {}

    oof_logits: list[np.ndarray] = []
    oof_targets: list[np.ndarray] = []
    per_img_summary: list[dict] = []
    rng = np.random.default_rng(42)

    with torch.inference_mode():
        for images, masks, patient_ids, img_rels in loader:
            images = (images.to(device) - mean) / std
            logits = model(images).cpu()  # (B, 6, H, W)
            for i in range(logits.shape[0]):
                lg = logits[i]  # (6, H, W)
                gt = masks[i]
                if mode_c:
                    gt_wound = (gt >= 1) & (gt < NUM_CLASSES)
                    pred = torch.zeros_like(gt)
                    pred[gt_wound] = lg[1:5].argmax(dim=0)[gt_wound] + 1
                else:
                    pred = lg.argmax(dim=0)

                update_confusion_matrix(cm, gt, pred, num_classes=NUM_CLASSES)
                pat = str(patient_ids[i])
                pcm = patient_cms.setdefault(pat, torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long))
                update_confusion_matrix(pcm, gt, pred, num_classes=NUM_CLASSES)

                if collect_oof:
                    # Collect tissue logits (channels 1..4) inside GT wound pixels (classes 1..4)
                    wmask = (gt >= 1) & (gt <= 4)
                    if torch.any(wmask):
                        t_lg = lg[1:5].permute(1, 2, 0)[wmask].numpy()  # (N, 4)
                        t_gt = (gt[wmask] - 1).numpy().astype(np.uint8)  # (N,) in 0..3
                        probs = np.exp(t_lg - t_lg.max(axis=1, keepdims=True))
                        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
                        img_cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
                        update_confusion_matrix(img_cm, gt, pred, num_classes=NUM_CLASSES)
                        im_m = calculate_metrics(img_cm)
                        per_img_summary.append(
                            {
                                "image": str(img_rels[i]),
                                "patient_id": pat,
                                "confidence": round(float(probs.max(axis=1).mean()), 5),
                                "clinical_3_dice": round(im_m["clinical_3_dice"], 5),
                                "clinical_4_dice": round(im_m["clinical_4_dice"], 5),
                            }
                        )
                        if len(t_gt) > max_oof_pixels_per_img:
                            sel = rng.choice(len(t_gt), size=max_oof_pixels_per_img, replace=False)
                            t_lg = t_lg[sel]
                            t_gt = t_gt[sel]
                        oof_logits.append(t_lg.astype(np.float16))
                        oof_targets.append(t_gt)

    m = calculate_metrics(cm)
    m["per_patient"] = calculate_per_patient_metrics(patient_cms)

    oof_pack = None
    if collect_oof and oof_logits:
        lg_cat = np.concatenate(oof_logits, axis=0)
        gt_cat = np.concatenate(oof_targets, axis=0)
        lg32 = lg_cat.astype(np.float32)
        shifted = lg32 - lg32.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
        m["calibration"] = compute_multiclass_calibration(probs, gt_cat)
        oof_pack = {
            "logits": lg_cat,
            "targets": gt_cat,
            "per_image_json": json.dumps(per_img_summary),
        }

    return m, oof_pack


def evaluate_end_to_end(
    stage1_model: nn.Module,
    stage1_size: int,
    stage1_th: float,
    stage1_letterbox: bool,
    stage2_model: nn.Module,
    stage2_size: int,
    stage2_pad_mode: str,
    samples: list[dict],
    device: torch.device,
    *,
    margin: float = 0.18,
    mode: str = "mode_c",
    multi_roi: bool = True,
    max_rois: int = 3,
    eval_size: int = 320,
) -> dict:
    """End-to-end Two-Stage evaluation supporting Multi-ROI and letterbox parity."""
    stage1_model.eval()
    stage2_model.eval()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
    patient_cms: dict[str, torch.Tensor] = {}

    with torch.inference_mode():
        for sample in samples:
            with Image.open(LUTSEG_DIR / sample["image"]) as im:
                orig_img = ImageOps.exif_transpose(im).convert("RGB")
            with Image.open(LUTSEG_DIR / sample["mask"]) as mk:
                gt_320 = np.array(mk.resize((eval_size, eval_size), Image.Resampling.NEAREST), dtype=np.int64)

            # 1. Stage 1 binary prediction with H-Flip TTA
            lb_meta = None
            if stage1_letterbox:
                s1_in, lb_meta = letterbox_image(orig_img, stage1_size, fill_rgb=IMAGENET_MEAN_RGB)
            else:
                s1_in = orig_img.resize((stage1_size, stage1_size), Image.Resampling.BILINEAR)

            s1_t = torch.from_numpy(np.array(s1_in, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            s1_t = (s1_t - mean) / std
            l1_o = stage1_model(s1_t)
            l1_f = stage1_model(torch.flip(s1_t, dims=[3]))
            p1 = 0.5 * (torch.sigmoid(l1_o)[0, 0] + torch.flip(torch.sigmoid(l1_f)[0, 0], dims=[1])).cpu().numpy()

            if stage1_letterbox and lb_meta is not None:
                p1_valid = p1[lb_meta.pad_t : lb_meta.pad_t + lb_meta.new_h, lb_meta.pad_l : lb_meta.pad_l + lb_meta.new_w]
                s1_grid_bin = p1_valid >= stage1_th
            else:
                p1_valid = p1
                s1_grid_bin = p1 >= stage1_th

            if multi_roi:
                cleaned_grid, rois = extract_filtered_multi_rois(
                    s1_grid_bin,
                    orig_img.size,
                    margin=margin,
                    min_pixels_orig=16,
                    max_rois=max_rois,
                )
                s1_bin_orig = (
                    np.asarray(
                        Image.fromarray(cleaned_grid.astype(np.uint8) * 255).resize(
                            orig_img.size, Image.Resampling.NEAREST
                        )
                    )
                    > 127
                )
            else:
                if stage1_letterbox and lb_meta is not None:
                    p1_orig = unletterbox_array(p1, lb_meta, is_label=False)
                    s1_bin_orig = p1_orig >= stage1_th
                else:
                    s1_bin_orig = (
                        np.asarray(
                            Image.fromarray(s1_grid_bin.astype(np.uint8) * 255).resize(
                                orig_img.size, Image.Resampling.NEAREST
                            )
                        )
                        > 127
                    )
                single_box = compute_single_square_roi(s1_bin_orig.astype(np.uint8), margin=margin, min_pixels=16)
                rois = [single_box] if single_box is not None else []

            full_pred = np.zeros((orig_img.height, orig_img.width), dtype=np.uint8)
            best_conf_map = np.full((orig_img.height, orig_img.width), -1.0, dtype=np.float32)

            for box in rois:
                sq_img, _, meta = crop_and_pad_square(orig_img, box, mask=None, pad_mode=stage2_pad_mode)
                s2_in = sq_img.resize((stage2_size, stage2_size), Image.Resampling.BILINEAR)
                s2_t = torch.from_numpy(np.array(s2_in, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                s2_t = (s2_t - mean) / std
                l2 = stage2_model(s2_t)[0].cpu().numpy()  # (6, S, S)

                if mode == "mode_c":
                    t_lg = l2[1:5]
                    shifted = t_lg - t_lg.max(axis=0, keepdims=True)
                    probs = np.exp(shifted)
                    probs /= np.clip(probs.sum(axis=0, keepdims=True), 1e-12, None)
                    roi_pred_small = (t_lg.argmax(axis=0) + 1).astype(np.uint8)
                    roi_conf_small = probs.max(axis=0).astype(np.float32)
                else:
                    shifted = l2 - l2.max(axis=0, keepdims=True)
                    probs = np.exp(shifted)
                    probs /= np.clip(probs.sum(axis=0, keepdims=True), 1e-12, None)
                    roi_pred_small = l2.argmax(axis=0).astype(np.uint8)
                    roi_conf_small = probs.max(axis=0).astype(np.float32)

                sq_pred = np.asarray(
                    Image.fromarray(roi_pred_small).resize((meta.side, meta.side), Image.Resampling.NEAREST)
                )
                sq_conf = np.asarray(
                    Image.fromarray(roi_conf_small, mode="F").resize((meta.side, meta.side), Image.Resampling.BILINEAR)
                )
                crop_pred = sq_pred[meta.pad_t : meta.pad_t + meta.ch, meta.pad_l : meta.pad_l + meta.cw]
                crop_conf = sq_conf[meta.pad_t : meta.pad_t + meta.ch, meta.pad_l : meta.pad_l + meta.cw]

                cur_conf = best_conf_map[meta.y1 : meta.y2, meta.x1 : meta.x2]
                take = crop_conf > cur_conf
                full_slice = full_pred[meta.y1 : meta.y2, meta.x1 : meta.x2]
                full_slice[take] = crop_pred[take]
                cur_conf[take] = crop_conf[take]

            if mode in {"mode_c", "mode_a"}:
                full_pred[~s1_bin_orig] = 0

            pred_320 = np.array(Image.fromarray(full_pred).resize((eval_size, eval_size), Image.Resampling.NEAREST), dtype=np.int64)
            gt_t = torch.from_numpy(gt_320)
            pr_t = torch.from_numpy(pred_320)
            update_confusion_matrix(cm, gt_t, pr_t, num_classes=NUM_CLASSES)

            pat = sample["patient_id"]
            pcm = patient_cms.setdefault(pat, torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long))
            update_confusion_matrix(pcm, gt_t, pr_t, num_classes=NUM_CLASSES)

    m = calculate_metrics(cm)
    m["per_patient"] = calculate_per_patient_metrics(patient_cms)
    return m


def _load_stage1_ckpt(path: Path, device: torch.device) -> tuple[nn.Module, int, bool] | None:
    if not path.exists():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = smp.Unet(
        encoder_name=ck["encoder"],
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )
    model.load_state_dict(ck["model_state"], strict=True)
    model.to(device).eval()
    return model, int(ck["image_size"]), bool(ck.get("letterbox", False))


def train_single_run(
    args: argparse.Namespace,
    train_samples: list[dict],
    val_samples: list[dict],
    out_dir: Path,
    device: torch.device,
    run_label: str,
    stage1_ckpt_path: Path | None,
) -> tuple[dict, dict | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Stage 2 [{run_label}] | encoder={args.encoder} | size={args.image_size} | "
        f"pad={args.pad_mode} | loss={args.loss_mode} | ignore_other={args.ignore_other} | "
        f"bs={args.batch_size}x{args.grad_accum} | ema={args.ema_decay} | device={device}",
        flush=True,
    )

    train_ds = ROITissueDataset(train_samples, args.image_size, augment=True, pad_mode=args.pad_mode)
    val_ds = ROITissueDataset(val_samples, args.image_size, augment=False, pad_mode=args.pad_mode)
    # drop_last=False ensures 100% of the 111 LUTSeg images are used every epoch
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    model = smp.Unet(
        encoder_name=args.encoder,
        encoder_weights=None if (args.init_v5 or args.no_pretrained) else "imagenet",
        in_channels=3,
        classes=NUM_CLASSES,
        activation=None,
    )
    if args.init_v5:
        v5_path = RUNS_DIR / "notebook_v5_augmented" / "best_model.pth"
        v5_ckpt = torch.load(v5_path, map_location="cpu", weights_only=True)
        model.load_state_dict(v5_ckpt["model_state"], strict=True)
        print(f"  Initialized from {v5_path}", flush=True)
    model = model.to(device)

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    stage1_bundle = _load_stage1_ckpt(stage1_ckpt_path, device) if stage1_ckpt_path is not None else None
    if stage1_bundle is not None:
        print(
            f"  Loaded Stage 1 ({stage1_ckpt_path.name}, size={stage1_bundle[1]}, letterbox={stage1_bundle[2]})",
            flush=True,
        )

    criterion = HybridTissueLoss(
        mode=args.loss_mode,
        ignore_other=args.ignore_other,
        masked_weight=0.7,
        full_weight=0.3,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-5)

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    best_score = -1.0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps_done = 0
        optimizer.zero_grad()

        for step, (images, masks, _, _) in enumerate(train_loader, 1):
            images = (images.to(device) - mean) / std
            masks = masks.to(device)
            logits = model(images)
            raw_loss = criterion(logits, masks)
            scaled_loss = raw_loss / max(args.grad_accum, 1)
            scaled_loss.backward()

            running_loss += float(raw_loss.item())
            steps_done += 1

            is_last_step = (step == len(train_loader)) or (
                args.max_steps_per_epoch > 0 and steps_done >= args.max_steps_per_epoch
            )
            if (steps_done % max(args.grad_accum, 1) == 0) or is_last_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                if ema is not None:
                    ema.update(model)

            if args.max_steps_per_epoch > 0 and steps_done >= args.max_steps_per_epoch:
                break

        scheduler.step()
        train_loss = running_loss / max(steps_done, 1)
        eval_model = ema.module if ema is not None else model
        roi_m, _ = evaluate_oracle_roi(eval_model, val_loader, device, mode_c=True, collect_oof=False)

        e2e_m = None
        if stage1_bundle is not None:
            s1_m, s1_sz, s1_lb = stage1_bundle
            e2e_m = evaluate_end_to_end(
                s1_m,
                s1_sz,
                args.stage1_th,
                s1_lb,
                eval_model,
                args.image_size,
                args.pad_mode,
                val_samples,
                device,
                mode="mode_c",
                multi_roi=args.multi_roi,
            )

        elapsed = time.perf_counter() - t0
        key_score = e2e_m["clinical_3_dice"] if e2e_m is not None else roi_m["clinical_3_dice"]
        key_c4 = e2e_m["clinical_4_dice"] if e2e_m is not None else roi_m["clinical_4_dice"]

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "roi_clinical_3": round(roi_m["clinical_3_dice"], 5),
            "roi_clinical_4": round(roi_m["clinical_4_dice"], 5),
            "e2e_wound_dice": round(e2e_m["wound_dice"], 5) if e2e_m else None,
            "e2e_clinical_3": round(e2e_m["clinical_3_dice"], 5) if e2e_m else None,
            "e2e_clinical_4": round(e2e_m["clinical_4_dice"], 5) if e2e_m else None,
            "e2e_macro_5": round(e2e_m["macro_tissue_dice"], 5) if e2e_m else None,
            "sec": round(elapsed, 1),
        }
        history.append(rec)

        e2e_str = (
            f" | E2E W={e2e_m['wound_dice']*100:.2f}% C3={e2e_m['clinical_3_dice']*100:.2f}% C4={e2e_m['clinical_4_dice']*100:.2f}%"
            if e2e_m
            else ""
        )
        print(
            f"[{run_label}] Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
            f"ROI C3={roi_m['clinical_3_dice']*100:.2f}% C4={roi_m['clinical_4_dice']*100:.2f}%{e2e_str} | {elapsed:.1f}s",
            flush=True,
        )

        save_this = (
            (epoch == args.epochs)
            if args.fixed_epochs_no_val_select
            else (key_score > best_score)
        )
        if save_this:
            best_score = key_score
            torch.save(
                {
                    "encoder": args.encoder,
                    "image_size": args.image_size,
                    "pad_mode": args.pad_mode,
                    "ignore_other": args.ignore_other,
                    "loss_mode": args.loss_mode,
                    "ema_used": ema is not None,
                    "epoch": epoch,
                    "clinical_3_dice": key_score,
                    "clinical_4_dice": key_c4,
                    "model_state": eval_model.state_dict(),
                },
                out_dir / "best_stage2.pth",
            )

    best_ckpt = torch.load(out_dir / "best_stage2.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state"])
    model.to(device)

    roi_best_m, oof_pack = evaluate_oracle_roi(model, val_loader, device, mode_c=True, collect_oof=True)
    if oof_pack is not None:
        np.savez_compressed(
            out_dir / "oof_stage2_logits.npz",
            logits=oof_pack["logits"],
            targets=oof_pack["targets"],
            per_image_json=np.array(oof_pack["per_image_json"]),
        )

    final_report: dict = {
        "run_label": run_label,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "best_epoch": best_ckpt["epoch"],
        "oracle_roi_metrics": roi_best_m,
        "history": history,
    }

    if stage1_bundle is not None:
        s1_m, s1_sz, s1_lb = stage1_bundle
        print(f"\n=== [{run_label}] END-TO-END ABLATION ===", flush=True)
        for mode_label, mode_key in [
            ("Mode C (Stage1 Mask + Tissue Argmax)", "mode_c"),
            ("Mode A (Hard Mask Stage1)", "mode_a"),
            ("Mode B (Soft Refinement)", "mode_b"),
        ]:
            m = evaluate_end_to_end(
                s1_m,
                s1_sz,
                args.stage1_th,
                s1_lb,
                model,
                args.image_size,
                args.pad_mode,
                val_samples,
                device,
                mode=mode_key,
                multi_roi=args.multi_roi,
            )
            d = m["dice_per_class"]
            print(
                f"  {mode_label:36s} | W={m['wound_dice']*100:.2f}% | C3={m['clinical_3_dice']*100:.2f}% | "
                f"C4={m['clinical_4_dice']*100:.2f}% | [Epi={d[1]*100:.1f} Slo={d[2]*100:.1f} Gra={d[3]*100:.1f} Nec={d[4]*100:.1f}]",
                flush=True,
            )
            final_report[mode_label] = m

    (out_dir / "metrics.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'best_stage2.pth'}", flush=True)
    return final_report, oof_pack


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V6/V6.1 Stage 2 ROI Tissue Segmenter.")
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--init-v5", action="store_true", help="Initialize weights from V5-Augmented resnet34 checkpoint")
    parser.add_argument("--pad-mode", choices=["mean", "reflect", "black"], default="mean")
    parser.add_argument("--loss-mode", choices=["hybrid_mode_c", "ce_dice"], default="hybrid_mode_c")
    parser.add_argument("--ignore-other", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--multi-roi", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stage1-ckpt", type=str, default="", help="Optional Stage 1 checkpoint for E2E eval")
    parser.add_argument("--stage1-run-dir", type=Path, default=None, help="Optional Stage 1 CV run dir (loads fold_k/best_stage1.pth)")
    parser.add_argument("--stage1-th", type=float, default=0.4)
    parser.add_argument("--folds-file", type=Path, default=None, help="Path to data/LUTSeg/folds_5.json for CV")
    parser.add_argument("--fold", type=int, default=-1)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", help="Skip folds that already have checkpoint + OOF saved")
    parser.add_argument("--fixed-epochs-no-val-select", action="store_true", help="Save final epoch EMA weights without selecting epoch on val set")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (use 2 on Colab/Linux CUDA)")
    parser.add_argument("--no-pretrained", action="store_true", help="Skip downloading ImageNet weights (offline/smoke test)")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-name", type=str, default="v6_1_stage2_resnet34")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = get_device()
    base_out_dir = RUNS_DIR / args.out_name

    if args.folds_file is not None:
        folds_data = json.loads(args.folds_file.read_text(encoding="utf-8"))
        n_folds = int(folds_data["n_folds"])
        fold_indices = list(range(n_folds)) if args.all_folds else [args.fold]
        if any(f < 0 or f >= n_folds for f in fold_indices):
            raise ValueError(f"Invalid fold index {fold_indices} for n_folds={n_folds}.")

        fold_reports = []
        oof_logits_list: list[np.ndarray] = []
        oof_targets_list: list[np.ndarray] = []
        oof_per_img: list[dict] = []

        for f_idx in fold_indices:
            fold_dir = base_out_dir / f"fold_{f_idx}"
            if (
                args.skip_existing
                and (fold_dir / "best_stage2.pth").exists()
                and (fold_dir / "metrics.json").exists()
                and (fold_dir / "oof_stage2_logits.npz").exists()
            ):
                print(f"[fold_{f_idx}] Skipping (already completed in {fold_dir})", flush=True)
                report = json.loads((fold_dir / "metrics.json").read_text(encoding="utf-8"))
                npz = np.load(fold_dir / "oof_stage2_logits.npz", allow_pickle=False)
                oof_pack = {
                    "logits": npz["logits"],
                    "targets": npz["targets"],
                    "per_image_json": str(npz["per_image_json"].item()),
                }
            else:
                torch.manual_seed(args.seed + f_idx)
                np.random.seed(args.seed + f_idx)
                random.seed(args.seed + f_idx)
                fold_entry = folds_data["folds"][f_idx]
                s1_path = None
                if args.stage1_run_dir is not None:
                    cand = args.stage1_run_dir / f"fold_{f_idx}" / "best_stage1.pth"
                    if cand.exists():
                        s1_path = cand
                elif args.stage1_ckpt:
                    s1_path = PROJECT_DIR / args.stage1_ckpt

                report, oof_pack = train_single_run(
                    args,
                    fold_entry["train"],
                    fold_entry["val"],
                    fold_dir,
                    device,
                    run_label=f"fold_{f_idx}",
                    stage1_ckpt_path=s1_path,
                )
            fold_reports.append(report)
            if oof_pack is not None:
                oof_logits_list.append(oof_pack["logits"])
                oof_targets_list.append(oof_pack["targets"])
                oof_per_img.extend(json.loads(oof_pack["per_image_json"]))

        if oof_logits_list:
            all_lg = np.concatenate(oof_logits_list, axis=0)
            all_gt = np.concatenate(oof_targets_list, axis=0)
            lg32 = all_lg.astype(np.float32)
            shifted = lg32 - lg32.max(axis=1, keepdims=True)
            probs = np.exp(shifted)
            probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
            oof_cal = compute_multiclass_calibration(probs, all_gt)

            np.savez_compressed(
                base_out_dir / "oof_stage2_combined.npz",
                logits=all_lg,
                targets=all_gt,
                per_image_json=np.array(json.dumps(oof_per_img)),
            )
            c3_vals = [r["oracle_roi_metrics"]["clinical_3_dice"] for r in fold_reports]
            c4_vals = [r["oracle_roi_metrics"]["clinical_4_dice"] for r in fold_reports]
            cv_summary = {
                "n_folds_completed": len(fold_indices),
                "oracle_roi_c3_mean": round(float(np.mean(c3_vals)), 5),
                "oracle_roi_c3_std": round(float(np.std(c3_vals)), 5),
                "oracle_roi_c4_mean": round(float(np.mean(c4_vals)), 5),
                "oracle_roi_c4_std": round(float(np.std(c4_vals)), 5),
                "combined_oof_calibration": oof_cal,
            }
            (base_out_dir / "cv_summary.json").write_text(json.dumps(cv_summary, indent=2), encoding="utf-8")
            print(
                f"\n=== STAGE 2 CV SUMMARY ===\n"
                f"ROI C3={cv_summary['oracle_roi_c3_mean']*100:.2f}% ± {cv_summary['oracle_roi_c3_std']*100:.2f}% | "
                f"ROI C4={cv_summary['oracle_roi_c4_mean']*100:.2f}% ± {cv_summary['oracle_roi_c4_std']*100:.2f}% | "
                f"ECE={oof_cal['ece']:.5f} | NLL={oof_cal['nll']:.5f}",
                flush=True,
            )
    else:
        tr_samples = _load_split_samples("train.txt")
        va_samples = _load_split_samples("val.txt")
        s1_path = (PROJECT_DIR / args.stage1_ckpt) if args.stage1_ckpt else None
        train_single_run(args, tr_samples, va_samples, base_out_dir, device, run_label="full_train", stage1_ckpt_path=s1_path)


if __name__ == "__main__":
    main()
