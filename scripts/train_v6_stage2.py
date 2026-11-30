"""Train V6.1/V6.5 Stage 2: 4-Channel Wound-Conditioned Tissue Segmenter with Modern Backbones."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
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
    NUM_CLASSES,
    calculate_metrics,
    calculate_per_patient_metrics,
    compute_multiclass_calibration,
    update_confusion_matrix,
)
from woundvision.losses import (
    HybridTissueLoss,
    ModelEMA,
    encode_wound_prior_tensor,
    perturb_wound_prior,
)
from woundvision.model import (
    SUPPORTED_ARCHS,
    build_optimizer_with_discriminative_lr,
    build_seg_model,
    build_warmup_cosine_scheduler,
)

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


def compute_sample_weights(samples: list[dict]) -> list[float]:
    """Up-weight rare Necrotic (21/111 imgs) and high-Slough images for class-balanced sampling."""
    weights: list[float] = []
    for s in samples:
        arr = np.asarray(Image.open(LUTSEG_DIR / s["mask"]))
        if arr.ndim == 3:
            arr = arr[..., 0]
        wound_px = max(1, int(((arr >= 1) & (arr <= 4)).sum()))
        has_nec = int((arr == 4).sum()) > 10
        slough_ratio = float((arr == 2).sum()) / float(wound_px)
        w = 1.0 + (1.5 if has_nec else 0.0) + (0.5 if slough_ratio > 0.15 else 0.0)
        weights.append(w)
    return weights


def _camera_preserving_augment(img: Image.Image, mask: Image.Image, pad_mode: str) -> tuple[Image.Image, Image.Image]:
    """Geometry + realistic phone-camera illumination augmentation without hue shift."""
    fill_rgb = list(IMAGENET_MEAN_RGB) if pad_mode != "black" else 0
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

    # Mild photometric / camera variation (NO aggressive hue shift!)
    if random.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.88, 1.12))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.88, 1.12))
    if random.random() < 0.35:
        # Mild gamma + subtle white-balance gain (±5% R/B) for hospital warm vs flash LED lighting
        arr = np.asarray(img, dtype=np.float32) / 255.0
        gamma = random.uniform(0.90, 1.10)
        arr = np.power(np.clip(arr, 1e-6, 1.0), gamma)
        gains = np.array([random.uniform(0.95, 1.05), 1.0, random.uniform(0.95, 1.05)], dtype=np.float32)
        arr = np.clip(arr * gains.reshape(1, 1, 3), 0.0, 1.0)
        img = Image.fromarray((arr * 255.0).astype(np.uint8), mode="RGB")
    if random.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.9)))
    if random.random() < 0.2:
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(68, 95))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img, mask


class ROITissueDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        image_size: int = 320,
        augment: bool = False,
        pad_mode: str = "mean",
        use_wound_prior: bool = True,
    ):
        self.image_size = image_size
        self.augment = augment
        self.pad_mode = pad_mode
        self.use_wound_prior = use_wound_prior
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        with Image.open(LUTSEG_DIR / sample["image"]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        with Image.open(LUTSEG_DIR / sample["mask"]) as mk:
            mask = mk.copy()

        mask_np = np.array(mask)
        if mask_np.ndim == 3:
            mask_np = mask_np[..., 0]
            mask = Image.fromarray(mask_np, mode="L")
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
            sq_img, sq_mask = _camera_preserving_augment(sq_img, sq_mask, self.pad_mode)

        img_t = torch.from_numpy(np.array(sq_img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        mask_t = torch.from_numpy(np.array(sq_mask, dtype=np.int64))
        prior_01 = ((mask_t > 0) & (mask_t < NUM_CLASSES)).float().unsqueeze(0)
        if self.use_wound_prior:
            prior_01 = perturb_wound_prior(prior_01, training=self.augment)
        return img_t, prior_01, mask_t, sample["patient_id"], sample["image"]


def _prepare_stage2_input(
    images: torch.Tensor,
    priors: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    use_wound_prior: bool,
) -> torch.Tensor:
    rgb_norm = (images - mean) / std
    if not use_wound_prior:
        return rgb_norm
    prior_enc = encode_wound_prior_tensor(priors)
    return torch.cat([rgb_norm, prior_enc], dim=1)


def _per_image_present_dice(img_cm: torch.Tensor) -> tuple[float, float]:
    """Compute present-class Clinical-3 and Clinical-4 Dice for one image (avoids penalizing absent classes)."""
    m = calculate_metrics(img_cm)
    cm_f = img_cm.float()
    true_px = cm_f.sum(dim=1)
    pred_px = cm_f.sum(dim=0)
    c3 = [m["dice_per_class"][c] for c in (2, 3, 4) if (true_px[c] + pred_px[c]) > 0]
    c4 = [m["dice_per_class"][c] for c in (1, 2, 3, 4) if (true_px[c] + pred_px[c]) > 0]
    return (
        float(np.mean(c3)) if c3 else 1.0,
        float(np.mean(c4)) if c4 else 1.0,
    )


def evaluate_oracle_roi(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    use_wound_prior: bool = True,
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
        for images, priors, masks, patient_ids, img_rels in loader:
            x = _prepare_stage2_input(images.to(device), priors.to(device), mean, std, use_wound_prior)
            logits = model(x).cpu()  # (B, 6, H, W)
            for i in range(logits.shape[0]):
                lg = logits[i]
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
                    wmask = (gt >= 1) & (gt <= 4)
                    if torch.any(wmask):
                        t_lg = lg[1:5].permute(1, 2, 0)[wmask].numpy()
                        t_gt = (gt[wmask] - 1).numpy().astype(np.uint8)
                        probs = np.exp(t_lg - t_lg.max(axis=1, keepdims=True))
                        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)

                        img_cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
                        update_confusion_matrix(img_cm, gt, pred, num_classes=NUM_CLASSES)
                        im_m = calculate_metrics(img_cm)
                        c3_pres, c4_pres = _per_image_present_dice(img_cm)
                        per_img_summary.append(
                            {
                                "image": str(img_rels[i]),
                                "patient_id": pat,
                                "confidence": round(float(probs.max(axis=1).mean()), 5),
                                "clinical_3_dice": round(im_m["clinical_3_dice"], 5),
                                "clinical_3_present_dice": round(c3_pres, 5),
                                "clinical_4_present_dice": round(c4_pres, 5),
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
    stage2_use_wound_prior: bool,
    samples: list[dict],
    device: torch.device,
    *,
    margin: float = 0.18,
    mode: str = "mode_c",
    multi_roi: bool = False,
    max_rois: int = 3,
    eval_size: int = 320,
) -> dict:
    """End-to-end Two-Stage evaluation supporting 3-ch & 4-ch Stage 2, letterbox, and Multi-ROI."""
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
            p1_full = 0.5 * (torch.sigmoid(l1_o)[0, 0] + torch.flip(torch.sigmoid(l1_f)[0, 0], dims=[1])).cpu().numpy()

            if stage1_letterbox and lb_meta is not None:
                p1_valid = p1_full[
                    lb_meta.pad_t : lb_meta.pad_t + lb_meta.new_h,
                    lb_meta.pad_l : lb_meta.pad_l + lb_meta.new_w,
                ]
                p1_orig = unletterbox_array(p1_full, lb_meta, is_label=False)
            else:
                p1_valid = p1_full
                p1_orig = np.asarray(
                    Image.fromarray(p1_valid.astype(np.float32), mode="F").resize(
                        orig_img.size, Image.Resampling.BILINEAR
                    )
                )

            s1_grid_bin = p1_valid >= stage1_th
            if multi_roi:
                cleaned_grid, rois = extract_filtered_multi_rois(
                    s1_grid_bin,
                    orig_img.size,
                    margin=margin,
                    min_pixels_orig=16,
                    max_rois=max_rois,
                )
                cleaned_prob = np.where(cleaned_grid, p1_valid, 0.0).astype(np.float32)
                p1_orig = np.asarray(
                    Image.fromarray(cleaned_prob, mode="F").resize(orig_img.size, Image.Resampling.BILINEAR)
                )
                s1_bin_orig = p1_orig >= stage1_th
            else:
                s1_bin_orig = p1_orig >= stage1_th
                single_box = compute_single_square_roi(s1_bin_orig.astype(np.uint8), margin=margin, min_pixels=16)
                rois = [single_box] if single_box is not None else []

            full_pred = np.zeros((orig_img.height, orig_img.width), dtype=np.uint8)
            best_conf_map = np.full((orig_img.height, orig_img.width), -1.0, dtype=np.float32)

            for box in rois:
                sq_img, _, meta = crop_and_pad_square(orig_img, box, mask=None, pad_mode=stage2_pad_mode)
                s2_in = sq_img.resize((stage2_size, stage2_size), Image.Resampling.BILINEAR)
                s2_rgb = torch.from_numpy(np.array(s2_in, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

                if stage2_use_wound_prior:
                    p_crop = p1_orig[meta.y1 : meta.y2, meta.x1 : meta.x2]
                    sq_prior = np.zeros((meta.side, meta.side), dtype=np.float32)
                    sq_prior[meta.pad_t : meta.pad_t + meta.ch, meta.pad_l : meta.pad_l + meta.cw] = p_crop
                    prior_resized = np.asarray(
                        Image.fromarray(sq_prior, mode="F").resize(
                            (stage2_size, stage2_size), Image.Resampling.BILINEAR
                        ),
                        dtype=np.float32,
                    )
                    prior_t = torch.from_numpy(prior_resized).unsqueeze(0).unsqueeze(0).to(device)
                else:
                    prior_t = torch.zeros((1, 1, stage2_size, stage2_size), device=device)

                s2_t = _prepare_stage2_input(s2_rgb, prior_t, mean, std, stage2_use_wound_prior)
                l2 = stage2_model(s2_t)[0].cpu().numpy()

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
    model = build_seg_model(
        arch=ck.get("arch", "Unet"),
        encoder=ck["encoder"],
        in_channels=int(ck.get("in_channels", 3)),
        classes=1,
        pretrained=False,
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
    in_channels = 4 if args.use_wound_prior else 3
    print(
        f"Stage 2 [{run_label}] | arch={args.arch} encoder={args.encoder} in_ch={in_channels} | "
        f"size={args.image_size} | pad={args.pad_mode} | loss={args.loss_mode}(g={args.focal_gamma}) | "
        f"bs={args.batch_size}x{args.grad_accum} | lr={args.lr}(enc*{args.encoder_lr_mult}) | "
        f"ema={args.ema_decay} | balanced={args.class_balanced_sampler} | device={device}",
        flush=True,
    )

    train_ds = ROITissueDataset(
        train_samples,
        args.image_size,
        augment=True,
        pad_mode=args.pad_mode,
        use_wound_prior=args.use_wound_prior,
    )
    val_ds = ROITissueDataset(
        val_samples,
        args.image_size,
        augment=False,
        pad_mode=args.pad_mode,
        use_wound_prior=args.use_wound_prior,
    )

    pin_mem = device.type == "cuda"
    sampler = None
    shuffle = True
    if args.class_balanced_sampler:
        w = compute_sample_weights(train_samples)
        sampler = WeightedRandomSampler(w, num_samples=len(train_ds), replacement=True)
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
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

    model = build_seg_model(
        arch=args.arch,
        encoder=args.encoder,
        in_channels=in_channels,
        classes=NUM_CLASSES,
        pretrained=not (args.init_v5 or args.no_pretrained),
    )
    if args.init_v5:
        if in_channels != 3 or args.arch != "Unet" or args.encoder != "resnet34":
            raise ValueError("--init-v5 only supports 3-channel Unet resnet34.")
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
        focal_gamma=args.focal_gamma,
    ).to(device)

    optimizer = build_optimizer_with_discriminative_lr(
        model,
        lr=args.lr,
        encoder_lr_mult=args.encoder_lr_mult,
        weight_decay=1e-4,
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_epochs=args.epochs,
        warmup_epochs=min(3, max(0, args.epochs - 1)),
    )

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

        for step, (images, priors, masks, _, _) in enumerate(train_loader, 1):
            x = _prepare_stage2_input(images.to(device), priors.to(device), mean, std, args.use_wound_prior)
            masks = masks.to(device)
            logits = model(x)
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
        roi_m, _ = evaluate_oracle_roi(
            eval_model, val_loader, device, use_wound_prior=args.use_wound_prior, mode_c=True, collect_oof=False
        )

        # Evaluate E2E every epoch on short runs or every 3 epochs / last 10 epochs on long runs for speed
        run_e2e_now = (
            stage1_bundle is not None
            and (args.epochs <= 25 or epoch % 3 == 0 or epoch > args.epochs - 10 or epoch == 1)
        )
        e2e_m = None
        if run_e2e_now and stage1_bundle is not None:
            s1_m, s1_sz, s1_lb = stage1_bundle
            e2e_m = evaluate_end_to_end(
                s1_m,
                s1_sz,
                args.stage1_th,
                s1_lb,
                eval_model,
                args.image_size,
                args.pad_mode,
                args.use_wound_prior,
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

        # Always select checkpoint on a consistent metric (ROI C3 when E2E is periodic, else E2E C3)
        sel_metric = roi_m["clinical_3_dice"] if (stage1_bundle is None or args.epochs > 25) else key_score
        save_this = (
            (epoch == args.epochs)
            if args.fixed_epochs_no_val_select
            else (sel_metric > best_score)
        )
        if save_this:
            best_score = sel_metric
            torch.save(
                {
                    "arch": args.arch,
                    "encoder": args.encoder,
                    "in_channels": in_channels,
                    "image_size": args.image_size,
                    "pad_mode": args.pad_mode,
                    "ignore_other": args.ignore_other,
                    "loss_mode": args.loss_mode,
                    "focal_gamma": args.focal_gamma,
                    "use_wound_prior": args.use_wound_prior,
                    "ema_used": ema is not None,
                    "epoch": epoch,
                    "clinical_3_dice": roi_m["clinical_3_dice"],
                    "clinical_4_dice": roi_m["clinical_4_dice"],
                    "model_state": eval_model.state_dict(),
                },
                out_dir / "best_stage2.pth",
            )

    best_ckpt = torch.load(out_dir / "best_stage2.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state"])
    model.to(device)

    roi_best_m, oof_pack = evaluate_oracle_roi(
        model, val_loader, device, use_wound_prior=args.use_wound_prior, mode_c=True, collect_oof=True
    )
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
                args.use_wound_prior,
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
    print(f"Saved {out_dir / 'best_stage2.pth'} (best_epoch={best_ckpt['epoch']})", flush=True)
    return final_report, oof_pack


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V6.1/V6.5 Stage 2 ROI Tissue Segmenter.")
    parser.add_argument("--arch", choices=SUPPORTED_ARCHS, default="FPN")
    parser.add_argument("--encoder", type=str, default="mit_b2")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-4, help="Decoder/head LR (encoder uses lr * encoder-lr-mult)")
    parser.add_argument("--encoder-lr-mult", type=float, default=0.2)
    parser.add_argument("--use-wound-prior", action=argparse.BooleanOptionalAction, default=True, help="4-channel RGB + Stage1 wound prior")
    parser.add_argument("--class-balanced-sampler", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-v5", action="store_true")
    parser.add_argument("--pad-mode", choices=["mean", "reflect", "black"], default="mean")
    parser.add_argument("--loss-mode", choices=["hybrid_mode_c", "ce_dice"], default="hybrid_mode_c")
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--ignore-other", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.92)
    parser.add_argument("--multi-roi", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage1-ckpt", type=str, default="")
    parser.add_argument("--stage1-run-dir", type=Path, default=None)
    parser.add_argument("--stage1-th", type=float, default=0.45)
    parser.add_argument("--folds-file", type=Path, default=None)
    parser.add_argument("--fold", type=int, default=-1)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--fixed-epochs-no-val-select", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-name", type=str, default="v6_5_stage2_fpn_mitb2_4ch")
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
            e2e_c3 = [
                r["Mode C (Stage1 Mask + Tissue Argmax)"]["clinical_3_dice"]
                for r in fold_reports
                if "Mode C (Stage1 Mask + Tissue Argmax)" in r
            ]
            cv_summary = {
                "n_folds_completed": len(fold_indices),
                "arch": args.arch,
                "encoder": args.encoder,
                "in_channels": 4 if args.use_wound_prior else 3,
                "oracle_roi_c3_mean": round(float(np.mean(c3_vals)), 5),
                "oracle_roi_c3_std": round(float(np.std(c3_vals)), 5),
                "oracle_roi_c4_mean": round(float(np.mean(c4_vals)), 5),
                "oracle_roi_c4_std": round(float(np.std(c4_vals)), 5),
                "e2e_mode_c_c3_mean": round(float(np.mean(e2e_c3)), 5) if e2e_c3 else None,
                "e2e_mode_c_c3_std": round(float(np.std(e2e_c3)), 5) if e2e_c3 else None,
                "combined_oof_calibration": oof_cal,
            }
            (base_out_dir / "cv_summary.json").write_text(json.dumps(cv_summary, indent=2), encoding="utf-8")
            print(
                f"\n=== STAGE 2 CV SUMMARY ({args.arch} + {args.encoder}, {cv_summary['in_channels']}ch) ===\n"
                f"ROI C3={cv_summary['oracle_roi_c3_mean']*100:.2f}% ± {cv_summary['oracle_roi_c3_std']*100:.2f}% | "
                f"ROI C4={cv_summary['oracle_roi_c4_mean']*100:.2f}% ± {cv_summary['oracle_roi_c4_std']*100:.2f}% | "
                f"ECE={oof_cal['ece']:.5f}",
                flush=True,
            )
    else:
        tr_samples = _load_split_samples("train.txt")
        va_samples = _load_split_samples("val.txt")
        s1_path = (PROJECT_DIR / args.stage1_ckpt) if args.stage1_ckpt else None
        train_single_run(args, tr_samples, va_samples, base_out_dir, device, run_label="full_train", stage1_ckpt_path=s1_path)


if __name__ == "__main__":
    main()
