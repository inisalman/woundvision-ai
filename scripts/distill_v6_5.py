"""Knowledge Distillation: compress 5-Fold (or Multi-Architecture) Teacher Ensemble into 1 ONNX-ready Student.

Supports:
  - Stage 1 distillation (`--task stage1`): compresses 5-fold Stage 1 teachers into 1 lightweight binary detector.
  - Stage 2 distillation (`--task stage2`): compresses 5-fold (or 10-model multi-arch) 4-channel Stage 2 teachers
    into 1 fast ONNX student (`FPN + mit_b2` or `Unet + efficientnet-b2`), with optional high-confidence
    semi-supervised distillation on unlabeled DFU ROI crops (Research Track, off by default).

Strict zero-leakage invariant: trains ONLY on LUTSeg/train.txt (+ hard negatives / optional DFU),
never using LUTSeg/val.txt for epoch selection or teacher supervision.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))

from roi_utils import compute_single_square_roi, crop_and_pad_square
from scripts.train_v6_stage1 import BinaryWoundDataset, _read_csv_rows
from scripts.train_v6_stage2 import (
    MEAN,
    STD,
    ROITissueDataset,
    _camera_preserving_augment,
    _load_split_samples,
    _prepare_stage2_input,
    compute_sample_weights,
)
from woundvision.evaluate import NUM_CLASSES
from woundvision.losses import (
    BinaryBCETverskyLoss,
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

DATA_DIR = PROJECT_DIR / "data"
RUNS_DIR = PROJECT_DIR / "runs"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def discover_teacher_checkpoints(teacher_dirs: list[Path], ckpt_name: str) -> list[Path]:
    found: list[Path] = []
    for d in teacher_dirs:
        if d.is_file() and d.suffix == ".pth":
            found.append(d)
            continue
        fold_ckpts = sorted(d.glob(f"fold_*/{ckpt_name}"))
        if fold_ckpts:
            found.extend(fold_ckpts)
        elif (d / ckpt_name).exists():
            found.append(d / ckpt_name)
    if not found:
        raise FileNotFoundError(f"No teacher checkpoints named {ckpt_name!r} found under {teacher_dirs}")
    return found


def load_teacher_ensemble(
    ckpt_paths: list[Path],
    classes: int,
    device: torch.device,
) -> list[tuple[nn.Module, dict]]:
    teachers: list[tuple[nn.Module, dict]] = []
    for p in ckpt_paths:
        ck = torch.load(p, map_location="cpu", weights_only=True)
        model = build_seg_model(
            arch=ck.get("arch", "Unet"),
            encoder=ck["encoder"],
            in_channels=int(ck.get("in_channels", 3)),
            classes=classes,
            pretrained=False,
        )
        model.load_state_dict(ck["model_state"], strict=True)
        model.to(device).eval()
        for param in model.parameters():
            param.requires_grad_(False)
        teachers.append((model, ck))
    return teachers


def binary_kd_loss(
    student_logits: torch.Tensor,
    teacher_probs_t: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Temperature-scaled soft binary cross-entropy distillation loss."""
    t = max(float(temperature), 0.5)
    return F.binary_cross_entropy_with_logits(student_logits / t, teacher_probs_t) * (t * t)


def multiclass_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 2.0,
    active_end: int = 5,
    pixel_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Temperature-scaled KL divergence distillation over active channels [0:active_end]."""
    t = max(float(temperature), 0.5)
    s_sub = student_logits[:, :active_end] / t
    t_sub = teacher_logits[:, :active_end] / t
    log_p_s = F.log_softmax(s_sub, dim=1)
    p_t = F.softmax(t_sub, dim=1)
    kl_map = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=1)  # (B, H, W)
    if pixel_mask is not None:
        m = pixel_mask.float()
        if m.sum() < 1.0:
            return student_logits.sum() * 0.0
        return (kl_map * m).sum() / m.sum() * (t * t)
    return kl_map.mean() * (t * t)


class UnlabeledDFUROIDataset(Dataset):
    """Unlabeled DFU ROI crops (DFUC2022 + FUSeg) for optional semi-supervised Stage 2 distillation."""

    def __init__(
        self,
        manifest_path: Path,
        image_size: int = 320,
        pad_mode: str = "mean",
        use_wound_prior: bool = True,
    ) -> None:
        self.image_size = image_size
        self.pad_mode = pad_mode
        self.use_wound_prior = use_wound_prior
        self.rows = [
            r
            for r in _read_csv_rows(manifest_path)
            if r["source"] in {"fuseg", "dfuc2022"} and r["mask_path"]
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(PROJECT_DIR / row["image_path"]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        with Image.open(PROJECT_DIR / row["mask_path"]) as mk:
            arr = np.array(mk)
            if arr.ndim == 3:
                arr = arr[..., 0]
            thresh = 127 if arr.max() > 1 else 0
            bin_arr = (arr > thresh).astype(np.uint8)
        mask = Image.fromarray(bin_arr, mode="L")
        box = compute_single_square_roi(
            bin_arr, margin=random.uniform(0.12, 0.25), min_pixels=16, jitter_shift=0.06
        )
        if box is None:
            box = (0, 0, img.width, img.height)
        sq_img, sq_mask, _ = crop_and_pad_square(img, box, mask=mask, pad_mode=self.pad_mode)
        assert sq_mask is not None
        sq_img = sq_img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        sq_mask = sq_mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        sq_img, sq_mask = _camera_preserving_augment(sq_img, sq_mask, self.pad_mode)

        img_t = torch.from_numpy(np.array(sq_img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        prior_01 = torch.from_numpy((np.array(sq_mask) > 0).astype(np.float32)).unsqueeze(0)
        if self.use_wound_prior:
            prior_01 = perturb_wound_prior(prior_01, training=True)
        return img_t, prior_01


def distill_stage1(args: argparse.Namespace, device: torch.device) -> None:
    ckpt_paths = discover_teacher_checkpoints(args.teacher_dirs, "best_stage1.pth")
    teachers = load_teacher_ensemble(ckpt_paths, classes=1, device=device)
    letterbox = bool(teachers[0][1].get("letterbox", True))
    print(
        f"Stage 1 Distillation | {len(teachers)} teachers -> student {args.student_arch} + {args.student_encoder} "
        f"@ {args.image_size}px (letterbox={letterbox}) | alpha={args.alpha} T_kd={args.kd_temp}",
        flush=True,
    )

    all_rows = _read_csv_rows(DATA_DIR / "stage1_train.csv")
    # Focus distillation on LUTSeg + hard negatives (+ optional DFU when requested)
    if args.include_dfu_stage1:
        train_rows = all_rows
    else:
        train_rows = [r for r in all_rows if r["source"] in {"lutseg_train", "normal_skin_train"}]

    train_ds = BinaryWoundDataset(
        train_rows,
        image_size=args.image_size,
        augment=True,
        lutseg_repeat=args.lutseg_repeat,
        use_letterbox=letterbox,
        synthetic_bg_hard_neg_repeat=1,
    )
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    student = build_seg_model(
        arch=args.student_arch,
        encoder=args.student_encoder,
        in_channels=3,
        classes=1,
        pretrained=not args.no_pretrained,
    ).to(device)
    ema = ModelEMA(student, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    gt_crit = BinaryBCETverskyLoss(bce_weight=0.5, tversky_weight=0.5)
    optimizer = build_optimizer_with_discriminative_lr(
        student, lr=args.lr, encoder_lr_mult=args.encoder_lr_mult, weight_decay=1e-4
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_epochs=args.epochs, warmup_epochs=min(3, max(0, args.epochs - 1))
    )

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    out_dir = RUNS_DIR / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        student.train()
        loss_sum = 0.0
        steps = 0
        for step, (images, masks, _, _, _) in enumerate(train_loader, 1):
            x = (images.to(device) - mean) / std
            masks = masks.to(device)
            with torch.no_grad():
                t_probs_sum = None
                for t_model, _ in teachers:
                    tl = t_model(x)
                    if args.teacher_tta:
                        tl_f = torch.flip(t_model(torch.flip(x, dims=[3])), dims=[3])
                        tp = 0.5 * (torch.sigmoid(tl / args.kd_temp) + torch.sigmoid(tl_f / args.kd_temp))
                    else:
                        tp = torch.sigmoid(tl / args.kd_temp)
                    t_probs_sum = tp if t_probs_sum is None else (t_probs_sum + tp)
                assert t_probs_sum is not None
                teacher_probs = t_probs_sum / float(len(teachers))

            optimizer.zero_grad()
            s_logits = student(x)
            loss_gt = gt_crit(s_logits, masks)
            loss_kd = binary_kd_loss(s_logits, teacher_probs, temperature=args.kd_temp)
            loss = (1.0 - args.alpha) * loss_gt + args.alpha * loss_kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            if ema is not None:
                ema.update(student)

            loss_sum += float(loss.item())
            steps += 1
            if args.max_steps_per_epoch > 0 and steps >= args.max_steps_per_epoch:
                break

        scheduler.step()
        avg_loss = loss_sum / max(steps, 1)
        elapsed = time.perf_counter() - t0
        history.append({"epoch": epoch, "loss": round(avg_loss, 5), "sec": round(elapsed, 1)})
        print(f"[Distill S1] Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | {elapsed:.1f}s", flush=True)

    final_model = ema.module if ema is not None else student
    ckpt_path = out_dir / "best_stage1.pth"
    torch.save(
        {
            "arch": args.student_arch,
            "encoder": args.student_encoder,
            "in_channels": 3,
            "image_size": args.image_size,
            "letterbox": letterbox,
            "distilled_from": [str(p) for p in ckpt_paths],
            "epoch": args.epochs,
            "model_state": final_model.state_dict(),
        },
        ckpt_path,
    )
    (out_dir / "metrics.json").write_text(
        json.dumps({"task": "stage1_distill", "num_teachers": len(teachers), "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved distilled Stage 1 student to {ckpt_path}", flush=True)


def distill_stage2(args: argparse.Namespace, device: torch.device) -> None:
    ckpt_paths = discover_teacher_checkpoints(args.teacher_dirs, "best_stage2.pth")
    teachers = load_teacher_ensemble(ckpt_paths, classes=NUM_CLASSES, device=device)
    pad_mode = str(teachers[0][1].get("pad_mode", "mean"))
    ignore_other = bool(teachers[0][1].get("ignore_other", True))
    use_wound_prior = bool(teachers[0][1].get("use_wound_prior", True))
    in_channels = 4 if use_wound_prior else 3
    active_end = 5 if ignore_other else NUM_CLASSES

    print(
        f"Stage 2 Distillation | {len(teachers)} teachers -> student {args.student_arch} + {args.student_encoder} "
        f"({in_channels}ch @ {args.image_size}px, pad={pad_mode}) | alpha={args.alpha} T_kd={args.kd_temp}",
        flush=True,
    )

    train_samples = _load_split_samples("train.txt")
    train_ds = ROITissueDataset(
        train_samples,
        image_size=args.image_size,
        augment=True,
        pad_mode=pad_mode,
        use_wound_prior=use_wound_prior,
    )
    pin_mem = device.type == "cuda"
    weights = compute_sample_weights(train_samples)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    unlab_iter = None
    unlab_loader = None
    if args.unlabeled_manifest is not None and args.unlabeled_manifest.exists():
        unlab_ds = UnlabeledDFUROIDataset(
            args.unlabeled_manifest,
            image_size=args.image_size,
            pad_mode=pad_mode,
            use_wound_prior=use_wound_prior,
        )
        if len(unlab_ds) > 0:
            unlab_loader = DataLoader(
                unlab_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=pin_mem,
                drop_last=True,
            )
            unlab_iter = iter(unlab_loader)
            print(
                f"  Semi-supervised KD enabled: {len(unlab_ds)} unlabeled DFU ROIs "
                f"(conf_th={args.unlab_conf_th}, weight={args.unlab_weight})",
                flush=True,
            )

    student = build_seg_model(
        arch=args.student_arch,
        encoder=args.student_encoder,
        in_channels=in_channels,
        classes=NUM_CLASSES,
        pretrained=not args.no_pretrained,
    ).to(device)
    ema = ModelEMA(student, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    gt_crit = HybridTissueLoss(
        mode="hybrid_mode_c",
        ignore_other=ignore_other,
        masked_weight=0.7,
        full_weight=0.3,
        focal_gamma=1.5,
    ).to(device)
    optimizer = build_optimizer_with_discriminative_lr(
        student, lr=args.lr, encoder_lr_mult=args.encoder_lr_mult, weight_decay=1e-4
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_epochs=args.epochs, warmup_epochs=min(3, max(0, args.epochs - 1))
    )

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    out_dir = RUNS_DIR / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        student.train()
        loss_sum = 0.0
        steps = 0

        for step, (images, priors, masks, _, _) in enumerate(train_loader, 1):
            x = _prepare_stage2_input(images.to(device), priors.to(device), mean, std, use_wound_prior)
            masks = masks.to(device)

            with torch.no_grad():
                t_logits_sum = None
                for t_model, t_ck in teachers:
                    t_ch = int(t_ck.get("in_channels", 3))
                    tx = x if t_ch == x.shape[1] else x[:, :t_ch]
                    tl = t_model(tx)
                    if args.teacher_tta:
                        tl_f = torch.flip(t_model(torch.flip(tx, dims=[3])), dims=[3])
                        tl = 0.5 * (tl + tl_f)
                    t_logits_sum = tl if t_logits_sum is None else (t_logits_sum + tl)
                assert t_logits_sum is not None
                teacher_logits = t_logits_sum / float(len(teachers))

            optimizer.zero_grad()
            s_logits = student(x)
            loss_gt = gt_crit(s_logits, masks)
            loss_kd = multiclass_kd_loss(
                s_logits, teacher_logits, temperature=args.kd_temp, active_end=active_end
            )
            loss = (1.0 - args.alpha) * loss_gt + args.alpha * loss_kd

            # Optional semi-supervised KD step on high-confidence unlabeled wound pixels
            if unlab_loader is not None and unlab_iter is not None:
                try:
                    u_imgs, u_priors = next(unlab_iter)
                except StopIteration:
                    unlab_iter = iter(unlab_loader)
                    u_imgs, u_priors = next(unlab_iter)
                ux = _prepare_stage2_input(u_imgs.to(device), u_priors.to(device), mean, std, use_wound_prior)
                with torch.no_grad():
                    u_sum = None
                    for t_model, t_ck in teachers:
                        t_ch = int(t_ck.get("in_channels", 3))
                        utx = ux if t_ch == ux.shape[1] else ux[:, :t_ch]
                        ul = t_model(utx)
                        u_sum = ul if u_sum is None else (u_sum + ul)
                    assert u_sum is not None
                    u_teacher_logits = u_sum / float(len(teachers))
                    u_probs = F.softmax(u_teacher_logits[:, :active_end], dim=1)
                    conf_mask = u_probs.max(dim=1).values >= args.unlab_conf_th
                u_s_logits = student(ux)
                u_kd = multiclass_kd_loss(
                    u_s_logits,
                    u_teacher_logits,
                    temperature=args.kd_temp,
                    active_end=active_end,
                    pixel_mask=conf_mask,
                )
                loss = loss + args.unlab_weight * u_kd

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            if ema is not None:
                ema.update(student)

            loss_sum += float(loss.item())
            steps += 1
            if args.max_steps_per_epoch > 0 and steps >= args.max_steps_per_epoch:
                break

        scheduler.step()
        avg_loss = loss_sum / max(steps, 1)
        elapsed = time.perf_counter() - t0
        history.append({"epoch": epoch, "loss": round(avg_loss, 5), "sec": round(elapsed, 1)})
        print(f"[Distill S2] Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | {elapsed:.1f}s", flush=True)

    final_model = ema.module if ema is not None else student
    ckpt_path = out_dir / "best_stage2.pth"
    torch.save(
        {
            "arch": args.student_arch,
            "encoder": args.student_encoder,
            "in_channels": in_channels,
            "image_size": args.image_size,
            "pad_mode": pad_mode,
            "ignore_other": ignore_other,
            "use_wound_prior": use_wound_prior,
            "distilled_from": [str(p) for p in ckpt_paths],
            "epoch": args.epochs,
            "model_state": final_model.state_dict(),
        },
        ckpt_path,
    )
    (out_dir / "metrics.json").write_text(
        json.dumps({"task": "stage2_distill", "num_teachers": len(teachers), "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved distilled Stage 2 student to {ckpt_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Fold Ensemble Knowledge Distillation for V6.5.")
    parser.add_argument("--task", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--teacher-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--student-arch", choices=SUPPORTED_ARCHS, default="FPN")
    parser.add_argument("--student-encoder", type=str, default="mit_b2")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--encoder-lr-mult", type=float, default=0.2)
    parser.add_argument("--ema-decay", type=float, default=0.92)
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight on KD soft-target loss vs GT loss")
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--teacher-tta", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lutseg-repeat", type=int, default=4, help="Stage 1 LUTSeg oversampling repeat")
    parser.add_argument("--include-dfu-stage1", action="store_true", help="Include DFU images during Stage 1 KD")
    parser.add_argument("--unlabeled-manifest", type=Path, default=None, help="Optional DFU CSV for semi-supervised Stage 2 KD (Research Track)")
    parser.add_argument("--unlab-conf-th", type=float, default=0.75)
    parser.add_argument("--unlab-weight", type=float, default=0.3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-name", type=str, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = get_device()
    if args.task == "stage1":
        distill_stage1(args, device)
    else:
        distill_stage2(args, device)


if __name__ == "__main__":
    main()
