"""Train and evaluate V6/V6.1 Stage 1: Binary Wound Segmentation (with Hard Negatives & 5-Fold CV)."""

from __future__ import annotations

import argparse
import csv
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

from roi_utils import IMAGENET_MEAN_RGB, letterbox_image, letterbox_mask, unletterbox_array
from woundvision.evaluate import compute_binary_calibration
from woundvision.losses import BatchAwareBinaryLoss, ModelEMA

DATA_DIR = PROJECT_DIR / "data"
LUTSEG_DIR = DATA_DIR / "LUTSeg"
RUNS_DIR = PROJECT_DIR / "runs"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_stage1_rows_for_fold(
    folds_data: dict,
    fold_idx: int,
    train_manifest: Path = DATA_DIR / "stage1_train.csv",
    val_manifest: Path = DATA_DIR / "stage1_val.csv",
) -> tuple[list[dict], list[dict]]:
    """Build leak-free Stage 1 train/val rows for a given LUTSeg CV fold.

    Keeps LUTSeg/val.txt completely locked out of training & validation!
    """
    fold_entry = folds_data["folds"][fold_idx]
    aux_train_rows = [
        r for r in _read_csv_rows(train_manifest) if r["source"] != "lutseg_train"
    ]
    normal_val_rows = [
        r for r in _read_csv_rows(val_manifest) if r["source"] == "normal_skin_val"
    ]

    fold_train_lutseg = [
        {
            "image_path": str((LUTSEG_DIR / s["image"]).relative_to(PROJECT_DIR)),
            "mask_path": str((LUTSEG_DIR / s["mask"]).relative_to(PROJECT_DIR)),
            "mask_type": "lutseg_multiclass",
            "source": "lutseg_train",
            "patient_id": s["patient_id"],
        }
        for s in fold_entry["train"]
    ]
    fold_val_lutseg = [
        {
            "image_path": str((LUTSEG_DIR / s["image"]).relative_to(PROJECT_DIR)),
            "mask_path": str((LUTSEG_DIR / s["mask"]).relative_to(PROJECT_DIR)),
            "mask_type": "lutseg_multiclass",
            "source": "lutseg_val",
            "patient_id": s["patient_id"],
        }
        for s in fold_entry["val"]
    ]
    return fold_train_lutseg + aux_train_rows, fold_val_lutseg + normal_val_rows


class BinaryWoundDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        image_size: int = 320,
        augment: bool = False,
        lutseg_repeat: int = 1,
        use_letterbox: bool = True,
    ):
        self.image_size = image_size
        self.augment = augment
        self.use_letterbox = use_letterbox
        self.rows: list[dict] = []

        for row in rows:
            reps = lutseg_repeat if row["source"] == "lutseg_train" else 1
            for _ in range(reps):
                self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def _load_mask(self, row: dict, size: tuple[int, int]) -> Image.Image:
        mtype = row["mask_type"]
        if mtype == "empty" or not row["mask_path"]:
            return Image.new("L", size, 0)

        with Image.open(PROJECT_DIR / row["mask_path"]) as mk:
            arr = np.array(mk)
            if arr.ndim == 3:
                arr = arr[..., 0]
            if mtype == "lutseg_multiclass":
                bin_arr = ((arr > 0) & (arr < 6)).astype(np.uint8) * 255
            else:
                thresh = 127 if arr.max() > 1 else 0
                bin_arr = (arr > thresh).astype(np.uint8) * 255
            return Image.fromarray(bin_arr, mode="L")

    def _apply_augment(self, img: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)
        if random.random() < 0.5:
            img = TF.vflip(img)
            mask = TF.vflip(mask)
        if random.random() < 0.5:
            k = random.choice([90, 180, 270])
            img = TF.rotate(img, k, fill=list(IMAGENET_MEAN_RGB) if self.use_letterbox else 0)
            mask = TF.rotate(mask, k, fill=0)
        if random.random() < 0.7:
            angle = random.uniform(-25.0, 25.0)
            scale = random.uniform(0.85, 1.15)
            max_dx = int(0.08 * img.width)
            max_dy = int(0.08 * img.height)
            trans = [random.randint(-max_dx, max_dx), random.randint(-max_dy, max_dy)]
            img = TF.affine(
                img,
                angle=angle,
                translate=trans,
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=TF.InterpolationMode.BILINEAR,
                fill=list(IMAGENET_MEAN_RGB) if self.use_letterbox else 0,
            )
            mask = TF.affine(
                mask,
                angle=angle,
                translate=trans,
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=TF.InterpolationMode.NEAREST,
                fill=0,
            )
        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))
        return img, mask

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(PROJECT_DIR / row["image_path"]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        mask = self._load_mask(row, img.size)

        if self.use_letterbox:
            img, lb_meta = letterbox_image(img, self.image_size, fill_rgb=IMAGENET_MEAN_RGB)
            mask = letterbox_mask(mask, lb_meta, fill_value=0)
            valid_box = torch.tensor(
                [lb_meta.pad_t, lb_meta.pad_t + lb_meta.new_h, lb_meta.pad_l, lb_meta.pad_l + lb_meta.new_w],
                dtype=torch.long,
            )
        else:
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            valid_box = torch.tensor([0, self.image_size, 0, self.image_size], dtype=torch.long)

        if self.augment:
            img, mask = self._apply_augment(img, mask)

        img_t = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        mask_t = torch.from_numpy((np.array(mask) > 127).astype(np.float32)).unsqueeze(0)
        return img_t, mask_t, row["source"], valid_box, row["image_path"]


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    collect_oof: bool = False,
    oof_grid: int = 160,
) -> tuple[dict, dict | None]:
    model.eval()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    lut_tp = lut_fp = lut_fn = 0.0
    norm_total = norm_fp_images = 0
    norm_fp_covs: list[float] = []

    oof_logits_list: list[np.ndarray] = []
    oof_targets_list: list[np.ndarray] = []
    oof_image_paths: list[str] = []
    oof_sources: list[str] = []
    oof_per_image_dice: list[float] = []

    with torch.inference_mode():
        for images, masks, sources, valid_boxes, img_paths in loader:
            images = (images.to(device) - mean) / std
            logits = model(images).cpu()  # (B, 1, H, W)
            probs = torch.sigmoid(logits)

            for i, src in enumerate(sources):
                y1, y2, x1, x2 = [int(v) for v in valid_boxes[i].tolist()]
                lg = logits[i, 0, y1:y2, x1:x2]
                pr = probs[i, 0, y1:y2, x1:x2]
                gt = masks[i, 0, y1:y2, x1:x2]
                pred = (pr >= threshold).float()

                if src == "lutseg_val":
                    tp = float((pred * gt).sum().item())
                    fp = float((pred * (1.0 - gt)).sum().item())
                    fn = float(((1.0 - pred) * gt).sum().item())
                    lut_tp += tp
                    lut_fp += fp
                    lut_fn += fn
                    img_dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
                elif src == "normal_skin_val":
                    norm_total += 1
                    cov = float(pred.mean().item()) * 100.0
                    norm_fp_covs.append(cov)
                    if cov > 1.0:
                        norm_fp_images += 1
                    img_dice = 1.0 if cov <= 1.0 else 0.0
                else:
                    img_dice = 0.0

                if collect_oof:
                    lg_pil = Image.fromarray(lg.numpy().astype(np.float32), mode="F").resize(
                        (oof_grid, oof_grid), Image.Resampling.BILINEAR
                    )
                    gt_pil = Image.fromarray((gt.numpy() > 0.5).astype(np.uint8) * 255).resize(
                        (oof_grid, oof_grid), Image.Resampling.NEAREST
                    )
                    oof_logits_list.append(np.asarray(lg_pil, dtype=np.float16))
                    oof_targets_list.append((np.asarray(gt_pil) > 127).astype(np.uint8))
                    oof_image_paths.append(str(img_paths[i]))
                    oof_sources.append(str(src))
                    oof_per_image_dice.append(round(float(img_dice), 5))

    wound_dice = (2.0 * lut_tp) / max(2.0 * lut_tp + lut_fp + lut_fn, 1.0)
    fpr = (norm_fp_images / norm_total * 100.0) if norm_total > 0 else 0.0
    mean_fp_cov = float(np.mean(norm_fp_covs)) if norm_fp_covs else 0.0
    metrics = {
        "lutseg_wound_dice": round(wound_dice, 5),
        "normal_fpr_pct": round(fpr, 2),
        "normal_mean_fp_cov_pct": round(mean_fp_cov, 3),
        "threshold": threshold,
    }

    oof_pack = None
    if collect_oof and oof_logits_list:
        logits_arr = np.stack(oof_logits_list, axis=0)
        targets_arr = np.stack(oof_targets_list, axis=0)
        probs_arr = 1.0 / (1.0 + np.exp(-np.clip(logits_arr.astype(np.float32), -30.0, 30.0)))
        lut_idx = [i for i, s in enumerate(oof_sources) if s == "lutseg_val"]
        if lut_idx:
            cal = compute_binary_calibration(probs_arr[lut_idx], targets_arr[lut_idx])
            metrics["calibration"] = cal
        oof_pack = {
            "logits": logits_arr,
            "targets": targets_arr,
            "image_paths": np.array(oof_image_paths),
            "sources": np.array(oof_sources),
            "per_image_dice": np.array(oof_per_image_dice, dtype=np.float32),
        }

    return metrics, oof_pack


def train_single_run(
    args: argparse.Namespace,
    train_rows: list[dict],
    val_rows: list[dict],
    out_dir: Path,
    device: torch.device,
    run_label: str,
) -> tuple[dict, dict | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Stage 1 [{run_label}] | encoder={args.encoder} | size={args.image_size} | "
        f"letterbox={args.letterbox} | loss={args.loss_mode} | ema={args.ema_decay} | device={device}",
        flush=True,
    )

    train_ds = BinaryWoundDataset(
        train_rows,
        args.image_size,
        augment=True,
        lutseg_repeat=args.lutseg_repeat,
        use_letterbox=args.letterbox,
    )
    val_ds = BinaryWoundDataset(
        val_rows,
        args.image_size,
        augment=False,
        lutseg_repeat=1,
        use_letterbox=args.letterbox,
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
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    model = smp.Unet(
        encoder_name=args.encoder,
        encoder_weights=None if args.no_pretrained else "imagenet",
        in_channels=3,
        classes=1,
        activation=None,
    ).to(device)

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    if args.loss_mode == "batch_bce_dice":
        criterion: nn.Module = BatchAwareBinaryLoss(bce_weight=0.5, dice_weight=0.5, smooth_ratio=0.01)
    else:
        bce = nn.BCEWithLogitsLoss()
        dice = smp.losses.DiceLoss(mode="binary", from_logits=True)

        class _LegacyLoss(nn.Module):
            def forward(self, lg: torch.Tensor, mk: torch.Tensor) -> torch.Tensor:
                return 0.5 * bce(lg, mk) + 0.5 * dice(lg, mk)

        criterion = _LegacyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-5)

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    best_dice = -1.0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps_done = 0
        for step, (images, masks, _, _, _) in enumerate(train_loader, 1):
            images = (images.to(device) - mean) / std
            masks = masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            running_loss += float(loss.item())
            steps_done += 1
            if step == 1 or step % 25 == 0 or step == len(train_loader):
                print(f"  [{run_label} E{epoch:02d}] step {step:03d}/{len(train_loader)} loss={loss.item():.4f}", flush=True)
            if args.max_steps_per_epoch > 0 and steps_done >= args.max_steps_per_epoch:
                break
        scheduler.step()

        train_loss = running_loss / max(steps_done, 1)
        eval_model = ema.module if ema is not None else model
        val_metrics, _ = evaluate(eval_model, val_loader, device, threshold=0.5, collect_oof=False)
        elapsed = time.perf_counter() - t0
        record = {"epoch": epoch, "train_loss": round(train_loss, 5), **val_metrics, "sec": round(elapsed, 1)}
        history.append(record)
        print(
            f"[{run_label}] Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
            f"LUTSeg Wound Dice={val_metrics['lutseg_wound_dice']*100:.2f}% | "
            f"Normal FPR={val_metrics['normal_fpr_pct']:.1f}% ({val_metrics['normal_mean_fp_cov_pct']:.2f}% px) | {elapsed:.1f}s",
            flush=True,
        )

        save_this = (
            (epoch == args.epochs)
            if args.fixed_epochs_no_val_select
            else (val_metrics["lutseg_wound_dice"] > best_dice)
        )
        if save_this:
            best_dice = val_metrics["lutseg_wound_dice"]
            torch.save(
                {
                    "encoder": args.encoder,
                    "image_size": args.image_size,
                    "letterbox": args.letterbox,
                    "loss_mode": args.loss_mode,
                    "ema_used": ema is not None,
                    "epoch": epoch,
                    "lutseg_wound_dice": best_dice,
                    "normal_fpr_pct": val_metrics["normal_fpr_pct"],
                    "model_state": eval_model.state_dict(),
                },
                out_dir / "best_stage1.pth",
            )

    best_ckpt = torch.load(out_dir / "best_stage1.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state"])
    model.to(device)

    print(f"\n[{run_label}] Threshold sweep on best Stage 1 checkpoint:", flush=True)
    best_t, best_t_dice = 0.5, -1.0
    sweep_results = []
    for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
        m, _ = evaluate(model, val_loader, device, threshold=th, collect_oof=False)
        sweep_results.append(m)
        print(f"  th={th:.1f} -> Wound Dice={m['lutseg_wound_dice']*100:.2f}%, Normal FPR={m['normal_fpr_pct']:.1f}%", flush=True)
        if m["lutseg_wound_dice"] > best_t_dice:
            best_t, best_t_dice = th, m["lutseg_wound_dice"]

    final_metrics, oof_pack = evaluate(model, val_loader, device, threshold=best_t, collect_oof=True)
    if oof_pack is not None:
        np.savez_compressed(out_dir / "oof_stage1_logits.npz", **oof_pack)

    summary = {
        "run_label": run_label,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "best_epoch": best_ckpt["epoch"],
        "best_lutseg_wound_dice_th05": best_dice,
        "best_threshold": best_t,
        "best_lutseg_wound_dice": best_t_dice,
        "final_metrics": final_metrics,
        "threshold_sweep": sweep_results,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'best_stage1.pth'} (best Wound Dice={best_t_dice*100:.2f}% @ th={best_t})", flush=True)
    return summary, oof_pack


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V6/V6.1 Stage 1 Binary Wound Detector.")
    parser.add_argument("--encoder", type=str, default="resnet18")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lutseg-repeat", type=int, default=3)
    parser.add_argument("--letterbox", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--loss-mode", choices=["batch_bce_dice", "legacy"], default="batch_bce_dice")
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--folds-file", type=Path, default=None, help="Path to data/LUTSeg/folds_5.json for CV")
    parser.add_argument("--fold", type=int, default=-1, help="Single fold index (0..K-1) when --folds-file is set")
    parser.add_argument("--all-folds", action="store_true", help="Run all folds in --folds-file and aggregate OOF")
    parser.add_argument("--skip-existing", action="store_true", help="Skip folds that already have checkpoint + OOF saved")
    parser.add_argument("--fixed-epochs-no-val-select", action="store_true", help="Save final epoch EMA weights without selecting epoch on val set")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (use 2 on Colab/Linux CUDA)")
    parser.add_argument("--no-pretrained", action="store_true", help="Skip downloading ImageNet weights (offline/smoke test)")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0, help="Cap steps/epoch for quick smoke testing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-name", type=str, default="v6_1_stage1_resnet18")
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
            raise ValueError(f"Invalid fold index {fold_indices} for n_folds={n_folds}. Pass --fold 0..{n_folds-1} or --all-folds.")

        fold_summaries = []
        oof_lut_logits: list[np.ndarray] = []
        oof_lut_targets: list[np.ndarray] = []
        oof_lut_paths: list[str] = []
        oof_lut_dices: list[float] = []

        for f_idx in fold_indices:
            fold_dir = base_out_dir / f"fold_{f_idx}"
            if (
                args.skip_existing
                and (fold_dir / "best_stage1.pth").exists()
                and (fold_dir / "metrics.json").exists()
                and (fold_dir / "oof_stage1_logits.npz").exists()
            ):
                print(f"[fold_{f_idx}] Skipping (already completed in {fold_dir})", flush=True)
                summary = json.loads((fold_dir / "metrics.json").read_text(encoding="utf-8"))
                npz = np.load(fold_dir / "oof_stage1_logits.npz", allow_pickle=False)
                oof_pack = {k: npz[k] for k in npz.files}
            else:
                torch.manual_seed(args.seed + f_idx)
                np.random.seed(args.seed + f_idx)
                random.seed(args.seed + f_idx)
                tr_rows, va_rows = build_stage1_rows_for_fold(folds_data, f_idx)
                summary, oof_pack = train_single_run(
                    args, tr_rows, va_rows, fold_dir, device, run_label=f"fold_{f_idx}"
                )
            fold_summaries.append(summary)
            if oof_pack is not None:
                lut_mask = oof_pack["sources"] == "lutseg_val"
                oof_lut_logits.append(oof_pack["logits"][lut_mask])
                oof_lut_targets.append(oof_pack["targets"][lut_mask])
                oof_lut_paths.extend(oof_pack["image_paths"][lut_mask].tolist())
                oof_lut_dices.extend(oof_pack["per_image_dice"][lut_mask].tolist())

        if oof_lut_logits:
            all_logits = np.concatenate(oof_lut_logits, axis=0)
            all_targets = np.concatenate(oof_lut_targets, axis=0)
            all_probs = 1.0 / (1.0 + np.exp(-np.clip(all_logits.astype(np.float32), -30.0, 30.0)))
            best_oof_th, best_oof_dice = 0.5, -1.0
            oof_sweep = []
            for th in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
                pred = (all_probs >= th).astype(np.float64)
                gt = all_targets.astype(np.float64)
                tp = float((pred * gt).sum())
                fp = float((pred * (1.0 - gt)).sum())
                fn = float(((1.0 - pred) * gt).sum())
                wd = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
                oof_sweep.append({"threshold": th, "oof_wound_dice": round(wd, 5)})
                if wd > best_oof_dice:
                    best_oof_th, best_oof_dice = th, wd

            oof_cal = compute_binary_calibration(all_probs, all_targets)
            np.savez_compressed(
                base_out_dir / "oof_stage1_combined.npz",
                logits=all_logits,
                targets=all_targets,
                image_paths=np.array(oof_lut_paths),
                per_image_dice=np.array(oof_lut_dices, dtype=np.float32),
            )
            cv_summary = {
                "n_folds_completed": len(fold_indices),
                "mean_fold_wound_dice": round(float(np.mean([s["best_lutseg_wound_dice"] for s in fold_summaries])), 5),
                "std_fold_wound_dice": round(float(np.std([s["best_lutseg_wound_dice"] for s in fold_summaries])), 5),
                "combined_oof_best_threshold": best_oof_th,
                "combined_oof_wound_dice": round(best_oof_dice, 5),
                "combined_oof_calibration": oof_cal,
                "oof_threshold_sweep": oof_sweep,
            }
            (base_out_dir / "cv_summary.json").write_text(json.dumps(cv_summary, indent=2), encoding="utf-8")
            print(
                f"\n=== STAGE 1 CV SUMMARY ===\n"
                f"Combined OOF Wound Dice = {best_oof_dice*100:.2f}% @ th={best_oof_th} | "
                f"ECE={oof_cal['ece']:.5f} | NLL={oof_cal['nll']:.5f}",
                flush=True,
            )
    else:
        tr_rows = _read_csv_rows(DATA_DIR / "stage1_train.csv")
        va_rows = _read_csv_rows(DATA_DIR / "stage1_val.csv")
        train_single_run(args, tr_rows, va_rows, base_out_dir, device, run_label="full_train")


if __name__ == "__main__":
    main()
