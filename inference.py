"""Lightweight Two-Stage ONNX Runtime inference engine for WoundVision AI (V6 / V6.1)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
import urllib.request

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from roi_utils import (
    IMAGENET_MEAN_RGB,
    compute_single_square_roi,
    crop_and_pad_square,
    extract_filtered_multi_rois,
    letterbox_image,
    unletterbox_array,
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# 1. Project & runtime configuration
PROJECT_DIR = Path(__file__).resolve().parent

DEFAULT_STAGE1_URL = (
    "https://huggingface.co/salmanid/woundvision-ai/resolve/main/"
    "woundvision_v6_stage1_wound.onnx"
)
DEFAULT_STAGE2_URL = (
    "https://huggingface.co/salmanid/woundvision-ai/resolve/main/"
    "woundvision_v6_stage2_tissue.onnx"
)

STAGE1_MODEL_PATH = Path(
    os.getenv(
        "STAGE1_MODEL_PATH",
        str(PROJECT_DIR / "models" / "woundvision_v6_stage1_wound.onnx"),
    )
)
STAGE2_MODEL_PATH = Path(
    os.getenv(
        "STAGE2_MODEL_PATH",
        str(PROJECT_DIR / "models" / "woundvision_v6_stage2_tissue.onnx"),
    )
)

STAGE1_MODEL_URL = os.getenv("STAGE1_MODEL_URL", DEFAULT_STAGE1_URL).strip()
STAGE2_MODEL_URL = os.getenv("STAGE2_MODEL_URL", DEFAULT_STAGE2_URL).strip()
MODEL_AUTH_TOKEN = os.getenv("MODEL_AUTH_TOKEN", "").strip()

ORT_INTRA_THREADS = int(os.getenv("ORT_INTRA_THREADS", "2"))
ORT_INTER_THREADS = int(os.getenv("ORT_INTER_THREADS", "1"))

STAGE1_SIZE = int(os.getenv("STAGE1_SIZE", "320"))
STAGE2_SIZE = int(os.getenv("STAGE2_SIZE", "320"))
STAGE1_THRESHOLD = float(os.getenv("STAGE1_THRESHOLD", "0.3"))
ROI_MARGIN = float(os.getenv("ROI_MARGIN", "0.18"))
MIN_WOUND_PIXELS = int(os.getenv("MIN_WOUND_PIXELS", "16"))
NUM_CLASSES = 6

# V6.1 Phase A controls (defaults stay 100% parity-safe with currently deployed V6 ONNX weights)
STAGE1_LETTERBOX = _env_bool("STAGE1_LETTERBOX", False)
STAGE1_PROB_UPSAMPLE = _env_bool("STAGE1_PROB_UPSAMPLE", False)
MULTI_ROI_ENABLED = _env_bool("MULTI_ROI_ENABLED", False)
MAX_ROIS = int(os.getenv("MAX_ROIS", "3"))
MIN_COMPONENT_RATIO = float(os.getenv("MIN_COMPONENT_RATIO", "0.025"))
ROI_MERGE_IOU = float(os.getenv("ROI_MERGE_IOU", "0.10"))
ROI_SPLIT_AREA_RATIO = float(os.getenv("ROI_SPLIT_AREA_RATIO", "1.8"))
ROI_PAD_MODE = os.getenv("ROI_PAD_MODE", "black").strip().lower()
IGNORE_OTHER_CLASS = _env_bool("IGNORE_OTHER_CLASS", False)
STAGE1_TEMPERATURE = float(os.getenv("STAGE1_TEMPERATURE", "1.0"))
STAGE2_TEMPERATURE = float(os.getenv("STAGE2_TEMPERATURE", "1.0"))

# ImageNet normalization constants matching training/evaluation
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

DEVICE = "cpu (onnxruntime)"


@dataclass
class TwoStageModel:
    stage1: ort.InferenceSession
    stage2: ort.InferenceSession


@dataclass
class PredictionResult:
    mask: np.ndarray
    stage1_ms: float
    stage2_ms: float
    inference_ms: float
    stage1_max_prob: float
    stage1_mean_prob: float | None
    stage2_confidence: float | None
    stage2_entropy: float | None
    stage2_ran: bool
    roi_count: int = 0


def _ensure_model_file(model_path: Path, model_url: str) -> Path:
    """Ensure ONNX model exists locally, downloading from URL if missing."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    if not model_url:
        raise FileNotFoundError(
            f"ONNX model not found at {model_path} and no download URL configured."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".onnx.tmp")

    headers = {"User-Agent": "WoundVision-AI/6.1"}
    if MODEL_AUTH_TOKEN:
        headers["Authorization"] = f"Bearer {MODEL_AUTH_TOKEN}"

    print(f"Downloading {model_path.name} from {model_url} ...", flush=True)
    req = urllib.request.Request(model_url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)

    tmp_path.replace(model_path)
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"Downloaded {model_path.name} ({size_mb:.2f} MB)", flush=True)
    return model_path


def _create_session(path: Path) -> ort.InferenceSession:
    """Create a low-RAM ONNX Runtime CPU session tuned for shared VPS containers."""
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = ORT_INTRA_THREADS
    sess_options.inter_op_num_threads = ORT_INTER_THREADS
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Disable large pre-allocated CPU memory arenas so two-stage peak RSS stays ~515 MB
    sess_options.enable_mem_pattern = False
    sess_options.enable_cpu_mem_arena = False
    return ort.InferenceSession(
        str(path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def _infer_session_size(session: ort.InferenceSession, fallback: int) -> int:
    """Read static spatial input size from ONNX session to prevent silent train-export mismatches."""
    try:
        shape = session.get_inputs()[0].shape
        if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0:
            return int(shape[2])
    except Exception:
        pass
    return fallback


def _infer_session_in_channels(session: ort.InferenceSession, fallback: int = 3) -> int:
    """Auto-detect 3-channel (RGB) vs 4-channel (RGB + Stage1 wound prior) ONNX input."""
    try:
        shape = session.get_inputs()[0].shape
        if len(shape) >= 4 and isinstance(shape[1], int) and shape[1] > 0:
            return int(shape[1])
    except Exception:
        pass
    return fallback


# 2. Load Stage 1 + Stage 2 ONNX sessions
def load_model() -> TwoStageModel:
    s1_path = _ensure_model_file(STAGE1_MODEL_PATH, STAGE1_MODEL_URL)
    s2_path = _ensure_model_file(STAGE2_MODEL_PATH, STAGE2_MODEL_URL)
    return TwoStageModel(
        stage1=_create_session(s1_path),
        stage2=_create_session(s2_path),
    )


# 3. Image preprocessing
def _image_to_tensor(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    arr = (arr - MEAN) / STD
    return np.ascontiguousarray(arr, dtype=np.float32)


def preprocess_image(image: Image.Image, size: int = STAGE1_SIZE) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    return _image_to_tensor(image)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray, axis: int = 0) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.clip(np.sum(exp, axis=axis, keepdims=True), 1e-12, None)


def _compute_square_roi(binary_mask: np.ndarray, margin: float = ROI_MARGIN):
    return compute_single_square_roi(
        binary_mask,
        margin=margin,
        min_pixels=MIN_WOUND_PIXELS,
        jitter_shift=0.0,
    )


# 4. Two-Stage Segmentation prediction
def predict_with_telemetry(
    model: TwoStageModel,
    image: Image.Image,
    *,
    stage1_threshold: float | None = None,
    stage1_letterbox: bool | None = None,
    stage1_prob_upsample: bool | None = None,
    multi_roi: bool | None = None,
    max_rois: int | None = None,
    min_component_ratio: float | None = None,
    roi_merge_iou: float | None = None,
    roi_split_area_ratio: float | None = None,
    roi_margin: float | None = None,
    roi_pad_mode: str | None = None,
    ignore_other_class: bool | None = None,
    stage1_temperature: float | None = None,
    stage2_temperature: float | None = None,
) -> PredictionResult:
    """Run Two-Stage ONNX segmentation and return mask alongside timing & confidence metrics."""
    t_total_start = time.perf_counter()
    orig = ImageOps.exif_transpose(image).convert("RGB")

    s1_th = STAGE1_THRESHOLD if stage1_threshold is None else float(stage1_threshold)
    use_lb = STAGE1_LETTERBOX if stage1_letterbox is None else bool(stage1_letterbox)
    use_prob_up = STAGE1_PROB_UPSAMPLE if stage1_prob_upsample is None else bool(stage1_prob_upsample)
    use_multi_roi = MULTI_ROI_ENABLED if multi_roi is None else bool(multi_roi)
    cap_rois = MAX_ROIS if max_rois is None else int(max_rois)
    comp_ratio = MIN_COMPONENT_RATIO if min_component_ratio is None else float(min_component_ratio)
    merge_iou = ROI_MERGE_IOU if roi_merge_iou is None else float(roi_merge_iou)
    split_ratio = ROI_SPLIT_AREA_RATIO if roi_split_area_ratio is None else float(roi_split_area_ratio)
    margin = ROI_MARGIN if roi_margin is None else float(roi_margin)
    pad_mode = ROI_PAD_MODE if roi_pad_mode is None else str(roi_pad_mode).strip().lower()
    ignore_other = IGNORE_OTHER_CLASS if ignore_other_class is None else bool(ignore_other_class)
    t1 = max(1e-3, STAGE1_TEMPERATURE if stage1_temperature is None else float(stage1_temperature))
    t2 = max(1e-3, STAGE2_TEMPERATURE if stage2_temperature is None else float(stage2_temperature))

    s1_size = _infer_session_size(model.stage1, STAGE1_SIZE)
    s2_size = _infer_session_size(model.stage2, STAGE2_SIZE)
    s2_in_channels = _infer_session_in_channels(model.stage2, 3)

    # Stage 1: Binary wound localization with sequential H-Flip TTA (low-RAM b=1)
    t_s1_start = time.perf_counter()
    lb_meta = None
    if use_lb:
        s1_pil, lb_meta = letterbox_image(orig, s1_size, fill_rgb=IMAGENET_MEAN_RGB)
        x1 = _image_to_tensor(s1_pil)
    else:
        x1 = preprocess_image(orig, s1_size)

    s1_in_name = model.stage1.get_inputs()[0].name
    l1_orig = model.stage1.run(None, {s1_in_name: x1})[0]
    l1_flip = model.stage1.run(None, {s1_in_name: np.ascontiguousarray(x1[:, :, :, ::-1])})[0]
    p1_full = 0.5 * (_sigmoid(l1_orig[0, 0] / t1) + _sigmoid(l1_flip[0, 0] / t1)[:, ::-1])

    if use_lb and lb_meta is not None:
        p1_valid = p1_full[
            lb_meta.pad_t : lb_meta.pad_t + lb_meta.new_h,
            lb_meta.pad_l : lb_meta.pad_l + lb_meta.new_w,
        ]
    else:
        p1_valid = p1_full

    s1_pos_grid = p1_valid >= s1_th
    stage1_max_prob = round(float(p1_valid.max()), 4)
    p1_orig: np.ndarray | None = None

    if use_multi_roi:
        cleaned_grid, rois = extract_filtered_multi_rois(
            s1_pos_grid,
            orig.size,
            margin=margin,
            min_pixels_orig=MIN_WOUND_PIXELS,
            min_component_ratio=comp_ratio,
            merge_iou_threshold=merge_iou,
            split_area_ratio_threshold=split_ratio,
            max_rois=cap_rois,
        )
        cleaned_prob_grid = np.where(cleaned_grid, p1_valid, 0.0).astype(np.float32)
        if use_prob_up or s2_in_channels == 4:
            p1_orig = np.asarray(
                Image.fromarray(cleaned_prob_grid, mode="F").resize(
                    orig.size, Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
        if use_prob_up and p1_orig is not None:
            s1_bin = p1_orig >= s1_th
            if rois and not np.any(s1_bin):
                s1_bin = (
                    np.asarray(
                        Image.fromarray(cleaned_grid.astype(np.uint8) * 255).resize(
                            orig.size, Image.Resampling.NEAREST
                        )
                    )
                    > 127
                )
        else:
            s1_bin = (
                np.asarray(
                    Image.fromarray(cleaned_grid.astype(np.uint8) * 255).resize(
                        orig.size, Image.Resampling.NEAREST
                    )
                )
                > 127
            )
        stage1_mean_prob = (
            round(float(p1_valid[cleaned_grid].mean()), 4) if np.any(cleaned_grid) else None
        )
    else:
        if use_prob_up or s2_in_channels == 4:
            if use_lb and lb_meta is not None:
                p1_orig = unletterbox_array(p1_full, lb_meta, is_label=False)
            else:
                p1_orig = np.asarray(
                    Image.fromarray(p1_valid.astype(np.float32), mode="F").resize(
                        orig.size, Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                )
        if use_prob_up and p1_orig is not None:
            s1_bin = p1_orig >= s1_th
        else:
            s1_bin = (
                np.asarray(
                    Image.fromarray(s1_pos_grid.astype(np.uint8) * 255).resize(
                        orig.size, Image.Resampling.NEAREST
                    )
                )
                > 127
            )
        stage1_mean_prob = (
            round(float(p1_valid[s1_pos_grid].mean()), 4) if np.any(s1_pos_grid) else None
        )
        single_box = _compute_square_roi(s1_bin, margin=margin)
        rois = [single_box] if single_box is not None else []

    stage1_ms = round((time.perf_counter() - t_s1_start) * 1000.0, 2)

    full_mask = np.zeros((orig.height, orig.width), dtype=np.uint8)
    if not rois:
        inference_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        return PredictionResult(
            mask=full_mask,
            stage1_ms=stage1_ms,
            stage2_ms=0.0,
            inference_ms=inference_ms,
            stage1_max_prob=stage1_max_prob,
            stage1_mean_prob=None,
            stage2_confidence=None,
            stage2_entropy=None,
            stage2_ran=False,
            roi_count=0,
        )

    # Stage 2: High-resolution tissue classification sequentially per ROI (low-RAM b=1)
    t_s2_start = time.perf_counter()
    s2_in_name = model.stage2.get_inputs()[0].name
    tissue_end = 5 if ignore_other else NUM_CLASSES
    num_tissue_classes = tissue_end - 1

    best_conf_map = np.full((orig.height, orig.width), -1.0, dtype=np.float32) if len(rois) > 1 else None
    conf_sum = 0.0
    entropy_sum = 0.0
    conf_pixels = 0

    for box in rois:
        sq_img, _, meta = crop_and_pad_square(orig, box, mask=None, pad_mode=pad_mode)
        x2_rgb = preprocess_image(sq_img, s2_size)
        if s2_in_channels == 4:
            # Build 4th wound-prior channel from Stage 1 continuous probability map, encoded to [-1, +1]
            prior_src = p1_orig if p1_orig is not None else s1_bin.astype(np.float32)
            p_crop = prior_src[meta.y1 : meta.y2, meta.x1 : meta.x2]
            sq_prior = np.zeros((meta.side, meta.side), dtype=np.float32)
            sq_prior[meta.pad_t : meta.pad_t + meta.ch, meta.pad_l : meta.pad_l + meta.cw] = p_crop
            prior_resized = np.asarray(
                Image.fromarray(sq_prior, mode="F").resize(
                    (s2_size, s2_size), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            prior_enc = ((np.clip(prior_resized, 0.0, 1.0) - 0.5) * 2.0)[None, None, :, :]
            x2 = np.ascontiguousarray(np.concatenate([x2_rgb, prior_enc], axis=1), dtype=np.float32)
        else:
            x2 = x2_rgb
        l2 = model.stage2.run(None, {s2_in_name: x2})[0]

        tissue_logits = l2[0, 1:tissue_end]
        # Temperature scaling is monotonic -> argmax is identical to unscaled logits
        scaled_logits = tissue_logits / t2
        tissue_probs = _softmax(scaled_logits, axis=0)
        max_probs = tissue_probs.max(axis=0).astype(np.float32)
        tissue_pred = (tissue_logits.argmax(axis=0) + 1).astype(np.uint8)

        sq_pred = np.asarray(
            Image.fromarray(tissue_pred).resize((meta.side, meta.side), Image.Resampling.NEAREST)
        )
        crop_pred = sq_pred[meta.pad_t : meta.pad_t + meta.ch, meta.pad_l : meta.pad_l + meta.cw]

        if best_conf_map is None:
            full_mask[meta.y1 : meta.y2, meta.x1 : meta.x2] = crop_pred
        else:
            sq_conf = np.asarray(
                Image.fromarray(max_probs, mode="F").resize(
                    (meta.side, meta.side), Image.Resampling.BILINEAR
                )
            )
            crop_conf = sq_conf[meta.pad_t : meta.pad_t + meta.ch, meta.pad_l : meta.pad_l + meta.cw]
            cur_conf = best_conf_map[meta.y1 : meta.y2, meta.x1 : meta.x2]
            take = crop_conf > cur_conf
            dst = full_mask[meta.y1 : meta.y2, meta.x1 : meta.x2]
            dst[take] = crop_pred[take]
            cur_conf[take] = crop_conf[take]

        # Accumulate Stage 2 confidence & normalized entropy within Stage 1 wound mask for this ROI
        s1_crop_mask = s1_bin[meta.y1 : meta.y2, meta.x1 : meta.x2]
        sq_s1 = np.zeros((meta.side, meta.side), dtype=np.uint8)
        sq_s1[meta.pad_t : meta.pad_t + meta.ch, meta.pad_l : meta.pad_l + meta.cw] = (
            s1_crop_mask.astype(np.uint8) * 255
        )
        s1_at_s2 = (
            np.asarray(
                Image.fromarray(sq_s1).resize((s2_size, s2_size), Image.Resampling.NEAREST)
            )
            > 127
        )
        roi_px = int(s1_at_s2.sum())
        if roi_px > 0:
            entropy = -(
                tissue_probs * np.log(np.clip(tissue_probs, 1e-7, 1.0))
            ).sum(axis=0) / np.log(float(num_tissue_classes))
            conf_sum += float(max_probs[s1_at_s2].sum())
            entropy_sum += float(entropy[s1_at_s2].sum())
            conf_pixels += roi_px

    full_mask[~s1_bin] = 0

    stage2_confidence = round(conf_sum / conf_pixels, 4) if conf_pixels > 0 else None
    stage2_entropy = round(entropy_sum / conf_pixels, 4) if conf_pixels > 0 else None

    stage2_ms = round((time.perf_counter() - t_s2_start) * 1000.0, 2)
    inference_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    return PredictionResult(
        mask=full_mask,
        stage1_ms=stage1_ms,
        stage2_ms=stage2_ms,
        inference_ms=inference_ms,
        stage1_max_prob=stage1_max_prob,
        stage1_mean_prob=stage1_mean_prob,
        stage2_confidence=stage2_confidence,
        stage2_entropy=stage2_entropy,
        stage2_ran=True,
        roi_count=len(rois),
    )


def predict(model: TwoStageModel, image: Image.Image) -> np.ndarray:
    return predict_with_telemetry(model, image).mask


# Tissue color mapping
TISSUE_COLORS = {
    1: (236, 72, 153),    # Epithelial (#EC4899)
    2: (234, 179, 8),     # Slough (#EAB308)
    3: (220, 38, 38),     # Granulation (#DC2626)
    4: (38, 38, 38),      # Necrotic (#262626)
    5: (168, 85, 247),    # Other (#A855F7)
}


def generate_overlay(
    image: Image.Image,
    mask: np.ndarray,
    alpha: float = 0.5,
) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")

    if mask.shape[1] != image.width or mask.shape[0] != image.height:
        mask_np = np.asarray(
            Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST)
        )
    else:
        mask_np = mask

    original = np.asarray(image, dtype=np.float32)
    overlay = original.copy()

    for class_id, color in TISSUE_COLORS.items():
        tissue_pixels = mask_np == class_id
        if np.any(tissue_pixels):
            overlay[tissue_pixels] = (
                (1.0 - alpha) * original[tissue_pixels]
                + alpha * np.array(color, dtype=np.float32)
            )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)


# Tissue class mapping
CLASS_NAMES = {
    0: "background",
    1: "epithelial",
    2: "slough",
    3: "granulation",
    4: "necrotic",
    5: "other",
}


def calculate_tissue_percentage(mask: np.ndarray) -> dict:
    total_pixels = int(mask.size)
    wound_pixels = int(np.isin(mask, [1, 2, 3, 4, 5]).sum())

    results = {}
    for class_id, class_name in CLASS_NAMES.items():
        if class_id == 0:
            continue

        pixels = int((mask == class_id).sum())
        percentage = (
            pixels / wound_pixels * 100.0
            if wound_pixels > 0
            else None
        )

        results[class_name] = {
            "pixels": pixels,
            "percentage": round(percentage, 2) if percentage is not None else None,
        }

    return {
        "total_pixels": total_pixels,
        "wound_pixels": wound_pixels,
        "wound_detected": wound_pixels > 0,
        "wound_coverage": round(wound_pixels / total_pixels * 100.0, 2),
        "tissues": results,
    }


if __name__ == "__main__":
    models = load_model()
    print("=== WOUNDVISION AI V6/V6.1-TWOSTAGE (ONNX RUNTIME) ===")
    print("Stage 1:", STAGE1_MODEL_PATH)
    print("Stage 2:", STAGE2_MODEL_PATH)
    print("Multi-ROI:", MULTI_ROI_ENABLED, "| Max ROIs:", MAX_ROIS, "| Letterbox:", STAGE1_LETTERBOX, "| Pad:", ROI_PAD_MODE)
    print("Temperatures (T1/T2):", STAGE1_TEMPERATURE, "/", STAGE2_TEMPERATURE)
    print("Threads (intra/inter):", ORT_INTRA_THREADS, "/", ORT_INTER_THREADS)
    print("Models loaded successfully!")
