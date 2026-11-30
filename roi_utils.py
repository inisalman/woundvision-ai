"""Pure-NumPy & Pillow geometry, letterbox, padding, and multi-ROI utilities.

Shared single source of truth between training scripts and production ONNX inference
(zero SciPy / OpenCV / PyTorch dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
from PIL import Image


# Rounded ImageNet RGB mean (0.485, 0.456, 0.406) * 255 -> normalizes near 0.0
IMAGENET_MEAN_RGB: tuple[int, int, int] = (124, 116, 104)


@dataclass(frozen=True)
class LetterboxMeta:
    orig_w: int
    orig_h: int
    target_size: int
    pad_l: int
    pad_t: int
    new_w: int
    new_h: int


@dataclass(frozen=True)
class SquareCropMeta:
    x1: int
    y1: int
    x2: int
    y2: int
    pad_l: int
    pad_t: int
    side: int
    cw: int
    ch: int


@dataclass(frozen=True)
class ComponentStats:
    label: int
    area: int
    x_min: int
    y_min: int
    x_max: int
    y_max: int


def letterbox_image(
    image: Image.Image,
    target_size: int,
    fill_rgb: tuple[int, int, int] = IMAGENET_MEAN_RGB,
    resample: Image.Resampling = Image.Resampling.BILINEAR,
) -> tuple[Image.Image, LetterboxMeta]:
    """Resize image preserving aspect ratio and pad symmetrically to square target_size."""
    orig_w, orig_h = image.size
    scale = target_size / float(max(orig_w, orig_h))
    new_w = max(1, min(target_size, int(round(orig_w * scale))))
    new_h = max(1, min(target_size, int(round(orig_h * scale))))

    resized = image.resize((new_w, new_h), resample)
    pad_l = (target_size - new_w) // 2
    pad_t = (target_size - new_h) // 2

    canvas = Image.new("RGB", (target_size, target_size), fill_rgb)
    canvas.paste(resized, (pad_l, pad_t))

    meta = LetterboxMeta(
        orig_w=orig_w,
        orig_h=orig_h,
        target_size=target_size,
        pad_l=pad_l,
        pad_t=pad_t,
        new_w=new_w,
        new_h=new_h,
    )
    return canvas, meta


def letterbox_mask(
    mask: Image.Image,
    meta: LetterboxMeta,
    fill_value: int = 0,
) -> Image.Image:
    """Apply the exact LetterboxMeta transform to a single-channel mask using NEAREST."""
    resized = mask.resize((meta.new_w, meta.new_h), Image.Resampling.NEAREST)
    canvas = Image.new(mask.mode, (meta.target_size, meta.target_size), fill_value)
    canvas.paste(resized, (meta.pad_l, meta.pad_t))
    return canvas


def unletterbox_array(
    arr: np.ndarray,
    meta: LetterboxMeta,
    *,
    is_label: bool = False,
) -> np.ndarray:
    """Remove letterbox padding and resize a 2D (H, W) or 3D (C, H, W) array back to orig size."""
    resample = Image.Resampling.NEAREST if is_label else Image.Resampling.BILINEAR
    y1, y2 = meta.pad_t, meta.pad_t + meta.new_h
    x1, x2 = meta.pad_l, meta.pad_l + meta.new_w

    if arr.ndim == 2:
        cropped = arr[y1:y2, x1:x2]
        if is_label:
            pil = Image.fromarray(cropped.astype(np.uint8))
            return np.asarray(pil.resize((meta.orig_w, meta.orig_h), resample), dtype=arr.dtype)
        pil = Image.fromarray(cropped.astype(np.float32), mode="F")
        return np.asarray(pil.resize((meta.orig_w, meta.orig_h), resample), dtype=np.float32)

    if arr.ndim == 3:
        channels = [
            unletterbox_array(arr[c], meta, is_label=is_label)
            for c in range(arr.shape[0])
        ]
        return np.stack(channels, axis=0)

    raise ValueError(f"Expected 2D or 3D array for unletterbox_array, got shape {arr.shape}")


def _make_square_box(
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    img_w: int,
    img_h: int,
    margin: float = 0.18,
    jitter_shift: float = 0.0,
) -> tuple[int, int, int, int]:
    """Compute a clamped square ROI box (x1, y1, x2, y2) around a foreground bbox."""
    bw = x_max - x_min + 1
    bh = y_max - y_min + 1
    side = int(max(bw, bh) * (1.0 + 2.0 * margin))
    side = max(side, 32)
    side = min(side, max(img_w, img_h))

    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    if jitter_shift > 0.0:
        cx += random.uniform(-jitter_shift, jitter_shift) * side
        cy += random.uniform(-jitter_shift, jitter_shift) * side

    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x2 = x1 + side
    y2 = y1 + side

    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > img_w:
        x1 = max(0, x1 - (x2 - img_w))
        x2 = img_w
    if y2 > img_h:
        y1 = max(0, y1 - (y2 - img_h))
        y2 = img_h

    return x1, y1, x2, y2


def compute_single_square_roi(
    binary_mask: np.ndarray,
    margin: float = 0.18,
    min_pixels: int = 16,
    jitter_shift: float = 0.0,
) -> tuple[int, int, int, int] | None:
    """Compute one global square ROI (x1, y1, x2, y2) around all foreground pixels."""
    ys, xs = np.where(binary_mask > 0)
    if len(xs) < min_pixels:
        return None
    h, w = binary_mask.shape
    return _make_square_box(
        int(xs.min()),
        int(ys.min()),
        int(xs.max()),
        int(ys.max()),
        w,
        h,
        margin=margin,
        jitter_shift=jitter_shift,
    )


def connected_components_8(
    binary_mask: np.ndarray,
) -> tuple[np.ndarray, list[ComponentStats]]:
    """Fast pure-NumPy/Python 8-connected components using horizontal run-length union-find.

    Returns:
        labels: int32 array (H, W) with 0=background and 1..K component IDs (sorted by area desc).
        stats: list of ComponentStats sorted by area descending.
    """
    mask = np.asarray(binary_mask, dtype=bool)
    h, w = mask.shape
    if h == 0 or w == 0 or not np.any(mask):
        return np.zeros((h, w), dtype=np.int32), []

    # Pad columns with False on both sides to detect run starts (+1) and ends (-1)
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    diffs = np.diff(padded, axis=1)

    start_rows, start_cols = np.where(diffs == 1)
    end_rows, end_cols = np.where(diffs == -1)

    num_runs = int(len(start_rows))
    if num_runs == 0:
        return np.zeros((h, w), dtype=np.int32), []

    parent = list(range(num_runs))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Group run indices per row (start_rows is already sorted by row, then col)
    row_slices: dict[int, tuple[int, int]] = {}
    if num_runs > 0:
        cur_row = int(start_rows[0])
        cur_start = 0
        for idx in range(1, num_runs):
            r = int(start_rows[idx])
            if r != cur_row:
                row_slices[cur_row] = (cur_start, idx)
                cur_row = r
                cur_start = idx
        row_slices[cur_row] = (cur_start, num_runs)

    # Two-pointer 8-connected overlap check between row r and row r-1
    # Two runs [s1, e1) and [s2, e2) are 8-adjacent iff s1 <= e2 and s2 <= e1
    s_list = start_cols.tolist()
    e_list = end_cols.tolist()

    for r, (c_start, c_end) in row_slices.items():
        prev = row_slices.get(r - 1)
        if prev is None:
            continue
        p_start, p_end = prev
        i, j = c_start, p_start
        while i < c_end and j < p_end:
            si, ei = s_list[i], e_list[i]
            sj, ej = s_list[j], e_list[j]
            if si <= ej and sj <= ei:
                union(i, j)
            # Advance whichever run ends earlier
            if ei < ej:
                i += 1
            else:
                j += 1

    # Aggregate stats per root
    root_stats: dict[int, list[int]] = {}
    run_roots = [0] * num_runs
    r_list = start_rows.tolist()
    for idx in range(num_runs):
        root = find(idx)
        run_roots[idx] = root
        row = r_list[idx]
        x0 = s_list[idx]
        x1 = e_list[idx] - 1
        length = x1 - x0 + 1
        acc = root_stats.get(root)
        if acc is None:
            root_stats[root] = [length, x0, row, x1, row]
        else:
            acc[0] += length
            if x0 < acc[1]:
                acc[1] = x0
            if row < acc[2]:
                acc[2] = row
            if x1 > acc[3]:
                acc[3] = x1
            if row > acc[4]:
                acc[4] = row

    # Sort components by area descending and assign contiguous 1..K labels
    sorted_roots = sorted(root_stats.items(), key=lambda kv: (-kv[1][0], kv[1][2], kv[1][1]))
    root_to_label: dict[int, int] = {}
    stats_out: list[ComponentStats] = []
    for new_label, (root, (area, x_min, y_min, x_max, y_max)) in enumerate(sorted_roots, start=1):
        root_to_label[root] = new_label
        stats_out.append(
            ComponentStats(
                label=new_label,
                area=area,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
            )
        )

    labels = np.zeros((h, w), dtype=np.int32)
    for idx in range(num_runs):
        lbl = root_to_label[run_roots[idx]]
        labels[r_list[idx], s_list[idx] : e_list[idx]] = lbl

    return labels, stats_out


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter) / float(max(union, 1))


def extract_filtered_multi_rois(
    binary_mask_grid: np.ndarray,
    orig_size: tuple[int, int],
    *,
    margin: float = 0.18,
    min_pixels_orig: int = 16,
    min_component_ratio: float = 0.015,
    merge_iou_threshold: float = 0.15,
    split_area_ratio_threshold: float = 1.8,
    max_rois: int = 3,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Filter stray noise components and compute merged per-component square ROIs.

    Args:
        binary_mask_grid: 2D bool/uint8 binary mask at Stage 1 grid resolution (fast CC).
        orig_size: (orig_w, orig_h) target coordinates for returned ROI boxes.
        margin: Fractional expansion margin on each side of each wound cluster.
        min_pixels_orig: Minimum pixel count (in orig image coordinates) to keep a component.
        min_component_ratio: Minimum area relative to the largest component to survive noise filter.
        merge_iou_threshold: Merge two component ROIs if their expanded boxes overlap above this IoU.
        split_area_ratio_threshold: Only keep multiple ROIs if a single global ROI would cover
            more than `split_area_ratio_threshold` times the sum of individual cluster ROI areas
            (avoids extra Stage 2 CPU passes when wounds sit close together).
        max_rois: Maximum number of sequential Stage 2 ROI boxes returned.

    Returns:
        cleaned_grid_mask: bool array (same shape as binary_mask_grid) with filtered noise removed.
        rois: list of (x1, y1, x2, y2) square ROI boxes in orig_size coordinates, sorted by area desc.
    """
    orig_w, orig_h = orig_size
    gh, gw = binary_mask_grid.shape
    labels, comps = connected_components_8(binary_mask_grid)
    if not comps:
        return np.zeros((gh, gw), dtype=bool), []

    area_scale = (orig_w * orig_h) / float(max(gw * gh, 1))
    largest_area = comps[0].area
    min_grid_area = max(
        min_pixels_orig / max(area_scale, 1e-6),
        min_component_ratio * largest_area,
    )

    kept = [c for c in comps if c.area >= min_grid_area]
    if not kept:
        # Fallback: if total mask exceeds min_pixels_orig, keep the single largest component
        if largest_area * area_scale >= min_pixels_orig:
            kept = [comps[0]]
        else:
            return np.zeros((gh, gw), dtype=bool), []

    kept_label_set = {c.label for c in kept}
    cleaned_mask = np.isin(labels, list(kept_label_set))

    sx = orig_w / float(gw)
    sy = orig_h / float(gh)

    # Represent each cluster as [area, raw_xmin, raw_ymin, raw_xmax, raw_ymax, square_roi]
    clusters: list[list] = []
    for c in kept:
        ox1 = max(0, int(np.floor(c.x_min * sx)))
        oy1 = max(0, int(np.floor(c.y_min * sy)))
        ox2 = min(orig_w - 1, int(np.ceil((c.x_max + 1) * sx)) - 1)
        oy2 = min(orig_h - 1, int(np.ceil((c.y_max + 1) * sy)) - 1)
        ox2 = max(ox1, ox2)
        oy2 = max(oy1, oy2)
        sq = _make_square_box(ox1, oy1, ox2, oy2, orig_w, orig_h, margin=margin)
        clusters.append([c.area, ox1, oy1, ox2, oy2, sq])

    # Iteratively merge clusters whose expanded square ROIs overlap significantly
    merged = True
    while merged and len(clusters) > 1:
        merged = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if box_iou(clusters[i][5], clusters[j][5]) > merge_iou_threshold:
                    area = clusters[i][0] + clusters[j][0]
                    nx1 = min(clusters[i][1], clusters[j][1])
                    ny1 = min(clusters[i][2], clusters[j][2])
                    nx2 = max(clusters[i][3], clusters[j][3])
                    ny2 = max(clusters[i][4], clusters[j][4])
                    nsq = _make_square_box(nx1, ny1, nx2, ny2, orig_w, orig_h, margin=margin)
                    clusters[i] = [area, nx1, ny1, nx2, ny2, nsq]
                    clusters.pop(j)
                    merged = True
                    break
            if merged:
                break

    clusters.sort(key=lambda item: -item[0])

    # Only pay extra Stage 2 passes when splitting genuinely saves significant background waste
    if len(clusters) > 1 and split_area_ratio_threshold > 1.0:
        gx1 = min(c[1] for c in clusters)
        gy1 = min(c[2] for c in clusters)
        gx2 = max(c[3] for c in clusters)
        gy2 = max(c[4] for c in clusters)
        global_sq = _make_square_box(gx1, gy1, gx2, gy2, orig_w, orig_h, margin=margin)
        global_area = max(1, (global_sq[2] - global_sq[0]) * (global_sq[3] - global_sq[1]))
        sum_roi_area = sum(max(1, (c[5][2] - c[5][0]) * (c[5][3] - c[5][1])) for c in clusters)
        if global_area <= split_area_ratio_threshold * sum_roi_area:
            return cleaned_mask, [global_sq]

    # Cap total ROIs by merging any tail clusters into the final slot so no foreground is dropped
    max_rois = max(1, int(max_rois))
    if len(clusters) > max_rois:
        head = clusters[: max_rois - 1]
        tail = clusters[max_rois - 1 :]
        t_area = sum(c[0] for c in tail)
        tx1 = min(c[1] for c in tail)
        ty1 = min(c[2] for c in tail)
        tx2 = max(c[3] for c in tail)
        ty2 = max(c[4] for c in tail)
        tsq = _make_square_box(tx1, ty1, tx2, ty2, orig_w, orig_h, margin=margin)
        head.append([t_area, tx1, ty1, tx2, ty2, tsq])
        clusters = head

    return cleaned_mask, [c[5] for c in clusters]


def crop_and_pad_square(
    img: Image.Image,
    box: tuple[int, int, int, int],
    mask: Image.Image | None = None,
    pad_mode: str = "mean",
) -> tuple[Image.Image, Image.Image | None, SquareCropMeta]:
    """Crop ROI box and pad symmetrically to square without distorting aspect ratio.

    pad_mode:
      - "mean": fill padding with IMAGENET_MEAN_RGB (124, 116, 104) (recommended V6.1).
      - "reflect": reflect border pixels (edge fallback if crop width/height < 2).
      - "black": legacy (0, 0, 0) fill for backward parity with V6 weights.
    """
    x1, y1, x2, y2 = box
    crop_img = img.crop((x1, y1, x2, y2))
    cw, ch = crop_img.size
    side = max(cw, ch)
    pad_l = (side - cw) // 2
    pad_t = (side - ch) // 2
    pad_r = side - cw - pad_l
    pad_b = side - ch - pad_t

    if pad_mode == "reflect" and (pad_l or pad_r or pad_t or pad_b):
        arr = np.asarray(crop_img)
        np_mode = "reflect" if (cw > 1 and ch > 1) else "edge"
        padded = np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode=np_mode)
        sq_img = Image.fromarray(padded, mode="RGB")
    elif pad_mode == "black":
        sq_img = Image.new("RGB", (side, side), (0, 0, 0))
        sq_img.paste(crop_img, (pad_l, pad_t))
    elif pad_mode == "mean":
        sq_img = Image.new("RGB", (side, side), IMAGENET_MEAN_RGB)
        sq_img.paste(crop_img, (pad_l, pad_t))
    else:
        raise ValueError(f"Unsupported pad_mode: {pad_mode!r}. Expected 'mean', 'reflect', or 'black'.")

    sq_mask = None
    if mask is not None:
        crop_mask = mask.crop((x1, y1, x2, y2))
        sq_mask = Image.new(mask.mode, (side, side), 0)
        sq_mask.paste(crop_mask, (pad_l, pad_t))

    meta = SquareCropMeta(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        pad_l=pad_l,
        pad_t=pad_t,
        side=side,
        cw=cw,
        ch=ch,
    )
    return sq_img, sq_mask, meta
