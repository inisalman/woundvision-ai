"""Generate deterministic 5-fold patient-level stratified CV splits for LUTSeg/train.txt.

Strictly locks LUTSeg/val.txt (30 images, 5 patients) as an untouched final holdout set
and verifies zero patient or image overlap across folds and holdout.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
LUTSEG_DIR = PROJECT_DIR / "data" / "LUTSeg"
DEFAULT_OUTPUT = LUTSEG_DIR / "folds_5.json"
NUM_CLASSES = 6
CLASS_NAMES = ["background", "epithelial", "slough", "granulation", "necrotic", "other"]


def _parse_split_file(split_path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for raw in split_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Malformed line in {split_path}: {raw!r}")
        pairs.append((parts[0], parts[1]))
    return pairs


def _extract_patient_id(image_rel: str) -> str:
    return Path(image_rel).parent.name


def build_folds(
    lutseg_dir: Path = LUTSEG_DIR,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    train_pairs = _parse_split_file(lutseg_dir / "train.txt")
    holdout_pairs = _parse_split_file(lutseg_dir / "val.txt")

    holdout_images = {img for img, _ in holdout_pairs}
    holdout_patients = {_extract_patient_id(img) for img, _ in holdout_pairs}

    # Group training samples by patient and compute stratification stats
    patients: dict[str, dict] = {}
    for img_rel, mask_rel in train_pairs:
        pat = _extract_patient_id(img_rel)
        assert img_rel not in holdout_images, f"Holdout image leakage: {img_rel}"
        assert pat not in holdout_patients, f"Holdout patient leakage: {pat}"

        mask_arr = np.asarray(Image.open(lutseg_dir / mask_rel))
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[..., 0]
        wound_cov = float(((mask_arr > 0) & (mask_arr < NUM_CLASSES)).mean())
        class_px = [int((mask_arr == c).sum()) for c in range(NUM_CLASSES)]

        info = patients.setdefault(
            pat,
            {
                "patient_id": pat,
                "samples": [],
                "coverages": [],
                "class_pixels": [0] * NUM_CLASSES,
            },
        )
        info["samples"].append({"image": img_rel, "mask": mask_rel, "patient_id": pat})
        info["coverages"].append(wound_cov)
        for c in range(NUM_CLASSES):
            info["class_pixels"][c] += class_px[c]

    patient_list: list[dict] = []
    for pat, info in sorted(patients.items()):
        info["num_images"] = len(info["samples"])
        info["has_necrotic"] = info["class_pixels"][4] > 0
        info["has_slough"] = info["class_pixels"][2] > 0
        info["mean_wound_coverage"] = float(np.mean(info["coverages"]))
        patient_list.append(info)

    # Deterministic stratified greedy assignment:
    # 1. Partition patients into necrotic vs non-necrotic strata.
    # 2. Within each stratum, sort by (num_images desc, mean_wound_coverage desc) with seeded tie-breaking.
    # 3. Assign each patient to the fold with fewest images (breaking ties by fewest patients in that stratum, then fewest total patients).
    rng = random.Random(seed)
    tie_keys = {p["patient_id"]: rng.random() for p in patient_list}

    fold_patients: list[list[dict]] = [[] for _ in range(n_folds)]
    fold_img_counts = [0] * n_folds
    fold_nec_counts = [0] * n_folds
    fold_cov_sums = [0.0] * n_folds

    strata = [
        [p for p in patient_list if p["has_necrotic"]],
        [p for p in patient_list if not p["has_necrotic"]],
    ]

    for stratum in strata:
        stratum.sort(
            key=lambda p: (
                -p["num_images"],
                -p["mean_wound_coverage"],
                tie_keys[p["patient_id"]],
            )
        )
        for p in stratum:
            if p["has_necrotic"]:
                best_fold = min(
                    range(n_folds),
                    key=lambda f: (
                        fold_nec_counts[f],
                        fold_img_counts[f],
                        fold_cov_sums[f],
                        f,
                    ),
                )
            else:
                best_fold = min(
                    range(n_folds),
                    key=lambda f: (
                        fold_img_counts[f],
                        len(fold_patients[f]),
                        fold_cov_sums[f],
                        f,
                    ),
                )
            fold_patients[best_fold].append(p)
            fold_img_counts[best_fold] += p["num_images"]
            fold_nec_counts[best_fold] += int(p["has_necrotic"])
            fold_cov_sums[best_fold] += p["mean_wound_coverage"] * p["num_images"]

    # Build fold manifests & verify strict invariants
    all_val_seen_images: set[str] = set()
    all_val_seen_patients: set[str] = set()
    folds_out: list[dict] = []

    for f_idx in range(n_folds):
        val_pats = sorted(p["patient_id"] for p in fold_patients[f_idx])
        val_pat_set = set(val_pats)
        train_pats = sorted(p["patient_id"] for p in patient_list if p["patient_id"] not in val_pat_set)

        assert not (val_pat_set & set(train_pats)), f"Fold {f_idx} train/val patient overlap!"
        assert not (val_pat_set & holdout_patients), f"Fold {f_idx} holdout patient overlap!"

        val_samples = [
            s
            for p in sorted(fold_patients[f_idx], key=lambda x: x["patient_id"])
            for s in p["samples"]
        ]
        train_samples = [
            s
            for p in patient_list
            if p["patient_id"] not in val_pat_set
            for s in p["samples"]
        ]

        val_img_set = {s["image"] for s in val_samples}
        train_img_set = {s["image"] for s in train_samples}
        assert not (val_img_set & train_img_set), f"Fold {f_idx} image overlap!"
        assert not (val_img_set & holdout_images), f"Fold {f_idx} holdout image overlap!"
        assert not (val_img_set & all_val_seen_images), f"Duplicate val image across folds!"
        assert not (val_pat_set & all_val_seen_patients), f"Duplicate val patient across folds!"

        all_val_seen_images.update(val_img_set)
        all_val_seen_patients.update(val_pat_set)

        val_class_px = [0] * NUM_CLASSES
        for p in fold_patients[f_idx]:
            for c in range(NUM_CLASSES):
                val_class_px[c] += p["class_pixels"][c]

        folds_out.append(
            {
                "fold": f_idx,
                "num_train_images": len(train_samples),
                "num_val_images": len(val_samples),
                "num_train_patients": len(train_pats),
                "num_val_patients": len(val_pats),
                "val_necrotic_patients": fold_nec_counts[f_idx],
                "val_mean_wound_coverage_pct": round(
                    fold_cov_sums[f_idx] / max(len(val_samples), 1) * 100.0, 2
                ),
                "val_class_pixels": dict(zip(CLASS_NAMES, val_class_px)),
                "train_patients": train_pats,
                "val_patients": val_pats,
                "train": train_samples,
                "val": val_samples,
            }
        )

    assert len(all_val_seen_images) == len(train_pairs), "Folds do not partition train.txt exactly!"
    assert len(all_val_seen_patients) == len(patient_list), "Folds do not partition train patients exactly!"

    return {
        "schema_version": "1.0",
        "dataset": "ksanchez84/LUTSeg",
        "source_split": "train.txt",
        "locked_holdout": "val.txt",
        "n_folds": n_folds,
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "total_train_pool_images": len(train_pairs),
        "total_train_pool_patients": len(patient_list),
        "holdout_images": len(holdout_pairs),
        "holdout_patients": sorted(holdout_patients),
        "folds": folds_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build patient-level stratified 5-fold CV manifest for LUTSeg.")
    parser.add_argument("--lutseg-dir", type=Path, default=LUTSEG_DIR)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    payload = build_folds(lutseg_dir=args.lutseg_dir, n_folds=args.n_folds, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Saved {args.n_folds}-fold patient-level CV manifest to {args.output} "
        f"({payload['total_train_pool_images']} imgs / {payload['total_train_pool_patients']} patients; "
        f"holdout locked: {payload['holdout_images']} imgs / {len(payload['holdout_patients'])} patients)"
    )
    for f in payload["folds"]:
        print(
            f"  Fold {f['fold']}: val={f['num_val_images']:2d} imgs ({f['num_val_patients']} pats, "
            f"nec_pats={f['val_necrotic_patients']}, avg_cov={f['val_mean_wound_coverage_pct']:5.2f}%) | "
            f"train={f['num_train_images']:2d} imgs ({f['num_train_patients']} pats)"
        )


if __name__ == "__main__":
    main()
