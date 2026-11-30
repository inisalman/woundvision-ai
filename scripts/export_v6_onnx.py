"""Export V6/V6.1 Two-Stage models to ONNX using each checkpoint's exact trained resolution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_STAGE1_CKPT = PROJECT_DIR / "runs" / "v6_stage1_resnet18" / "best_stage1.pth"
DEFAULT_STAGE2_CKPT = PROJECT_DIR / "runs" / "v6_stage2_resnet34_384" / "best_stage2.pth"

DEFAULT_STAGE1_ONNX = PROJECT_DIR / "models" / "woundvision_v6_stage1_wound.onnx"
DEFAULT_STAGE2_ONNX = PROJECT_DIR / "models" / "woundvision_v6_stage2_tissue.onnx"

NUM_CLASSES = 6


def export_model(model: torch.nn.Module, output_path: Path, size: int) -> float:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, size, size, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, str(output_path), save_as_external_data=False)
    mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Exported {output_path.name}: {mb:.2f} MB (native size={size}x{size})")
    return round(mb, 2)


def verify_model(
    pt_model: torch.nn.Module,
    onnx_path: Path,
    size: int,
    batch_size: int = 1,
    max_diff_tol: float = 1e-3,
) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42)
    x = rng.standard_normal((batch_size, 3, size, size)).astype(np.float32)
    with torch.inference_mode():
        pt_out = pt_model(torch.from_numpy(x)).numpy()

    # Warmup + timed run
    _ = sess.run(["logits"], {"input": x})[0]
    t0 = time.perf_counter()
    ort_out = sess.run(["logits"], {"input": x})[0]
    ms = (time.perf_counter() - t0) * 1000.0
    diff = float(np.max(np.abs(pt_out - ort_out)))
    print(
        f"  Parity [{onnx_path.name} b={batch_size} @ {size}px]: "
        f"max_diff={diff:.6f}, cpu_time={ms:.1f}ms"
    )
    assert diff < max_diff_tol, f"Parity failed for {onnx_path.name}: {diff} >= {max_diff_tol}"
    return {"batch_size": batch_size, "size": size, "max_abs_diff": round(diff, 7), "cpu_ms": round(ms, 2)}


def _resolve_size(ckpt: dict, override: int | None, label: str) -> int:
    trained_size = int(ckpt["image_size"])
    if override is not None and override != trained_size:
        print(
            f"WARNING [{label}]: overriding trained size {trained_size} -> {override}. "
            f"Prefer matching trained resolution to avoid train-inference mismatch!"
        )
        return int(override)
    return trained_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Stage 1 & Stage 2 checkpoints to ONNX with parity check.")
    parser.add_argument("--stage1-ckpt", type=Path, default=DEFAULT_STAGE1_CKPT)
    parser.add_argument("--stage2-ckpt", type=Path, default=DEFAULT_STAGE2_CKPT)
    parser.add_argument("--stage1-out", type=Path, default=DEFAULT_STAGE1_ONNX)
    parser.add_argument("--stage2-out", type=Path, default=DEFAULT_STAGE2_ONNX)
    parser.add_argument("--override-stage1-size", type=int, default=None)
    parser.add_argument("--override-stage2-size", type=int, default=None)
    parser.add_argument("--metadata-out", type=Path, default=None, help="Optional JSON manifest of exported specs")
    args = parser.parse_args()

    s1_ck = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=True)
    s1_size = _resolve_size(s1_ck, args.override_stage1_size, "Stage1")
    s1 = smp.Unet(
        encoder_name=s1_ck["encoder"],
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    ).eval()
    s1.load_state_dict(s1_ck["model_state"], strict=True)
    s1_mb = export_model(s1, args.stage1_out, s1_size)
    s1_parity = verify_model(s1, args.stage1_out, s1_size, batch_size=1)

    s2_ck = torch.load(args.stage2_ckpt, map_location="cpu", weights_only=True)
    s2_size = _resolve_size(s2_ck, args.override_stage2_size, "Stage2")
    s2 = smp.Unet(
        encoder_name=s2_ck["encoder"],
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
        activation=None,
    ).eval()
    s2.load_state_dict(s2_ck["model_state"], strict=True)
    s2_mb = export_model(s2, args.stage2_out, s2_size)
    s2_parity = verify_model(s2, args.stage2_out, s2_size, batch_size=1)

    meta = {
        "stage1": {
            "checkpoint": str(args.stage1_ckpt),
            "onnx": str(args.stage1_out),
            "encoder": s1_ck["encoder"],
            "image_size": s1_size,
            "letterbox": bool(s1_ck.get("letterbox", False)),
            "size_mb": s1_mb,
            "parity": s1_parity,
        },
        "stage2": {
            "checkpoint": str(args.stage2_ckpt),
            "onnx": str(args.stage2_out),
            "encoder": s2_ck["encoder"],
            "image_size": s2_size,
            "pad_mode": s2_ck.get("pad_mode", "black"),
            "ignore_other": bool(s2_ck.get("ignore_other", False)),
            "size_mb": s2_mb,
            "parity": s2_parity,
        },
    }
    if args.metadata_out is not None:
        args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Saved export metadata to {args.metadata_out}")


if __name__ == "__main__":
    main()
