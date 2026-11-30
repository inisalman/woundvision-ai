"""Unified segmentation model factory and discriminative LR helpers for WoundVision AI."""

from __future__ import annotations

import math

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

SUPPORTED_ARCHS = ("Unet", "FPN", "UnetPlusPlus", "MAnet")


def build_seg_model(
    arch: str = "Unet",
    encoder: str = "resnet34",
    in_channels: int = 3,
    classes: int = 6,
    pretrained: bool = True,
) -> nn.Module:
    """Build an SMP segmentation model supporting modern encoders and 3/4-channel inputs."""
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported architecture {arch!r}. Choose from {SUPPORTED_ARCHS}.")
    arch_cls = getattr(smp, arch)
    return arch_cls(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=int(in_channels),
        classes=int(classes),
        activation=None,
    )


def build_model() -> nn.Module:
    """Legacy V0.1/V0.2 U-Net ResNet34 builder (preserved for backward compatibility)."""
    return build_seg_model(
        arch="Unet",
        encoder="resnet34",
        in_channels=3,
        classes=6,
        pretrained=False,
    )


def split_encoder_decoder_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split trainable parameters into (encoder_params, decoder_and_head_params)."""
    encoder_param_ids = {
        id(p) for p in model.encoder.parameters() if p.requires_grad
    } if hasattr(model, "encoder") else set()

    enc_params: list[nn.Parameter] = []
    dec_params: list[nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in encoder_param_ids:
            enc_params.append(p)
        else:
            dec_params.append(p)
    return enc_params, dec_params


def build_optimizer_with_discriminative_lr(
    model: nn.Module,
    lr: float,
    encoder_lr_mult: float = 0.2,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """AdamW optimizer with separate learning rates for pretrained encoder vs random decoder."""
    enc_params, dec_params = split_encoder_decoder_params(model)
    param_groups = []
    if enc_params:
        param_groups.append({"params": enc_params, "lr": lr * float(encoder_lr_mult)})
    if dec_params:
        param_groups.append({"params": dec_params, "lr": float(lr)})
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 3,
    min_lr_ratio: float = 0.02,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * base_lr."""
    total_epochs = max(1, int(total_epochs))
    warmup_epochs = max(0, min(int(warmup_epochs), max(0, total_epochs - 1)))

    def lr_lambda(epoch_idx: int) -> float:
        # epoch_idx is 0-based inside LambdaLR
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs + 1)
        denom = max(1, total_epochs - warmup_epochs)
        progress = min(1.0, float(epoch_idx - warmup_epochs) / float(denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
