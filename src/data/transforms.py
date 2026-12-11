"""Deterministic video transforms and spatial padding helpers."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def validate_video_tensor(clip: torch.Tensor) -> None:
    """Assert video clip contract: [T, 3, H, W] or [B, T, 3, H, W] float in [0, 1]."""
    if clip.ndim not in (4, 5):
        raise ValueError(f"Expected 4D/5D video tensor, got shape {tuple(clip.shape)}")
    channels = clip.shape[-3]
    if channels != 3:
        raise ValueError(f"Expected 3 RGB channels, got {channels}")
    if not torch.isfinite(clip).all():
        raise ValueError("Video tensor contains NaN or Inf values")
    if float(clip.min()) < -1e-5 or float(clip.max()) > 1.0 + 1e-5:
        raise ValueError(f"Video values out of [0, 1]: min={clip.min():.4f}, max={clip.max():.4f}")


def random_or_center_crop_clip(
    clip: torch.Tensor, crop_size: int, is_train: bool, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Crop [T, C, H, W] clip to [T, C, crop_size, crop_size]."""
    _, _, h, w = clip.shape
    if h < crop_size or w < crop_size:
        clip = F.interpolate(clip, size=(max(h, crop_size), max(w, crop_size)), mode="bicubic", align_corners=False)
        clip = clip.clamp(0.0, 1.0)
        _, _, h, w = clip.shape
    if is_train:
        top = int(torch.randint(0, h - crop_size + 1, (1,), generator=generator).item())
        left = int(torch.randint(0, w - crop_size + 1, (1,), generator=generator).item())
    else:
        top = (h - crop_size) // 2
        left = (w - crop_size) // 2
    return clip[:, :, top : top + crop_size, left : left + crop_size]


def random_horizontal_flip_clip(
    clip: torch.Tensor, p: float = 0.5, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Apply consistent horizontal flip across all frames of [T, C, H, W]."""
    if float(torch.rand(1, generator=generator).item()) < p:
        return torch.flip(clip, dims=[-1])
    return clip


def pad_to_multiple(x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Reflect-pad spatial dims [..., H, W] to a multiple of `multiple`."""
    h, w = x.shape[-2], x.shape[-1]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
    orig_shape = x.shape
    x_4d = x.reshape(-1, orig_shape[-3], h, w)
    padded = F.pad(x_4d, (0, pad_w, 0, pad_h), mode=mode)
    return padded.reshape(*orig_shape[:-2], h + pad_h, w + pad_w), (pad_h, pad_w)


def unpad_from_multiple(x: torch.Tensor, pad_hw: Tuple[int, int]) -> torch.Tensor:
    """Remove trailing spatial padding added by pad_to_multiple."""
    pad_h, pad_w = pad_hw
    h_end = x.shape[-2] - pad_h if pad_h > 0 else x.shape[-2]
    w_end = x.shape[-1] - pad_w if pad_w > 0 else x.shape[-1]
    return x[..., :h_end, :w_end]
