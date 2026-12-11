"""Parameter breakdown, latency, and VRAM profiling helpers."""

from __future__ import annotations

import time
from typing import Dict

import torch
import torch.nn as nn


def count_parameters(module: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a module."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def profile_codec_modules(model: nn.Module) -> Dict[str, float]:
    """Report parameter counts (in millions) for Module A, Module B, Module C, and total."""
    breakdown: Dict[str, float] = {}
    for attr, label in [
        ("module_a", "module_a_M"),
        ("module_b", "module_b_M"),
        ("module_c", "module_c_M"),
    ]:
        sub = getattr(model, attr, None)
        if isinstance(sub, nn.Module):
            breakdown[label] = round(count_parameters(sub)["total"] / 1e6, 3)
    totals = count_parameters(model)
    breakdown["total_M"] = round(totals["total"] / 1e6, 3)
    breakdown["trainable_M"] = round(totals["trainable"] / 1e6, 3)
    return breakdown


@torch.no_grad()
def benchmark_forward_latency(
    model: nn.Module,
    clip: torch.Tensor,
    rate_norm: torch.Tensor,
    warmup: int = 1,
    runs: int = 3,
) -> Dict[str, float]:
    """Measure wall-clock inference latency, FPS, and peak GPU VRAM (if CUDA)."""
    model.eval()
    device = clip.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        _ = model(clip, rate_norm=rate_norm, training_mode=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(clip, rate_norm=rate_norm, training_mode=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, runs)
    num_frames = int(clip.shape[0] * clip.shape[1])
    fps = num_frames / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "latency_ms": round(elapsed_ms, 2),
        "fps": round(fps, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }
