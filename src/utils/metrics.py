"""Video compression & restoration metrics: RGB/Y PSNR, SSIM, MS-SSIM, tOF, BD-Rate."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Compute RGB PSNR (dB) on tensors in [0, 1].
    pred, target: [B, ..., C, H, W] -> scalar tensor
    """
    mse = F.mse_loss(pred.clamp(0.0, 1.0), target.clamp(0.0, 1.0))
    return 10.0 * torch.log10(1.0 / (mse + eps))


def rgb_to_y_bt709(x: torch.Tensor) -> torch.Tensor:
    """Convert RGB [0, 1] tensor to BT.709 luma Y channel.
    x: [..., 3, H, W] -> [..., 1, H, W]
    """
    r = x[..., 0:1, :, :]
    g = x[..., 1:2, :, :]
    b = x[..., 2:3, :, :]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def compute_y_psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Compute BT.709 Y-channel PSNR (dB)."""
    return compute_psnr(rgb_to_y_bt709(pred), rgb_to_y_bt709(target), eps=eps)


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute differentiable SSIM on [B, C, H, W] tensors in [0, 1]."""
    if pred.ndim == 5:
        b, t, c, h, w = pred.shape
        pred = pred.reshape(b * t, c, h, w)
        target = target.reshape(b * t, c, h, w)
    c = pred.shape[1]
    win = min(window_size, pred.shape[-2], pred.shape[-1])
    if win % 2 == 0:
        win = max(1, win - 1)
    kernel = _gaussian_window(win, 1.5, c, pred.device, pred.dtype)
    pad = win // 2
    mu1 = F.conv2d(pred, kernel, padding=pad, groups=c)
    mu2 = F.conv2d(target, kernel, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, kernel, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * target, kernel, padding=pad, groups=c) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq.clamp(min=0.0) + sigma2_sq.clamp(min=0.0) + c2)
    return (num / (den + 1e-12)).mean()


def compute_ms_ssim(pred: torch.Tensor, target: torch.Tensor, levels: int = 3) -> torch.Tensor:
    """Compute multi-scale SSIM (adapts scale count cleanly to small crops)."""
    if pred.ndim == 5:
        b, t, c, h, w = pred.shape
        pred = pred.reshape(b * t, c, h, w)
        target = target.reshape(b * t, c, h, w)
    weights = [0.25, 0.35, 0.40][:levels]
    x, y = pred, target
    scores = []
    for i in range(levels):
        scores.append(compute_ssim(x, y))
        if i < levels - 1 and min(x.shape[-2], x.shape[-1]) >= 16:
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
            y = F.avg_pool2d(y, kernel_size=2, stride=2)
    total_w = sum(weights[: len(scores)])
    return sum(w * s for w, s in zip(weights, scores)) / total_w


def compute_temporal_diff_error(pred_clip: torch.Tensor, target_clip: torch.Tensor) -> torch.Tensor:
    """Compute temporal consistency error |(x_hat_t - x_hat_{t-1}) - (x_t - x_{t-1})|.
    pred_clip, target_clip: [B, T, C, H, W] -> scalar tensor
    """
    if pred_clip.shape[1] < 2:
        return torch.tensor(0.0, device=pred_clip.device, dtype=pred_clip.dtype)
    diff_pred = pred_clip[:, 1:] - pred_clip[:, :-1]
    diff_gt = target_clip[:, 1:] - target_clip[:, :-1]
    return F.l1_loss(diff_pred, diff_gt)


def compute_bd_rate(
    r1: Sequence[float], q1: Sequence[float], r2: Sequence[float], q2: Sequence[float]
) -> float:
    """Compute Bjontegaard Delta Rate (%) of curve 2 vs anchor curve 1 (negative is better)."""
    l_r1, l_r2 = np.log(np.asarray(r1, dtype=np.float64)), np.log(np.asarray(r2, dtype=np.float64))
    q1_arr, q2_arr = np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64)
    p1 = np.polyfit(q1_arr, l_r1, deg=min(3, len(q1_arr) - 1))
    p2 = np.polyfit(q2_arr, l_r2, deg=min(3, len(q2_arr) - 1))
    min_q = max(q1_arr.min(), q2_arr.min())
    max_q = min(q1_arr.max(), q2_arr.max())
    if max_q <= min_q:
        return float("nan")
    int1 = np.polyint(p1)
    int2 = np.polyint(p2)
    avg_diff = (
        (np.polyval(int2, max_q) - np.polyval(int2, min_q))
        - (np.polyval(int1, max_q) - np.polyval(int1, min_q))
    ) / (max_q - min_q)
    return float((math.exp(avg_diff) - 1.0) * 100.0)
