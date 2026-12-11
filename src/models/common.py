"""Shared building blocks: LayerNorm2d, FiLM, ConvNeXtBlock, NAFBlock, flow_warp."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for [B, C, H, W] feature maps."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, C, H, W]
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation conditioned on embedding vector e: [B, D]."""

    def __init__(self, embed_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(embed_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W], emb: [B, D] -> [B, C, H, W]
        scale_shift = self.proj(emb).unsqueeze(-1).unsqueeze(-1)
        scale, shift = scale_shift.chunk(2, dim=1)
        return x * (1.0 + scale) + shift


class RateStepEmbedding(nn.Module):
    """Continuous MLP embedding for normalized rate r_tilde in [0, 1] and step k."""

    def __init__(self, embed_dim: int, max_steps: int = 4) -> None:
        super().__init__()
        self.max_steps = max(1, max_steps)
        self.net = nn.Sequential(
            nn.Linear(2, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, rate_norm: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        # rate_norm: [B, 1] -> [B, embed_dim]
        b = rate_norm.shape[0]
        step_val = torch.full(
            (b, 1),
            float(step_idx) / float(self.max_steps),
            device=rate_norm.device,
            dtype=rate_norm.dtype,
        )
        return self.net(torch.cat([rate_norm, step_val], dim=1))


class ConvNeXtBlock(nn.Module):
    """ConvNeXt residual block with optional FiLM conditioning."""

    def __init__(self, channels: int, embed_dim: int | None = None) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.norm = LayerNorm2d(channels)
        self.pwconv1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.film = FiLM(embed_dim, channels) if embed_dim is not None else None

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, C, H, W]
        h = self.dwconv(x)
        h = self.norm(h)
        if self.film is not None and emb is not None:
            h = self.film(h, emb)
        h = self.pwconv2(self.act(self.pwconv1(h)))
        return x + h


class SimpleGate(nn.Module):
    """Channel-splitting multiplicative gate used in NAFNet."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2C, H, W] -> [B, C, H, W]
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Linear O(HW) Nonlinear Activation Free Block with optional FiLM conditioning."""

    def __init__(self, channels: int, embed_dim: int | None = None) -> None:
        super().__init__()
        dw_ch = channels * 2
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=1)
        self.film = FiLM(embed_dim, channels) if embed_dim is not None else None

        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.ffn2 = nn.Conv2d(channels, channels, kernel_size=1)
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, C, H, W]
        h = self.norm1(x)
        if self.film is not None and emb is not None:
            h = self.film(h, emb)
        h = self.sg(self.conv2(self.conv1(h)))
        h = h * self.sca(h)
        y = x + self.conv3(h) * self.beta
        h2 = self.ffn2(self.sg(self.ffn1(self.norm2(y))))
        return y + h2 * self.gamma


def flow_warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward-warp feature map x [B, C, H, W] using optical flow [B, 2, H, W] in pixels."""
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=x.device, dtype=x.dtype),
        torch.arange(w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    grid_x = (xx.unsqueeze(0).expand(b, -1, -1) + flow[:, 0]) / max(w - 1, 1) * 2.0 - 1.0
    grid_y = (yy.unsqueeze(0).expand(b, -1, -1) + flow[:, 1]) / max(h - 1, 1) * 2.0 - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
