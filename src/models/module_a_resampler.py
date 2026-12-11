"""Module A (C_res): End-to-End Rate-Adaptive Learnt-LR Resampling Encoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.common import ConvNeXtBlock, RateStepEmbedding


class LearntLRResampler(nn.Module):
    """Module A (C_res): Compresses HR frame [B, 3, H, W] into Learnt-LR [B, 3, H/s, W/s].

    Folds quantization-resilient high-frequency cues into the compact LR canvas
    anchored around bicubic downsampling. Supports `use_learnt_lr=False` for Ablation 1.
    """

    def __init__(
        self,
        scale_factor: int = 2,
        channels: int = 64,
        num_blocks: int = 4,
        rate_embed_dim: int = 64,
        use_learnt_lr: bool = True,
    ) -> None:
        super().__init__()
        if scale_factor not in (2, 4):
            raise ValueError(f"scale_factor must be 2 or 4, got {scale_factor}")
        self.scale_factor = scale_factor
        self.use_learnt_lr = use_learnt_lr

        if use_learnt_lr:
            self.rate_embed = RateStepEmbedding(rate_embed_dim, max_steps=1)
            self.stem = nn.Conv2d(3, channels, kernel_size=3, stride=2, padding=1)
            self.extra_down = (
                nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
                if scale_factor == 4
                else nn.Identity()
            )
            self.blocks = nn.ModuleList(
                [ConvNeXtBlock(channels, embed_dim=rate_embed_dim) for _ in range(num_blocks)]
            )
            self.head = nn.Conv2d(channels, 3, kernel_size=3, padding=1)
            nn.init.normal_(self.head.weight, std=1e-3)
            nn.init.zeros_(self.head.bias)

    def bicubic_down(self, x_hr: torch.Tensor) -> torch.Tensor:
        # x_hr: [B, 3, H, W] -> [B, 3, H/s, W/s]
        h, w = x_hr.shape[-2], x_hr.shape[-1]
        return F.interpolate(
            x_hr,
            size=(h // self.scale_factor, w // self.scale_factor),
            mode="bicubic",
            align_corners=False,
        ).clamp(0.0, 1.0)

    def forward(self, x_hr: torch.Tensor, rate_norm: torch.Tensor) -> torch.Tensor:
        # x_hr: [B, 3, H, W], rate_norm: [B, 1] -> x_lr: [B, 3, H/s, W/s]
        base_lr = self.bicubic_down(x_hr)
        if not self.use_learnt_lr:
            return base_lr
        emb = self.rate_embed(rate_norm, step_idx=0)
        h = self.extra_down(self.stem(x_hr))
        for blk in self.blocks:
            h = blk(h, emb)
        residual = 0.25 * torch.tanh(self.head(h))
        return (base_lr + residual).clamp(0.0, 1.0)
