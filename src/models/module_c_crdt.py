"""Module C: Weight-Shared 3-Level NAFNet Hard-Conditioned CR-DT & Zero-Bitrate Depth Router."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.models.common import NAFBlock, RateStepEmbedding, flow_warp


class ZeroBitrateComplexityRouter(nn.Module):
    """Computes local frame complexity xi_t and dynamic depth K_t = K(r, xi_t) with 0 extra bits."""

    def __init__(self, lr_feat_channels: int = 64, hidden: int = 64, max_steps: int = 4) -> None:
        super().__init__()
        self.max_steps = max_steps
        in_dim = 3 + 3 + lr_feat_channels
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    @staticmethod
    def _spatial_grad_gap(x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, H, W] -> [B, 3]
        gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean(dim=(2, 3))
        gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean(dim=(2, 3))
        return 0.5 * (gx + gy)

    def forward(
        self,
        x_hat_lr: torch.Tensor,
        prev_x_hat_lr: torch.Tensor | None,
        f_hat_lr: torch.Tensor,
        rate_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Returns xi_t: [B, 1] in (0, 1), k_steps: [B] integer tensor in [1, max_steps]
        grad_gap = self._spatial_grad_gap(x_hat_lr)
        if prev_x_hat_lr is None:
            motion_gap = torch.zeros_like(grad_gap)
        else:
            motion_gap = (x_hat_lr - prev_x_hat_lr).abs().mean(dim=(2, 3))
        feat_gap = f_hat_lr.mean(dim=(2, 3))
        xi_t = torch.sigmoid(self.mlp(torch.cat([grad_gap, motion_gap, feat_gap], dim=1)))
        raw_k = self.max_steps * (0.6 * (1.0 - rate_norm.clamp(0.0, 1.0)) + 0.4 * xi_t)
        k_steps = torch.ceil(raw_k).clamp(1, self.max_steps).long().squeeze(-1)
        return xi_t, k_steps


class NAFNet3Level(nn.Module):
    """Weight-shared 3-level NAFNet (strictly O(HW), zero spatial self-attention)."""

    def __init__(
        self,
        in_channels: int,
        width: int = 64,
        enc_blocks: Sequence[int] = (2, 2, 4),
        mid_blocks: int = 4,
        dec_blocks: Sequence[int] = (2, 2, 2),
        embed_dim: int = 64,
        use_temporal_skip: bool = True,
    ) -> None:
        super().__init__()
        self.width = width
        self.use_temporal_skip = use_temporal_skip
        self.intro = nn.Conv2d(in_channels, width, kernel_size=3, padding=1)
        self.ending = nn.Conv2d(width, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.ending.weight, std=1e-3)
        nn.init.zeros_(self.ending.bias)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        ch = width
        for num in enc_blocks:
            self.encoders.append(nn.ModuleList([NAFBlock(ch, embed_dim=embed_dim) for _ in range(num)]))
            self.downs.append(nn.Conv2d(ch, ch * 2, kernel_size=2, stride=2))
            ch *= 2

        self.middle = nn.ModuleList([NAFBlock(ch, embed_dim=embed_dim) for _ in range(mid_blocks)])

        for num in dec_blocks:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            ch //= 2
            self.decoders.append(nn.ModuleList([NAFBlock(ch, embed_dim=embed_dim) for _ in range(num)]))

        if use_temporal_skip:
            self.temp_fuse = nn.Conv2d(width * 2, width, kernel_size=1)

    def forward(
        self,
        inp: torch.Tensor,
        emb: torch.Tensor,
        prev_skip: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # inp: [B, C_in, H, W], emb: [B, D] -> residual: [B, 3, H, W], skip_out: [B, width, H, W]
        x = self.intro(inp)
        if self.use_temporal_skip and prev_skip is not None:
            x = self.temp_fuse(torch.cat([x, prev_skip], dim=1))

        skips = []
        for enc_stage, down in zip(self.encoders, self.downs):
            for blk in enc_stage:
                x = blk(x, emb)
            skips.append(x)
            x = down(x)

        for blk in self.middle:
            x = blk(x, emb)

        for up, dec_stage, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = up(x) + skip
            for blk in dec_stage:
                x = blk(x, emb)

        return self.ending(x), x


class CRDTModule(nn.Module):
    """Module C: Hard-Conditioned Progressive Residual Domain Transfer with Dynamic Depth."""

    def __init__(
        self,
        scale_factor: int = 2,
        lr_feat_channels: int = 64,
        naf_width: int = 64,
        naf_enc_blocks: Sequence[int] = (2, 2, 4),
        naf_mid_blocks: int = 4,
        naf_dec_blocks: Sequence[int] = (2, 2, 2),
        rate_embed_dim: int = 64,
        max_steps: int = 4,
        hard_conditioning: bool = True,
        use_temporal_skip: bool = True,
        dynamic_depth: bool = True,
        fixed_k: int | None = None,
    ) -> None:
        super().__init__()
        self.scale_factor = scale_factor
        self.max_steps = max_steps
        self.hard_conditioning = hard_conditioning
        self.use_temporal_skip = use_temporal_skip
        self.dynamic_depth = dynamic_depth
        self.fixed_k = fixed_k

        self.router = ZeroBitrateComplexityRouter(lr_feat_channels, hidden=64, max_steps=max_steps)
        self.rate_step_embed = RateStepEmbedding(rate_embed_dim, max_steps=max_steps)
        in_ch = 3 + (3 + lr_feat_channels if hard_conditioning else 0)
        self.backbone = NAFNet3Level(
            in_channels=in_ch,
            width=naf_width,
            enc_blocks=naf_enc_blocks,
            mid_blocks=naf_mid_blocks,
            dec_blocks=naf_dec_blocks,
            embed_dim=rate_embed_dim,
            use_temporal_skip=use_temporal_skip,
        )

    def _run_step(
        self,
        s_prev: torch.Tensor,
        cond_hr: torch.Tensor | None,
        emb: torch.Tensor,
        prev_skip: torch.Tensor | None,
        use_ckpt: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([s_prev, cond_hr], dim=1) if cond_hr is not None else s_prev
        if use_ckpt and self.training and inp.requires_grad:
            delta, skip_out = checkpoint(self.backbone, inp, emb, prev_skip, use_reentrant=False)
        else:
            delta, skip_out = self.backbone(inp, emb, prev_skip)
        return (s_prev + delta).clamp(0.0, 1.0), skip_out

    def forward_frame(
        self,
        x_hat_lr: torch.Tensor,
        f_hat_lr: torch.Tensor,
        rate_norm: torch.Tensor,
        prev_x_hat_lr: torch.Tensor | None = None,
        prev_skips: List[torch.Tensor] | None = None,
        flow_lr: torch.Tensor | None = None,
        training_mode: bool = True,
        use_grad_checkpoint: bool = False,
    ) -> Dict[str, object]:
        # x_hat_lr: [B, 3, H_lr, W_lr], f_hat_lr: [B, C_f, H_lr, W_lr]
        h_hr = x_hat_lr.shape[-2] * self.scale_factor
        w_hr = x_hat_lr.shape[-1] * self.scale_factor
        x_up = F.interpolate(x_hat_lr, size=(h_hr, w_hr), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        f_up = F.interpolate(f_hat_lr, size=(h_hr, w_hr), mode="bilinear", align_corners=False)
        cond_hr = torch.cat([x_up, f_up], dim=1) if self.hard_conditioning else None

        xi_t, k_pred = self.router(x_hat_lr, prev_x_hat_lr, f_hat_lr, rate_norm)
        if self.fixed_k is not None:
            num_steps = int(self.fixed_k)
        elif training_mode:
            num_steps = self.max_steps
        elif self.dynamic_depth:
            num_steps = int(k_pred.max().item())
        else:
            num_steps = self.max_steps

        flow_hr = None
        if self.use_temporal_skip and prev_skips is not None and flow_lr is not None:
            flow_hr = (
                F.interpolate(flow_lr, size=(h_hr, w_hr), mode="bilinear", align_corners=False)
                * float(self.scale_factor)
            )

        s = x_up
        step_outputs: List[torch.Tensor] = []
        next_skips: List[torch.Tensor] = []
        for k in range(1, num_steps + 1):
            emb = self.rate_step_embed(rate_norm, step_idx=k)
            prev_h = None
            if self.use_temporal_skip and prev_skips is not None:
                raw_h = prev_skips[min(k - 1, len(prev_skips) - 1)]
                prev_h = flow_warp(raw_h, flow_hr) if flow_hr is not None else raw_h
            s, skip_out = self._run_step(s, cond_hr, emb, prev_h, use_ckpt=use_grad_checkpoint)
            step_outputs.append(s)
            next_skips.append(skip_out)

        # Carry forward last skip state if inference halted early (Phase 1 Auditor Fix #4)
        while len(next_skips) < self.max_steps:
            next_skips.append(next_skips[-1])

        return {
            "x_hat": step_outputs[-1],
            "step_outputs": step_outputs,
            "xi_t": xi_t,
            "k_steps": k_pred if self.fixed_k is None else torch.full_like(k_pred, num_steps),
            "next_skips": next_skips,
        }
