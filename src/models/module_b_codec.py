"""Module B: Learnt-LR Contextual Codec, Continuous Rate Gains & Parallel Entropy Model."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.common import ConvNeXtBlock, flow_warp


class LRSpyNet(nn.Module):
    """3-level pyramid optical flow estimator operating strictly in Learnt-LR space."""

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.levels = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(8, hidden, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(hidden, hidden, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(hidden, 2, 3, padding=1),
                )
                for _ in range(3)
            ]
        )

    def forward(self, curr_lr: torch.Tensor, ref_lr: torch.Tensor) -> torch.Tensor:
        # curr_lr, ref_lr: [B, 3, H_lr, W_lr] -> flow: [B, 2, H_lr, W_lr]
        b, _, h, w = curr_lr.shape
        pyr_c = [curr_lr]
        pyr_r = [ref_lr]
        for _ in range(2):
            pyr_c.append(F.avg_pool2d(pyr_c[-1], 2, 2))
            pyr_r.append(F.avg_pool2d(pyr_r[-1], 2, 2))
        flow = torch.zeros(
            b, 2, pyr_c[-1].shape[-2], pyr_c[-1].shape[-1], device=curr_lr.device, dtype=curr_lr.dtype
        )
        for lvl, net in enumerate(self.levels):
            idx = 2 - lvl
            c_img, r_img = pyr_c[idx], pyr_r[idx]
            if lvl > 0:
                flow = F.interpolate(flow, size=c_img.shape[-2:], mode="bilinear", align_corners=False) * 2.0
            warped_r = flow_warp(r_img, flow)
            delta = net(torch.cat([c_img, warped_r, flow], dim=1))
            flow = flow + delta
        return flow


class ContinuousRateGain(nn.Module):
    """Continuous channel-wise gain vectors g_enc(r) and g_dec(r) interpolated by r_tilde."""

    def __init__(self, channels: int, num_anchors: int = 4) -> None:
        super().__init__()
        self.num_anchors = num_anchors
        self.enc_anchors = nn.Parameter(torch.linspace(0.5, 2.0, num_anchors).unsqueeze(1).repeat(1, channels))
        self.dec_anchors = nn.Parameter(torch.linspace(2.0, 0.5, num_anchors).unsqueeze(1).repeat(1, channels))

    def _interp(self, anchors: torch.Tensor, rate_norm: torch.Tensor) -> torch.Tensor:
        # rate_norm: [B, 1] -> [B, C, 1, 1]
        pos = rate_norm.clamp(0.0, 1.0).squeeze(-1) * (self.num_anchors - 1)
        idx0 = pos.floor().long().clamp(0, self.num_anchors - 2)
        idx1 = idx0 + 1
        alpha = (pos - idx0.float()).unsqueeze(-1)
        g = (1.0 - alpha) * anchors[idx0] + alpha * anchors[idx1]
        return F.softplus(g).unsqueeze(-1).unsqueeze(-1)

    def encode_gain(self, z: torch.Tensor, rate_norm: torch.Tensor) -> torch.Tensor:
        return z * self._interp(self.enc_anchors, rate_norm)

    def decode_gain(self, z_hat: torch.Tensor, rate_norm: torch.Tensor) -> torch.Tensor:
        return z_hat * self._interp(self.dec_anchors, rate_norm)


def dual_path_quantize(z: torch.Tensor, training: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dual-path quantization: uniform noise for rate branch, STE round for recon branch."""
    if training:
        z_rate = z + torch.empty_like(z).uniform_(-0.5, 0.5)
        z_recon = z + (torch.round(z) - z).detach()
    else:
        z_rate = torch.round(z)
        z_recon = z_rate
    return z_rate, z_recon


def gaussian_bits(x: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Compute differentiable bit count -log2(P(x | N(mean, scale^2))) safely."""
    scale = F.softplus(scale) + 0.11
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    upper = 0.5 * (1.0 + torch.erf((x - mean + 0.5) / scale * inv_sqrt2))
    lower = 0.5 * (1.0 + torch.erf((x - mean - 0.5) / scale * inv_sqrt2))
    probs = (upper - lower).clamp(min=1e-6)
    return -torch.log2(probs).sum(dim=(1, 2, 3))


class ParallelEntropyModel(nn.Module):
    """Hyperprior + 2-Pass Checkerboard Spatial Context + 4-Slice Channel AR."""

    def __init__(self, latent_channels: int, hyper_channels: int, num_slices: int = 4) -> None:
        super().__init__()
        if latent_channels % num_slices != 0:
            raise ValueError("latent_channels must be divisible by num_slices")
        self.latent_channels = latent_channels
        self.num_slices = num_slices
        self.slice_ch = latent_channels // num_slices

        self.hyper_enc = nn.Sequential(
            nn.Conv2d(latent_channels, hyper_channels, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hyper_channels, hyper_channels, 3, stride=2, padding=1),
        )
        self.hyper_dec = nn.Sequential(
            nn.ConvTranspose2d(hyper_channels, hyper_channels, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(hyper_channels, latent_channels * 2, 4, stride=2, padding=1),
        )
        self.hyper_mean = nn.Parameter(torch.zeros(1, hyper_channels, 1, 1))
        self.hyper_scale = nn.Parameter(torch.ones(1, hyper_channels, 1, 1))

        self.checker_ctx = nn.Conv2d(self.slice_ch, self.slice_ch * 2, 3, padding=1)
        self.slice_mlps = nn.ModuleList(
            [
                nn.Conv2d(
                    self.slice_ch * 2 + self.slice_ch * i + self.slice_ch * 2,
                    self.slice_ch * 2,
                    kernel_size=1,
                )
                for i in range(num_slices)
            ]
        )

    @staticmethod
    def _checkerboard_mask(x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        yy = torch.arange(h, device=x.device).view(1, 1, h, 1)
        xx = torch.arange(w, device=x.device).view(1, 1, 1, w)
        return ((yy + xx) % 2 == 0).to(x.dtype)

    def forward(self, z: torch.Tensor, training: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z: [B, C_z, H_z, W_z] -> z_recon, content_bits, hyperprior_bits
        h_lat = self.hyper_enc(z)
        h_rate, h_recon = dual_path_quantize(h_lat, training)
        hyper_bits = gaussian_bits(h_rate, self.hyper_mean, self.hyper_scale)
        hyper_params = self.hyper_dec(h_recon)
        if hyper_params.shape[-2:] != z.shape[-2:]:
            hyper_params = F.interpolate(hyper_params, size=z.shape[-2:], mode="bilinear", align_corners=False)

        z_rate, z_recon = dual_path_quantize(z, training)
        anchor_mask = self._checkerboard_mask(z)
        slices_rate = z_rate.chunk(self.num_slices, dim=1)
        slices_recon = z_recon.chunk(self.num_slices, dim=1)
        hp_slices = hyper_params.chunk(self.num_slices, dim=1)

        total_bits = hyper_bits
        prev_slices = []
        for i in range(self.num_slices):
            sr, sq, hp = slices_rate[i], slices_recon[i], hp_slices[i]
            # Pass 1: Anchor positions (no spatial neighbor)
            zero_ctx = torch.zeros_like(hp)
            inp_p1 = torch.cat([hp, *prev_slices, zero_ctx], dim=1)
            p1 = self.slice_mlps[i](inp_p1)
            mu1, sc1 = p1.chunk(2, dim=1)
            # Pass 2: Non-anchor positions conditioned on decoded anchors
            anchor_ctx = self.checker_ctx(sq * anchor_mask)
            inp_p2 = torch.cat([hp, *prev_slices, anchor_ctx], dim=1)
            p2 = self.slice_mlps[i](inp_p2)
            mu2, sc2 = p2.chunk(2, dim=1)

            mu = mu1 * anchor_mask + mu2 * (1.0 - anchor_mask)
            sc = sc1 * anchor_mask + sc2 * (1.0 - anchor_mask)
            total_bits = total_bits + gaussian_bits(sr, mu, sc)
            prev_slices.append(sq)
        content_bits = total_bits - hyper_bits
        return z_recon, content_bits, hyper_bits


class LearntLRContextualCodec(nn.Module):
    """Module B: LR Motion Estimation, Temporal Context Coding, Entropy, and Dual Decoder G."""

    def __init__(
        self,
        codec_channels: int = 96,
        latent_channels: int = 128,
        hyper_channels: int = 96,
        lr_feat_channels: int = 64,
        num_ar_slices: int = 4,
    ) -> None:
        super().__init__()
        self.lr_feat_channels = lr_feat_channels
        self.spynet = LRSpyNet(hidden=max(24, codec_channels // 3))
        self.motion_enc = nn.Conv2d(2, latent_channels // 4, 3, stride=2, padding=1)
        self.motion_dec = nn.ConvTranspose2d(latent_channels // 4, 2, 4, stride=2, padding=1)
        self.motion_mean = nn.Parameter(torch.zeros(1, latent_channels // 4, 1, 1))
        self.motion_scale = nn.Parameter(torch.ones(1, latent_channels // 4, 1, 1))

        self.ctx_refine = nn.Sequential(
            nn.Conv2d(lr_feat_channels, codec_channels, 3, padding=1),
            nn.GELU(),
            ConvNeXtBlock(codec_channels),
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(3 + codec_channels, codec_channels, 3, stride=2, padding=1),
            nn.GELU(),
            ConvNeXtBlock(codec_channels),
            nn.Conv2d(codec_channels, latent_channels, 3, stride=2, padding=1),
        )
        self.rate_gain = ContinuousRateGain(latent_channels)
        self.entropy = ParallelEntropyModel(latent_channels, hyper_channels, num_slices=num_ar_slices)
        self.decoder_body = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, codec_channels, 4, stride=2, padding=1),
            nn.GELU(),
            ConvNeXtBlock(codec_channels),
            nn.ConvTranspose2d(codec_channels, codec_channels, 4, stride=2, padding=1),
            nn.GELU(),
        )
        self.rgb_head = nn.Conv2d(codec_channels + codec_channels, 3, 3, padding=1)
        self.feat_head = nn.Conv2d(codec_channels + codec_channels, lr_feat_channels, 3, padding=1)

    def encode_decode_frame(
        self,
        x_lr: torch.Tensor,
        rate_norm: torch.Tensor,
        ref_x_lr: torch.Tensor | None,
        ref_f_lr: torch.Tensor | None,
        training: bool,
    ) -> Dict[str, torch.Tensor]:
        # x_lr: [B, 3, H_lr, W_lr]
        b, _, h_lr, w_lr = x_lr.shape
        if ref_x_lr is None or ref_f_lr is None:
            flow = torch.zeros(b, 2, h_lr, w_lr, device=x_lr.device, dtype=x_lr.dtype)
            motion_bits = torch.zeros(b, device=x_lr.device, dtype=x_lr.dtype)
            ctx = torch.zeros(
                b, self.ctx_refine[0].out_channels, h_lr, w_lr, device=x_lr.device, dtype=x_lr.dtype
            )
        else:
            raw_flow = self.spynet(x_lr, ref_x_lr)
            m_lat = self.motion_enc(raw_flow)
            m_rate, m_recon = dual_path_quantize(m_lat, training)
            motion_bits = gaussian_bits(m_rate, self.motion_mean, self.motion_scale)
            flow = self.motion_dec(m_recon)
            if flow.shape[-2:] != (h_lr, w_lr):
                flow = F.interpolate(flow, size=(h_lr, w_lr), mode="bilinear", align_corners=False)
            warped_feat = flow_warp(ref_f_lr, flow)
            ctx = self.ctx_refine(warped_feat)

        z = self.encoder(torch.cat([x_lr, ctx], dim=1))
        z_mod = self.rate_gain.encode_gain(z, rate_norm)
        z_hat, latent_bits, hyperprior_bits = self.entropy(z_mod, training=training)
        z_dec = self.rate_gain.decode_gain(z_hat, rate_norm)

        dec_feat = self.decoder_body(z_dec)
        if dec_feat.shape[-2:] != (h_lr, w_lr):
            dec_feat = F.interpolate(dec_feat, size=(h_lr, w_lr), mode="bilinear", align_corners=False)
        fused = torch.cat([dec_feat, ctx], dim=1)
        x_hat_lr = torch.sigmoid(self.rgb_head(fused))
        f_hat_lr = self.feat_head(fused)
        return {
            "x_hat_lr": x_hat_lr,
            "f_hat_lr": f_hat_lr,
            "flow_lr": flow,
            "content_bits": latent_bits,
            "hyperprior_bits": hyperprior_bits,
            "motion_bits": motion_bits,
            "total_bits": latent_bits + hyperprior_bits + motion_bits,
        }
