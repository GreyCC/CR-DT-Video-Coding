"""Complete 5-Term Joint Loss Function & PatchGAN Discriminator (Proposal Slide 11)."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.common import flow_warp
from src.utils.metrics import compute_ms_ssim


class PatchGANDiscriminator(nn.Module):
    """Lightweight PatchGAN discriminator for Stage 4 perceptual branch."""

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, base_ch, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 4, 1, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, H, W] -> logits: [B, 1, H/8, W/8]
        return self.net(x)


def compute_r1_penalty(disc: nn.Module, real_imgs: torch.Tensor) -> torch.Tensor:
    """Compute R1 gradient penalty on real images."""
    real_req = real_imgs.detach().requires_grad_(True)
    logits = disc(real_req).sum()
    grads = torch.autograd.grad(logits, real_req, create_graph=True)[0]
    return grads.pow(2).reshape(real_req.shape[0], -1).sum(dim=1).mean()


class CRDTCompositeLoss(nn.Module):
    """5-Term Rate-Distortion-Perception-Temporal Objective with Detached Gate Loss."""

    def __init__(self, loss_cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.cfg = loss_cfg
        self.eps = float(loss_cfg.get("charbonnier_eps", 1e-3))
        self.beta_ssim = float(loss_cfg.get("beta_ssim", 0.1))
        self.alpha_lr_start = float(loss_cfg.get("alpha_lr", 0.05))
        self.alpha_lr_end = float(loss_cfg.get("alpha_lr_end", 0.005))
        self.alpha_temp = float(loss_cfg.get("alpha_temp", 0.1))
        self.alpha_gate = float(loss_cfg.get("alpha_gate", 0.05))
        self.lambda_p0 = float(loss_cfg.get("lambda_p0", 0.0))
        self.multi_exit = bool(loss_cfg.get("multi_exit", True))
        self.gate_gamma = float(loss_cfg.get("gate_gamma", 25.0))
        self.gate_delta0 = float(loss_cfg.get("gate_delta0", 0.015))
        self.lambda_d_min = float(loss_cfg.get("lambda_d_min", 16.0))
        self.lambda_d_max = float(loss_cfg.get("lambda_d_max", 2048.0))

    def rate_to_lambda_d(self, rate_norm: torch.Tensor) -> torch.Tensor:
        # Log-linear mapping from r_tilde in [0, 1] -> [lambda_d_min, lambda_d_max]
        log_min = torch.log(torch.tensor(self.lambda_d_min, device=rate_norm.device, dtype=rate_norm.dtype))
        log_max = torch.log(torch.tensor(self.lambda_d_max, device=rate_norm.device, dtype=rate_norm.dtype))
        return torch.exp(log_min + rate_norm.clamp(0.0, 1.0) * (log_max - log_min))

    def charbonnier(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target).pow(2) + self.eps ** 2).mean()

    def _perceptual_gradient_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Lightweight multi-scale edge/texture perceptual proxy when LPIPS weights are offline
        loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        p, g = pred, target
        for _ in range(2):
            px = p[..., :, 1:] - p[..., :, :-1]
            gx = g[..., :, 1:] - g[..., :, :-1]
            py = p[..., 1:, :] - p[..., :-1, :]
            gy = g[..., 1:, :] - g[..., :-1, :]
            loss = loss + F.l1_loss(px, gx) + F.l1_loss(py, gy)
            if min(p.shape[-2], p.shape[-1]) >= 16:
                p = F.avg_pool2d(p, 2, 2)
                g = F.avg_pool2d(g, 2, 2)
        return 0.5 * loss

    def forward(
        self,
        outputs: Dict[str, Any],
        gt_clip: torch.Tensor,
        rate_norm: torch.Tensor,
        progress: float = 0.0,
        discriminator: nn.Module | None = None,
    ) -> Dict[str, torch.Tensor]:
        # gt_clip: [B, T, 3, H, W], rate_norm: [B, 1]
        b, t_len, _, h, w = gt_clip.shape
        device = gt_clip.device
        lambda_d = self.rate_to_lambda_d(rate_norm).mean()
        r_bpp = outputs["mean_bpp"]

        # 2. Multi-Exit Distortion L_multiD with weights w_k proportional to k
        l_multid = torch.tensor(0.0, device=device)
        step_outputs = outputs["step_outputs"]
        for t in range(t_len):
            gt_t = gt_clip[:, t]
            steps_t = step_outputs[t]
            if self.multi_exit and len(steps_t) > 1:
                weights = [float(k + 1) for k in range(len(steps_t))]
                w_sum = sum(weights)
                frame_d = torch.tensor(0.0, device=device)
                for wk, s_k in zip(weights, steps_t):
                    d_k = self.charbonnier(s_k, gt_t) + self.beta_ssim * (1.0 - compute_ms_ssim(s_k, gt_t))
                    frame_d = frame_d + (wk / w_sum) * d_k
            else:
                s_last = steps_t[-1]
                frame_d = self.charbonnier(s_last, gt_t) + self.beta_ssim * (1.0 - compute_ms_ssim(s_last, gt_t))
            l_multid = l_multid + frame_d / float(t_len)

        # 3. Annealed Learnt-LR Anchor Loss L_LR
        alpha_lr = self.alpha_lr_start + (self.alpha_lr_end - self.alpha_lr_start) * min(max(progress, 0.0), 1.0)
        l_lr = F.l1_loss(outputs["lr_frames"], outputs["lr_bic_frames"].detach())

        # 4. Occlusion-Masked Temporal Warping Consistency L_temp
        l_temp = torch.tensor(0.0, device=device)
        if self.alpha_temp > 0.0 and t_len > 1:
            recon = outputs["recon_clip"]
            flows_lr = outputs["flows_lr"]
            scale = float(h) / float(flows_lr.shape[-2])
            for t in range(1, t_len):
                flow_hr = F.interpolate(flows_lr[:, t], size=(h, w), mode="bilinear", align_corners=False) * scale
                warped_gt = flow_warp(gt_clip[:, t - 1], flow_hr.detach())
                warped_rec = flow_warp(recon[:, t - 1], flow_hr.detach())
                occ_mask = torch.exp(-20.0 * (gt_clip[:, t] - warped_gt).abs().mean(dim=1, keepdim=True))
                l_temp = l_temp + (occ_mask * (recon[:, t] - warped_rec - (gt_clip[:, t] - warped_gt)).abs()).mean()
            l_temp = l_temp / float(t_len - 1)

        # 5a. Rate-Modulated Perceptual + GAN Loss (Stage 4 only)
        l_perc = torch.tensor(0.0, device=device)
        lambda_p = self.lambda_p0 * ((1.0 - rate_norm.clamp(0.0, 1.0)) ** 2).mean()
        if self.lambda_p0 > 0.0:
            rec_flat = outputs["recon_clip"].reshape(b * t_len, 3, h, w)
            gt_flat = gt_clip.reshape(b * t_len, 3, h, w)
            l_perc = self._perceptual_gradient_loss(rec_flat, gt_flat)
            if discriminator is not None:
                adv = F.softplus(-discriminator(rec_flat)).mean()
                l_perc = l_perc + 0.05 * adv

        # 5b. Self-Supervised Detached Complexity Gate Loss L_gate
        l_gate = torch.tensor(0.0, device=device)
        if self.alpha_gate > 0.0 and len(step_outputs[0]) > 1:
            xi = outputs["xi"]  # [B, T, 1]
            for t in range(t_len):
                e1 = (step_outputs[t][0].detach() - gt_clip[:, t]).abs().mean(dim=(1, 2, 3), keepdim=False)
                ek = (step_outputs[t][-1].detach() - gt_clip[:, t]).abs().mean(dim=(1, 2, 3), keepdim=False)
                delta_e = (e1 - ek).unsqueeze(-1)
                target_xi = torch.sigmoid(self.gate_gamma * (delta_e - self.gate_delta0))
                l_gate = l_gate + F.mse_loss(xi[:, t], target_xi)
            l_gate = l_gate / float(t_len)

        total = (
            r_bpp
            + lambda_d * (l_multid + alpha_lr * l_lr + self.alpha_temp * l_temp)
            + lambda_p * l_perc
            + self.alpha_gate * l_gate
        )
        return {
            "loss": total,
            "bpp": r_bpp.detach(),
            "l_multid": l_multid.detach(),
            "l_lr": l_lr.detach(),
            "l_temp": l_temp.detach(),
            "l_perc": l_perc.detach(),
            "l_gate": l_gate.detach(),
        }
