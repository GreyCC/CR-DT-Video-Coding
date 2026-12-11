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
        return torch.sqrt((pred - target).pow(2) + self.eps ** 2).flatten(1).mean(dim=1)

    def sample_distortion(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Distortion per clip item before λ weighting and batch averaging."""
        charb = self.charbonnier(pred, target)
        ssim = torch.stack(
            [compute_ms_ssim(pred[i:i + 1], target[i:i + 1]) for i in range(pred.shape[0])]
        )
        return charb + self.beta_ssim * (1.0 - ssim)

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
        lambda_d = self.rate_to_lambda_d(rate_norm).view(-1)
        r_bpp = outputs["mean_bpp"]

        # 2. Multi-Exit Distortion L_multiD with weights w_k proportional to k
        l_multid = torch.tensor(0.0, device=device)
        step_outputs = outputs["step_outputs"]
        frame_multis = []
        for t in range(t_len):
            gt_t = gt_clip[:, t]
            steps_t = step_outputs[t]
            if self.multi_exit and len(steps_t) > 1:
                weights = [float(k + 1) for k in range(len(steps_t))]
                w_sum = sum(weights)
                frame_d = torch.zeros(b, device=device, dtype=gt_clip.dtype)
                for wk, s_k in zip(weights, steps_t):
                    frame_d = frame_d + (wk / w_sum) * self.sample_distortion(s_k, gt_t)
            else:
                frame_d = self.sample_distortion(steps_t[-1], gt_t)
            frame_multis.append(frame_d)
        frame_distortion = torch.stack(frame_multis, dim=1).mean(dim=1)
        l_multid = frame_distortion.mean()

        # 3. Annealed Learnt-LR Anchor Loss L_LR
        alpha_lr = self.alpha_lr_start + (self.alpha_lr_end - self.alpha_lr_start) * min(max(progress, 0.0), 1.0)
        l_lr_per_clip = (outputs["lr_frames"] - outputs["lr_bic_frames"].detach()).abs().flatten(1).mean(dim=1)
        l_lr = l_lr_per_clip.mean()

        # 4. Occlusion-Masked Temporal Warping Consistency L_temp
        l_temp_per_clip = torch.zeros(b, device=device, dtype=gt_clip.dtype)
        if self.alpha_temp > 0.0 and t_len > 1:
            recon = outputs["recon_clip"]
            flows_lr = outputs["flows_lr"]
            scale = float(h) / float(flows_lr.shape[-2])
            temp_terms = []
            for t in range(1, t_len):
                flow_hr = F.interpolate(flows_lr[:, t], size=(h, w), mode="bilinear", align_corners=False) * scale
                warped_gt = flow_warp(gt_clip[:, t - 1], flow_hr.detach())
                warped_rec = flow_warp(recon[:, t - 1], flow_hr.detach())
                occ_mask = torch.exp(-20.0 * (gt_clip[:, t] - warped_gt).abs().mean(dim=1, keepdim=True))
                temp_terms.append((occ_mask * (recon[:, t] - warped_rec - (gt_clip[:, t] - warped_gt)).abs()).flatten(1).mean(dim=1))
            l_temp_per_clip = torch.stack(temp_terms, dim=1).mean(dim=1)
        l_temp = l_temp_per_clip.mean()

        # 5a. Rate-Modulated Perceptual + GAN Loss (Stage 4 only)
        l_perc_per_clip = torch.zeros(b, device=device, dtype=gt_clip.dtype)
        lambda_p = self.lambda_p0 * ((1.0 - rate_norm.clamp(0.0, 1.0)) ** 2).view(-1)
        if self.lambda_p0 > 0.0:
            rec_flat = outputs["recon_clip"].reshape(b * t_len, 3, h, w)
            gt_flat = gt_clip.reshape(b * t_len, 3, h, w)
            for i in range(b):
                sl = slice(i * t_len, (i + 1) * t_len)
                p_i = self._perceptual_gradient_loss(rec_flat[sl], gt_flat[sl])
                if discriminator is not None:
                    p_i = p_i + 0.05 * F.softplus(-discriminator(rec_flat[sl])).mean()
                l_perc_per_clip[i] = p_i
        l_perc = l_perc_per_clip.mean()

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

        weighted_clip_loss = (
            frame_distortion
            + alpha_lr * l_lr_per_clip
            + self.alpha_temp * l_temp_per_clip
            + lambda_p * l_perc_per_clip
        )
        total = r_bpp + (lambda_d * weighted_clip_loss).mean() + self.alpha_gate * l_gate
        return {
            "loss": total,
            "bpp": r_bpp.detach(),
            "l_multid": l_multid.detach(),
            "l_lr": l_lr.detach(),
            "l_temp": l_temp.detach(),
            "l_perc": l_perc.detach(),
            "l_gate": l_gate.detach(),
        }
