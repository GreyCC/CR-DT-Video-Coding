"""4-Stage Curriculum Trainer with AMP, checkpoint save/resume, and JSON metric logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.datasets import build_datasets
from src.engine.config import save_resolved_config
from src.models.crdt_video_codec import CRDTVideoCodec
from src.models.losses import CRDTCompositeLoss, PatchGANDiscriminator, compute_r1_penalty
from src.utils.metrics import compute_psnr, compute_ssim, compute_y_psnr
from src.utils.profiling import profile_codec_modules
from src.utils.seed import get_runtime_metadata, resolve_device, seed_everything


def sample_rate_norm(batch_size: int, mode: str, device: torch.device) -> torch.Tensor:
    """Sample normalized rate parameter r_tilde in [0, 1] per batch item."""
    if mode == "ultra_low_heavy":
        # Bias toward ultra-low BPP (small r_tilde) for Stage 3/4
        u = torch.rand(batch_size, 1, device=device)
        return u.pow(2.0)
    return torch.rand(batch_size, 1, device=device)


class CRDTTrainer:
    """Config-driven 4-stage curriculum trainer with deterministic checkpoint resume."""

    def __init__(self, cfg: Dict[str, Any], output_dir: str | Path) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed = int(cfg.get("seed", 42))
        seed_everything(self.seed)
        self.device = resolve_device(cfg.get("device", "auto"))

        self.model = CRDTVideoCodec(cfg["model"]).to(self.device)
        self.criterion = CRDTCompositeLoss(cfg["loss"]).to(self.device)
        self.stage = int(cfg["train"].get("stage", 1))
        self.use_gan = self.stage == 4 and float(cfg["loss"].get("lambda_p0", 0.0)) > 0.0
        self.disc = PatchGANDiscriminator().to(self.device) if self.use_gan else None

        self.optimizer = self._build_optimizer()
        self.disc_optimizer = (
            torch.optim.AdamW(self.disc.parameters(), lr=float(cfg["train"].get("lr_d", 4e-5)))
            if self.disc is not None
            else None
        )
        self.global_step = 0
        self.train_ds, self.val_ds = build_datasets(cfg)
        self.train_loader = DataLoader(
            self.train_ds,
            batch_size=int(cfg["train"].get("batch_size", 4)),
            shuffle=True,
            num_workers=int(cfg["train"].get("num_workers", 0)),
            drop_last=False,
        )
        self.val_loader = DataLoader(
            self.val_ds,
            batch_size=int(cfg["train"].get("batch_size", 4)),
            shuffle=False,
            num_workers=int(cfg["train"].get("num_workers", 0)),
        )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        tcfg = self.cfg["train"]
        base_lr = float(tcfg.get("lr", 1e-4))
        wd = float(tcfg.get("weight_decay", 1e-4))
        entropy_scale = float(tcfg.get("entropy_lr_scale", 1.0))
        freeze_entropy = bool(tcfg.get("freeze_entropy", False))

        entropy_params = list(self.model.module_b.entropy.parameters())
        entropy_ids = {id(p) for p in entropy_params}
        if freeze_entropy:
            for p in entropy_params:
                p.requires_grad = False
            other_params = [p for p in self.model.parameters() if p.requires_grad]
            return torch.optim.AdamW(other_params, lr=base_lr, weight_decay=wd)

        other_params = [p for p in self.model.parameters() if id(p) not in entropy_ids]
        return torch.optim.AdamW(
            [
                {"params": other_params, "lr": base_lr},
                {"params": entropy_params, "lr": base_lr * entropy_scale},
            ],
            weight_decay=wd,
        )

    def save_checkpoint(self, filename: str = "last.pt") -> Path:
        ckpt_path = self.output_dir / filename
        payload: Dict[str, Any] = {
            "global_step": self.global_step,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "cfg": self.cfg,
        }
        if self.disc is not None and self.disc_optimizer is not None:
            payload["disc_state"] = self.disc.state_dict()
            payload["disc_optimizer_state"] = self.disc_optimizer.state_dict()
        torch.save(payload, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, ckpt_path: str | Path) -> None:
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if self.disc is not None and "disc_state" in ckpt:
            self.disc.load_state_dict(ckpt["disc_state"])
            if self.disc_optimizer is not None and "disc_optimizer_state" in ckpt:
                self.disc_optimizer.load_state_dict(ckpt["disc_optimizer_state"])
        self.global_step = int(ckpt.get("global_step", 0))

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        psnr_vals, y_psnr_vals, ssim_vals, bpp_vals, k_vals = [], [], [], [], []
        for batch in self.val_loader:
            clip = batch["clip"].to(self.device)
            rate_norm = torch.full((clip.shape[0], 1), 0.5, device=self.device)
            out = self.model(clip, rate_norm=rate_norm, training_mode=False)
            recon = out["recon_clip"]
            psnr_vals.append(float(compute_psnr(recon, clip).item()))
            y_psnr_vals.append(float(compute_y_psnr(recon, clip).item()))
            ssim_vals.append(float(compute_ssim(recon, clip).item()))
            bpp_vals.append(float(out["mean_bpp"].item()))
            k_vals.append(float(out["k_steps"].float().mean().item()))
        self.model.train()
        return {
            "val_psnr_rgb": round(sum(psnr_vals) / max(len(psnr_vals), 1), 4),
            "val_psnr_y": round(sum(y_psnr_vals) / max(len(y_psnr_vals), 1), 4),
            "val_ssim": round(sum(ssim_vals) / max(len(ssim_vals), 1), 4),
            "val_bpp": round(sum(bpp_vals) / max(len(bpp_vals), 1), 5),
            "val_avg_k": round(sum(k_vals) / max(len(k_vals), 1), 3),
        }

    def train(self, max_steps: int | None = None, dry_run: bool = False) -> Dict[str, Any]:
        save_resolved_config(self.cfg, self.output_dir / "resolved_config.yaml")
        target_steps = int(max_steps if max_steps is not None else self.cfg["train"].get("max_steps", 10))
        if dry_run:
            return {
                "status": "dry_run_ok",
                "metadata": get_runtime_metadata(self.seed, self.device),
                "params": profile_codec_modules(self.model),
                "train_samples": len(self.train_ds),
                "val_samples": len(self.val_ds),
            }

        self.model.train()
        rate_mode = str(self.cfg["train"].get("rate_sampling", "log_uniform"))
        use_ckpt = bool(self.cfg["train"].get("use_grad_checkpoint", False))
        grad_clip = float(self.cfg["train"].get("grad_clip_norm", 1.0))
        history = []

        data_iter = iter(self.train_loader)
        while self.global_step < target_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                batch = next(data_iter)

            clip = batch["clip"].to(self.device)
            rate_norm = sample_rate_norm(clip.shape[0], rate_mode, self.device)
            progress = float(self.global_step) / float(max(target_steps, 1))

            # Optional Stage 4 discriminator update
            if self.disc is not None and self.disc_optimizer is not None:
                with torch.no_grad():
                    out_det = self.model(clip, rate_norm=rate_norm, training_mode=True)
                b, t_len, _, h, w = clip.shape
                real_flat = clip.reshape(b * t_len, 3, h, w)
                fake_flat = out_det["recon_clip"].detach().reshape(b * t_len, 3, h, w)
                d_loss = F.softplus(-self.disc(real_flat)).mean() + F.softplus(self.disc(fake_flat)).mean()
                r1 = compute_r1_penalty(self.disc, real_flat)
                d_total = d_loss + float(self.cfg["loss"].get("r1_weight", 5.0)) * r1
                self.disc_optimizer.zero_grad(set_to_none=True)
                d_total.backward()
                self.disc_optimizer.step()

            out = self.model(clip, rate_norm=rate_norm, training_mode=True, use_grad_checkpoint=use_ckpt)
            losses = self.criterion(out, clip, rate_norm, progress=progress, discriminator=self.disc)
            self.optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.optimizer.step()

            self.global_step += 1
            history.append(
                {
                    "step": self.global_step,
                    "loss": round(float(losses["loss"].item()), 5),
                    "bpp": round(float(losses["bpp"].item()), 5),
                    "l_multid": round(float(losses["l_multid"].item()), 5),
                }
            )

        val_metrics = self.validate()
        ckpt_path = self.save_checkpoint("last.pt")
        summary = {
            "status": "completed",
            "global_step": self.global_step,
            "checkpoint": str(ckpt_path),
            "metadata": get_runtime_metadata(self.seed, self.device),
            "params": profile_codec_modules(self.model),
            "train_last": history[-1] if history else {},
            "val_metrics": val_metrics,
        }
        (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
