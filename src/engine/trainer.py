"""4-Stage Curriculum Trainer with AMP, checkpoint save/resume, and JSON metric logging."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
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


def sample_rate_norm(
    batch_size: int,
    mode: str,
    device: torch.device,
    global_step: int = 0,
    schedule_cfg: Dict[str, Any] | None = None,
) -> torch.Tensor:
    """Sample normalized rate parameter r_tilde in [0, 1] per batch item."""
    schedule_cfg = schedule_cfg or {}
    warmup_steps = int(schedule_cfg.get("warmup_fixed_lambda_steps", 0))
    if global_step < warmup_steps:
        lambda_d = float(schedule_cfg.get("warmup_lambda_d", 1024.0))
        lambda_min = float(schedule_cfg.get("lambda_d_min", 16.0))
        lambda_max = float(schedule_cfg.get("lambda_d_max", 2048.0))
        if not lambda_min > 0 or not lambda_max >= lambda_min:
            raise ValueError("Invalid lambda range")
        r = (torch.log(torch.tensor(lambda_d, dtype=torch.float32)) - torch.log(torch.tensor(lambda_min, dtype=torch.float32))) / (torch.log(torch.tensor(lambda_max, dtype=torch.float32)) - torch.log(torch.tensor(lambda_min, dtype=torch.float32)))
        return torch.full((batch_size, 1), float(r.clamp(0.0, 1.0)), device=device)
    if mode == "ultra_low_heavy":
        u = torch.rand(batch_size, 1, device=device)
        return u.pow(2.0)
    if mode == "uniform":
        return torch.rand(batch_size, 1, device=device)
    if mode != "log_uniform":
        raise ValueError(f"Unsupported rate_sampling mode: {mode}")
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
        allowed_rates = {"log_uniform", "uniform", "ultra_low_heavy"}
        rate_mode = str(cfg["train"].get("rate_sampling", "log_uniform"))
        if rate_mode not in allowed_rates:
            raise ValueError(f"Unsupported rate_sampling mode: {rate_mode}")
        if int(cfg["train"].get("batch_size", 1)) < 1:
            raise ValueError("batch_size must be positive")
        if str(cfg.get("precision", "fp32")).lower() not in {"fp32"}:
            raise ValueError("Plan 1 accepts FP32 only")
        self.use_gan = self.stage == 4 and float(cfg["loss"].get("lambda_p0", 0.0)) > 0.0
        self.disc = PatchGANDiscriminator().to(self.device) if self.use_gan else None

        self.optimizer = self._build_optimizer()
        self.disc_optimizer = (
            torch.optim.AdamW(self.disc.parameters(), lr=float(cfg["train"].get("lr_d", 4e-5)))
            if self.disc is not None
            else None
        )
        self.global_step = 0
        self.epoch = 0
        self.loader_cursor = 0
        self.loader_permutation: List[int] = []
        self.loader_generator = torch.Generator().manual_seed(self.seed)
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
            "stage": self.stage,
            "epoch": self.epoch,
            "loader_cursor": self.loader_cursor,
            "loader_permutation": self.loader_permutation,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "cfg": self.cfg,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "loader_rng_state": self.loader_generator.get_state(),
        }
        if self.disc is not None and self.disc_optimizer is not None:
            payload["disc_state"] = self.disc.state_dict()
            payload["disc_optimizer_state"] = self.disc_optimizer.state_dict()
        if torch.cuda.is_available():
            payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        tmp_path = ckpt_path.with_suffix(".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, ckpt_path: str | Path) -> None:
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if "cfg" in ckpt:
            self._validate_resume_config(ckpt["cfg"])
        self.model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if self.disc is not None and "disc_state" in ckpt:
            self.disc.load_state_dict(ckpt["disc_state"])
            if self.disc_optimizer is not None and "disc_optimizer_state" in ckpt:
                self.disc_optimizer.load_state_dict(ckpt["disc_optimizer_state"])
        self.global_step = int(ckpt.get("global_step", 0))
        self.epoch = int(ckpt.get("epoch", 0))
        self.loader_cursor = int(ckpt.get("loader_cursor", 0))
        self.loader_permutation = list(ckpt.get("loader_permutation", []))
        if "python_rng_state" in ckpt:
            random.setstate(ckpt["python_rng_state"])
        if "numpy_rng_state" in ckpt:
            np.random.set_state(ckpt["numpy_rng_state"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"])
        if "loader_rng_state" in ckpt:
            self.loader_generator.set_state(ckpt["loader_rng_state"])
        if "cuda_rng_state" in ckpt and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
        stage_saved = int(ckpt.get("stage", self.stage))
        if stage_saved != self.stage:
            raise ValueError(f"Resume stage mismatch: checkpoint={stage_saved}, current={self.stage}")

    def init_from_weights(self, ckpt_path: str | Path) -> None:
        """Weights-only initialization for a new stage; resets counters and optimizer."""
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        state = ckpt.get("model_state", ckpt)
        try:
            self.model.load_state_dict(state, strict=False)
        except Exception as exc:
            raise ValueError("Incompatible model checkpoint") from exc
        self.global_step = 0
        self.epoch = 0
        self.loader_cursor = 0
        self.loader_permutation = []
        self.optimizer = self._build_optimizer()

    def _validate_resume_config(self, saved_cfg: Dict[str, Any]) -> None:
        fields = [("model",), ("train", "batch_size"), ("train", "max_steps"), ("train", "warmup_fixed_lambda_steps")]
        for path in fields:
            saved = saved_cfg
            cur = self.cfg
            try:
                for key in path:
                    saved = saved[key]
                    cur = cur[key]
            except KeyError:
                continue
            if path == ("model",):
                for key in ("scale_factor", "latent_channels", "codec_channels", "fixed_k", "use_temporal_skip", "dynamic_depth"):
                    if saved.get(key) != cur.get(key):
                        raise ValueError(f"Resume architecture mismatch: {key}")
            elif saved != cur:
                key = ".".join(path)
                raise ValueError(f"Resume incompatible setting: {key}")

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

    def _ensure_epoch(self) -> None:
        if not self.loader_permutation or self.loader_cursor >= len(self.loader_permutation):
            n = len(self.train_ds)
            if n == 0:
                raise ValueError("Training split is empty")
            permutation_seed = self.seed + self.epoch * 1000003
            gen = torch.Generator().manual_seed(permutation_seed)
            self.loader_permutation = torch.randperm(n, generator=gen).tolist()
            self.loader_cursor = 0

    def _next_train_batch(self) -> tuple[torch.Tensor, List[str]]:
        batch_size = int(self.cfg["train"].get("batch_size", 4))
        self._ensure_epoch()
        indices = self.loader_permutation[self.loader_cursor:self.loader_cursor + batch_size]
        self.loader_cursor += len(indices)
        if self.loader_cursor >= len(self.loader_permutation):
            self.epoch += 1
            self.loader_cursor = 0
            self.loader_permutation = []
        items = [self.train_ds[i] for i in indices]
        clip = torch.stack([item["clip"] for item in items], dim=0).to(self.device)
        clip_ids = [str(item["clip_id"]) for item in items]
        return clip, clip_ids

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
        log_interval = int(self.cfg["train"].get("log_interval", 10))
        val_interval = int(self.cfg["train"].get("val_interval", 50))
        ckpt_interval = int(self.cfg["train"].get("ckpt_interval", 100))
        schedule_horizon = int(self.cfg["train"].get("max_steps", target_steps))
        metrics_path = self.output_dir / "step_metrics.jsonl"
        train_last: Dict[str, Any] = {}
        while self.global_step < target_steps:
            clip, clip_ids = self._next_train_batch()
            rate_norm = sample_rate_norm(
                clip.shape[0],
                rate_mode,
                self.device,
                global_step=self.global_step,
                schedule_cfg={**self.cfg["train"], **self.cfg["loss"]},
            )
            progress = float(self.global_step) / float(max(schedule_horizon, 1))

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

            grad_norm = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    grad_norm += float(p.grad.detach().float().norm().item() ** 2)
            grad_norm = grad_norm ** 0.5
            self.global_step += 1
            train_last = {
                "step": self.global_step,
                "loss": round(float(losses["loss"].item()), 8),
                "bpp": round(float(losses["bpp"].item()), 8),
                "l_multid": round(float(losses["l_multid"].item()), 8),
                "l_lr": round(float(losses["l_lr"].item()), 8),
                "l_temp": round(float(losses["l_temp"].item()), 8),
                "l_perc": round(float(losses["l_perc"].item()), 8),
                "l_gate": round(float(losses["l_gate"].item()), 8),
                "grad_norm": round(grad_norm, 8),
                "clip_ids": clip_ids,
                "rate_norm": [round(float(v), 8) for v in rate_norm.detach().flatten().cpu().tolist()],
                "lambda_d": [round(float(v), 8) for v in self.criterion.rate_to_lambda_d(rate_norm).detach().flatten().cpu().tolist()],
            }
            if self.global_step % log_interval == 0 or self.global_step == 1:
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(train_last, sort_keys=True) + "\n")
            if self.global_step % ckpt_interval == 0:
                self.save_checkpoint("last.pt")
            if self.global_step % val_interval == 0:
                self.validate()

        val_metrics = self.validate()
        ckpt_path = self.save_checkpoint("last.pt")
        summary = {
            "status": "completed",
            "global_step": self.global_step,
            "checkpoint": str(ckpt_path),
            "metadata": get_runtime_metadata(self.seed, self.device),
            "params": profile_codec_modules(self.model),
            "train_last": train_last,
            "val_metrics": val_metrics,
        }
        (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
