"""Streaming GOP=32 Evaluator for CTC benchmarks with structured JSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

from src.data.datasets import build_datasets
from src.models.crdt_video_codec import CRDTVideoCodec
from src.utils.metrics import (
    compute_ms_ssim,
    compute_psnr,
    compute_temporal_diff_error,
    compute_y_psnr,
)
from src.utils.profiling import profile_codec_modules
from src.utils.seed import get_runtime_metadata, resolve_device, seed_everything


@torch.no_grad()
def evaluate_streaming(
    cfg: Dict[str, Any],
    output_dir: str | Path,
    checkpoint: str | Path | None = None,
    max_clips: int | None = None,
) -> Dict[str, Any]:
    """Run multi-rate streaming GOP evaluation and write machine-parseable JSON results."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))

    model = CRDTVideoCodec(cfg["model"]).to(device)
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
    model.eval()

    _, val_ds = build_datasets(cfg)
    loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    ecfg = cfg.get("eval", {})
    gop_size = int(ecfg.get("gop_size", 32))
    rate_points: List[float] = [float(r) for r in ecfg.get("rate_points", [0.05, 0.25, 0.55, 0.85])]

    rd_curve = []
    for r_val in rate_points:
        psnrs, y_psnrs, msssims, bpps, tofs, ks = [], [], [], [], [], []
        content_bpps, hyper_bpps, motion_bpps = [], [], []
        i_motion_bpps, p_motion_bpps = [], []
        noisy_bpps, rounded_bpps, noisy_rounded_gaps = [], [], []
        for idx, batch in enumerate(loader):
            if max_clips is not None and idx >= max_clips:
                break
            clip = batch["clip"].to(device)
            rate_norm = torch.full((clip.shape[0], 1), r_val, device=device)
            out = model(clip, rate_norm=rate_norm, training_mode=False, gop_size=gop_size)
            recon = out["recon_clip"]
            psnrs.append(float(compute_psnr(recon, clip).item()))
            y_psnrs.append(float(compute_y_psnr(recon, clip).item()))
            msssims.append(float(compute_ms_ssim(recon, clip).item()))
            bpps.append(float(out["mean_bpp"].item()))
            tofs.append(float(compute_temporal_diff_error(recon, clip).item()))
            ks.append(float(out["k_steps"].float().mean().item()))
            content_bpps.append(float(out["content_bpp_per_frame"].mean().item()))
            hyper_bpps.append(float(out["hyperprior_bpp_per_frame"].mean().item()))
            motion_bpps.append(float(out["motion_bpp_per_frame"].mean().item()))
            i_motion_bpps.append(float(out["motion_bpp_per_frame"][:, 0].mean().item()))
            p_motion_bpps.append(float(out["motion_bpp_per_frame"][:, 1:].mean().item()) if clip.shape[1] > 1 else 0.0)
            noisy = model(clip, rate_norm=rate_norm, training_mode=True, gop_size=gop_size)
            noisy_value = float(noisy["mean_bpp"].item())
            rounded_value = float(out["mean_bpp"].item())
            noisy_bpps.append(noisy_value)
            rounded_bpps.append(rounded_value)
            noisy_rounded_gaps.append(abs(noisy_value - rounded_value))
        n = max(len(psnrs), 1)
        rd_curve.append(
            {
                "rate_norm": r_val,
                "bpp": round(sum(bpps) / n, 5),
                "psnr_rgb": round(sum(psnrs) / n, 4),
                "psnr_y": round(sum(y_psnrs) / n, 4),
                "ms_ssim": round(sum(msssims) / n, 4),
                "temporal_error": round(sum(tofs) / n, 5),
                "avg_k_steps": round(sum(ks) / n, 3),
                "estimated_bpp_total": round(sum(bpps) / n, 5),
                "estimated_content_bpp": round(sum(content_bpps) / n, 5),
                "estimated_hyperprior_bpp": round(sum(hyper_bpps) / n, 5),
                "estimated_motion_bpp": round(sum(motion_bpps) / n, 5),
                "estimated_i_motion_bpp": round(sum(i_motion_bpps) / n, 5),
                "estimated_p_motion_bpp": round(sum(p_motion_bpps) / n, 5),
                "estimated_noisy_bpp": round(sum(noisy_bpps) / n, 5),
                "estimated_rounded_bpp": round(sum(rounded_bpps) / n, 5),
                "estimated_noisy_rounded_gap": round(sum(noisy_rounded_gaps) / n, 5),
                "provenance": "[MEASURED]",
            }
        )

    result = {
        "status": "completed",
        "gop_size": gop_size,
        "metadata": get_runtime_metadata(seed, device),
        "params": profile_codec_modules(model),
        "rd_curve": rd_curve,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
