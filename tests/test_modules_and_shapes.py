"""Verification Ladder 1: Unit, Shape, Non-Divisible Resolution, Ablation & Gradient Tests."""

from __future__ import annotations

import pytest
import torch

from src.engine.config import load_merged_config
from src.models.crdt_video_codec import CRDTVideoCodec
from src.models.losses import CRDTCompositeLoss
from src.utils.metrics import compute_bd_rate


def _tiny_cfg():
    return load_merged_config(["configs/base.yaml", "configs/model/crdt_tiny.yaml"])


@pytest.mark.parametrize("height,width,scale", [(64, 64, 2), (70, 54, 2), (68, 84, 4)])
def test_forward_backward_edge_resolutions(height: int, width: int, scale: int) -> None:
    cfg = _tiny_cfg()
    cfg["model"]["scale_factor"] = scale
    model = CRDTVideoCodec(cfg["model"])
    criterion = CRDTCompositeLoss(cfg["loss"])

    clip = torch.rand(1, 3, 3, height, width)
    rate_norm = torch.tensor([[0.35]])
    out = model(clip, rate_norm=rate_norm, training_mode=True)

    assert out["recon_clip"].shape == clip.shape
    assert torch.isfinite(out["recon_clip"]).all()
    assert torch.isfinite(out["mean_bpp"]).all()
    assert out["k_steps"].shape == (1, 3)

    losses = criterion(out, clip, rate_norm, progress=0.25)
    assert torch.isfinite(losses["loss"]).all()
    losses["loss"].backward()

    grad_count = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
            grad_count += 1
    assert grad_count > 0


def test_ablation_switches_and_early_exit_carry_forward() -> None:
    cfg = _tiny_cfg()
    cfg["model"]["use_learnt_lr"] = False
    cfg["model"]["hard_conditioning"] = False
    cfg["model"]["dynamic_depth"] = True
    model = CRDTVideoCodec(cfg["model"]).eval()

    clip = torch.rand(1, 3, 3, 64, 64)
    # High rate_norm -> shallow K_t (e.g. 1-2 steps) testing skip state carry-forward
    out = model(clip, rate_norm=torch.tensor([[0.95]]), training_mode=False)
    assert out["recon_clip"].shape == clip.shape
    assert int(out["k_steps"].min().item()) >= 1
    assert int(out["k_steps"].max().item()) <= 4


def test_bd_rate_sanity() -> None:
    # Lower bitrate at identical PSNR should yield negative BD-Rate
    r_anchor = [0.02, 0.05, 0.10, 0.20]
    psnr = [28.0, 31.0, 34.0, 37.0]
    r_better = [r * 0.85 for r in r_anchor]
    bd = compute_bd_rate(r_anchor, psnr, r_better, psnr)
    assert -16.0 < bd < -14.0
