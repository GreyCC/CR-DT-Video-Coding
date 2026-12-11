from __future__ import annotations

import torch

from src.engine.config import load_merged_config
from src.engine.trainer import sample_rate_norm
from src.models.crdt_video_codec import CRDTVideoCodec
from src.models.losses import CRDTCompositeLoss


def test_stage1_three_frames_k1_stage2_seven_frames() -> None:
    stage1 = load_merged_config([
        "configs/base.yaml", "configs/model/crdt_tiny.yaml",
        "configs/data/vimeo90k.yaml", "configs/exp/stage1_warmup.yaml",
    ])
    stage2 = load_merged_config([
        "configs/base.yaml", "configs/model/crdt_tiny.yaml",
        "configs/data/vimeo90k.yaml", "configs/exp/stage2_unroll.yaml",
    ])
    assert stage1["data"]["clip_len"] == 3
    assert stage1["model"]["fixed_k"] == 1
    assert stage1["train"]["warmup_fixed_lambda_steps"] == 100000
    assert stage1["train"]["warmup_lambda_d"] == 1024.0
    assert stage2["data"]["clip_len"] == 7


def test_fixed_warmup_boundary_short_horizon() -> None:
    cfg = {"warmup_fixed_lambda_steps": 3, "warmup_lambda_d": 1024.0,
           "lambda_d_min": 16.0, "lambda_d_max": 2048.0}
    last_fixed = sample_rate_norm(4, "log_uniform", torch.device("cpu"), 2, cfg)
    first_sampled = sample_rate_norm(4, "log_uniform", torch.device("cpu"), 3, cfg)
    assert torch.allclose(last_fixed, torch.full((4, 1), 6.0 / 7.0), atol=1e-3)
    assert torch.all((first_sampled >= 0) & (first_sampled <= 1))


def test_mixed_batch_loss_equals_mean_of_singletons() -> None:
    cfg = load_merged_config(["configs/base.yaml", "configs/exp/stage1_warmup.yaml"])
    criterion = CRDTCompositeLoss(cfg["loss"])
    gt = torch.rand(2, 1, 3, 8, 8)
    pred = gt.clone()
    pred[0] = pred[0] + 0.2
    pred[1] = pred[1] - 0.1
    pred = pred.clamp(0, 1)
    rates = torch.tensor([[0.1], [0.9]])
    bpp_values = torch.tensor([0.25, 0.75])

    def loss_for(indices: torch.Tensor) -> torch.Tensor:
        i = indices
        p = pred[i]
        g = gt[i]
        r = rates[i]
        outputs = {
            "mean_bpp": bpp_values[i].mean(),
            "step_outputs": [[p[:, 0] if False else p[:, 0]]],
            "lr_frames": torch.zeros_like(p),
            "lr_bic_frames": torch.zeros_like(p),
            "recon_clip": p,
            "flows_lr": torch.zeros(p.shape[0], p.shape[1], 2, 1, 1),
            "xi": torch.zeros(p.shape[0], p.shape[1], 1),
        }
        # One-frame step output with shape [B,C,H,W]
        outputs["step_outputs"] = [[p[:, t] for t in range(p.shape[1])][0]]
        # rebuild as List[T][K]: exactly the required contract
        outputs["step_outputs"] = [[p[:, t]] for t in range(p.shape[1])]
        return criterion(outputs, g, r, progress=0.0)["loss"]

    mixed = loss_for(torch.tensor([0, 1]))
    single0 = loss_for(torch.tensor([0]))
    single1 = loss_for(torch.tensor([1]))
    assert torch.allclose(mixed, (single0 + single1) / 2, atol=2e-5, rtol=2e-5)


def test_component_bpp_reconciles_and_i_frame_motion_zero() -> None:
    cfg = load_merged_config(["configs/base.yaml", "configs/model/crdt_tiny.yaml"])
    model = CRDTVideoCodec(cfg["model"]).eval()
    clip = torch.rand(2, 3, 3, 64, 64)
    rate = torch.tensor([[0.2], [0.8]])
    out = model(clip, rate, training_mode=False)
    component_fields = (
        "content_bpp_per_frame", "hyperprior_bpp_per_frame", "motion_bpp_per_frame"
    )
    for name in component_fields:
        assert torch.isfinite(out[name]).all()
    recon_total = sum(out[name] for name in component_fields)
    assert torch.allclose(recon_total, out["bpp_per_frame"], atol=1e-5, rtol=1e-5)
    assert torch.all(out["motion_bpp_per_frame"][:, 0] == 0)

    noisy = model(clip, rate, training_mode=True)
    noisy_gap = (noisy["bpp_per_frame"] - out["bpp_per_frame"]).abs()
    assert torch.isfinite(noisy_gap).all()
    assert torch.isfinite(noisy["bpp_per_frame"]).all()
