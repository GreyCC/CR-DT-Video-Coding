"""Verification Ladder 3: Single-Batch Overfit Test validating end-to-end gradient flow."""

from __future__ import annotations

import torch

from src.data.datasets import SyntheticVideoDataset
from src.engine.config import load_merged_config
from src.models.crdt_video_codec import CRDTVideoCodec
from src.models.losses import CRDTCompositeLoss
from src.utils.seed import seed_everything


def test_single_batch_overfit_reduces_loss() -> None:
    seed_everything(42)
    cfg = load_merged_config(["configs/base.yaml", "configs/model/crdt_tiny.yaml", "configs/exp/stage2_unroll.yaml"])
    model = CRDTVideoCodec(cfg["model"])
    criterion = CRDTCompositeLoss(cfg["loss"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)

    ds = SyntheticVideoDataset(num_samples=2, clip_len=2, crop_size=32, split="train", seed=42)
    clip = torch.stack([ds[0]["clip"], ds[1]["clip"]], dim=0)  # [2, 2, 3, 32, 32]
    rate_norm = torch.full((2, 1), 0.75)

    losses = []
    for _ in range(25):
        out = model(clip, rate_norm=rate_norm, training_mode=True)
        res = criterion(out, clip, rate_norm, progress=0.0)
        optimizer.zero_grad(set_to_none=True)
        res["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(res["loss"].item()))

    assert losses[-1] < losses[0] * 0.65, f"Expected loss drop on single batch, got {losses[0]:.3f} -> {losses[-1]:.3f}"
