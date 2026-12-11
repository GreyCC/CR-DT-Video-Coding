"""Verification Ladder 2: Data Pipeline Audit & Zero Train/Val Overlap Tests."""

from __future__ import annotations

import pytest

from src.data.datasets import build_datasets, verify_disjoint_splits
from src.data.transforms import validate_video_tensor
from src.engine.config import load_merged_config


def test_synthetic_pipeline_contract_and_disjoint_splits() -> None:
    cfg = load_merged_config(["configs/base.yaml", "configs/data/synthetic.yaml"])
    train_ds, val_ds = build_datasets(cfg)
    assert len(train_ds) > 0 and len(val_ds) > 0
    verify_disjoint_splits(train_ds.clip_ids, val_ds.clip_ids)

    item0 = train_ds[0]["clip"]
    item0_repeat = train_ds[0]["clip"]
    validate_video_tensor(item0)
    assert item0.shape == (cfg["data"]["clip_len"], 3, cfg["data"]["crop_size"], cfg["data"]["crop_size"])
    assert (item0 == item0_repeat).all(), "Dataset indexing must be deterministic"


def test_split_overlap_verifier_catches_leakage() -> None:
    with pytest.raises(ValueError, match="leakage"):
        verify_disjoint_splits(["clip_001", "clip_002"], ["clip_002", "clip_003"])
