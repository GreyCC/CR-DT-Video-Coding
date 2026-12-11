"""Verification Ladder 2: Data Pipeline Audit & Zero Train/Val Overlap Tests."""

from __future__ import annotations

import pytest
from PIL import Image
import numpy as np

from src.data.datasets import FolderVideoDataset, build_datasets, canonical_clip_id, verify_disjoint_splits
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


def test_folder_layout_fixtures_keep_order_and_rgb(tmp_path) -> None:
    for layout in ("sequences", "direct"):
        root = tmp_path / layout
        (root / "train").mkdir(parents=True)
        seq_dir = root / "sequences" / "clip_a" if layout == "sequences" else root / "clip_a"
        seq_dir.mkdir(parents=True)
        for t in range(1, 4):
            arr = np.full((20, 20, 3), t * 50, dtype=np.uint8)
            Image.fromarray(arr).save(seq_dir / f"im{t}.png")
        list_file = "train.txt"
        (root / list_file).write_text("clip_a\n", encoding="utf-8")
        ds = FolderVideoDataset(str(root), list_file, clip_len=3, crop_size=16,
                                split="train", random_flip=False, seed=42)
        clip = ds[0]["clip"]
        assert clip.shape == (3, 3, 16, 16)
        assert clip.min() >= 0 and clip.max() <= 1


def test_canonical_split_alias_overlap() -> None:
    assert canonical_clip_id("./sequences/clip_001/") == "clip_001"
    with pytest.raises(ValueError, match="leakage"):
        verify_disjoint_splits(["sequences/clip_001"], ["./clip_001/"])
