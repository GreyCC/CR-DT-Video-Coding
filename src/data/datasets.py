"""Video datasets (Synthetic, Vimeo-90K Septuplet, BVI-DVC) and split verifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data.transforms import (
    random_horizontal_flip_clip,
    random_or_center_crop_clip,
    validate_video_tensor,
)


def canonical_clip_id(identifier: str) -> str:
    """Canonicalize manifest separators and optional sequences/ prefixes."""
    value = identifier.strip().replace("\\", "/").strip("./")
    if value.startswith("sequences/"):
        value = value[len("sequences/"):]
    return value.rstrip("/")


def verify_disjoint_splits(train_ids: List[str], val_ids: List[str]) -> None:
    """Raise ValueError if train and validation splits share a canonical clip identifier."""
    train_canonical = {canonical_clip_id(v) for v in train_ids}
    val_canonical = {canonical_clip_id(v) for v in val_ids}
    overlap: Set[str] = train_canonical.intersection(val_canonical)
    if overlap:
        sample = sorted(list(overlap))[:5]
        raise ValueError(f"Train/val leakage detected ({len(overlap)} shared IDs): {sample}")


class SyntheticVideoDataset(Dataset):
    """Deterministic synthetic moving-texture video clips for CPU/CI verification."""

    def __init__(
        self,
        num_samples: int,
        clip_len: int,
        crop_size: int,
        split: str = "train",
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.clip_len = clip_len
        self.crop_size = crop_size
        self.split = split
        self.seed_offset = seed + (0 if split == "train" else 100000)
        self.clip_ids = [f"synthetic_{split}_{i:05d}" for i in range(num_samples)]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed_offset + idx)
        h = w = self.crop_size
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, h, dtype=np.float32),
            np.linspace(0.0, 1.0, w, dtype=np.float32),
            indexing="ij",
        )
        freq = rng.uniform(2.0, 6.0)
        vx, vy = rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=(3,))
        frames = []
        for t in range(self.clip_len):
            sx = xx - vx * t
            sy = yy - vy * t
            r = 0.5 + 0.45 * np.sin(2.0 * np.pi * freq * sx + phase[0]) * np.cos(2.0 * np.pi * 2.0 * sy)
            g = 0.5 + 0.45 * np.cos(2.0 * np.pi * (freq * 0.8) * sy + phase[1])
            b = 0.5 + 0.45 * np.sin(2.0 * np.pi * (sx + sy) * 2.5 + phase[2])
            frame = np.stack([r, g, b], axis=0).clip(0.0, 1.0)
            frames.append(frame)
        clip = torch.from_numpy(np.stack(frames, axis=0)).float()  # [T, 3, H, W]
        validate_video_tensor(clip)
        return {"clip": clip, "clip_id": self.clip_ids[idx]}


class FolderVideoDataset(Dataset):
    """Generic image-sequence dataset supporting Vimeo-90K Septuplet and BVI-DVC."""

    def __init__(
        self,
        root: str,
        list_file: str,
        clip_len: int,
        crop_size: int,
        split: str = "train",
        random_flip: bool = True,
        seed: int = 42,
    ) -> None:
        self.root = Path(root)
        self.clip_len = clip_len
        self.crop_size = crop_size
        self.is_train = split == "train"
        self.random_flip = random_flip and self.is_train
        self.seed = seed
        list_path = self.root / list_file
        if not list_path.exists():
            raise FileNotFoundError(f"Split list not found: {list_path}")
        self.clip_ids = [
            line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.clip_ids)

    def _load_frame(self, path: Path) -> torch.Tensor:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rel = self.clip_ids[idx]
        seq_dir = self.root / "sequences" / rel if (self.root / "sequences" / rel).exists() else self.root / rel
        import re
        frame_paths = sorted(
            [p for p in seq_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
            key=lambda p: (0, int(re.findall(r"(\d+)", p.stem)[-1])) if re.findall(r"(\d+)", p.stem) else (1, p.stem),
        )
        if len(frame_paths) < self.clip_len:
            raise ValueError(f"Clip {seq_dir} has {len(frame_paths)} frames, need {self.clip_len}")
        selected = frame_paths[: self.clip_len]
        clip = torch.stack([self._load_frame(p) for p in selected], dim=0)  # [T, 3, H, W]
        gen = torch.Generator().manual_seed(self.seed + idx)
        clip = random_or_center_crop_clip(clip, self.crop_size, self.is_train, generator=gen)
        if self.random_flip:
            clip = random_horizontal_flip_clip(clip, generator=gen)
        validate_video_tensor(clip)
        return {"clip": clip, "clip_id": rel}


def build_datasets(cfg: Dict[str, Any]) -> Tuple[Dataset, Dataset]:
    """Instantiate train and val datasets and assert zero split overlap."""
    dcfg = cfg["data"]
    name = dcfg["name"].lower()
    seed = int(cfg.get("seed", 42))
    if name == "synthetic":
        train_ds = SyntheticVideoDataset(
            num_samples=int(dcfg.get("train_samples", 16)),
            clip_len=int(dcfg.get("clip_len", 4)),
            crop_size=int(dcfg.get("crop_size", 64)),
            split="train",
            seed=seed,
        )
        val_ds = SyntheticVideoDataset(
            num_samples=int(dcfg.get("val_samples", 4)),
            clip_len=int(dcfg.get("clip_len", 4)),
            crop_size=int(dcfg.get("crop_size", 64)),
            split="val",
            seed=seed,
        )
    elif name in {"vimeo90k", "bvi_dvc"}:
        train_ds = FolderVideoDataset(
            root=dcfg["root"],
            list_file=dcfg["train_list"],
            clip_len=int(dcfg.get("clip_len", 7)),
            crop_size=int(dcfg.get("crop_size", 256)),
            split="train",
            random_flip=bool(dcfg.get("random_flip", True)),
            seed=seed,
        )
        val_ds = FolderVideoDataset(
            root=dcfg["root"],
            list_file=dcfg["val_list"],
            clip_len=int(dcfg.get("clip_len", 7)),
            crop_size=int(dcfg.get("crop_size", 256)),
            split="val",
            random_flip=False,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported dataset: {name}")
    verify_disjoint_splits(train_ds.clip_ids, val_ds.clip_ids)
    return train_ds, val_ds
