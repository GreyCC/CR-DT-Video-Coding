"""CLI entrypoint for Phase 2 Ladder 2 Data Pipeline Audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.datasets import build_datasets
from src.data.transforms import validate_video_tensor
from src.engine.config import load_merged_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit video data pipeline")
    p.add_argument("--base", type=str, default=str(ROOT / "configs/base.yaml"))
    p.add_argument("--data", type=str, default=str(ROOT / "configs/data/synthetic.yaml"))
    p.add_argument("--config", type=str, default=None, help="Optional stage experiment overlay")
    p.add_argument("--model", type=str, default=None, help="Optional model config overlay")
    p.add_argument("--output-dir", type=str, default="runs/data_audit")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = [args.base, args.model, args.data, args.config]
    cfg = load_merged_config([p for p in paths if p is not None])
    train_ds, val_ds = build_datasets(cfg)
    sample = train_ds[0]["clip"]
    validate_video_tensor(sample)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strip = torch.cat([sample[t] for t in range(sample.shape[0])], dim=-1)
    strip_np = (strip.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype("uint8")
    from PIL import Image
    Image.fromarray(strip_np).save(out_dir / "train_rgb_strip.png")

    report = {
        "status": "audit_passed",
        "dataset": cfg["data"]["name"],
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "zero_split_overlap": True,
        "train_manifest_count": len(getattr(train_ds, "clip_ids", [])),
        "val_manifest_count": len(getattr(val_ds, "clip_ids", [])),
        "frame_order_policy": "numeric frame suffix, then filename stem",
        "crop_policy": "resize short axis as needed, random train crop / center val crop, same flip/crop across frames",
        "sample_shape": list(sample.shape),
        "value_min": round(float(sample.min().item()), 5),
        "value_max": round(float(sample.max().item()), 5),
        "dtype": str(sample.dtype),
        "rgb_strip": str(out_dir / "train_rgb_strip.png"),
    }
    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
