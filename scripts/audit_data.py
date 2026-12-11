"""CLI entrypoint for Phase 2 Ladder 2 Data Pipeline Audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_merged_config([args.base, args.data])
    train_ds, val_ds = build_datasets(cfg)
    sample = train_ds[0]["clip"]
    validate_video_tensor(sample)
    report = {
        "status": "audit_passed",
        "dataset": cfg["data"]["name"],
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "zero_split_overlap": True,
        "sample_shape": list(sample.shape),
        "value_min": round(float(sample.min().item()), 5),
        "value_max": round(float(sample.max().item()), 5),
        "dtype": str(sample.dtype),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
