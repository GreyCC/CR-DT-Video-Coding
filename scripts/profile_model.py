"""CLI entrypoint for parameter budget breakdown and latency/VRAM profiling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.config import load_merged_config
from src.models.crdt_video_codec import CRDTVideoCodec
from src.utils.profiling import benchmark_forward_latency, profile_codec_modules
from src.utils.seed import resolve_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile CR-DT Video Codec")
    p.add_argument("--base", type=str, default=str(ROOT / "configs/base.yaml"))
    p.add_argument("--model", type=str, default=str(ROOT / "configs/model/crdt_default.yaml"))
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--skip-latency", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_merged_config([args.base, args.model])
    device = resolve_device(cfg.get("device", "auto"))
    model = CRDTVideoCodec(cfg["model"]).to(device)
    report = {
        "device": str(device),
        "params": profile_codec_modules(model),
        "provenance": "[MEASURED]",
    }
    if not args.skip_latency:
        clip = torch.rand(1, args.frames, 3, args.height, args.width, device=device)
        rate = torch.tensor([[0.5]], device=device)
        report["timing"] = benchmark_forward_latency(model, clip, rate, warmup=1, runs=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
