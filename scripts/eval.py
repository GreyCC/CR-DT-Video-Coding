"""CLI entrypoint for streaming GOP=32 CTC evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.config import load_merged_config
from src.engine.evaluator import evaluate_streaming


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate CR-DT Video Codec")
    p.add_argument("--base", type=str, default=str(ROOT / "configs/base.yaml"))
    p.add_argument("--config", type=str, default=str(ROOT / "configs/eval/ctc_streaming.yaml"))
    p.add_argument("--model", type=str, default=str(ROOT / "configs/model/crdt_default.yaml"))
    p.add_argument("--data", type=str, default=str(ROOT / "configs/data/synthetic.yaml"))
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="runs/eval")
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_merged_config([args.base, args.model, args.data, args.config])
    if args.seed is not None:
        cfg["seed"] = args.seed
    result = evaluate_streaming(
        cfg=cfg,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        max_clips=args.max_clips,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
