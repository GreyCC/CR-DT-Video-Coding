"""CLI entrypoint for 4-stage CR-DT curriculum training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.config import load_merged_config
from src.engine.trainer import CRDTTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CR-DT Video Codec")
    p.add_argument("--base", type=str, default=str(ROOT / "configs/base.yaml"))
    p.add_argument("--config", type=str, required=True, help="Experiment stage YAML")
    p.add_argument("--model", type=str, default=str(ROOT / "configs/model/crdt_default.yaml"))
    p.add_argument("--data", type=str, default=str(ROOT / "configs/data/synthetic.yaml"))
    p.add_argument("--output-dir", type=str, default="runs/default")
    resume_group = p.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", type=str, default=None, help="Continue the same stage with full optimizer/RNG state")
    resume_group.add_argument("--init-from", type=str, default=None, help="Initialize model weights only for a new stage")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_merged_config([args.base, args.model, args.data, args.config])
    if args.seed is not None:
        cfg["seed"] = args.seed
    trainer = CRDTTrainer(cfg, output_dir=args.output_dir)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    elif args.init_from:
        trainer.init_from_weights(args.init_from)
    summary = trainer.train(max_steps=args.max_steps, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
