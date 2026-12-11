"""Verification Ladder 4: Full-Loop Smoke Run (Train -> Val -> Save -> Resume -> Eval JSON)."""

from __future__ import annotations

import json
from pathlib import Path

from src.engine.config import load_merged_config
from src.engine.evaluator import evaluate_streaming
from src.engine.trainer import CRDTTrainer


def test_full_loop_train_save_resume_and_eval(tmp_path: Path) -> None:
    cfg = load_merged_config(
        [
            "configs/base.yaml",
            "configs/model/crdt_tiny.yaml",
            "configs/data/synthetic.yaml",
            "configs/exp/stage4_perceptual.yaml",
        ]
    )
    cfg["data"]["clip_len"] = 2
    cfg["data"]["crop_size"] = 32
    cfg["data"]["train_samples"] = 4
    cfg["data"]["val_samples"] = 2
    cfg["train"]["batch_size"] = 2

    run_dir = tmp_path / "run_smoke"
    trainer = CRDTTrainer(cfg, output_dir=run_dir)
    dry = trainer.train(dry_run=True)
    assert dry["status"] == "dry_run_ok"

    summary1 = trainer.train(max_steps=2)
    assert summary1["global_step"] == 2
    assert (run_dir / "last.pt").exists()
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "resolved_config.yaml").exists()

    # Resume from saved checkpoint for 2 more steps
    trainer2 = CRDTTrainer(cfg, output_dir=run_dir)
    trainer2.load_checkpoint(run_dir / "last.pt")
    assert trainer2.global_step == 2
    summary2 = trainer2.train(max_steps=4)
    assert summary2["global_step"] == 4

    # Streaming evaluation with loaded checkpoint
    cfg["eval"]["rate_points"] = [0.1, 0.8]
    eval_dir = tmp_path / "eval_smoke"
    eval_res = evaluate_streaming(cfg, output_dir=eval_dir, checkpoint=run_dir / "last.pt", max_clips=1)
    assert eval_res["status"] == "completed"
    assert len(eval_res["rd_curve"]) == 2
    loaded = json.loads((eval_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert loaded["rd_curve"][0]["provenance"] == "[MEASURED]"
