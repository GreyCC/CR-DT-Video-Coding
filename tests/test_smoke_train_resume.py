"""Verification Ladder 4: Full-Loop Smoke Run (Train -> Val -> Save -> Resume -> Eval JSON)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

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
    curve0 = loaded["rd_curve"][0]
    assert abs(curve0["estimated_content_bpp"] + curve0["estimated_hyperprior_bpp"] + curve0["estimated_motion_bpp"] - curve0["estimated_bpp_total"]) < 1e-4
    assert curve0["estimated_i_motion_bpp"] == 0.0


def test_uninterrupted_matches_interrupted_across_uneven_final_batch(tmp_path: Path) -> None:
    cfg = load_merged_config([
        "configs/base.yaml", "configs/model/crdt_tiny.yaml",
        "configs/data/synthetic.yaml", "configs/exp/stage1_warmup.yaml",
    ])
    cfg["data"]["clip_len"] = 2
    cfg["data"]["crop_size"] = 32
    cfg["data"]["train_samples"] = 5
    cfg["data"]["val_samples"] = 2
    cfg["train"]["batch_size"] = 2
    cfg["train"]["log_interval"] = 1
    cfg["train"]["val_interval"] = 1000
    cfg["train"]["ckpt_interval"] = 1000

    continuous_dir = tmp_path / "continuous"
    continuous = CRDTTrainer(cfg, continuous_dir)
    cont_summary = continuous.train(max_steps=5)

    interrupted_dir = tmp_path / "interrupted"
    first = CRDTTrainer(cfg, interrupted_dir)
    first.train(max_steps=2)
    mid_ckpt = interrupted_dir / "last.pt"
    # Force an off-cycle atomic checkpoint exactly after step 2.
    first.save_checkpoint(mid_ckpt.name)

    resumed = CRDTTrainer(cfg, interrupted_dir)
    resumed.load_checkpoint(mid_ckpt)
    resumed_summary = resumed.train(max_steps=5)

    cont_lines = [json.loads(line) for line in (continuous_dir / "step_metrics.jsonl").read_text().splitlines()]
    resume_lines = [json.loads(line) for line in (interrupted_dir / "step_metrics.jsonl").read_text().splitlines()]
    assert len(cont_lines) == len(resume_lines) == 5
    for a, b in zip(cont_lines, resume_lines):
        assert a["clip_ids"] == b["clip_ids"]
        assert a["rate_norm"] == b["rate_norm"]
        assert a["lambda_d"] == b["lambda_d"]
        assert abs(a["loss"] - b["loss"]) < 1e-2
    assert abs(cont_summary["train_last"]["loss"] - resumed_summary["train_last"]["loss"]) < 1e-2
    for key, tensor in continuous.model.state_dict().items():
        assert torch.allclose(tensor, resumed.model.state_dict()[key], atol=1e-3, rtol=1e-3)
    cont_opt = continuous.optimizer.state_dict()["state"]
    resumed_opt = resumed.optimizer.state_dict()["state"]
    assert cont_opt.keys() == resumed_opt.keys()
    for param_id in cont_opt:
        for key, value in cont_opt[param_id].items():
            if torch.is_tensor(value):
                assert torch.allclose(value, resumed_opt[param_id][key], atol=1e-3, rtol=1e-3)


def test_stage1_to_stage2_weights_handoff(tmp_path: Path) -> None:
    stage1 = load_merged_config([
        "configs/base.yaml", "configs/model/crdt_tiny.yaml",
        "configs/data/synthetic.yaml", "configs/exp/stage1_warmup.yaml",
    ])
    stage1["data"]["clip_len"] = 2
    stage1["data"]["crop_size"] = 32
    stage1["data"]["train_samples"] = 2
    stage1["data"]["val_samples"] = 1
    first = CRDTTrainer(stage1, tmp_path / "stage1")
    first.train(max_steps=1)

    stage2 = load_merged_config([
        "configs/base.yaml", "configs/model/crdt_tiny.yaml",
        "configs/data/synthetic.yaml", "configs/exp/stage2_unroll.yaml",
    ])
    stage2["data"]["clip_len"] = 2
    stage2["data"]["crop_size"] = 32
    stage2["data"]["train_samples"] = 2
    stage2["data"]["val_samples"] = 1
    second = CRDTTrainer(stage2, tmp_path / "stage2")
    second.init_from_weights(tmp_path / "stage1" / "last.pt")
    assert second.global_step == 0
    assert second.epoch == 0
