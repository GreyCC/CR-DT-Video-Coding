# AGENTS.md — CR-DT Video Coding

This repository implements **Conditional Residual Domain Transfer (CR-DT) for Ultra-Low Bitrate Video Coding** (feed-forward design, zero test-time Domain Anchoring), following the gated `cv-dl-research-engine` protocol.

## Repository Map

- `docs/phase1_technical_design.md`: Formal specification, tensor contracts, 3-persona adversarial peer review, and architectural fixes.
- `docs/experiment_ablation_matrix.md`: Prioritized experiment schedule (Baselines -> Main Method -> 4 Mandatory Ablations -> Stress Tests).
- `configs/`: Pure YAML configs (`base.yaml`, `model/`, `data/`, `exp/`, `eval/`). No hyperparameters are hardcoded in Python.
- `src/data/`: Deterministic video datasets (`SyntheticVideoDataset`, `Vimeo90KDataset`, `BVIDVCDataset`), transforms, and train/val split overlap verifier.
- `src/models/`:
  - `common.py`: `ConvNeXtBlock`, `FiLM`, `NAFBlock`, `RateStepEmbedding`, bilinear flow warping.
  - `module_a_resampler.py`: Module A (`C_res`) — HR `[B, 3, H, W]` -> Learnt-LR `[B, 3, H/s, W/s]`.
  - `module_b_codec.py`: Module B — LR 3-level SpyNet, feature warping, continuous rate gain units, hyperprior + 2-pass checkerboard + 4-slice channel AR entropy model, dual-path quantization, dual-output decoder `G` (`x_hat_lr`, `f_hat_lr`).
  - `module_c_crdt.py`: Module C (`D^(K_t)`) — Weight-shared 3-level NAFNet, hard-conditioned residual loop, temporal skip alignment, zero-bitrate complexity router `K(r, xi_t)`.
  - `crdt_video_codec.py`: End-to-end `CRDTVideoCodec` supporting chunk training and streaming GOP=32 / tiled 4K inference.
  - `losses.py`: 5-term loss (`R(Z)`, `L_multiD`, `L_LR`, `L_temp`, `L_perc` + PatchGAN/R1, `L_gate`).
- `src/engine/`: Config loader (`config.py`), 4-stage curriculum trainer (`trainer.py`), streaming evaluator (`evaluator.py`).
- `src/utils/`: Deterministic seeding (`seed.py`), metrics (`metrics.py`), profiling (`profiling.py`).
- `scripts/`: Non-interactive CLIs (`train.py`, `eval.py`, `profile_model.py`, `audit_data.py`).
- `tests/`: Mandatory 4-rung Verification Ladder (`pytest`).

## Mandatory Commands

```bash
# 1. Run full 4-rung Verification Ladder
pytest -q

# 2. Dry-run training check (no weights written)
python3 scripts/train.py --config configs/exp/stage1_warmup.yaml --model configs/model/crdt_tiny.yaml --data configs/data/synthetic.yaml --dry-run

# 3. Smoke training run (structured JSON summary emitted to output_dir/summary.json)
python3 scripts/train.py --config configs/exp/stage1_warmup.yaml --model configs/model/crdt_tiny.yaml --data configs/data/synthetic.yaml --max-steps 3 --seed 42 --output-dir runs/smoke

# 4. Streaming GOP evaluation
python3 scripts/eval.py --config configs/eval/ctc_streaming.yaml --model configs/model/crdt_tiny.yaml --data configs/data/synthetic.yaml --max-clips 2 --output-dir runs/eval_smoke

# 5. Parameter & latency profiling
python3 scripts/profile_model.py --model configs/model/crdt_default.yaml --height 256 --width 256 --frames 3

# 6. Data pipeline audit
python3 scripts/audit_data.py --data configs/data/synthetic.yaml
```

## Core Tensor Invariants & Coding Rules

1. **Video Tensor Layout**: All video clips use `[B, T, C, H, W]` with RGB float32 values strictly in `[0.0, 1.0]`. Per-frame modules use `[B, C, H, W]`.
2. **Spatial Divisibility**: `CRDTVideoCodec` automatically pads input frames to multiples of `s * 16` (where `s in {2, 4}`) and unpads outputs to exact `[H, W]`.
3. **Zero Hidden State**: Every hyperparameter, path, rate range, and loss weight comes from YAML configs. Every run records resolved config, git hash, and random seed.
4. **Detached Complexity Target**: `L_gate` detaches `s_t^(1)` and `s_t^(K_max)` before computing marginal L1 gain `delta_e_t` so gate training never perturbs restoration gradients.
5. **Variable Dynamic Depth State Propagation**: When inference halts early at `K_t < K_max`, cached skip state `h_t^(k)` for `k > K_t` carries forward `h_t^(K_t)` to prevent shape/missing-state errors if frame `t+1` executes deeper steps.
6. **File Size Discipline**: Keep every Python module under 300 lines and single-responsibility.
7. **Metric Provenance**: Always tag reported results in docs/tables as `[MEASURED]`, `[PAPER_REPORTED]`, or `[PENDING]`.
