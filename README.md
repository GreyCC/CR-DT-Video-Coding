# Conditional Residual Domain Transfer (CR-DT) for Ultra-Low Bitrate Video Coding

A feed-forward, zero-Domain-Anchoring neural video codec combining **rate-adaptive Learnt-LR resampling (Module A)**, **contextual coding in Learnt-LR space with continuous rate control (Module B)**, and **hard-conditioned progressive residual restoration with zero-bitrate dynamic depth (Module C)**.

## Key Architectural Highlights

- **Zero Test-Time Domain Anchoring**: Hard structural conditioning concatenates decoded Learnt-LR RGB $\hat{x}_{r,t}$ and 64-channel latent features $\hat{f}_{r,t}$ into every residual step $k \in \{1 \dots K_t\}$ with multi-exit supervision.
- **Learnt-LR Coding Space**: Runs 3-level SpyNet motion estimation, temporal context coding, hyperprior + 2-pass checkerboard + 4-slice channel-AR entropy modeling at $H/s \times W/s$ ($s \in \{2, 4\}$, $4\times$–$16\times$ fewer pixels than 2160p).
- **Linear $O(HW)$ HR Restoration**: Weight-shared 3-level NAFNet with zero quadratic spatial self-attention, enabling single-RTX 4090 4K streaming inference (plus optional $1024 \times 1024$ tiled HR decoding).
- **Zero-Bitrate Dynamic Depth $K(r, \xi_t)$**: Decoder-side complexity MLP computes $\xi_t$ from decoded LR spatial gradients, temporal differences, and features to allocate $K_t \in [1, 4]$ steps with zero bitstream overhead.
- **Complete 5-Term Objective & 4-Stage Curriculum**: Supports both **Ours-PSNR** (Stage 3) and **Ours-Perceptual** (Stage 4 with rate-modulated LPIPS + PatchGAN + R1).

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run the 4-rung Verification Ladder
pytest -q

# Profile the default (~36M-40M) architecture
python3 scripts/profile_model.py --model configs/model/crdt_default.yaml

# Run a Stage 1 smoke training loop on synthetic data
python3 scripts/train.py \
  --config configs/exp/stage1_warmup.yaml \
  --model configs/model/crdt_tiny.yaml \
  --data configs/data/synthetic.yaml \
  --max-steps 5 --seed 42 --output-dir runs/smoke
```

## Documentation

- [Phase 1 Technical Design & 3-Persona Adversarial Peer Review](docs/phase1_technical_design.md)
- [Experiment & Ablation Matrix](docs/experiment_ablation_matrix.md)
- [Agent & Developer Guide (`AGENTS.md`)](AGENTS.md)
