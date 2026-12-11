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

- [Plan 1 — Before training](docs/01_before_training.md): correctness fixes, data audit, restart tests, and a bounded pilot ending in a Stage 1 launch decision.
- [Plan 2 — Training, evaluation, and further improvement](docs/02_training_and_evaluation.md): staged production runs, actual-bitstream benchmarks, and evidence-driven experiments after that decision.
- [Phase 1 Technical Design & 3-Persona Adversarial Peer Review](docs/phase1_technical_design.md)
- [Experiment & Ablation Matrix](docs/experiment_ablation_matrix.md)
- [Agent & Developer Guide (`AGENTS.md`)](AGENTS.md)

## References

This project builds upon and extends the following foundational works on Domain Transfer and hybrid neural video coding:

1. **Shaohua Jia, Wan-Chi Siu, Pengyu Liu, and Kebin Jia**, *"Novel Nesting of Deep Learning Domain Transfer and Hybrid Video Coding for Video Compression,"* Research Square Preprint, Jan. 2026. [[PDF]](https://assets-eu.researchsquare.com/files/rs-8146081/v1_covered_4820b370-0005-4a3a-b730-65238798bbc5.pdf)
2. **Chun-Chuen Hui, Wan-Chi Siu, and Ngai-Fong Law**, *"Domain Transfer in Latent Space (DTLS) Wins on Image Super-Resolution -- a Non-Denoising Model,"* arXiv preprint arXiv:2311.02358, Nov. 2023. [[arXiv]](https://arxiv.org/abs/2311.02358)

<details>
<summary>BibTeX</summary>

```bibtex
@article{jia2026novel,
  title={Novel Nesting of Deep Learning Domain Transfer and Hybrid Video Coding for Video Compression},
  author={Jia, Shaohua and Siu, Wan-Chi and Liu, Pengyu and Jia, Kebin},
  journal={Research Square Preprint},
  year={2026},
  month={January}
}

@article{hui2023dtls,
  title={Domain Transfer in Latent Space (DTLS) Wins on Image Super-Resolution -- a Non-Denoising Model},
  author={Hui, Chun-Chuen and Siu, Wan-Chi and Law, Ngai-Fong},
  journal={arXiv preprint arXiv:2311.02358},
  year={2023},
  month={November}
}
```
</details>
