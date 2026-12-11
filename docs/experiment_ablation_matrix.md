# Experiment & Ablation Matrix (CR-DT Video Coding)

All metrics are tracked as `[PENDING]` until full GPU runs complete on 1x RTX 4090.

## 1. Training Curriculum (4 Stages)

| Stage | Config | Sequence & Crop | Active Objectives | Optimizer & Schedule | Milestone | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Stage 1 | `configs/exp/stage1_warmup.yaml` | 3 frames, 256x256, $K=1$ | $R(Z) + \lambda_d(\mathcal{L}_{\text{multiD}} + 0.05\mathcal{L}_{\text{LR}})$ | AdamW, lr `1e-4`, bs=8, 250k iters | Stable Learnt-LR codec + 1-step baseline | `[PENDING]` |
| Stage 2 | `configs/exp/stage2_unroll.yaml` | 7 frames (Vimeo-90K), $K=1..4$ | $+\;0.1\mathcal{L}_{\text{temp}} + \mathcal{L}_{\text{gate}}$ + skip align | AdamW, lr `5e-5`, bs=4 + grad ckpt, 200k | Multi-step CR-DT + trained $\xi_t$ | `[PENDING]` |
| Stage 3 | `configs/exp/stage3_psnr.yaml` | 7 frames, 256/384 (Vimeo + BVI-DVC) | Ultra-low BPP focus, $\alpha_{\text{lr}} \to 0.005$, STE | AdamW, lr `2e-5 -> 1e-6` cosine, 150k | **Ours-PSNR** (Max PSNR / BD-Rate) | `[PENDING]` |
| Stage 4 | `configs/exp/stage4_perceptual.yaml` | Branch from Stage 3 | Freeze/0.1x entropy + $\lambda_p(r)\mathcal{L}_{\text{perc}}$ | AdamW, lr_G `2e-5`, lr_D `4e-5`, 80k | **Ours-Perceptual** (Sharp $<0.03$ BPP) | `[PENDING]` |

## 2. Standard Benchmarks & Baselines (CTC)

- **Datasets**: UVG (2160p / 1080p), MCL-JCV (1080p), HEVC Class B (1080p), Class C (480p), Class D (240p), Class E (720p).
- **Rate Points**: Minimum 4 rate points spanning `0.005`–`0.15` BPP ($\tilde{r} \in \{0.05, 0.25, 0.55, 0.85\}$).
- **Baselines**:
  - Traditional: H.264/AVC, H.265/HM, H.266/VTM.
  - Hybrid DT/VSR: Jia et al. (OURS1 / OURS2), CAVSR.
  - Neural Video Codecs: DCVC-FM, DMVC, DHVC.
- **Required Metrics**: RGB PSNR (dB), Y-PSNR (dB), MS-SSIM, LPIPS, BPP, BD-Rate (%) vs. VTM/HM, tOF warping error, Params (M), MACs (G), Peak VRAM (GB), FPS.

## 3. Four Mandatory Ablation Studies + Parameter-Matched Control

| ID | Study | Variants Compared | Config Toggle | Primary Metrics | Hypothesis |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | **Learnt-LR vs. Fixed Bicubic** | Module A (`C_res`) vs. fixed bicubic $\downarrow s$ | `model.use_learnt_lr` | BD-Rate @ $<0.05$ BPP, PSNR | H1 |
| A2 | **Dynamic Depth $K(r, \xi_t)$ vs. Fixed $K$** | Dynamic $K_t \in [1,4]$ vs. Fixed $K \in \{1, 2, 4\}$ | `model.dynamic_depth`, `model.fixed_k` | Decoder MACs, Latency vs. PSNR/LPIPS | H2 |
| A3 | **Hard Conditioning + Multi-Exit vs. Unconditioned** | Concat $(\hat{x}_{r,t}, \hat{f}_{r,t})$ + multi-exit vs. unconditioned loop & single-exit | `model.hard_conditioning`, `loss.multi_exit` | Drift across $k=1..4$, PSNR | H3 |
| A4 | **Chunk Recurrent Skip vs. Single-Frame / 3-Frame** | Recurrent $h_{t-1}^{(k)}$ + $\mathcal{L}_{\text{temp}}$ vs. no skip & 3-frame window | `model.use_temporal_skip`, `loss.alpha_temp` | tOF warping error, 4K VRAM, FPS | H4 |
| C1 | **Parameter-Matched 1-Step Control** | Weight-shared 4-step CR-DT vs. 1-step deeper NAFNet at equal params | `model.naf_blocks_per_level` | PSNR/LPIPS at equal Params & MACs | Novelty check |
