# Phase 1: Technical Design Document & 3-Persona Adversarial Peer Review

**Project**: Conditional Residual Domain Transfer (CR-DT) for Ultra-Low Bitrate Video Coding  
**Target Venue**: IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)  
**Hardware Budget**: Single NVIDIA RTX 4090 (24 GB VRAM), ~5–7 days total 4-stage curriculum training  
**Metric Provenance Note**: All training/benchmark targets below are labeled `[PENDING]` until executed on GPU; architectural parameter counts verified locally are labeled `[MEASURED]`.

---

## 1. Formal Problem Specification

### 1.1 Inputs, Outputs, and Tensor Contracts
Given an input RGB video clip $X = \{x_1, \dots, x_T\} \in [0, 1]^{B \times T \times 3 \times H \times W}$, a spatial downscale factor $s \in \{2, 4\}$, and a continuous normalized rate control parameter $\tilde{r} \in [0, 1]$ (mapping monotonically to distortion weight $\lambda_d(r)$ and channel-wise gain vectors):

1. **Module A — Rate-Adaptive Resampler ($C_{\text{res}}$)**:
   - Input: $x_t \in [0, 1]^{B \times 3 \times H \times W}$, rate $\tilde{r} \in [0, 1]^{B \times 1}$.
   - Output: Learnt-LR frame $x_{r,t} \in [0, 1]^{B \times 3 \times (H/s) \times (W/s)}$ folding quantization-resilient high-frequency cues into the compact canvas.
   - Budget: ~2.5M parameters (ConvNeXt + FiLM).

2. **Module B — Learnt-LR Contextual Codec ($C_{\text{enc}}, Q(\cdot) + \text{Entropy}, G$)**:
   - Operates strictly in Learnt-LR space ($H/s \times W/s$, reducing pixel count by $4\times$ to $16\times$ vs. 2160p).
   - **Motion & Context ($C_{\text{enc}}$)**: 3-level SpyNet estimates LR optical flow $m_t \in \mathbb{R}^{B \times 2 \times (H/s) \times (W/s)}$ for P-frames ($t > 1$), warps previous LR feature $\hat{f}_{r,t-1}$ to generate multi-scale temporal context $\tilde{c}_t$, and modulates latent $z_t$ with continuous gain unit $\mathbf{g}_{\text{enc}}(r)$.
   - **Dual-Path Quantization & Parallel Entropy**:
     - Rate branch: additive uniform noise $\tilde{z}_t = z_t + \mathcal{U}(-0.5, 0.5)$ for differentiable BPP estimation $R(Z)$.
     - Reconstruction branch: Straight-Through Estimator (STE) $\hat{z}_t = \text{round}(z_t)$.
     - Probability model: Hyperprior $\hat{h}_t$ + 2-pass spatial checkerboard context (anchor $\to$ non-anchor) + 4-slice channel-wise autoregression.
   - **Dual-Output Decoder ($G$)**: Applies inverse gain $\mathbf{g}_{\text{dec}}(r)$ and outputs both explicit LR RGB $\hat{x}_{r,t} \in [0, 1]^{B \times 3 \times (H/s) \times (W/s)}$ and 64-channel latent features $\hat{f}_{r,t} \in \mathbb{R}^{B \times 64 \times (H/s) \times (W/s)}$.
   - Budget: ~16M parameters total.

3. **Module C — Hard-Conditioned Feed-Forward CR-DT ($D^{(K_t)}$)**:
   - Zero test-time Domain Anchoring (zero test-time backpropagation).
   - Initial state: $s_t^{(0)} = \text{Bic}_{\uparrow s}(\hat{x}_{r,t}) \in [0, 1]^{B \times 3 \times H \times W}$.
   - Residual update for $k = 1 \dots K_t$:
     $$s_t^{(k)} = s_t^{(k-1)} + f_\theta\!\left(s_t^{(k-1)}, \hat{x}_{r,t}, \hat{f}_{r,t}, h_{t-1}^{(k)}, \mathbf{e}(r, k)\right)$$
     where $f_\theta$ is a weight-shared 3-level NAFNet ($O(HW)$ complexity, zero spatial self-attention), $h_{t-1}^{(k)}$ is the temporally aligned skip feature propagated from frame $t-1$, and $\mathbf{e}(r, k)$ is the FiLM rate-and-step embedding.
   - **Zero-Bitrate Dynamic Depth Router $K(r, \xi_t)$**:
     $$\xi_t = \sigma\!\left(\text{MLP}\!\left(\text{GAP}(|\nabla \hat{x}_{r,t}|) \,\|\, \text{GAP}(|\hat{x}_{r,t} - \hat{x}_{r,t-1}|) \,\|\, \text{GAP}(\hat{f}_{r,t})\right)\right)$$
     $$K_t = \text{clip}\!\left(\lceil K_{\max}(0.6(1 - \tilde{r}) + 0.4\xi_t) \rceil, 1, K_{\max}\right)$$
   - Budget: ~18M parameters (total end-to-end budget ~36M–40M parameters).

### 1.2 Complete 5-Term Objective
$$\mathcal{L}_{\text{total}} = R(Z) + \lambda_d(r)\left(\mathcal{L}_{\text{multiD}} + \alpha_{\text{lr}}\mathcal{L}_{\text{LR}} + \alpha_{\text{temp}}\mathcal{L}_{\text{temp}}\right) + \lambda_p(r)\mathcal{L}_{\text{perc}} + \alpha_\xi\mathcal{L}_{\text{gate}}$$
- $R(Z)$: Mean chunk BPP across latent $\hat{z}_t$, hyperprior $\hat{h}_t$, and motion $\hat{m}_t$.
- $\mathcal{L}_{\text{multiD}}$: Weighted multi-exit distortion over $k=1 \dots K_{\max}$ with $w_k \propto k$, using Charbonnier ($\epsilon = 10^{-3}$) $+ 0.1(1 - \text{MS-SSIM})$.
- $\mathcal{L}_{\text{LR}}$: $\|x_{r,t} - \text{Bic}_{\downarrow s}(x_t)\|_1$ with $\alpha_{\text{lr}}$ annealed $0.05 \to 0.005$.
- $\mathcal{L}_{\text{temp}}$: Occlusion-masked optical-flow warping difference vs. ground truth ($\alpha_{\text{temp}} = 0.1$).
- $\mathcal{L}_{\text{perc}}$: Rate-modulated $\lambda_p(r) = \lambda_{p,0}(1 - \tilde{r})^2$ activating LPIPS + PatchGAN + R1 regularization in Stage 4 only.
- $\mathcal{L}_{\text{gate}}$: Self-supervised MSE/BCE matching $\xi_t$ to the detached normalized marginal L1 gain $\Delta e_t = \|s_t^{(1)} - x_t\|_1 - \|s_t^{(K_{\max})} - x_t\|_1$.

### 1.3 Core Falsifiable Hypotheses
- **H1 (Learnt-LR Carrier)**: End-to-end Learnt-LR resampling ($C_{\text{res}}$) with annealed $\mathcal{L}_{\text{LR}}$ improves BD-Rate at $<0.05$ BPP over fixed bicubic downsampling at identical Module B/C capacity.
- **H2 (Zero-Bitrate Dynamic Depth)**: Complexity-aware routing $K(r, \xi_t)$ reduces average HR decoder MACs by 30%–50% while matching fixed $K=4$ PSNR/LPIPS within $<0.05$ dB.
- **H3 (Hard-Conditioned Drift Suppression)**: Concatenating immutable $(\hat{x}_{r,t}, \hat{f}_{r,t})$ at every step with multi-exit supervision eliminates iterative drift without test-time Domain Anchoring backpropagation.
- **H4 (Temporal Stability & 4K Feasibility)**: Chunk recurrent skip alignment + $\mathcal{L}_{\text{temp}}$ lowers temporal warping error (tOF) vs. single-frame restoration while keeping 2160p streaming VRAM under 24 GB (and $<12$ GB with $1024 \times 1024$ tiling).

---

## 2. Adversarial Peer Review (3 Personas) & Architectural Fixes

### Persona 1: The Novelty Skeptic
- **Critique**: Reviewers may view CR-DT as a modular combination of DCVC-FM-style LR coding plus a NAFNet super-resolution enhancer. Without parameter-matched controls, gains could be attributed to extra capacity or iterative unrolling rather than the hard-conditioned domain transfer mechanism.
- **Fix Integrated**:
  1. Added a parameter-matched 1-step deeper NAFNet control in `docs/experiment_ablation_matrix.md`.
  2. Made Module A (`use_learnt_lr: true/false`), Module C hard conditioning (`hard_conditioning: true/false`), temporal skip alignment (`use_temporal_skip: true/false`), and dynamic depth (`dynamic_depth: true/false`) clean YAML boolean switches so all 4 mandatory ablations run from the exact same codebase.

### Persona 2: The Math & Architecture Auditor
- **Critique 1 (Chunk Length Mismatch)**: Proposal Slide 6 illustrates $N=8$ frames (1 I + 7 P), Slide 13 trains on Vimeo-90K septuplets ($N=7$), and Slide 15 evaluates at GOP=32. Hardcoding $N=8$ would break Vimeo-90K loading and streaming GOPs.
  - **Fix**: Decoupled temporal processing completely from fixed $N$; `CRDTVideoCodec` processes arbitrary clip lengths $T \ge 1$ and exposes stateful `encode_frame`/`decode_frame` streaming hooks for arbitrary GOP sizes.
- **Critique 2 (Non-Divisible Spatial Resolutions)**: Standard 1080p ($1920 \times 1080$) is not divisible by $s \times 16 = 64$ when $s=4$. Naive downsampling causes tensor mismatch during skip concatenation.
  - **Fix**: Added automatic reflect-padding to multiples of `s * 16` at `CRDTVideoCodec.forward()` entry and exact cropping back to `(H, W)` on exit.
- **Critique 3 (Gate Gradient Leakage)**: If $\mathcal{L}_{\text{gate}}$ backpropagates through $\Delta e_t = \|s_t^{(1)} - x_t\|_1 - \|s_t^{(4)} - x_t\|_1$, the optimizer can trivially minimize $\mathcal{L}_{\text{gate}}$ by degrading $s_t^{(1)}$ or $s_t^{(4)}$.
  - **Fix**: Strictly `.detach()` both $s_t^{(1)}$ and $s_t^{(K_{\max})}$ before computing $\Delta e_t$, and map $\Delta e_t$ to a bounded target $\tau_t = \sigma(\gamma(\Delta e_t - \delta_0)) \in (0, 1)$.
- **Critique 4 (Variable-$K_t$ Temporal Skip Mismatch)**: If frame $t-1$ exits early at $K_{t-1}=1$ and frame $t$ runs $K_t=4$, skip states $h_{t-1}^{(2..4)}$ would be undefined.
  - **Fix**: When halting at $K_t < K_{\max}$, fill remaining cached skip slots $k > K_t$ with $h_t^{(K_t)}$ so frame $t+1$ always receives a valid feature tensor at every step.
- **Critique 5 (Entropy Scale Collapse)**: Predicted Gaussian scale $\sigma$ can approach 0 at ultra-low BPP, causing `log(0)` NaNs in $R(Z)$.
  - **Fix**: Clamp scale $\sigma = \text{softplus}(\hat{\sigma}) + 0.11$ and clamp cumulative likelihood differences $\ge 10^{-6}$.

### Persona 3: The Experimental Rigor Reviewer
- **Critique**: Comparing RGB PSNR against YUV420 anchors, or reporting perceptual sharpness without bitrate-matched distortion/temporal metrics, invites immediate rejection at TCSVT.
- **Fix Integrated**:
  - `src/utils/metrics.py` computes both **RGB PSNR** and **BT.709 Y-channel PSNR**, **SSIM / MS-SSIM**, **tOF temporal warping error**, and **Bjontegaard BD-Rate / BD-PSNR** across $\ge 4$ rate points.
  - `src/utils/profiling.py` reports per-module parameter counts (Module A / B / C), wall-clock latency, FPS, and peak VRAM with explicit hardware/precision tags.
  - `src/data/datasets.py` includes a deterministic train/val overlap verifier to guarantee zero leakage.
