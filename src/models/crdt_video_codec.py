"""End-to-End CR-DT Video Codec unifying Modules A, B, and C with streaming & tiled inference."""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

from src.data.transforms import pad_to_multiple, unpad_from_multiple
from src.models.module_a_resampler import LearntLRResampler
from src.models.module_b_codec import LearntLRContextualCodec
from src.models.module_c_crdt import CRDTModule


class CRDTVideoCodec(nn.Module):
    """Feed-Forward Conditional Residual Domain Transfer (CR-DT) Video Codec."""

    def __init__(self, model_cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.cfg = model_cfg
        self.scale_factor = int(model_cfg.get("scale_factor", 2))
        self.pad_multiple = self.scale_factor * 16

        self.module_a = LearntLRResampler(
            scale_factor=self.scale_factor,
            channels=int(model_cfg.get("resampler_channels", 64)),
            num_blocks=int(model_cfg.get("resampler_blocks", 4)),
            rate_embed_dim=int(model_cfg.get("rate_embed_dim", 64)),
            use_learnt_lr=bool(model_cfg.get("use_learnt_lr", True)),
        )
        self.module_b = LearntLRContextualCodec(
            codec_channels=int(model_cfg.get("codec_channels", 96)),
            latent_channels=int(model_cfg.get("latent_channels", 128)),
            hyper_channels=int(model_cfg.get("hyper_channels", 96)),
            lr_feat_channels=int(model_cfg.get("lr_feat_channels", 64)),
            num_ar_slices=int(model_cfg.get("num_ar_slices", 4)),
        )
        self.module_c = CRDTModule(
            scale_factor=self.scale_factor,
            lr_feat_channels=int(model_cfg.get("lr_feat_channels", 64)),
            naf_width=int(model_cfg.get("naf_width", 64)),
            naf_enc_blocks=tuple(model_cfg.get("naf_enc_blocks", [2, 2, 4])),
            naf_mid_blocks=int(model_cfg.get("naf_mid_blocks", 4)),
            naf_dec_blocks=tuple(model_cfg.get("naf_dec_blocks", [2, 2, 2])),
            rate_embed_dim=int(model_cfg.get("rate_embed_dim", 64)),
            max_steps=int(model_cfg.get("max_steps", 4)),
            hard_conditioning=bool(model_cfg.get("hard_conditioning", True)),
            use_temporal_skip=bool(model_cfg.get("use_temporal_skip", True)),
            dynamic_depth=bool(model_cfg.get("dynamic_depth", True)),
            fixed_k=model_cfg.get("fixed_k", None),
        )

    def forward(
        self,
        clip: torch.Tensor,
        rate_norm: torch.Tensor,
        training_mode: bool = True,
        use_grad_checkpoint: bool = False,
        gop_size: int | None = None,
    ) -> Dict[str, Any]:
        """Process a video clip [B, T, 3, H, W] -> reconstructed clip, BPP, and intermediate states."""
        b, t_len, _, orig_h, orig_w = clip.shape
        padded_clip, pad_hw = pad_to_multiple(clip, self.pad_multiple)
        num_hr_pixels = float(orig_h * orig_w)

        recon_frames: List[torch.Tensor] = []
        lr_frames: List[torch.Tensor] = []
        lr_bic_frames: List[torch.Tensor] = []
        lr_recon_frames: List[torch.Tensor] = []
        flows_lr: List[torch.Tensor] = []
        xi_list: List[torch.Tensor] = []
        k_list: List[torch.Tensor] = []
        all_step_outputs: List[List[torch.Tensor]] = []
        frame_bpps: List[torch.Tensor] = []
        content_bpps: List[torch.Tensor] = []
        hyper_bpps: List[torch.Tensor] = []
        motion_bpps: List[torch.Tensor] = []

        ref_x_lr = None
        ref_f_lr = None
        prev_skips = None

        for t in range(t_len):
            is_iframe = (t == 0) or (gop_size is not None and gop_size > 0 and t % gop_size == 0)
            if is_iframe:
                ref_x_lr, ref_f_lr, prev_skips = None, None, None

            x_t = padded_clip[:, t]  # [B, 3, H_p, W_p]
            x_lr = self.module_a(x_t, rate_norm)
            x_bic = self.module_a.bicubic_down(x_t)

            b_out = self.module_b.encode_decode_frame(
                x_lr=x_lr,
                rate_norm=rate_norm,
                ref_x_lr=ref_x_lr,
                ref_f_lr=ref_f_lr,
                training=training_mode,
            )
            c_out = self.module_c.forward_frame(
                x_hat_lr=b_out["x_hat_lr"],
                f_hat_lr=b_out["f_hat_lr"],
                rate_norm=rate_norm,
                prev_x_hat_lr=ref_x_lr,
                prev_skips=prev_skips,
                flow_lr=b_out["flow_lr"],
                training_mode=training_mode,
                use_grad_checkpoint=use_grad_checkpoint,
            )

            ref_x_lr = b_out["x_hat_lr"]
            ref_f_lr = b_out["f_hat_lr"]
            prev_skips = c_out["next_skips"]

            x_hat_t = unpad_from_multiple(c_out["x_hat"], pad_hw)
            steps_t = [unpad_from_multiple(s, pad_hw) for s in c_out["step_outputs"]]
            recon_frames.append(x_hat_t)
            all_step_outputs.append(steps_t)
            lr_frames.append(x_lr)
            lr_bic_frames.append(x_bic)
            lr_recon_frames.append(b_out["x_hat_lr"])
            flows_lr.append(b_out["flow_lr"])
            xi_list.append(c_out["xi_t"])
            k_list.append(c_out["k_steps"])
            frame_bpps.append(b_out["total_bits"] / num_hr_pixels)
            content_bpps.append(b_out["content_bits"] / num_hr_pixels)
            hyper_bpps.append(b_out["hyperprior_bits"] / num_hr_pixels)
            motion_bpps.append(b_out["motion_bits"] / num_hr_pixels)

        return {
            "recon_clip": torch.stack(recon_frames, dim=1),  # [B, T, 3, H, W]
            "step_outputs": all_step_outputs,  # List[T][K] of [B, 3, H, W]
            "lr_frames": torch.stack(lr_frames, dim=1),
            "lr_bic_frames": torch.stack(lr_bic_frames, dim=1),
            "lr_recon_frames": torch.stack(lr_recon_frames, dim=1),
            "flows_lr": torch.stack(flows_lr, dim=1),
            "xi": torch.stack(xi_list, dim=1),  # [B, T, 1]
            "k_steps": torch.stack(k_list, dim=1),  # [B, T]
            "bpp_per_frame": torch.stack(frame_bpps, dim=1),  # [B, T]
            "content_bpp_per_frame": torch.stack(content_bpps, dim=1),
            "hyperprior_bpp_per_frame": torch.stack(hyper_bpps, dim=1),
            "motion_bpp_per_frame": torch.stack(motion_bpps, dim=1),
            "mean_bpp": torch.stack(frame_bpps, dim=1).mean(),
        }
