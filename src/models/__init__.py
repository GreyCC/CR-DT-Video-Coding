"""Model components for Conditional Residual Domain Transfer (CR-DT) Video Coding."""

from src.models.crdt_video_codec import CRDTVideoCodec
from src.models.losses import CRDTCompositeLoss, PatchGANDiscriminator

__all__ = ["CRDTVideoCodec", "CRDTCompositeLoss", "PatchGANDiscriminator"]
