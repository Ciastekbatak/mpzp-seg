"""Tri-Head Polish MPZP Segmentation Architecture (Zones + Polygon Boundaries + Building Setback Lines).

Architecture highlights:
- Patches SMP `MixVisionTransformer` (`mit_b2`/`mit_b4`) `Attention.forward` to use fused
  `torch.nn.functional.scaled_dot_product_attention` (FlashAttention-2 / MemEfficient SDPA),
  cutting 1024x1024 attention activation memory by ~10x while preserving exact math & weights.
- Consumes the full 256-channel decoder feature map directly and pairs it with a high-frequency
  H/2 spatial skip stem for crisp 3px zone boundaries and 4px building setback lines (`LZN=1`, `LZO=2`).
"""

from __future__ import annotations

from typing import Dict

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders.mix_transformer import Attention as MiTAttention
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from mpzp_seg.taxonomy import NUM_CLASSES, SETBACK_NUM_CLASSES

ARCH_REGISTRY = {
    "segformer_b4": ("Segformer", "mit_b4"),
    "segformer_b2": ("Segformer", "mit_b2"),
    "convnext_base_upernet": ("UPerNet", "tu-convnext_base"),
    "convnext_large_upernet": ("UPerNet", "tu-convnext_large"),
    "resnet50_unetplusplus": ("UnetPlusPlus", "resnet50"),
    "resnet18_unet": ("Unet", "resnet18"),
}

_ORIGINAL_MIT_ATTENTION_FORWARD = MiTAttention.forward


def _mit_attention_sdpa_forward(self: MiTAttention, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Exact drop-in SDPA replacement for SMP MiT Attention (uses FlashAttention / MemEfficient kernels)."""
    batch_size, n_tokens, channels = x.shape
    head_dim = channels // self.num_heads
    q = self.q(x).reshape(batch_size, n_tokens, self.num_heads, head_dim).permute(0, 2, 1, 3)

    if self.sr_ratio > 1:
        x_ = x.permute(0, 2, 1).reshape(batch_size, channels, height, width)
        x_ = self.sr(x_).reshape(batch_size, channels, -1).permute(0, 2, 1)
        x_ = self.norm(x_)
        kv = self.kv(x_).reshape(batch_size, -1, 2, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
    else:
        kv = self.kv(x).reshape(batch_size, -1, 2, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
    k, v = kv[0], kv[1]

    drop_p = float(self.attn_drop.p) if self.training else 0.0
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, scale=self.scale)
    out = out.transpose(1, 2).reshape(batch_size, n_tokens, channels)
    out = self.proj(out)
    out = self.proj_drop(out)
    return out


def enable_mit_sdpa() -> None:
    """Idempotently patch SMP MixVisionTransformer Attention to use PyTorch fused SDPA."""
    if not getattr(MiTAttention, "_mpzp_sdpa_patched", False):
        MiTAttention.forward = _mit_attention_sdpa_forward  # type: ignore[method-assign]
        MiTAttention._mpzp_sdpa_patched = True  # type: ignore[attr-defined]


class MPZPTriHeadModel(nn.Module):
    """Shared encoder-decoder with rich 256-ch semantic Zone head + H/2 high-res Boundary & Setback heads."""

    def __init__(
        self,
        arch: str = "segformer_b4",
        num_classes: int = NUM_CLASSES,
        setback_classes: int = SETBACK_NUM_CLASSES,
        pretrained: bool = True,
        use_sdpa: bool = True,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if arch not in ARCH_REGISTRY:
            raise ValueError(f"Unknown arch {arch!r}; choose from {sorted(ARCH_REGISTRY)}")
        if use_sdpa:
            enable_mit_sdpa()

        self.arch = arch
        self.num_classes = int(num_classes)
        self.setback_classes = int(setback_classes)
        self.grad_checkpointing = bool(grad_checkpointing)
        smp_cls_name, encoder_name = ARCH_REGISTRY[arch]
        smp_cls = getattr(smp, smp_cls_name)

        self.backbone = smp_cls(
            encoder_name=encoder_name,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=num_classes,
        )
        # Inspect native decoder output channels (256 for Segformer/UPerNet, 16 for Unet) and drop unused seg head
        seg_conv = self.backbone.segmentation_head[0]
        dec_ch = int(getattr(seg_conv, "in_channels", 64))
        self.backbone.segmentation_head = nn.Identity()

        # Lightweight H/2 spatial skip stem preserves crisp 2-4 px black lines, hatching & setback triangles
        self.detail_stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
        )

        # Head 1: Full-bandwidth semantic zoning head at decoder resolution -> upsampled to (H, W)
        zone_mid = max(64, min(128, dec_ch))
        self.zone_head = nn.Sequential(
            nn.Conv2d(dec_ch, zone_mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(zone_mid),
            nn.GELU(),
            nn.Conv2d(zone_mid, num_classes, kernel_size=1),
        )

        # Shared semantic projection to H/2 fused with detail_stem for sharp Boundary + Setback heads
        line_sem_ch = max(48, min(96, dec_ch))
        self.line_proj = nn.Sequential(
            nn.Conv2d(dec_ch, line_sem_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(line_sem_ch),
            nn.GELU(),
        )
        fused_ch = line_sem_ch + 16
        self.boundary_head = nn.Sequential(
            nn.Conv2d(fused_ch, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 1, kernel_size=1),
        )
        self.setback_head = nn.Sequential(
            nn.Conv2d(fused_ch, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, setback_classes, kernel_size=1),
        )

    def _encode(self, x: torch.Tensor):
        if self.grad_checkpointing and self.training and hasattr(self.backbone.encoder, "block1"):
            enc = self.backbone.encoder
            b, _, height, width = x.shape
            outs = [x, torch.empty(b, 0, height // 2, width // 2, device=x.device, dtype=x.dtype)]
            cur = x
            for stage_idx in (1, 2, 3, 4):
                patch_embed = getattr(enc, f"patch_embed{stage_idx}")
                blocks = getattr(enc, f"block{stage_idx}")
                norm = getattr(enc, f"norm{stage_idx}")
                cur = patch_embed(cur)
                for blk in blocks:
                    if stage_idx >= 2:
                        cur = grad_checkpoint(blk, cur, use_reentrant=False)
                    else:
                        cur = blk(cur)
                cur = norm(cur).contiguous()
                outs.append(cur)
            return outs
        return self.backbone.encoder(x)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h, w = x.shape[-2], x.shape[-1]
        feats = self._encode(x)
        dec = self.backbone.decoder(feats)

        # Head 1: Zone logits (computed at native decoder res, upsampled cleanly to HxW)
        zone_logits = self.zone_head(dec)
        if zone_logits.shape[-2:] != (h, w):
            zone_logits = F.interpolate(zone_logits, size=(h, w), mode="bilinear", align_corners=False)

        # Heads 2 & 3: High-frequency H/2 fusion (semantic decoder + RGB detail stem)
        detail = self.detail_stem(x)  # (B, 16, H/2, W/2)
        sem_line = self.line_proj(dec)
        if sem_line.shape[-2:] != detail.shape[-2:]:
            sem_line = F.interpolate(sem_line, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([sem_line, detail], dim=1)

        boundary_logits = self.boundary_head(fused)
        setback_logits = self.setback_head(fused)
        if boundary_logits.shape[-2:] != (h, w):
            boundary_logits = F.interpolate(boundary_logits, size=(h, w), mode="bilinear", align_corners=False)
            setback_logits = F.interpolate(setback_logits, size=(h, w), mode="bilinear", align_corners=False)

        return {
            "zone_logits": zone_logits,
            "boundary_logits": boundary_logits,
            "setback_logits": setback_logits,
        }


# Backwards-compatible alias
MPZPDualHeadModel = MPZPTriHeadModel


def build_model(
    arch: str = "segformer_b4",
    num_classes: int = NUM_CLASSES,
    setback_classes: int = SETBACK_NUM_CLASSES,
    pretrained: bool = True,
    use_sdpa: bool = True,
    grad_checkpointing: bool = False,
) -> MPZPTriHeadModel:
    return MPZPTriHeadModel(
        arch=arch,
        num_classes=num_classes,
        setback_classes=setback_classes,
        pretrained=pretrained,
        use_sdpa=use_sdpa,
        grad_checkpointing=grad_checkpointing,
    )
