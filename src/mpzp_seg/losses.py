"""Partially-supervised Tri-Head Composite Loss (Zones CE+Dice+Lovasz + Boundary BCE+Dice + Masked Setback CE+Dice).

GPU throughput optimizations:
- Shares a single fp32 softmax computation across Dice and Lovasz.
- Avoids materializing a large int64 `(B, C, H, W)` one-hot tensor in Dice.
- Computes Lovasz-Softmax at max 256x256 spatial resolution with a single `bincount` host sync
  instead of 12 full-resolution sorts.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mpzp_seg.taxonomy import IGNORE_INDEX, NUM_CLASSES, SETBACK_NUM_CLASSES


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    p = gt_sorted.numel()
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_loss(
    logits_or_probs: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
    is_probs: bool = False,
    max_side: int = 256,
) -> torch.Tensor:
    probs = logits_or_probs.float() if is_probs else F.softmax(logits_or_probs.float(), dim=1)
    tgt = targets
    h, w = probs.shape[-2], probs.shape[-1]
    if max_side > 0 and max(h, w) > max_side:
        scale = float(max_side) / float(max(h, w))
        nh = max(16, int(round(h * scale)))
        nw = max(16, int(round(w * scale)))
        probs = F.interpolate(probs, size=(nh, nw), mode="bilinear", align_corners=False)
        tgt = F.interpolate(tgt.unsqueeze(1).float(), size=(nh, nw), mode="nearest").squeeze(1).long()

    c = probs.shape[1]
    probs_flat = probs.permute(0, 2, 3, 1).reshape(-1, c)
    targets_flat = tgt.reshape(-1)
    valid = targets_flat != ignore_index
    probs_flat = probs_flat[valid]
    targets_flat = targets_flat[valid]
    if targets_flat.numel() == 0:
        return logits_or_probs.sum() * 0.0

    # Single host sync to determine present classes instead of C separate syncs
    present_ids = torch.nonzero(torch.bincount(targets_flat, minlength=c) > 0, as_tuple=False).flatten().tolist()
    if not present_ids:
        return logits_or_probs.sum() * 0.0

    losses = []
    for cls in present_ids:
        fg = (targets_flat == cls).float()
        errors = (fg - probs_flat[:, cls]).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))
    return torch.stack(losses).mean()


def multiclass_dice_loss(
    logits_or_probs: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    eps: float = 1e-5,
    is_probs: bool = False,
) -> torch.Tensor:
    probs = logits_or_probs.float() if is_probs else F.softmax(logits_or_probs.float(), dim=1)
    valid = targets != ignore_index
    if not bool(valid.any()):
        return logits_or_probs.sum() * 0.0

    valid_f = valid.float()
    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    present_ids = torch.nonzero(torch.bincount(safe_t[valid], minlength=num_classes) > 0, as_tuple=False).flatten().tolist()
    if not present_ids:
        return logits_or_probs.sum() * 0.0

    dices = []
    for cls in present_ids:
        tgt_c = (safe_t == cls).float() * valid_f
        pr_c = probs[:, cls] * valid_f
        inter = (pr_c * tgt_c).sum()
        denom = pr_c.sum() + tgt_c.sum()
        dices.append((2.0 * inter + eps) / (denom + eps))
    return 1.0 - torch.stack(dices).mean()


def binary_dice_loss(logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.sigmoid(logits.float()) * valid_mask
    tgt = targets.float() * valid_mask
    inter = (probs * tgt).sum()
    denom = probs.sum() + tgt.sum()
    return 1.0 - (2.0 * inter + eps) / (denom + eps)


class MPZPTriHeadLoss(nn.Module):
    """Tri-head loss with partial supervision for setback lines (IGNORE_INDEX=255 on unlabeled cities)."""

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        ce_weight: float = 1.0,
        dice_weight: float = 0.75,
        lovasz_weight: float = 0.50,
        boundary_weight: float = 0.65,
        boundary_pos_weight: float = 8.0,
        setback_weight: float = 0.75,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.lovasz_weight = lovasz_weight
        self.boundary_weight = boundary_weight
        self.setback_weight = setback_weight
        self.register_buffer("class_weights", class_weights if class_weights is not None else torch.ones(NUM_CLASSES))
        self.register_buffer("bnd_pos_weight", torch.tensor([boundary_pos_weight], dtype=torch.float32))
        # Thin 4px setback lines are sparse (~1-3% pixels): strongly upweight classes 1 (LZN) and 2 (LZO)
        self.register_buffer("setback_weights", torch.tensor([0.25, 8.0, 12.0], dtype=torch.float32))

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        boundaries: torch.Tensor,
        setbacks: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        zone_logits = outputs["zone_logits"]
        bnd_logits = outputs["boundary_logits"]

        loss_ce = F.cross_entropy(
            zone_logits.float(),
            targets,
            weight=self.class_weights.float(),
            ignore_index=IGNORE_INDEX,
        )
        # Share one fp32 softmax tensor across Dice and Lovasz
        zone_probs = F.softmax(zone_logits.float(), dim=1)
        loss_dice = multiclass_dice_loss(zone_probs, targets, num_classes=NUM_CLASSES, is_probs=True)
        loss_lovasz = lovasz_softmax_loss(zone_probs, targets, is_probs=True, max_side=256)

        valid_mask = (targets != IGNORE_INDEX).unsqueeze(1).float()
        bce_map = F.binary_cross_entropy_with_logits(
            bnd_logits.float(),
            boundaries.float(),
            pos_weight=self.bnd_pos_weight.float(),
            reduction="none",
        )
        loss_bnd_bce = (bce_map * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
        loss_bnd_dice = binary_dice_loss(bnd_logits, boundaries, valid_mask)
        loss_bnd = 0.5 * loss_bnd_bce + 0.5 * loss_bnd_dice

        # Head 3: Masked setback line loss (zero gradient on tiles where setbacks == IGNORE_INDEX everywhere!)
        if setbacks is not None and "setback_logits" in outputs:
            stb_logits = outputs["setback_logits"]
            has_valid_stb = bool((setbacks != IGNORE_INDEX).any())
            if has_valid_stb:
                loss_stb_ce = F.cross_entropy(
                    stb_logits.float(),
                    setbacks,
                    weight=self.setback_weights.float(),
                    ignore_index=IGNORE_INDEX,
                )
                loss_stb_dice = multiclass_dice_loss(stb_logits, setbacks, num_classes=SETBACK_NUM_CLASSES)
                loss_stb = 0.5 * loss_stb_ce + 0.5 * loss_stb_dice
            else:
                loss_stb = stb_logits.sum() * 0.0
        else:
            loss_stb = zone_logits.sum() * 0.0

        total = (
            self.ce_weight * loss_ce
            + self.dice_weight * loss_dice
            + self.lovasz_weight * loss_lovasz
            + self.boundary_weight * loss_bnd
            + self.setback_weight * loss_stb
        )
        return {
            "loss": total,
            "loss_ce": loss_ce.detach(),
            "loss_dice": loss_dice.detach(),
            "loss_lovasz": loss_lovasz.detach(),
            "loss_boundary": loss_bnd.detach(),
            "loss_setback": loss_stb.detach(),
        }


# Backwards-compatible alias
MPZPDualHeadLoss = MPZPTriHeadLoss
