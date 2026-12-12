"""PL-MPZP-Bench Official Evaluator — computes mIoU, per-class IoU, per-city breakdown & README table."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from mpzp_seg.dataset import MPZPTileDataset
from mpzp_seg.model import build_model
from mpzp_seg.taxonomy import CLASS_ID_TO_CODE, IGNORE_INDEX, NUM_CLASSES
from mpzp_seg.train import compute_iou_metrics, render_val_visual, update_confusion_matrix


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    data_dir: Path,
    split: str = "test",
    out_dir: Path = Path("out/eval"),
    device_str: str = "auto",
    batch_size: int = 8,
) -> Dict[str, Any]:
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = str(state.get("arch", "segformer_b4"))
    img_size = int(state.get("val_img_size") or state.get("img_size", 1024))

    model = build_model(arch=arch, num_classes=NUM_CLASSES, pretrained=False).to(device)
    weights = state.get("ema_model") or state.get("model") or state
    model.load_state_dict(weights)
    model.eval()

    ds = MPZPTileDataset(data_dir, split=split, img_size=img_size, is_train=False, native_val_scale=True)
    eval_workers = 0 if device.type == "cpu" else min(4, max(2, (os.cpu_count() or 4) - 2))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=(device.type == "cuda"),
    )

    global_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    city_cms: Dict[str, np.ndarray] = {}
    bnd_tp = bnd_fp = bnd_fn = 0.0
    stb_tp = stb_fp = stb_fn = 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_vis = False

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for batch in loader:
        imgs = batch["image"].to(device)
        masks = batch["mask"].to(device)
        bnds = batch["boundary"].to(device)
        stbs = batch["setback"].to(device)
        cities = batch["city"]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(imgs)
        preds = out["zone_logits"].argmax(dim=1)
        bnd_probs = torch.sigmoid(out["boundary_logits"].float())
        stb_preds = out["setback_logits"].argmax(dim=1)

        p_np = preds.cpu().numpy()
        m_np = masks.cpu().numpy()
        update_confusion_matrix(global_cm, p_np, m_np)
        for i, c in enumerate(cities):
            cm_c = city_cms.setdefault(c, np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64))
            update_confusion_matrix(cm_c, p_np[i], m_np[i])

        bnd_bin = (bnd_probs >= 0.45) & (masks.unsqueeze(1) != IGNORE_INDEX)
        bnd_gt = (bnds >= 0.5) & (masks.unsqueeze(1) != IGNORE_INDEX)
        bnd_tp += float((bnd_bin & bnd_gt).sum().item())
        bnd_fp += float((bnd_bin & ~bnd_gt).sum().item())
        bnd_fn += float((~bnd_bin & bnd_gt).sum().item())

        stb_valid = stbs != IGNORE_INDEX
        if bool(stb_valid.any()):
            stb_p_fg = (stb_preds > 0) & stb_valid
            stb_g_fg = (stbs > 0) & stb_valid
            stb_tp += float(((stb_preds == stbs) & stb_g_fg).sum().item())
            stb_fp += float((stb_p_fg & (stb_preds != stbs)).sum().item())
            stb_fn += float((stb_g_fg & (stb_preds != stbs)).sum().item())

        if not saved_vis:
            render_val_visual(imgs, masks, preds, bnd_probs, out_dir / f"bench_{split}_preview.png", setback_preds=stb_preds)
            saved_vis = True

    overall_miou, per_class = compute_iou_metrics(global_cm)
    bnd_f1 = round((2.0 * bnd_tp) / max(1e-6, 2.0 * bnd_tp + bnd_fp + bnd_fn), 4)
    stb_f1 = round((2.0 * stb_tp) / max(1e-6, 2.0 * stb_tp + stb_fp + stb_fn), 4)
    by_city = {c: compute_iou_metrics(cm_c)[0] for c, cm_c in sorted(city_cms.items())}

    results = {
        "benchmark": "PL-MPZP-Bench v2 (Tri-Head + Cross-City Rzeszow)",
        "split": split,
        "checkpoint": str(checkpoint_path),
        "arch": arch,
        "img_size": img_size,
        "num_tiles": len(ds),
        "overall_fg_miou": overall_miou,
        "boundary_f1": bnd_f1,
        "setback_f1": stb_f1,
        "miou_by_city": by_city,
        "per_class_iou": per_class,
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_lines = [
        f"## PL-MPZP-Bench v2 Results (`{arch}`, `{img_size}px`, `{len(ds)}` held-out tiles)",
        "",
        f"- **Foreground mIoU:** `{overall_miou * 100:.2f}%`",
        f"- **Boundary Edge F1:** `{bnd_f1 * 100:.2f}%`",
        f"- **Building Setback Line F1 (LZN / LZO):** `{stb_f1 * 100:.2f}%`",
        "",
        "| City | Foreground mIoU |",
        "|---|---|",
    ]
    for c, v in by_city.items():
        md_lines.append(f"| {c.title()} | `{v * 100:.2f}%` |")
    md_lines += ["", "| Class | Code | IoU |", "|---|---|---|"]
    for cid in range(NUM_CLASSES):
        code = CLASS_ID_TO_CODE[cid]
        val = per_class[code]
        val_s = f"`{val * 100:.2f}%`" if not np.isnan(val) else "n/a"
        md_lines.append(f"| {cid} | `{code}` | {val_s} |")
    (out_dir / "benchmark_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MPZP checkpoint on PL-MPZP-Bench")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="data/tiles")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", default="out/eval")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    res = evaluate_checkpoint(
        Path(args.checkpoint),
        Path(args.data_dir),
        split=args.split,
        out_dir=Path(args.out_dir),
        device_str=args.device,
        batch_size=args.batch_size,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
