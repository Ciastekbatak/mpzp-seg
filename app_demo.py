#!/usr/bin/env python3
"""Interactive Gradio Demo: Upload any Polish MPZP raster (PNG/JPG/TIFF) -> instant GeoJSON + visual overlay.

Supports both local `.safetensors` / `.pt` weights AND automatic download from Hugging Face Hub
(`--hf-repo <username>/mpzp-seg-base` or `MPZP_HF_REPO` environment variable).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from rasterio.transform import Affine

from mpzp_seg.geometry import colorize_mask
from mpzp_seg.polygonize import load_checkpoint_model, polygonize_predictions, predict_sheet_sliding_window
from mpzp_seg.taxonomy import CLASS_ID_TO_CODE, SETBACK_COLORS_RGB

LEGEND_MD = """
**Legend:**
- **Zones:** `MN` (Yellow/Tan) · `MW` (Brown) · `MN_U` (Orange) · `U` (Red/Pink) · `P_U` (Purple) · `KD` (Light Gray) · `ZP_ZL` (Green) · `R` (Light Yellow) · `WS` (Blue) · `IT` (Dark Gray)
- **Borders:** Magenta (`boundary_prob >= 0.45`)
- **Building Setbacks:** Cyan = *Nieprzekraczalna linia zabudowy* (`LZN`) · Gold = *Obowiązująca linia zabudowy* (`LZO`)

*Disclaimer: Automated ML screening output — NOT a legally binding extract (wypis i wyrys z MPZP).*
"""


def resolve_weights_path(checkpoint: Optional[str], hf_repo: Optional[str], filename: str = "mpzp-seg-base.safetensors") -> Path:
    if checkpoint and Path(checkpoint).exists():
        return Path(checkpoint)
    repo_id = hf_repo or os.environ.get("MPZP_HF_REPO", "").strip()
    if repo_id:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=repo_id, filename=filename))
    raise FileNotFoundError(
        "Provide --checkpoint <path-to-safetensors-or-pt> or set --hf-repo / MPZP_HF_REPO=<user>/mpzp-seg-base"
    )


def build_demo(
    checkpoint_path: Path,
    arch: str = "segformer_b4",
    tile_size: int = 1024,
    examples: Optional[list[str]] = None,
):
    import gradio as gr  # Imported lazily so core CLI needs no Gradio

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, loaded_arch, ckpt_tile = load_checkpoint_model(
        checkpoint_path, device, default_arch=arch, default_tile_size=tile_size
    )
    eff_tile = min(int(tile_size), int(ckpt_tile)) if device.type == "cpu" else int(ckpt_tile)

    def run_inference(img: np.ndarray, overlay_alpha: float = 0.45) -> tuple[np.ndarray, str, str]:
        if img is None:
            raise gr.Error("Upload a Polish MPZP raster image (PNG/JPG/TIFF).")
        rgb = np.asarray(Image.fromarray(img).convert("RGB"), dtype=np.uint8)
        mask, conf, bnd, stb = predict_sheet_sliding_window(model, rgb, device, tile_size=eff_tile)
        alpha = float(np.clip(overlay_alpha, 0.1, 0.85))
        overlay = cv2.addWeighted(rgb, 1.0 - alpha, colorize_mask(mask), alpha, 0)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        overlay[bnd >= 0.45] = (255, 0, 128)
        overlay[cv2.dilate((stb == 1).astype(np.uint8), k) > 0] = SETBACK_COLORS_RGB[1]
        overlay[cv2.dilate((stb == 2).astype(np.uint8), k) > 0] = SETBACK_COLORS_RGB[2]

        fc = polygonize_predictions(mask, conf, bnd, Affine.identity(), src_crs=None, setback_mask=stb)
        tmp = Path(tempfile.gettempdir()) / "mpzp_seg_prediction.geojson"
        tmp.write_text(json.dumps(fc, indent=2, ensure_ascii=False), encoding="utf-8")

        z_feats = [f for f in fc["features"] if f["properties"].get("feature_type") == "zoning_polygon"]
        s_feats = [f for f in fc["features"] if f["properties"].get("feature_type") == "setback_line"]
        counts = Counter(f["properties"]["class_code"] for f in z_feats)
        top_classes = ", ".join(f"{k}: {v}" for k, v in counts.most_common(6)) or "none"
        summary = (
            f"Model: {loaded_arch} ({device}) | Image: {rgb.shape[1]}x{rgb.shape[0]}px\n"
            f"Detected: {len(z_feats)} zoning polygons + {len(s_feats)} centerline setback lines\n"
            f"Mean confidence: {float(np.mean(conf)) * 100:.1f}%\n"
            f"Top detected zone types: {top_classes}"
        )
        return overlay, summary, str(tmp)

    with gr.Blocks(title="mpzp-seg-base v2 — Polish MPZP Raster-to-Vector Demo") as demo:
        gr.Markdown(
            "# `mpzp-seg-base` v2 (Tri-Head) — Polish MPZP Raster-to-Vector\n"
            "Upload any Polish local zoning plan raster (*rysunek MPZP*: PNG / JPG / TIFF) to extract "
            "**topological zoning polygons**, **dividing borders**, and **building setback centerlines (`LZN` / `LZO`)** as GeoJSON."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp_img = gr.Image(label="Upload Polish MPZP Raster Sheet (PNG / JPG / TIFF)")
                alpha_slider = gr.Slider(0.15, 0.80, value=0.45, step=0.05, label="Overlay Opacity")
                run_btn = gr.Button("Vectorize MPZP Plan", variant="primary")
            with gr.Column(scale=1):
                out_img = gr.Image(label="Predicted Zones + Magenta Borders + Cyan/Gold Setbacks")
                out_txt = gr.Textbox(label="Detection Summary", lines=4)
                out_file = gr.File(label="Download GeoJSON")

        run_btn.click(run_inference, inputs=[inp_img, alpha_slider], outputs=[out_img, out_txt, out_file])
        if examples:
            gr.Examples(examples=[[e, 0.45] for e in examples], inputs=[inp_img, alpha_slider])
        gr.Markdown(LEGEND_MD)

    return demo


def launch_demo(
    checkpoint_path: Path,
    arch: str = "segformer_b4",
    tile_size: int = 1024,
    port: int = 7860,
    share: bool = False,
) -> None:
    demo = build_demo(checkpoint_path, arch=arch, tile_size=tile_size)
    demo.launch(server_port=port, share=share)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None, help="Local path to mpzp-seg-base.safetensors or best_miou.pt")
    p.add_argument("--hf-repo", default=None, help="Hugging Face model repo ID (e.g. your-org/mpzp-seg-base)")
    p.add_argument("--arch", default="segformer_b4")
    p.add_argument("--tile-size", type=int, default=1024)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    a = p.parse_args()
    wpath = resolve_weights_path(a.checkpoint, a.hf_repo)
    launch_demo(wpath, arch=a.arch, tile_size=a.tile_size, port=a.port, share=a.share)
