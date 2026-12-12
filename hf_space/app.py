#!/usr/bin/env python3
"""Hugging Face Spaces entrypoint for `mpzp-seg-base` v2 (Tri-Head Polish MPZP Raster-to-Vector).

Set Space environment variable `MPZP_HF_REPO=<your-hf-username>/mpzp-seg-base` (in Space Settings -> Variables)
or place `mpzp-seg-base.safetensors` alongside this file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Support running both from inside a standalone HF Space (`./src`) and from repo root (`../src`)
for candidate in (ROOT / "src", ROOT.parent / "src"):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
if str(ROOT.parent) not in sys.path and (ROOT.parent / "app_demo.py").exists():
    sys.path.insert(0, str(ROOT.parent))

from app_demo import build_demo, resolve_weights_path  # noqa: E402

LOCAL_WEIGHTS = ROOT / "mpzp-seg-base.safetensors"
DEFAULT_HF_REPO = os.environ.get("MPZP_HF_REPO", "").strip()

weights_path = resolve_weights_path(
    checkpoint=str(LOCAL_WEIGHTS) if LOCAL_WEIGHTS.exists() else None,
    hf_repo=DEFAULT_HF_REPO or None,
)

examples_dir = ROOT / "examples"
example_files = [str(p) for p in sorted(examples_dir.glob("*.png"))] if examples_dir.exists() else []

demo = build_demo(
    checkpoint_path=weights_path,
    arch="segformer_b4",
    tile_size=1024,
    examples=example_files or None,
)

if __name__ == "__main__":
    demo.launch()
