#!/usr/bin/env python3
"""Wave 4 Visual QA: Render `out/qa/augment_preview.png` from real harvested tiles."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from mpzp_seg.augment import build_augment_preview_grid
from mpzp_seg.dataset import discover_tile_triplets


def main() -> int:
    root = Path(".").resolve()
    triplets = discover_tile_triplets(root / "data/tiles", "train")
    if not triplets:
        print("ERROR: No train tiles found to build augment preview!", file=sys.stderr)
        return 1

    # Pick 1 sample from up to 4 distinct cities
    picked = []
    seen = set()
    for t in triplets:
        if t["city"] not in seen:
            seen.add(t["city"])
            img = np.asarray(Image.open(t["img_path"]).convert("RGB"), dtype=np.uint8)
            msk = np.asarray(Image.open(t["mask_path"]).convert("UINT8" if False else "L"), dtype=np.uint8)
            bnd = np.asarray(Image.open(t["bnd_path"]).convert("L"), dtype=np.uint8)
            picked.append((img, msk, bnd, f"{t['city']} | {t['tile_id'][:34]}"))
        if len(picked) >= 4:
            break

    grid = build_augment_preview_grid(picked, img_size=512, panel_size=288)
    out = root / "out/qa/augment_preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out, optimize=True)
    print(f"Saved augmentation preview ({len(picked)} cities, {grid.shape[1]}x{grid.shape[0]}) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
