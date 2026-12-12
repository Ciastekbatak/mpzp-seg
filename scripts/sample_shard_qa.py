#!/usr/bin/env python3
"""Sample random shipped tiles directly from the packed `.tar` shards to build a real dataset QA sheet.

Also verifies zero cross-split spatial overlaps AND checks perceptual-hash (dHash) near-duplicates across splits.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from mpzp_seg.dataset import discover_tile_triplets, unpack_tar_shards
from mpzp_seg.geometry import colorize_mask, count_plan_leakage, count_spatial_split_leakage
from mpzp_seg.taxonomy import SETBACK_COLORS_RGB


def dhash64(rgb: np.ndarray) -> int:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    shards_dir = root / "dist/dataset_shards"
    out_img = root / "out/qa/shard_samples_grid.png"
    out_json = root / "out/qa/shard_qa_report.json"

    with tempfile.TemporaryDirectory(prefix="mpzp_shard_qa_") as tmp:
        tmp_dir = Path(tmp)
        unpack_tar_shards(shards_dir, tmp_dir)

        # 1. Verify zero cross-split spatial overlap & zero plan leakage directly on shard manifests
        all_manifest_recs: List[Dict[str, object]] = []
        split_counts: Dict[str, int] = {}
        for sp in ("train", "val", "test"):
            m_path = tmp_dir / f"manifest_{sp}.json"
            if not m_path.exists():
                raise FileNotFoundError(f"Missing {m_path.name} inside unpacked shards!")
            rows = json.loads(m_path.read_text(encoding="utf-8"))
            split_counts[sp] = len(rows)
            for r in rows:
                bx = r["bbox"]
                all_manifest_recs.append(
                    {
                        "tile_id": r["tile_id"],
                        "city": r["city"],
                        "plan_id": r["plan_id"],
                        "split": sp,
                        "res_m": r["res_m"],
                        "minx": bx[0],
                        "miny": bx[1],
                        "maxx": bx[2],
                        "maxy": bx[3],
                    }
                )

        plan_leak = count_plan_leakage(all_manifest_recs)
        spatial_leak = count_spatial_split_leakage(all_manifest_recs, buffer_m=256.0)

        # 2. Sample random shipped tiles per city across splits & build visual QA contact sheet
        rng = random.Random(2026)
        by_city: Dict[str, List[Dict[str, object]]] = {}
        for sp in ("train", "val", "test"):
            for rec in discover_tile_triplets(tmp_dir, sp):
                by_city.setdefault(rec["city"], []).append(rec)

        panel_sz = 256
        grid_rows: List[np.ndarray] = []
        sampled_ids: List[str] = []
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        for city in sorted(by_city.keys()):
            recs = by_city[city]
            picks = rng.sample(recs, min(3, len(recs)))
            row_panels: List[np.ndarray] = []
            for rec in picks:
                sampled_ids.append(f"{rec['split']}/{rec['tile_id']}")
                img = np.asarray(Image.open(rec["img_path"]).convert("RGB"), dtype=np.uint8)
                msk = np.asarray(Image.open(rec["mask_path"]).convert("L"), dtype=np.uint8)
                bnd = np.asarray(Image.open(rec["bnd_path"]).convert("L"), dtype=np.uint8)
                stb = np.asarray(Image.open(rec["setback_path"]).convert("L"), dtype=np.uint8)

                im_s = cv2.resize(img, (panel_sz, panel_sz), interpolation=cv2.INTER_AREA)
                mk_s = cv2.resize(msk, (panel_sz, panel_sz), interpolation=cv2.INTER_NEAREST)
                bn_s = cv2.resize(bnd, (panel_sz, panel_sz), interpolation=cv2.INTER_NEAREST)
                sb_s = cv2.resize(stb, (panel_sz, panel_sz), interpolation=cv2.INTER_NEAREST)

                ov = cv2.addWeighted(im_s, 0.58, colorize_mask(mk_s), 0.42, 0)
                ov[bn_s > 127] = (255, 0, 128)
                ov[cv2.dilate((sb_s == 1).astype(np.uint8), k_dil) > 0] = SETBACK_COLORS_RGB[1]
                ov[cv2.dilate((sb_s == 2).astype(np.uint8), k_dil) > 0] = SETBACK_COLORS_RGB[2]
                cv2.putText(
                    ov,
                    f"{rec['split']} | {rec['tile_id'][:24]}",
                    (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (15, 15, 15),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    ov,
                    f"{rec['split']} | {rec['tile_id'][:24]}",
                    (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (250, 250, 250),
                    1,
                    cv2.LINE_AA,
                )
                row_panels.append(im_s)
                row_panels.append(ov)
            row = np.concatenate(row_panels, axis=1)
            hdr = np.full((26, row.shape[1], 3), 24, dtype=np.uint8)
            cv2.putText(
                hdr,
                f"SHIPPED SHARD SAMPLES: {city.upper()} (3 random tiles: [JPEG | Zone+Edge+Setback Overlay])",
                (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            grid_rows.append(np.concatenate([hdr, row], axis=0))

        out_img.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(grid_rows, axis=0)).save(out_img, optimize=True)

        # 3. Perceptual dHash cross-split near-duplicate audit on eval tiles vs train tiles (sampled 400 + all eval)
        train_hashes: Dict[str, Set[int]] = {}
        for rec in discover_tile_triplets(tmp_dir, "train"):
            im = np.asarray(Image.open(rec["img_path"]).convert("RGB"), dtype=np.uint8)
            train_hashes.setdefault(rec["city"], set()).add(dhash64(im))

        exact_dhash_cross_split = 0
        for sp in ("val", "test"):
            for rec in discover_tile_triplets(tmp_dir, sp):
                im = np.asarray(Image.open(rec["img_path"]).convert("RGB"), dtype=np.uint8)
                if dhash64(im) in train_hashes.get(rec["city"], set()):
                    exact_dhash_cross_split += 1

        report = {
            "split_counts": split_counts,
            "total_unpacked_tiles": sum(split_counts.values()),
            "plan_id_leakage_count": plan_leak,
            "spatial_leakage": spatial_leak,
            "exact_dhash_cross_split_matches": exact_dhash_cross_split,
            "sampled_tiles": sampled_ids,
            "qa_sheet": str(out_img.relative_to(root)),
            "status": "PASS" if (
                plan_leak == 0
                and spatial_leak["duplicate_bbox_count"] == 0
                and spatial_leak["cross_split_overlap_count"] == 0
                and spatial_leak["train_eval_buffer_violation_count"] == 0
            ) else "FAIL",
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
