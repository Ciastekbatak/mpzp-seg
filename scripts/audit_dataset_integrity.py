#!/usr/bin/env python3
"""Full 100% pixel-level + spatial-leakage + disk-manifest parity integrity scanner across all harvested tiles."""

from __future__ import annotations

import concurrent.futures
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from mpzp_seg.geometry import count_plan_leakage, count_spatial_split_leakage
from mpzp_seg.taxonomy import IGNORE_INDEX, NUM_CLASSES, SETBACK_NUM_CLASSES


def verify_one(args: Tuple[Path, Tuple[Any, ...]]) -> Tuple[str, List[str]]:
    root, row = args
    tid, city, plan_id, split, res_m, minx, miny, maxx, maxy, img_rel, mask_rel, bnd_rel, stb_rel, has_stb = row
    errs: List[str] = []
    try:
        img_p = root / img_rel
        msk_p = root / mask_rel
        bnd_p = root / bnd_rel
        stb_p = root / stb_rel if stb_rel else None

        if not img_p.exists():
            return tid, ["missing_img"]
        if not msk_p.exists():
            return tid, ["missing_mask"]
        if not bnd_p.exists():
            return tid, ["missing_bnd"]
        if stb_p is None or not stb_p.exists():
            return tid, ["missing_setback"]

        img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
        msk = np.asarray(Image.open(msk_p).convert("L"), dtype=np.uint8)
        bnd = np.asarray(Image.open(bnd_p).convert("L"), dtype=np.uint8)
        stb = np.asarray(Image.open(stb_p).convert("L"), dtype=np.uint8)

        if img.shape != (1024, 1024, 3):
            errs.append(f"bad_img_shape:{img.shape}")
        if msk.shape != (1024, 1024):
            errs.append(f"bad_mask_shape:{msk.shape}")
        if bnd.shape != (1024, 1024):
            errs.append(f"bad_bnd_shape:{bnd.shape}")
        if stb.shape != (1024, 1024):
            errs.append(f"bad_stb_shape:{stb.shape}")

        if not bool(np.all((msk < NUM_CLASSES) | (msk == IGNORE_INDEX))):
            errs.append("bad_mask_class_id")
        if not bool(np.all((stb < SETBACK_NUM_CLASSES) | (stb == IGNORE_INDEX))):
            errs.append("bad_setback_class_id")
        if not has_stb and not bool(np.all(stb == IGNORE_INDEX)):
            errs.append("unlabeled_plan_setback_not_255")
    except Exception as exc:
        errs.append(f"exc:{exc!r}")
    return tid, errs


def main() -> int:
    root = Path(".").resolve()
    conn = sqlite3.connect(str(root / "data/harvest_manifest.sqlite"))
    rows = conn.execute(
        "SELECT tile_id, city, plan_id, split, res_m, minx, miny, maxx, maxy, "
        "img_rel, mask_rel, boundary_rel, setback_rel, has_setback_gt "
        "FROM tiles WHERE status='ok'"
    ).fetchall()
    conn.close()

    recs = [
        {
            "tile_id": r[0],
            "city": r[1],
            "plan_id": r[2],
            "split": r[3],
            "res_m": r[4],
            "minx": r[5],
            "miny": r[6],
            "maxx": r[7],
            "maxy": r[8],
        }
        for r in rows
    ]
    leakage = count_plan_leakage(recs)
    spatial = count_spatial_split_leakage(recs, buffer_m=256.0)

    # F8: Strict disk-vs-manifest parity check (zero stray untracked files!)
    tracked_imgs = {(root / r[9]).resolve() for r in rows}
    disk_imgs = {p.resolve() for p in (root / "data/tiles").rglob("*_img.jpg")} if (root / "data/tiles").exists() else set()
    stray_imgs = disk_imgs - tracked_imgs

    failures: Dict[str, List[str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for tid, errs in ex.map(verify_one, [(root, r) for r in rows]):
            if errs:
                failures[tid] = errs

    ok = (
        len(failures) == 0
        and leakage == 0
        and spatial["duplicate_bbox_count"] == 0
        and spatial["cross_split_overlap_count"] == 0
        and spatial["train_eval_buffer_violation_count"] == 0
        and len(stray_imgs) == 0
    )
    report = {
        "tiles_audited": len(rows),
        "files_audited": len(rows) * 4,
        "disk_img_count": len(disk_imgs),
        "stray_disk_img_count": len(stray_imgs),
        "plan_id_leakage_count": leakage,
        "spatial_leakage": spatial,
        "corrupt_tile_count": len(failures),
        "sample_failures": dict(list(failures.items())[:10]),
        "status": "PASS" if ok else "FAIL",
    }
    out = root / "out/qa/full_5000_integrity_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
