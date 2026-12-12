#!/usr/bin/env python3
"""Pack aligned Polish MPZP dataset tiles & OOD archival scans into fast `.tar` shards with SHA-256 sums.

Packing invariants:
- Enumerates tiles strictly from `data/harvest_manifest.sqlite` (`status='ok'`), never blindly rglobbing disk.
- Embeds authoritative `manifest_<split>.json` inside the first shard of each split.
- Asserts packed shard counts match `data/dataset_stats.json["by_split"]` to the exact tile.
- Records per-split counts & deterministic `tile_ids_sha256` inside `dataset_card.json` (`PL-MPZP-Bench v2`).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sqlite3
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest_rows(project_dir: Path, split: str) -> List[Dict[str, Any]]:
    db_path = project_dir / "data/harvest_manifest.sqlite"
    if not db_path.exists():
        raise FileNotFoundError(f"Authoritative manifest missing: {db_path}")
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT tile_id, city, plan_id, split, res_m, minx, miny, maxx, maxy, "
            "img_rel, mask_rel, boundary_rel, setback_rel, has_setback_gt "
            "FROM tiles WHERE status='ok' AND split=? ORDER BY tile_id",
            (split,),
        ).fetchall()
    finally:
        conn.close()

    out: List[Dict[str, Any]] = []
    for r in rows:
        tid, city, pid, sp, res_m, minx, miny, maxx, maxy, img_r, msk_r, bnd_r, stb_r, has_stb = r
        img_p = project_dir / img_r
        msk_p = project_dir / msk_r
        bnd_p = project_dir / bnd_r
        stb_p = (project_dir / stb_r) if stb_r else None
        if not (img_p.exists() and msk_p.exists() and bnd_p.exists()):
            raise FileNotFoundError(f"Manifest tile {tid} missing files on disk!")
        if stb_p is None or not stb_p.exists():
            raise FileNotFoundError(f"Manifest tile {tid} missing _setback.png on disk!")
        tiles_root = project_dir / "data/tiles"
        out.append(
            {
                "tile_id": tid,
                "city": city.lower(),
                "plan_id": pid,
                "split": sp,
                "res_m": float(res_m),
                "bbox": [float(minx), float(miny), float(maxx), float(maxy)],
                "has_setback_gt": bool(has_stb),
                "img_rel": img_p.relative_to(tiles_root).as_posix(),
                "mask_rel": msk_p.relative_to(tiles_root).as_posix(),
                "bnd_rel": bnd_p.relative_to(tiles_root).as_posix(),
                "setback_rel": stb_p.relative_to(tiles_root).as_posix(),
                "_paths": [img_p, msk_p, bnd_p, stb_p],
            }
        )
    return out


def pack_split(project_dir: Path, split: str, out_dir: Path, max_shard_mb: int = 300) -> Tuple[List[Path], int, List[str]]:
    tiles_root = project_dir / "data/tiles"
    recs = load_manifest_rows(project_dir, split)
    if not recs:
        return [], 0, []

    manifest_payload = [
        {k: v for k, v in rec.items() if k != "_paths"}
        for rec in recs
    ]
    manifest_bytes = json.dumps(manifest_payload, indent=2, ensure_ascii=False).encode("utf-8")

    max_bytes = max_shard_mb * 1024 * 1024
    shards: List[Path] = []
    shard_idx = 0
    cur_bytes = 0
    cur_items: List[Path] = []
    cur_tiles = 0

    def flush() -> None:
        nonlocal shard_idx, cur_bytes, cur_items, cur_tiles
        if not cur_items:
            return
        tar_path = out_dir / f"{split}_shard_{shard_idx:03d}.tar"
        with tarfile.open(tar_path, "w") as tf:
            if shard_idx == 0:
                ti = tarfile.TarInfo(name=f"manifest_{split}.json")
                ti.size = len(manifest_bytes)
                tf.addfile(ti, io.BytesIO(manifest_bytes))
            for p in cur_items:
                tf.add(p, arcname=p.relative_to(tiles_root).as_posix())
        shards.append(tar_path)
        print(f"  packed {tar_path.name} ({tar_path.stat().st_size / (1024*1024):.1f} MB, {cur_tiles} tiles)", flush=True)
        shard_idx += 1
        cur_bytes = 0
        cur_items = []
        cur_tiles = 0

    for rec in recs:
        item_group: List[Path] = rec["_paths"]
        sz = sum(p.stat().st_size for p in item_group)
        if cur_items and cur_bytes + sz > max_bytes:
            flush()
        cur_items.extend(item_group)
        cur_bytes += sz
        cur_tiles += 1
    flush()
    return shards, len(recs), [r["tile_id"] for r in recs]


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack manifest-verified mpzp-seg dataset into Colab-ready tar shards")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--max-shard-mb", type=int, default=300)
    args = parser.parse_args()

    root = Path(args.project_dir).resolve()
    ood_root = root / "data/ood_hard_scans"
    out_dir = root / "dist/dataset_shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    for old in out_dir.glob("*.tar"):
        old.unlink()

    all_shards: List[Path] = []
    packed_by_split: Dict[str, int] = {}
    all_tile_ids: List[str] = []

    for split in ("train", "val", "test"):
        shards, count, tids = pack_split(root, split, out_dir, max_shard_mb=args.max_shard_mb)
        all_shards.extend(shards)
        packed_by_split[split] = count
        all_tile_ids.extend(tids)

    # F8 Hard Assertion: packed shard counts MUST exactly match data/dataset_stats.json["by_split"]!
    stats_path = root / "data/dataset_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    expected_by_split = stats.get("by_split", {})
    for sp in ("train", "val", "test"):
        exp_n = int(expected_by_split.get(sp, 0))
        got_n = int(packed_by_split.get(sp, 0))
        if exp_n != got_n:
            raise RuntimeError(f"Pack mismatch on split={sp!r}: packed {got_n} tiles vs dataset_stats {exp_n}!")

    ood_count = 0
    if ood_root.exists() and any(ood_root.iterdir()):
        ood_tar = out_dir / "ood_hard_scans.tar"
        with tarfile.open(ood_tar, "w") as tf:
            for p in sorted(ood_root.rglob("*")):
                if p.is_file():
                    tf.add(p, arcname=p.relative_to(ood_root.parent).as_posix())
                    if p.suffix.lower() in {".png", ".tif", ".tiff", ".jpg", ".jpeg"}:
                        ood_count += 1
        all_shards.append(ood_tar)
        print(f"  packed {ood_tar.name} ({ood_tar.stat().st_size / (1024*1024):.1f} MB, {ood_count} OOD scans)", flush=True)

    if not all_shards:
        print("ERROR: No dataset shards produced!", file=sys.stderr)
        return 1

    sha_lines = []
    shard_meta: List[Dict[str, object]] = []
    for p in sorted(all_shards):
        digest = sha256_file(p)
        sha_lines.append(f"{digest}  {p.name}")
        shard_meta.append({"file": p.name, "bytes": p.stat().st_size, "sha256": digest})
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    tile_ids_sha256 = hashlib.sha256("\n".join(sorted(all_tile_ids)).encode("utf-8")).hexdigest()
    card = {
        "name": "PL-MPZP-Seg & PL-MPZP-Bench v2 (Tri-Head + Spatially Leak-Free)",
        "packed_at_utc": datetime.now(timezone.utc).isoformat(),
        "crs": "EPSG:2180",
        "tile_px": 1024,
        "resolutions_m_per_px": [0.25, 0.50],
        "packed_by_split": packed_by_split,
        "packed_total_tiles": sum(packed_by_split.values()),
        "packed_ood_scans": ood_count,
        "tile_ids_sha256": tile_ids_sha256,
        "stats": stats,
        "shards": shard_meta,
    }
    (out_dir / "dataset_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Packed {len(all_shards)} shards ({sum(packed_by_split.values())} exact manifest tiles + {ood_count} OOD scans) -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
