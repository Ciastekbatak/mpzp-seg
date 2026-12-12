"""PyTorch Dataset for aligned Polish MPZP `(image, mask, boundary, setback)` tiles & packed `.tar` shards.

Design invariants:
- Enumerates tiles strictly from the verified manifest (`manifest.json` inside unpacked shards or
  `harvest_manifest.sqlite` locally) whenever present, eliminating untracked stray disk files.
- Avoids redundant double validation in the training hot path (retains full validation in tests/dry-run).
"""

from __future__ import annotations

import json
import sqlite3
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from mpzp_seg.augment import ArchivalScanTransform, normalize_image_tensor
from mpzp_seg.taxonomy import IGNORE_INDEX, NUM_CLASSES, SETBACK_NUM_CLASSES


def validate_sample_arrays(
    image: np.ndarray,
    mask: np.ndarray,
    boundary: np.ndarray,
    tile_id: str,
    setback: Optional[np.ndarray] = None,
) -> None:
    """Strict data invariant check: shapes MUST match and class IDs MUST be bounded."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"[{tile_id}] Expected RGB image (H,W,3), got {image.shape}")
    h, w, _ = image.shape
    if mask.shape != (h, w):
        raise ValueError(f"[{tile_id}] Mask shape {mask.shape} != image {(h, w)}")
    if boundary.shape != (h, w):
        raise ValueError(f"[{tile_id}] Boundary shape {boundary.shape} != image {(h, w)}")
    valid = (mask < NUM_CLASSES) | (mask == IGNORE_INDEX)
    if not bool(np.all(valid)):
        bad_vals = sorted(set(int(v) for v in np.unique(mask[~valid])))
        raise ValueError(f"[{tile_id}] Invalid class IDs in mask: {bad_vals} (allowed: 0..{NUM_CLASSES-1}, {IGNORE_INDEX})")
    if setback is not None:
        if setback.shape != (h, w):
            raise ValueError(f"[{tile_id}] Setback shape {setback.shape} != image {(h, w)}")
        s_valid = (setback < SETBACK_NUM_CLASSES) | (setback == IGNORE_INDEX)
        if not bool(np.all(s_valid)):
            bad_s = sorted(set(int(v) for v in np.unique(setback[~s_valid])))
            raise ValueError(f"[{tile_id}] Invalid setback IDs: {bad_s} (allowed: 0..{SETBACK_NUM_CLASSES-1}, {IGNORE_INDEX})")


def _load_manifest_records(data_root: Path, split: str) -> Optional[List[Dict[str, Any]]]:
    """Read authoritative split records from `manifest.json` (in shards) or `harvest_manifest.sqlite` (local)."""
    json_manifest = data_root / f"manifest_{split}.json"
    if json_manifest.exists():
        rows = json.loads(json_manifest.read_text(encoding="utf-8"))
        out: List[Dict[str, Any]] = []
        missing_ids: List[str] = []
        for rec in rows:
            img_p = data_root / rec["img_rel"]
            msk_p = data_root / rec["mask_rel"]
            bnd_p = data_root / rec["bnd_rel"]
            stb_rel = rec.get("setback_rel")
            stb_p = (data_root / stb_rel) if stb_rel else None
            if img_p.exists() and msk_p.exists() and bnd_p.exists():
                out.append(
                    {
                        "tile_id": rec["tile_id"],
                        "city": rec["city"],
                        "split": split,
                        "img_path": img_p,
                        "mask_path": msk_p,
                        "bnd_path": bnd_p,
                        "setback_path": stb_p if (stb_p is not None and stb_p.exists()) else None,
                    }
                )
            else:
                missing_ids.append(str(rec.get("tile_id")))
        if missing_ids:
            raise FileNotFoundError(
                f"Manifest {json_manifest.name} lists {len(rows)} tiles, but {len(missing_ids)} are missing on disk "
                f"(first 5: {missing_ids[:5]}) — incomplete shard extraction!"
            )
        return out

    sqlite_path = data_root.parent / "harvest_manifest.sqlite"
    if sqlite_path.exists():
        conn = sqlite3.connect(str(sqlite_path))
        try:
            rows = conn.execute(
                "SELECT tile_id, city, img_rel, mask_rel, boundary_rel, setback_rel "
                "FROM tiles WHERE status='ok' AND split=? ORDER BY tile_id",
                (split,),
            ).fetchall()
        finally:
            conn.close()
        if rows:
            proj_root = data_root.parent.parent
            out = []
            for tid, city, img_r, msk_r, bnd_r, stb_r in rows:
                img_p = proj_root / img_r
                msk_p = proj_root / msk_r
                bnd_p = proj_root / bnd_r
                stb_p = (proj_root / stb_r) if stb_r else None
                if img_p.exists() and msk_p.exists() and bnd_p.exists():
                    out.append(
                        {
                            "tile_id": tid,
                            "city": city.lower(),
                            "split": split,
                            "img_path": img_p,
                            "mask_path": msk_p,
                            "bnd_path": bnd_p,
                            "setback_path": stb_p if (stb_p is not None and stb_p.exists()) else None,
                        }
                    )
            return out
    return None


def discover_tile_triplets(data_root: Path, split: str) -> List[Dict[str, Any]]:
    """Discover all `(img, mask, bnd, [setback])` tile records for `split` (manifest-first, rglob fallback)."""
    manifest_recs = _load_manifest_records(data_root, split)
    if manifest_recs is not None:
        return manifest_recs

    split_dir = data_root / split
    if not split_dir.exists():
        return []
    triplets: List[Dict[str, Any]] = []
    for img_path in sorted(split_dir.rglob("*_img.jpg")):
        stem = img_path.name[: -len("_img.jpg")]
        mask_path = img_path.with_name(f"{stem}_mask.png")
        bnd_path = img_path.with_name(f"{stem}_bnd.png")
        setback_path = img_path.with_name(f"{stem}_setback.png")
        if not mask_path.exists() or not bnd_path.exists():
            continue
        city = img_path.parent.name
        triplets.append(
            {
                "tile_id": stem,
                "city": city,
                "split": split,
                "img_path": img_path,
                "mask_path": mask_path,
                "bnd_path": bnd_path,
                "setback_path": setback_path if setback_path.exists() else None,
            }
        )
    return triplets


def unpack_tar_shards(shards_dir: Path, target_dir: Path, splits: Tuple[str, ...] = ("train", "val", "test")) -> Path:
    """Extract `.tar` shards into a fast local SSD directory (idempotent)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        for tar_path in sorted(shards_dir.glob(f"{split}_shard_*.tar")):
            marker = target_dir / f".extracted_{tar_path.name}"
            if marker.exists():
                continue
            with tarfile.open(tar_path, "r") as tf:
                tf.extractall(path=target_dir, filter="data")
            marker.write_text("ok\n", encoding="utf-8")
    return target_dir


class MPZPTileDataset(Dataset):
    """PyTorch Dataset returning `(image, mask, boundary, setback, meta)` with archival scan augmentations."""

    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        img_size: int = 512,
        is_train: Optional[bool] = None,
        seed: int = 42,
        max_samples: Optional[int] = None,
        strict_validate: bool = True,
        native_val_scale: bool = True,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.img_size = int(img_size)
        self.is_train = (split == "train") if is_train is None else bool(is_train)
        self.strict_validate = strict_validate

        self.samples = discover_tile_triplets(self.data_root, split)
        if not self.samples:
            raise FileNotFoundError(f"No MPZP tile triplets found under {self.data_root / split}")
        if max_samples is not None:
            self.samples = self.samples[: int(max_samples)]

        self.transform = ArchivalScanTransform(
            img_size=self.img_size,
            is_train=self.is_train,
            seed=seed,
            native_val_scale=native_val_scale,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = np.asarray(Image.open(rec["img_path"]).convert("RGB"), dtype=np.uint8)
        msk = np.asarray(Image.open(rec["mask_path"]).convert("L"), dtype=np.uint8)
        bnd = np.asarray(Image.open(rec["bnd_path"]).convert("L"), dtype=np.uint8)
        if rec.get("setback_path") is not None:
            stb = np.asarray(Image.open(rec["setback_path"]).convert("L"), dtype=np.uint8)
        else:
            stb = np.full(msk.shape, IGNORE_INDEX, dtype=np.uint8)

        if self.strict_validate:
            validate_sample_arrays(img, msk, bnd, rec["tile_id"], setback=stb)

        img_t, msk_t, bnd_t, stb_t = self.transform(img, msk, bnd, stb)
        img_chw = normalize_image_tensor(img_t)
        bnd_bin = (bnd_t > 127).astype(np.float32)[None, :, :]

        return {
            "image": torch.from_numpy(img_chw),
            "mask": torch.from_numpy(msk_t.astype(np.int64)),
            "boundary": torch.from_numpy(bnd_bin),
            "setback": torch.from_numpy(stb_t.astype(np.int64)),
            "tile_id": rec["tile_id"],
            "city": rec["city"],
        }


def compute_class_weights_from_stats(stats_path: Path, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Compute smooth inverse-log class weights from `data/dataset_stats.json` (never extreme/NaN)."""
    if not stats_path.exists():
        return torch.ones(num_classes, dtype=torch.float32)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    px_map = stats.get("pixel_counts_by_class", {})
    from mpzp_seg.taxonomy import CLASS_ID_TO_CODE

    counts = np.array([max(1.0, float(px_map.get(CLASS_ID_TO_CODE[i], 1.0))) for i in range(num_classes)], dtype=np.float64)
    probs = counts / counts.sum()
    weights = 1.0 / np.log(1.02 + probs)
    weights = np.clip(weights / np.mean(weights), 0.35, 3.5)
    weights[0] = min(weights[0], 0.65)
    return torch.tensor(weights, dtype=torch.float32)
