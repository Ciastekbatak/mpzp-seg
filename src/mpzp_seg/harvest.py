"""Resumable Polish MPZP GIS Harvester (6 cities: ArcGIS REST + WFS GeoJSON + Vector Setback Lines + OOD Hard Scans).

Data integrity invariants:
- Stratified 2048m x 2048m spatial-block splitting per city, global cell deduplication on
  `(city, res_m, minx, miny)`, strict zero cross-split plan cells, and a 512m (1 full tile) buffer
  separating every `train` tile from every `val`/`test` tile. Guarantees 0 duplicate bboxes,
  0 cross-split bbox intersections, and 0 plan_id leakage across balanced per-city splits.
- Workers never write directly to `data/tiles/`; the main thread persists files only for accepted
  rows up to the split quota and immediately records them in `harvest_manifest.sqlite`, preventing
  untracked stray disk tiles.
- Retains `IGNORE_INDEX (255)` zones during vector ingestion so in-plan unparseable/`BD` zones are
  rasterized as `255` (ignored in zone loss) rather than mislabeled as `BG (0)`.
- Marks setback GT per plan (a tile gets `has_setback_gt=True` only if its plan(s) have digitized
  setback lines in the municipal layer; otherwise `255` so unannotated plans never inject false negatives).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import httpx
import numpy as np
from PIL import Image
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree
from shapely.validation import make_valid

from mpzp_seg.geometry import (
    BBox2180,
    assign_city_spatial_splits,
    count_plan_leakage,
    count_spatial_split_leakage,
    parse_line_geometry,
    parse_polygon_geometry,
    rasterize_setbacks,
    rasterize_zones,
    spatial_block_id,
)
from mpzp_seg.taxonomy import (
    CLASS_ID_TO_CODE,
    IGNORE_INDEX,
    NUM_CLASSES,
    SETBACK_ID_TO_CODE,
    setback_type_to_class_id,
    symbol_to_class_id,
)


@dataclass
class ZoneFeature:
    city: str
    plan_id: str
    raw_symbol: str
    class_id: int
    geom: Polygon | MultiPolygon


@dataclass
class SetbackFeature:
    city: str
    setback_class: int  # 1=NIEPRZEKRACZALNA, 2=OBOWIAZUJACA
    geom: LineString | MultiLineString


def load_registry(registry_path: Path) -> Dict[str, Any]:
    return json.loads(registry_path.read_text(encoding="utf-8"))


def extract_symbol(attrs: Dict[str, Any], symbol_fields: Sequence[str]) -> Tuple[str, int]:
    first_nonempty = ""
    for field in symbol_fields:
        val = attrs.get(field)
        if val is None:
            continue
        s = str(val).strip()
        if not s:
            continue
        if not first_nonempty:
            first_nonempty = s
        cid = symbol_to_class_id(s)
        if cid not in (IGNORE_INDEX, 11):
            return s, cid
    if first_nonempty:
        return first_nonempty, symbol_to_class_id(first_nonempty)
    return "", IGNORE_INDEX


def fetch_arcgis_city_zones(
    city_cfg: Dict[str, Any],
    cache_dir: Path,
    max_features: int = 20_000,
    page_size: int = 1000,
) -> List[ZoneFeature]:
    city = city_cfg["city"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{city.lower()}_zones_2180.json"

    raw_features: List[Dict[str, Any]] = []
    if cache_file.exists() and cache_file.stat().st_size > 1000:
        raw_features = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        url = city_cfg["vector_url"].rstrip("/") + "/query"
        where = city_cfg.get("where_clause", "1=1")
        out_fields = list(dict.fromkeys([city_cfg["plan_id_field"], *city_cfg["symbol_fields"]]))

        with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0), verify=False) as client:
            id_resp = client.get(url, params={"where": where, "returnIdsOnly": "true", "f": "json"})
            oids = id_resp.json().get("objectIds") or []
            if oids:
                oids = sorted(oids)[:max_features]
                chunk_size = min(page_size, 400)
                for i in range(0, len(oids), chunk_size):
                    batch = oids[i : i + chunk_size]
                    for attempt in range(3):
                        try:
                            r = client.post(
                                url,
                                data={
                                    "objectIds": ",".join(str(x) for x in batch),
                                    "outFields": ",".join(out_fields),
                                    "returnGeometry": "true",
                                    "outSR": "2180",
                                    "f": "json",
                                },
                            )
                            raw_features.extend(r.json().get("features") or [])
                            break
                        except Exception:
                            if attempt == 2:
                                raise
                            time.sleep(1.0 * (attempt + 1))
                    if (i // chunk_size) % 5 == 0:
                        print(f"  [{city}] fetched {len(raw_features)}/{len(oids)} vector zones...", flush=True)
            else:
                offset = 0
                while len(raw_features) < max_features:
                    r = client.get(
                        url,
                        params={
                            "where": where,
                            "outFields": ",".join(out_fields),
                            "returnGeometry": "true",
                            "outSR": "2180",
                            "resultOffset": offset,
                            "resultRecordCount": page_size,
                            "f": "json",
                        },
                    )
                    feats = r.json().get("features") or []
                    if not feats:
                        break
                    raw_features.extend(feats)
                    offset += len(feats)
                    if len(feats) < page_size:
                        break
        if raw_features:
            cache_file.write_text(json.dumps(raw_features, ensure_ascii=False), encoding="utf-8")

    zones: List[ZoneFeature] = []
    plan_field = city_cfg["plan_id_field"]
    sym_fields = city_cfg["symbol_fields"]
    for feat in raw_features:
        attrs = feat.get("attributes") or feat.get("properties") or {}
        poly = parse_polygon_geometry(feat.get("geometry"))
        if poly is None or poly.area < 25.0:
            continue
        # F11: Keep IGNORE_INDEX zones so they burn as 255 (ignored) instead of false BG (0)!
        raw_sym, cid = extract_symbol(attrs, sym_fields)
        plan_val = attrs.get(plan_field)
        plan_id = str(plan_val).strip() if plan_val is not None and str(plan_val).strip() else "UNKNOWN_PLAN"
        zones.append(ZoneFeature(city=city, plan_id=plan_id, raw_symbol=raw_sym, class_id=cid, geom=poly))
    return zones


def fetch_wfs_geojson_city_zones(
    city_cfg: Dict[str, Any],
    cache_dir: Path,
    max_features: int = 12_000,
) -> List[ZoneFeature]:
    """Download & cache WFS GeoJSON polygons (Gliwice EPSG:2180 & Rzeszow EPSG:4326->2180)."""
    city = city_cfg["city"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{city.lower()}_wfs_geojson.json"

    if cache_file.exists() and cache_file.stat().st_size > 1000:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        wfs_ver = city_cfg.get("wfs_version", "2.0.0")
        params: Dict[str, Any] = {
            "SERVICE": "WFS",
            "VERSION": wfs_ver,
            "REQUEST": "GetFeature",
            "OUTPUTFORMAT": "application/json",
        }
        if wfs_ver.startswith("2."):
            params["TYPENAMES"] = city_cfg["wfs_typename"]
            params["COUNT"] = str(max_features)
            params["SRSNAME"] = city_cfg.get("wfs_srs", "EPSG:2180")
        else:
            params["TYPENAME"] = city_cfg["wfs_typename"]
            params["MAXFEATURES"] = str(max_features)
            params["SRSNAME"] = "EPSG:2180"

        print(f"  [{city}] downloading WFS GeoJSON ({city_cfg['wfs_typename']})...", flush=True)
        with httpx.Client(timeout=httpx.Timeout(90.0, connect=15.0), verify=False) as client:
            r = client.get(city_cfg["wfs_url"], params=params, follow_redirects=True)
            r.raise_for_status()
            data = r.json()
        cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    feats = data.get("features") or []
    src_srs = city_cfg.get("wfs_srs", "EPSG:2180")
    to_2180 = Transformer.from_crs("EPSG:4326", "EPSG:2180", always_xy=True).transform if src_srs == "EPSG:4326" else None

    plan_field = city_cfg["plan_id_field"]
    sym_fields = city_cfg["symbol_fields"]
    zones: List[ZoneFeature] = []
    for feat in feats:
        attrs = feat.get("properties") or {}
        poly = parse_polygon_geometry(feat.get("geometry"))
        if poly is None:
            continue
        minx, miny, maxx, maxy = poly.bounds
        if 14.0 <= minx <= 25.0 and 48.0 <= miny <= 56.0:
            tr = to_2180 or Transformer.from_crs("EPSG:4326", "EPSG:2180", always_xy=True).transform
            poly = shapely_transform(tr, poly)
            if not poly.is_valid:
                poly = make_valid(poly)
            if not isinstance(poly, (Polygon, MultiPolygon)):
                continue
        if poly.area < 25.0:
            continue
        # F11: Keep IGNORE_INDEX zones so they burn as 255 instead of BG (0)!
        raw_sym, cid = extract_symbol(attrs, sym_fields)
        plan_val = attrs.get(plan_field)
        plan_id = str(plan_val).strip() if plan_val is not None and str(plan_val).strip() else "UNKNOWN_PLAN"
        zones.append(ZoneFeature(city=city, plan_id=plan_id, raw_symbol=raw_sym, class_id=cid, geom=poly))
    return zones


def fetch_city_zones(city_cfg: Dict[str, Any], cache_dir: Path, max_features: int = 20_000) -> List[ZoneFeature]:
    proto = city_cfg.get("vector_protocol", "arcgis_rest")
    if proto == "wfs_geojson":
        return fetch_wfs_geojson_city_zones(city_cfg, cache_dir, max_features=max_features)
    return fetch_arcgis_city_zones(city_cfg, cache_dir, max_features=max_features)


def fetch_city_setbacks(
    city_cfg: Dict[str, Any],
    cache_dir: Path,
    max_features: int = 25_000,
) -> List[SetbackFeature]:
    """Download & cache official vector building setback lines (nieprzekraczalna=1, obowiazujaca=2) in EPSG:2180."""
    if not city_cfg.get("has_setback_gt") or not city_cfg.get("setback_url"):
        return []
    city = city_cfg["city"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{city.lower()}_setbacks_2180.json"

    raw_features: List[Dict[str, Any]] = []
    if cache_file.exists() and cache_file.stat().st_size > 1000:
        raw_features = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        url = city_cfg["setback_url"].rstrip("/") + "/query"
        where = city_cfg.get("setback_where", "1=1")
        type_field = city_cfg["setback_type_field"]
        with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0), verify=False) as client:
            oids = client.get(url, params={"where": where, "returnIdsOnly": "true", "f": "json"}).json().get("objectIds") or []
            oids = sorted(oids)[:max_features]
            chunk_size = 500
            for i in range(0, len(oids), chunk_size):
                batch = oids[i : i + chunk_size]
                for attempt in range(3):
                    try:
                        r = client.post(
                            url,
                            data={
                                "objectIds": ",".join(str(x) for x in batch),
                                "outFields": type_field,
                                "returnGeometry": "true",
                                "outSR": "2180",
                                "f": "json",
                            },
                        )
                        raw_features.extend(r.json().get("features") or [])
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(1.0 * (attempt + 1))
                if (i // chunk_size) % 8 == 0:
                    print(f"  [{city}] fetched {len(raw_features)}/{len(oids)} setback lines...", flush=True)
        if raw_features:
            cache_file.write_text(json.dumps(raw_features, ensure_ascii=False), encoding="utf-8")

    type_field = city_cfg["setback_type_field"]
    out: List[SetbackFeature] = []
    for feat in raw_features:
        attrs = feat.get("attributes") or feat.get("properties") or {}
        cls_id = setback_type_to_class_id(attrs.get(type_field))
        if cls_id not in (1, 2):
            continue
        geom = parse_line_geometry(feat.get("geometry"))
        if geom is None:
            continue
        out.append(SetbackFeature(city=city, setback_class=cls_id, geom=geom))
    return out


def fetch_wms_tile(
    client: httpx.Client,
    wms_url: str,
    wms_layers: str,
    bbox: BBox2180,
    width: int = 1024,
    height: int = 1024,
    wms_version: str = "1.1.1",
    axis_order: str = "xy",
) -> Optional[np.ndarray]:
    params: Dict[str, Any] = {
        "SERVICE": "WMS",
        "REQUEST": "GetMap",
        "VERSION": wms_version,
        "LAYERS": wms_layers,
        "STYLES": "",
        "FORMAT": "image/png",
        "TRANSPARENT": "FALSE",
        "BGCOLOR": "0xFFFFFF",
        "WIDTH": str(width),
        "HEIGHT": str(height),
        "BBOX": bbox.to_wms_bbox_str(axis_order),
    }
    if wms_version.startswith("1.3"):
        params["CRS"] = "EPSG:2180"
    else:
        params["SRS"] = "EPSG:2180"

    for attempt in range(3):
        try:
            r = client.get(wms_url, params=params, follow_redirects=True)
            ct = r.headers.get("content-type", "").lower()
            if r.status_code == 200 and ("image" in ct or r.content[:4] == b"\x89PNG"):
                img = Image.open(io.BytesIO(r.content)).convert("RGBA")
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                rgb_img = Image.alpha_composite(bg, img).convert("RGB")
                if rgb_img.size != (width, height):
                    rgb_img = rgb_img.resize((width, height), Image.Resampling.BILINEAR)
                return np.asarray(rgb_img, dtype=np.uint8)
        except Exception:
            pass
        time.sleep(0.5 * (attempt + 1))
    return None


def is_informative_raster(rgb: np.ndarray, min_nonwhite_ratio: float = 0.025) -> bool:
    nonwhite = np.any(rgb < 248, axis=-1)
    if float(np.mean(nonwhite)) < min_nonwhite_ratio:
        return False
    if float(np.std(rgb)) < 3.0:
        return False
    return True


def find_setback_annotated_plans(
    zones: Sequence[ZoneFeature],
    setbacks: Sequence[SetbackFeature],
) -> Set[str]:
    """Identify which plans have digitized vector setback lines (per-plan GT coverage)."""
    if not setbacks or not zones:
        return set()
    stb_tree = STRtree([s.geom for s in setbacks])
    annotated: Set[str] = set()
    for z in zones:
        if z.plan_id in annotated:
            continue
        for sidx in stb_tree.query(z.geom):
            if setbacks[int(sidx)].geom.intersects(z.geom):
                annotated.add(z.plan_id)
                break
    return annotated


def generate_candidate_tiles(
    zones: List[ZoneFeature],
    city: str,
    resolutions_m: Sequence[float] = (0.25, 0.50),
    tile_px: int = 1024,
    max_tiles_per_plan: int = 40,
    held_out_cities: Optional[set[str]] = None,
    block_m: float = 2048.0,
    train_eval_buffer_m: float = 512.0,
) -> List[Dict[str, Any]]:
    """Generate globally deduplicated, spatially leak-free candidate tiles using 2048m spatial blocks."""
    if not zones:
        return []
    held = held_out_cities or {"Rzeszow"}

    # 1. Assign each plan a primary 2048m spatial block (from area-weighted centroid of its zones)
    by_plan: Dict[str, List[ZoneFeature]] = {}
    for z in zones:
        by_plan.setdefault(z.plan_id, []).append(z)

    plan_block: Dict[str, Tuple[int, int]] = {}
    for pid, pzones in by_plan.items():
        tot_a = 0.0
        wx = 0.0
        wy = 0.0
        for z in pzones:
            a = max(1.0, float(z.geom.area))
            c = z.geom.centroid
            wx += c.x * a
            wy += c.y * a
            tot_a += a
        plan_block[pid] = spatial_block_id(wx / tot_a, wy / tot_a, block_m=block_m)

    # 2. Stratify all populated spatial blocks in the city into train / val / test (~70% / 15% / 15%)
    all_blocks = list(set(plan_block.values()))
    # Also include blocks touched by any zone geometry so every cell's block has a split
    for z in zones:
        b = z.geom.bounds
        all_blocks.append(spatial_block_id(0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]), block_m=block_m))
    block_split = assign_city_spatial_splits(
        city, all_blocks, held_out_cities=held, val_ratio=0.15, test_ratio=0.15, seed="pl-mpzp-bench-v2"
    )
    plan_split: Dict[str, str] = {pid: block_split[blk] for pid, blk in plan_block.items()}

    # 3. Globally deduplicate candidate grid cells on (res_m, minx, miny) across the whole city
    tree = STRtree([z.geom for z in zones])
    seen_cells: Set[Tuple[float, int, int]] = set()
    raw_candidates: List[Dict[str, Any]] = []

    # Round-robin across plans (by split & size) so val/test draw from many distinct plans
    sorted_plans = sorted(by_plan.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)

    for plan_id, plan_zones in sorted_plans:
        p_split = plan_split[plan_id]
        xs = [g.geom.bounds[0] for g in plan_zones] + [g.geom.bounds[2] for g in plan_zones]
        ys = [g.geom.bounds[1] for g in plan_zones] + [g.geom.bounds[3] for g in plan_zones]
        p_minx, p_maxx = min(xs), max(xs)
        p_miny, p_maxy = min(ys), max(ys)

        for res_m in resolutions_m:
            span_m = res_m * tile_px
            gx0 = np.floor(p_minx / span_m) * span_m
            gy0 = np.floor(p_miny / span_m) * span_m
            nx = max(1, int(np.ceil((p_maxx - gx0) / span_m)))
            ny = max(1, int(np.ceil((p_maxy - gy0) / span_m)))

            plan_cells: List[BBox2180] = []
            for ix in range(nx):
                for iy in range(ny):
                    bx = BBox2180(
                        float(gx0 + ix * span_m),
                        float(gy0 + iy * span_m),
                        float(gx0 + (ix + 1) * span_m),
                        float(gy0 + (iy + 1) * span_m),
                    )
                    if bx.is_in_poland():
                        plan_cells.append(bx)

            if len(plan_cells) > max_tiles_per_plan:
                step = len(plan_cells) / float(max_tiles_per_plan)
                plan_cells = [plan_cells[int(i * step)] for i in range(max_tiles_per_plan)]

            for bx in plan_cells:
                cell_key = (round(float(res_m), 4), int(round(bx.minx)), int(round(bx.miny)))
                if cell_key in seen_cells:
                    continue
                seen_cells.add(cell_key)

                # Every 256m/512m cell lies strictly inside ONE 2048m spatial block!
                cblk = spatial_block_id(0.5 * (bx.minx + bx.maxx), 0.5 * (bx.miny + bx.maxy), block_m=block_m)
                cblk_split = block_split.get(cblk, p_split)

                # Query ALL city zones touching this cell: reject if plans from >1 split touch it!
                qbox = bx.to_shapely()
                idxs = tree.query(qbox)
                touching_splits: Set[str] = set()
                touching_plans: Set[str] = set()
                valid_fg_count = 0
                inter_area = 0.0
                for idx in idxs:
                    z = zones[int(idx)]
                    if z.geom.intersects(qbox):
                        ia = float(z.geom.intersection(qbox).area)
                        if ia <= 1.0:
                            continue
                        touching_splits.add(plan_split[z.plan_id])
                        touching_plans.add(z.plan_id)
                        inter_area += ia
                        if z.class_id != IGNORE_INDEX:
                            valid_fg_count += 1

                if len(touching_splits) != 1 or valid_fg_count < 2:
                    continue
                only_split = next(iter(touching_splits))
                if only_split != cblk_split:
                    continue
                cov = inter_area / (bx.width_m * bx.height_m)
                if cov < 0.08:
                    continue

                tile_id = f"{city.lower()}__b{cblk[0]}_{cblk[1]}__r{int(round(res_m * 100))}__{int(round(bx.minx))}_{int(round(bx.miny))}"
                # Primary plan_id = deterministic dominant plan inside cell (guaranteed same split!)
                rep_plan = plan_id if plan_id in touching_plans else sorted(touching_plans)[0]
                raw_candidates.append(
                    {
                        "tile_id": tile_id,
                        "city": city,
                        "plan_id": rep_plan,
                        "touching_plans": sorted(touching_plans),
                        "split": only_split,
                        "res_m": float(res_m),
                        "bbox": bx,
                    }
                )

    # 4. Enforce 1-tile spatial buffer between `train` and `val`/`test` (drops any train tile near eval!)
    eval_boxes = [
        box(
            c["bbox"].minx - train_eval_buffer_m,
            c["bbox"].miny - train_eval_buffer_m,
            c["bbox"].maxx + train_eval_buffer_m,
            c["bbox"].maxy + train_eval_buffer_m,
        )
        for c in raw_candidates
        if c["split"] in ("val", "test")
    ]
    eval_tree = STRtree(eval_boxes) if eval_boxes else None

    clean_candidates: List[Dict[str, Any]] = []
    for c in raw_candidates:
        if c["split"] == "train" and eval_tree is not None:
            q = c["bbox"].to_shapely()
            too_close = False
            for j in eval_tree.query(q):
                if eval_boxes[int(j)].intersection(q).area > 1e-3:
                    too_close = True
                    break
            if too_close:
                continue
        clean_candidates.append(c)

    return clean_candidates


def init_manifest_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tiles (
            tile_id TEXT PRIMARY KEY,
            city TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            split TEXT NOT NULL,
            res_m REAL NOT NULL,
            minx REAL NOT NULL,
            miny REAL NOT NULL,
            maxx REAL NOT NULL,
            maxy REAL NOT NULL,
            fg_ratio REAL NOT NULL,
            class_hist_json TEXT NOT NULL,
            img_rel TEXT NOT NULL,
            mask_rel TEXT NOT NULL,
            boundary_rel TEXT NOT NULL,
            status TEXT NOT NULL,
            setback_rel TEXT NOT NULL DEFAULT '',
            has_setback_gt INTEGER NOT NULL DEFAULT 0,
            setback_hist_json TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(tiles)").fetchall()}
    if "setback_rel" not in cols:
        conn.execute("ALTER TABLE tiles ADD COLUMN setback_rel TEXT NOT NULL DEFAULT ''")
    if "has_setback_gt" not in cols:
        conn.execute("ALTER TABLE tiles ADD COLUMN has_setback_gt INTEGER NOT NULL DEFAULT 0")
    if "setback_hist_json" not in cols:
        conn.execute("ALTER TABLE tiles ADD COLUMN setback_hist_json TEXT NOT NULL DEFAULT '{}'")
    conn.commit()
    return conn


def harvest_cities(
    project_dir: Path,
    cities_filter: Optional[Sequence[str]] = None,
    target_per_city: int = 1000,
    city_targets: Optional[Dict[str, int]] = None,
    held_out_target: int = 400,
    tile_px: int = 1024,
    workers: int = 8,
    max_vector_features: int = 20_000,
    wms_rgb_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    registry = load_registry(project_dir / "data/sources_registry.json")
    cache_dir = project_dir / "data/vector_cache"
    tiles_root = project_dir / "data/tiles"
    db_path = project_dir / "data/harvest_manifest.sqlite"
    conn = init_manifest_db(db_path)

    existing_ids = {row[0] for row in conn.execute("SELECT tile_id FROM tiles").fetchall()}
    held_out = {c["city"] for c in registry["cities"] if c.get("role") == "held_out_cross_city_test"}

    selected_cities = [
        c for c in registry["cities"]
        if c.get("live_verified") and c.get("vector_protocol") in {"arcgis_rest", "wfs_geojson"}
        and (not cities_filter or c["city"].lower() in {x.lower() for x in cities_filter})
    ]

    for city_cfg in selected_cities:
        city = city_cfg["city"]
        if city_targets and city in city_targets:
            city_target = int(city_targets[city])
        else:
            city_target = held_out_target if city in held_out else target_per_city
        city_has_stb = bool(city_cfg.get("has_setback_gt", False))

        cur_ok = conn.execute("SELECT COUNT(*) FROM tiles WHERE city=? AND status='ok'", (city,)).fetchone()[0]
        if cur_ok >= city_target:
            print(f"[{city}] already has {cur_ok} >= {city_target} tiles, skipping harvest.", flush=True)
            continue

        print(f"\n=== Harvesting {city} (current={cur_ok}, target={city_target}, setback_gt={city_has_stb}) ===", flush=True)
        zones = fetch_city_zones(city_cfg, cache_dir, max_features=max_vector_features)
        setbacks = fetch_city_setbacks(city_cfg, cache_dir) if city_has_stb else []
        annotated_plans = find_setback_annotated_plans(zones, setbacks) if (city_has_stb and setbacks) else set()
        print(
            f"[{city}] loaded {len(zones)} zones + {len(setbacks)} setbacks "
            f"(annotated plans: {len(annotated_plans)})",
            flush=True,
        )
        if not zones:
            continue

        tree = STRtree([z.geom for z in zones])
        stb_tree = STRtree([s.geom for s in setbacks]) if (city_has_stb and setbacks) else None
        candidates = generate_candidate_tiles(
            zones,
            city=city,
            resolutions_m=(0.25, 0.50),
            tile_px=tile_px,
            max_tiles_per_plan=40,
            held_out_cities=held_out,
        )
        pending = [c for c in candidates if c["tile_id"] not in existing_ids]

        # Stratified per-split quotas: ensure val (~15%) and test (~15%) are always well-populated
        if city in held_out:
            split_quotas = {"test": city_target}
        else:
            q_val = max(40, int(round(city_target * 0.15)))
            q_test = max(40, int(round(city_target * 0.15)))
            q_train = city_target - q_val - q_test
            split_quotas = {"train": q_train, "val": q_val, "test": q_test}

        split_cur: Dict[str, int] = {}
        for sp in ("train", "val", "test"):
            split_cur[sp] = conn.execute(
                "SELECT COUNT(*) FROM tiles WHERE city=? AND split=? AND status='ok'", (city, sp)
            ).fetchone()[0]

        # Interleave pending candidates across splits & plans for high plan diversity
        by_sp: Dict[str, List[Dict[str, Any]]] = {"val": [], "test": [], "train": []}
        for c in pending:
            by_sp.setdefault(c["split"], []).append(c)

        ordered_pending: List[Dict[str, Any]] = []
        # Process val & test first (so their quotas are guaranteed filled), then train!
        for sp in ("val", "test", "train"):
            if sp not in split_quotas:
                continue
            sp_cands = by_sp.get(sp, [])
            # Spread across all plans in round-robin order so many plans contribute
            per_plan: Dict[str, List[Dict[str, Any]]] = {}
            for c in sp_cands:
                per_plan.setdefault(c["plan_id"], []).append(c)
            rr: List[Dict[str, Any]] = []
            plan_lists = list(per_plan.values())
            idx_k = 0
            while True:
                added = False
                for pl in plan_lists:
                    if idx_k < len(pl):
                        rr.append(pl[idx_k])
                        added = True
                if not added:
                    break
                idx_k += 1
            need_sp = max(0, split_quotas[sp] - split_cur.get(sp, 0))
            ordered_pending.extend(rr[: int(need_sp * 1.55) + 45])

        print(
            f"[{city}] clean leak-free candidates={len(candidates)} "
            f"(val={len(by_sp['val'])}, test={len(by_sp['test'])}, train={len(by_sp['train'])}) | queued={len(ordered_pending)}",
            flush=True,
        )

        # Pre-gather vector features per work item
        work_items = []
        for cand in ordered_pending:
            bx: BBox2180 = cand["bbox"]
            qbox = bx.to_shapely()
            feats = []
            for idx in tree.query(qbox):
                z = zones[int(idx)]
                if z.geom.intersects(qbox):
                    feats.append((z.geom, z.class_id))
            stb_feats = []
            if city_has_stb and stb_tree is not None:
                for sidx in stb_tree.query(qbox):
                    sf = setbacks[int(sidx)]
                    if sf.geom.intersects(qbox):
                        stb_feats.append((sf.geom, sf.setback_class))
            # F12: Per-plan setback GT flag (True if tile has setback lines OR all touching plans have digitized setbacks)
            t_plans = cand.get("touching_plans") or [cand["plan_id"]]
            tile_has_stb = bool(
                city_has_stb and (len(stb_feats) > 0 or (annotated_plans and all(p in annotated_plans for p in t_plans)))
            )
            work_items.append((cand, feats, stb_feats, tile_has_stb))

        wms_url = city_cfg["wms_url"]
        wms_layers = city_cfg["wms_layers"]
        wms_ver = city_cfg.get("wms_version", "1.1.1")
        axis_order = city_cfg.get("wms_axis_order", "xy")
        stop_event = threading.Event()
        split_done = {sp: (split_cur.get(sp, 0) >= q) for sp, q in split_quotas.items()}
        split_lock = threading.Lock()

        def process_one(item: Tuple[Dict[str, Any], List[Any], List[Any], bool]) -> Optional[Dict[str, Any]]:
            cand, feats, stb_feats, tile_has_stb = item
            sp = cand["split"]
            if stop_event.is_set():
                return None
            with split_lock:
                if split_done.get(sp, True):
                    return None

            bx: BBox2180 = cand["bbox"]
            rgb: Optional[np.ndarray] = None

            # Reuse previously fetched WMS RGB tile if exact (city, res, minx, miny) exists in cache!
            if wms_rgb_cache_dir is not None:
                cache_jpg = wms_rgb_cache_dir / f"{city.lower()}_r{int(round(cand['res_m']*100))}_{int(round(bx.minx))}_{int(round(bx.miny))}.jpg"
                if cache_jpg.exists():
                    try:
                        rgb = np.asarray(Image.open(cache_jpg).convert("RGB"), dtype=np.uint8)
                        if rgb.shape != (tile_px, tile_px, 3):
                            rgb = None
                    except Exception:
                        rgb = None

            if rgb is None:
                with httpx.Client(timeout=httpx.Timeout(22.0, connect=8.0), verify=False) as client:
                    rgb = fetch_wms_tile(
                        client, wms_url, wms_layers, bx, width=tile_px, height=tile_px,
                        wms_version=wms_ver, axis_order=axis_order,
                    )

            if rgb is None or not is_informative_raster(rgb):
                return {"status": "skip_blank_wms", "cand": cand, "fg_ratio": 0.0, "has_stb": tile_has_stb}

            mask, boundary = rasterize_zones(feats, bx, width=tile_px, height=tile_px, boundary_px=3)
            fg_ratio = float(np.mean((mask > 0) & (mask != IGNORE_INDEX)))
            if fg_ratio < 0.04:
                return {"status": "skip_low_fg", "cand": cand, "fg_ratio": fg_ratio, "has_stb": tile_has_stb}

            stb_mask = rasterize_setbacks(stb_feats, bx, width=tile_px, height=tile_px, line_px=4, has_setback_gt=tile_has_stb)
            hist = {str(cid): int(np.sum(mask == cid)) for cid in range(NUM_CLASSES) if np.any(mask == cid)}
            shist = {str(k): int(np.sum(stb_mask == k)) for k in (1, 2) if np.any(stb_mask == k)}
            return {
                "status": "ok",
                "cand": cand,
                "fg_ratio": fg_ratio,
                "has_stb": tile_has_stb,
                "rgb": rgb,
                "mask": mask,
                "boundary": boundary,
                "setback": stb_mask,
                "hist": hist,
                "shist": shist,
            }

        batch_rows: List[Tuple[Any, ...]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(process_one, it) for it in work_items]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                cand = res["cand"]
                sp = cand["split"]
                bx: BBox2180 = cand["bbox"]
                tid = cand["tile_id"]

                if res["status"] != "ok":
                    batch_rows.append(
                        (
                            tid, city, cand["plan_id"], sp, cand["res_m"],
                            bx.minx, bx.miny, bx.maxx, bx.maxy, res["fg_ratio"],
                            "{}", "", "", "", res["status"], "", 1 if res["has_stb"] else 0, "{}",
                        )
                    )
                    existing_ids.add(tid)
                    continue

                # F8: Main thread checks exact split quota BEFORE writing a single file to disk!
                if split_cur.get(sp, 0) >= split_quotas.get(sp, 0) or cur_ok >= city_target:
                    continue

                split_dir = tiles_root / sp / city.lower()
                split_dir.mkdir(parents=True, exist_ok=True)
                img_path = split_dir / f"{tid}_img.jpg"
                mask_path = split_dir / f"{tid}_mask.png"
                bnd_path = split_dir / f"{tid}_bnd.png"
                stb_path = split_dir / f"{tid}_setback.png"

                Image.fromarray(res["rgb"]).save(img_path, quality=92, optimize=True)
                Image.fromarray(res["mask"]).save(mask_path, optimize=True)
                Image.fromarray(res["boundary"]).save(bnd_path, optimize=True)
                Image.fromarray(res["setback"]).save(stb_path, optimize=True)

                batch_rows.append(
                    (
                        tid, city, cand["plan_id"], sp, cand["res_m"],
                        bx.minx, bx.miny, bx.maxx, bx.maxy, res["fg_ratio"],
                        json.dumps(res["hist"]),
                        str(img_path.relative_to(project_dir)),
                        str(mask_path.relative_to(project_dir)),
                        str(bnd_path.relative_to(project_dir)),
                        "ok",
                        str(stb_path.relative_to(project_dir)),
                        1 if res["has_stb"] else 0,
                        json.dumps(res["shist"]),
                    )
                )
                existing_ids.add(tid)
                cur_ok += 1
                split_cur[sp] = split_cur.get(sp, 0) + 1
                with split_lock:
                    if split_cur[sp] >= split_quotas.get(sp, 0):
                        split_done[sp] = True

                if len(batch_rows) >= 50:
                    conn.executemany(
                        "INSERT OR REPLACE INTO tiles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch_rows,
                    )
                    conn.commit()
                    batch_rows.clear()
                    print(
                        f"  [{city}] checkpoint: {cur_ok}/{city_target} ok "
                        f"(train={split_cur.get('train',0)}, val={split_cur.get('val',0)}, test={split_cur.get('test',0)})",
                        flush=True,
                    )

                if cur_ok >= city_target or all(split_done.values()):
                    stop_event.set()
                    for pending_fut in futs:
                        pending_fut.cancel()
                    break

        if batch_rows:
            conn.executemany(
                "INSERT OR REPLACE INTO tiles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                batch_rows,
            )
            conn.commit()
            batch_rows.clear()

        # If val/test had fewer available cells than 15%, top up remaining city_target from train cleanly
        if cur_ok < city_target and city not in held_out:
            rem_train = [c for c in by_sp.get("train", []) if c["tile_id"] not in existing_ids]
            rem_need = city_target - cur_ok
            if rem_train and rem_need > 0:
                print(f"  [{city}] topping up {rem_need} train tiles to hit target {city_target}...", flush=True)
                extra_items = []
                for cand in rem_train[: int(rem_need * 1.6) + 30]:
                    bx = cand["bbox"]
                    qbox = bx.to_shapely()
                    feats = [(zones[int(idx)].geom, zones[int(idx)].class_id) for idx in tree.query(qbox) if zones[int(idx)].geom.intersects(qbox)]
                    stb_feats = []
                    if city_has_stb and stb_tree is not None:
                        stb_feats = [(setbacks[int(si)].geom, setbacks[int(si)].setback_class) for si in stb_tree.query(qbox) if setbacks[int(si)].geom.intersects(qbox)]
                    t_plans = cand.get("touching_plans") or [cand["plan_id"]]
                    tile_has_stb = bool(city_has_stb and (len(stb_feats) > 0 or (annotated_plans and all(p in annotated_plans for p in t_plans))))
                    extra_items.append((cand, feats, stb_feats, tile_has_stb))
                stop_event.clear()
                split_done = {"train": False}
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = [ex.submit(process_one, it) for it in extra_items]
                    for fut in concurrent.futures.as_completed(futs):
                        res = fut.result()
                        if res is None or res["status"] != "ok":
                            continue
                        if cur_ok >= city_target:
                            stop_event.set()
                            for pf in futs:
                                pf.cancel()
                            break
                        cand = res["cand"]
                        sp = cand["split"]
                        bx = cand["bbox"]
                        tid = cand["tile_id"]
                        split_dir = tiles_root / sp / city.lower()
                        split_dir.mkdir(parents=True, exist_ok=True)
                        img_path = split_dir / f"{tid}_img.jpg"
                        mask_path = split_dir / f"{tid}_mask.png"
                        bnd_path = split_dir / f"{tid}_bnd.png"
                        stb_path = split_dir / f"{tid}_setback.png"
                        Image.fromarray(res["rgb"]).save(img_path, quality=92, optimize=True)
                        Image.fromarray(res["mask"]).save(mask_path, optimize=True)
                        Image.fromarray(res["boundary"]).save(bnd_path, optimize=True)
                        Image.fromarray(res["setback"]).save(stb_path, optimize=True)
                        batch_rows.append(
                            (
                                tid, city, cand["plan_id"], sp, cand["res_m"],
                                bx.minx, bx.miny, bx.maxx, bx.maxy, res["fg_ratio"],
                                json.dumps(res["hist"]),
                                str(img_path.relative_to(project_dir)),
                                str(mask_path.relative_to(project_dir)),
                                str(bnd_path.relative_to(project_dir)),
                                "ok",
                                str(stb_path.relative_to(project_dir)),
                                1 if res["has_stb"] else 0,
                                json.dumps(res["shist"]),
                            )
                        )
                        existing_ids.add(tid)
                        cur_ok += 1
                        split_cur[sp] = split_cur.get(sp, 0) + 1
                if batch_rows:
                    conn.executemany(
                        "INSERT OR REPLACE INTO tiles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch_rows,
                    )
                    conn.commit()
                    batch_rows.clear()

        print(
            f"[{city}] DONE: {cur_ok} ok tiles "
            f"(train={split_cur.get('train',0)}, val={split_cur.get('val',0)}, test={split_cur.get('test',0)})",
            flush=True,
        )

    stats = write_dataset_stats(project_dir, conn)
    conn.close()
    return stats


def write_dataset_stats(project_dir: Path, conn: sqlite3.Connection) -> Dict[str, Any]:
    rows = conn.execute(
        "SELECT tile_id, city, plan_id, split, res_m, minx, miny, maxx, maxy, fg_ratio, "
        "class_hist_json, has_setback_gt, setback_hist_json FROM tiles WHERE status='ok'"
    ).fetchall()
    records = [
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
    leakage = count_plan_leakage(records)
    spatial_leak = count_spatial_split_leakage(records, buffer_m=256.0)

    by_split: Dict[str, int] = {}
    by_city: Dict[str, int] = {}
    by_city_split: Dict[str, Dict[str, int]] = {}
    pixel_hist: Dict[str, int] = {CLASS_ID_TO_CODE[i]: 0 for i in range(NUM_CLASSES)}
    setback_px: Dict[str, int] = {SETBACK_ID_TO_CODE[1]: 0, SETBACK_ID_TO_CODE[2]: 0}
    tiles_with_setback_gt = 0
    tiles_with_positive_setbacks = 0
    unique_plans: set[Tuple[str, str]] = set()

    for r in rows:
        _, city, plan_id, split, _, _, _, _, _, _, hist_s, has_stb, shist_s = r
        by_split[split] = by_split.get(split, 0) + 1
        by_city[city] = by_city.get(city, 0) + 1
        by_city_split.setdefault(city, {})[split] = by_city_split.get(city, {}).get(split, 0) + 1
        unique_plans.add((city, plan_id))
        for cid_s, px in json.loads(hist_s).items():
            code = CLASS_ID_TO_CODE.get(int(cid_s))
            if code:
                pixel_hist[code] += int(px)
        if has_stb:
            tiles_with_setback_gt += 1
            sh = json.loads(shist_s or "{}")
            pos = 0
            for sid_s, px in sh.items():
                scode = SETBACK_ID_TO_CODE.get(int(sid_s))
                if scode:
                    setback_px[scode] += int(px)
                    pos += int(px)
            if pos > 0:
                tiles_with_positive_setbacks += 1

    stats = {
        "total_tiles": len(rows),
        "unique_plans": len(unique_plans),
        "plan_id_leakage_count": leakage,
        "duplicate_bbox_count": spatial_leak["duplicate_bbox_count"],
        "cross_split_overlap_count": spatial_leak["cross_split_overlap_count"],
        "train_eval_buffer_violation_count": spatial_leak["train_eval_buffer_violation_count"],
        "tiles_with_setback_gt": tiles_with_setback_gt,
        "tiles_with_positive_setbacks": tiles_with_positive_setbacks,
        "setback_pixel_counts": setback_px,
        "by_split": by_split,
        "by_city": by_city,
        "by_city_split": by_city_split,
        "pixel_counts_by_class": pixel_hist,
    }
    stats_path = project_dir / "data/dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def harvest_ood_hard_scans(project_dir: Path, tile_px: int = 1024) -> int:
    registry = load_registry(project_dir / "data/sources_registry.json")
    out_dir = project_dir / "data/ood_hard_scans"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    with httpx.Client(timeout=httpx.Timeout(25.0, connect=10.0), verify=False) as client:
        for src in registry.get("ood_hard_scan_sources", []):
            name = src["name"]
            for i, coords in enumerate(src.get("sample_bboxes_2180", [])):
                img_path = out_dir / f"{name.lower()}_{i:02d}.png"
                if img_path.exists() and img_path.stat().st_size > 5000:
                    saved += 1
                    continue
                bx = BBox2180(*coords)
                rgb = fetch_wms_tile(
                    client, src["wms_url"], src["wms_layers"], bx, width=tile_px, height=tile_px,
                    wms_version=src.get("wms_version", "1.1.1"), axis_order=src.get("wms_axis_order", "xy"),
                )
                if rgb is None or not is_informative_raster(rgb, min_nonwhite_ratio=0.02):
                    continue
                pgw_path = out_dir / f"{name.lower()}_{i:02d}.pgw"
                meta_path = out_dir / f"{name.lower()}_{i:02d}.json"
                Image.fromarray(rgb).save(img_path, optimize=True)
                px_x = bx.width_m / tile_px
                px_y = -bx.height_m / tile_px
                pgw_path.write_text(
                    f"{px_x:.6f}\n0.0\n0.0\n{px_y:.6f}\n{bx.minx + px_x/2:.3f}\n{bx.maxy + px_y/2:.3f}\n",
                    encoding="utf-8",
                )
                meta_path.write_text(
                    json.dumps(
                        {"source": name, "crs": "EPSG:2180", "bbox": [bx.minx, bx.miny, bx.maxx, bx.maxy], "width": tile_px, "height": tile_px},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                saved += 1
                print(f"  [OOD] saved {img_path.name}", flush=True)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest spatially leak-free Polish MPZP WMS+WFS tiles + setback lines")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--cities", nargs="*", default=None)
    parser.add_argument("--target-per-city", type=int, default=1000)
    parser.add_argument("--held-out-target", type=int, default=400)
    parser.add_argument("--tile-px", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--wms-rgb-cache", type=str, default=None)
    parser.add_argument("--ood-only", action="store_true")
    args = parser.parse_args()

    pdir = Path(args.project_dir).resolve()
    if args.ood_only:
        n = harvest_ood_hard_scans(pdir, tile_px=args.tile_px)
        print(f"Total OOD archival hard scans ready: {n}")
        return 0 if n > 0 else 1

    stats = harvest_cities(
        pdir,
        cities_filter=args.cities,
        target_per_city=args.target_per_city,
        held_out_target=args.held_out_target,
        tile_px=args.tile_px,
        workers=args.workers,
        wms_rgb_cache_dir=Path(args.wms_rgb_cache).resolve() if args.wms_rgb_cache else None,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
