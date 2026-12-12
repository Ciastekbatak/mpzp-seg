"""EPSG:2180 spatial math, WMS bbox formatting, WFS/ArcGIS polygon & setback-line rasterization & leakage-free spatial splits.

Key invariants:
- Stratified 2048m x 2048m spatial-block splitting per city + STRtree spatial leakage verifier
  (`count_spatial_split_leakage`) asserting 0 duplicate bboxes and 0 cross-split bbox overlaps.
- `rasterize_zones` preserves `IGNORE_INDEX (255)` in-plan polygons (both in `class_mask` and
  `inst_shapes`) so unparseable/BRAK DANYCH zones are ignored rather than mislabeled as BG (0).
- `rasterize_setbacks` uses sub-pixel fixed-point coordinates (`shift=4`, `(inv_tf@pt - 0.5)*16`)
  eliminating systematic -0.5 px int32 truncation bias.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

import cv2
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import Affine, from_bounds
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box, shape
from shapely.strtree import STRtree
from shapely.validation import make_valid

from mpzp_seg.taxonomy import CLASS_COLORS_RGB, IGNORE_INDEX, SETBACK_COLORS_RGB

POLAND_X_MIN, POLAND_X_MAX = 140_000.0, 890_000.0
POLAND_Y_MIN, POLAND_Y_MAX = 110_000.0, 810_000.0


@dataclass(frozen=True)
class BBox2180:
    """Metric bounding box in EPSG:2180 (PUWG 1992): X = Easting, Y = Northing."""

    minx: float
    miny: float
    maxx: float
    maxy: float

    def __post_init__(self) -> None:
        if self.maxx <= self.minx or self.maxy <= self.miny:
            raise ValueError(f"Degenerate BBox2180: {self}")

    @property
    def width_m(self) -> float:
        return self.maxx - self.minx

    @property
    def height_m(self) -> float:
        return self.maxy - self.miny

    def is_in_poland(self) -> bool:
        return (
            POLAND_X_MIN <= self.minx < self.maxx <= POLAND_X_MAX
            and POLAND_Y_MIN <= self.miny < self.maxy <= POLAND_Y_MAX
        )

    def to_wms_bbox_str(self, axis_order: str = "xy") -> str:
        if axis_order == "xy":
            return f"{self.minx:.3f},{self.miny:.3f},{self.maxx:.3f},{self.maxy:.3f}"
        if axis_order == "yx":
            return f"{self.miny:.3f},{self.minx:.3f},{self.maxy:.3f},{self.maxx:.3f}"
        raise ValueError(f"Invalid axis_order: {axis_order!r}; expected 'xy' or 'yx'")

    def to_arcgis_envelope(self) -> str:
        return f"{self.minx:.3f},{self.miny:.3f},{self.maxx:.3f},{self.maxy:.3f}"

    def to_affine(self, width: int, height: int) -> Affine:
        return from_bounds(self.minx, self.miny, self.maxx, self.maxy, width, height)

    def to_shapely(self) -> Polygon:
        return box(self.minx, self.miny, self.maxx, self.maxy)

    def pixel_to_world(self, col: float, row: float, width: int, height: int) -> Tuple[float, float]:
        tf = self.to_affine(width, height)
        x, y = tf @ (col, row)
        return float(x), float(y)

    def world_to_pixel(self, x: float, y: float, width: int, height: int) -> Tuple[float, float]:
        tf = ~self.to_affine(width, height)
        col, row = tf @ (x, y)
        return float(col), float(row)


def parse_polygon_geometry(geom_obj: Dict[str, Any]) -> Polygon | MultiPolygon | None:
    """Convert either GeoJSON geometry or ArcGIS JSON (`rings`) into a valid Shapely polygon."""
    if not geom_obj:
        return None
    geom = None
    if "type" in geom_obj and "coordinates" in geom_obj:
        geom = shape(geom_obj)
    elif "rings" in geom_obj and geom_obj["rings"]:
        rings = geom_obj["rings"]
        shells: List[Polygon] = []
        holes: List[List[Tuple[float, float]]] = []
        for ring in rings:
            if len(ring) < 4:
                continue
            pts = [(float(p[0]), float(p[1])) for p in ring]
            area2 = sum(
                pts[i][0] * pts[i + 1][1] - pts[i + 1][0] * pts[i][1]
                for i in range(len(pts) - 1)
            )
            if area2 < 0 or not shells:
                shells.append(Polygon(pts))
            else:
                holes.append(pts)
        if not shells:
            return None
        if not holes:
            geom = shells[0] if len(shells) == 1 else MultiPolygon(shells)
        else:
            built: List[Polygon] = []
            for sh in shells:
                sh_holes = [h for h in holes if sh.contains(Polygon(h).representative_point())]
                built.append(Polygon(sh.exterior.coords, sh_holes))
            geom = built[0] if len(built) == 1 else MultiPolygon(built)
    else:
        return None

    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
        if not polys:
            return None
        flat: List[Polygon] = []
        for p in polys:
            if isinstance(p, Polygon):
                flat.append(p)
            else:
                flat.extend(list(p.geoms))
        return flat[0] if len(flat) == 1 else MultiPolygon(flat)
    return None


def parse_line_geometry(geom_obj: Dict[str, Any]) -> LineString | MultiLineString | None:
    """Convert ArcGIS polyline (`paths`) or GeoJSON LineString/MultiLineString into Shapely."""
    if not geom_obj:
        return None
    geom = None
    if "type" in geom_obj and "coordinates" in geom_obj:
        geom = shape(geom_obj)
    elif "paths" in geom_obj and geom_obj["paths"]:
        lines: List[LineString] = []
        for path in geom_obj["paths"]:
            if len(path) >= 2:
                pts = [(float(p[0]), float(p[1])) for p in path]
                ls = LineString(pts)
                if not ls.is_empty and ls.length > 0.1:
                    lines.append(ls)
        if not lines:
            return None
        geom = lines[0] if len(lines) == 1 else MultiLineString(lines)
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, (LineString, MultiLineString)):
        return geom
    return None


def rasterize_zones(
    features: Sequence[Tuple[Polygon | MultiPolygon, int]],
    bbox: BBox2180,
    width: int = 1024,
    height: int = 1024,
    boundary_px: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize EPSG:2180 zoning polygons into `(class_mask, boundary_mask)`.

    F11 fix: `IGNORE_INDEX (255)` polygons are preserved and burned with `255` in `class_mask`
    (respecting area order) and included in `inst_shapes` so their borders supervise boundaries
    without corrupting `BG (0)`!
    """
    tf = bbox.to_affine(width, height)
    clip_box = bbox.to_shapely()

    clipped: List[Tuple[Polygon | MultiPolygon, int, float]] = []
    for geom, cid in features:
        if geom is None or geom.is_empty:
            continue
        inter = geom.intersection(clip_box)
        if inter.is_empty:
            continue
        area = float(inter.area)
        if area <= 0.0:
            continue
        clipped.append((inter, int(cid), area))

    if not clipped:
        return (
            np.zeros((height, width), dtype=np.uint8),
            np.zeros((height, width), dtype=np.uint8),
        )

    clipped.sort(key=lambda item: item[2], reverse=True)
    class_shapes = [(g, cid) for g, cid, _ in clipped]
    inst_shapes = [(g, idx + 1) for idx, (g, _, _) in enumerate(clipped)]

    class_mask = rasterize(
        class_shapes,
        out_shape=(height, width),
        transform=tf,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )

    inst_mask = rasterize(
        inst_shapes,
        out_shape=(height, width),
        transform=tf,
        fill=0,
        dtype=np.int32,
        all_touched=False,
    )

    edge = np.zeros((height, width), dtype=np.uint8)
    edge[:-1, :] |= (inst_mask[:-1, :] != inst_mask[1:, :]).astype(np.uint8)
    edge[:, :-1] |= (inst_mask[:, :-1] != inst_mask[:, 1:]).astype(np.uint8)
    fg_neighbor = np.zeros((height, width), dtype=bool)
    fg_neighbor |= inst_mask > 0
    fg_neighbor[:-1, :] |= inst_mask[1:, :] > 0
    fg_neighbor[:, :-1] |= inst_mask[:, 1:] > 0
    edge = (edge & fg_neighbor.astype(np.uint8)) * 255

    if boundary_px > 1:
        k = max(1, int(boundary_px))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        boundary_mask = cv2.dilate(edge, kernel, iterations=1)
    else:
        boundary_mask = edge

    return class_mask, boundary_mask


def rasterize_setbacks(
    lines: Sequence[Tuple[LineString | MultiLineString, int]],
    bbox: BBox2180,
    width: int = 1024,
    height: int = 1024,
    line_px: int = 4,
    has_setback_gt: bool = True,
) -> np.ndarray:
    """Rasterize EPSG:2180 building setback lines (`nieprzekraczalna=1`, `obowiazujaca=2`).

    F17 fix: Uses sub-pixel fixed-point coordinates (`shift=4`, `(inv_tf@pt - 0.5)*16`) so line
    centers align to pixel centers within 1/16 px instead of int32 floor truncation (-0.5 px bias).
    When `has_setback_gt=False`, returns `IGNORE_INDEX (255)` everywhere for partially supervised loss.
    """
    if not has_setback_gt:
        return np.full((height, width), IGNORE_INDEX, dtype=np.uint8)

    out = np.zeros((height, width), dtype=np.uint8)
    if not lines:
        return out

    clip_box = bbox.to_shapely()
    inv_tf = ~bbox.to_affine(width, height)
    shift = 4
    scale = float(1 << shift)

    for target_cls in (1, 2):
        for geom, cid in lines:
            if cid != target_cls or geom is None or geom.is_empty:
                continue
            inter = geom.intersection(clip_box)
            if inter.is_empty:
                continue
            parts: List[LineString] = []
            if isinstance(inter, LineString):
                parts = [inter]
            elif isinstance(inter, MultiLineString):
                parts = list(inter.geoms)
            elif hasattr(inter, "geoms"):
                parts = [g for g in inter.geoms if isinstance(g, LineString)]
            for ls in parts:
                coords = list(ls.coords)
                if len(coords) < 2:
                    continue
                pts_f = np.array([inv_tf @ (float(x), float(y)) for x, y in coords], dtype=np.float64)
                # Affine pixel center of (col=0, row=0) is (0.5, 0.5); OpenCV integer (0, 0) is pixel center
                px_pts = np.round((pts_f - 0.5) * scale).astype(np.int32)
                cv2.polylines(
                    out,
                    [px_pts],
                    isClosed=False,
                    color=int(target_cls),
                    thickness=max(1, int(line_px)),
                    shift=shift,
                )

    return out


def spatial_block_id(x: float, y: float, block_m: float = 2048.0) -> Tuple[int, int]:
    """Map EPSG:2180 point `(x, y)` to a coarse spatial grid block index (`2048m` = exact multiple of 256m & 512m)."""
    return int(math.floor(x / block_m)), int(math.floor(y / block_m))


def assign_city_spatial_splits(
    city: str,
    block_ids: Sequence[Tuple[int, int]],
    held_out_cities: Set[str] | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: str = "pl-mpzp-bench-v2",
) -> Dict[Tuple[int, int], str]:
    """Deterministically stratify spatial blocks per city into train/val/test (fixes F1 & F23)."""
    unique_blocks = sorted(set(block_ids))
    held = {c.lower() for c in (held_out_cities or set())}
    if city.lower() in held:
        return {b: "test" for b in unique_blocks}

    def _rank(b: Tuple[int, int]) -> str:
        key = f"{seed}:{city.lower()}:{b[0]}:{b[1]}".encode("utf-8")
        return hashlib.sha256(key).hexdigest()

    ranked = sorted(unique_blocks, key=_rank)
    n = len(ranked)
    n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    if n_test + n_val >= n and n >= 3:
        n_test = 1
        n_val = 1

    out: Dict[Tuple[int, int], str] = {}
    for i, b in enumerate(ranked):
        if i < n_test:
            out[b] = "test"
        elif i < n_test + n_val:
            out[b] = "val"
        else:
            out[b] = "train"
    return out


def assign_plan_split(
    city: str,
    plan_id: str,
    held_out_cities: Set[str] | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: str = "pl-mpzp-bench-v1",
) -> str:
    """Deterministically assign a `(city, plan_id)` to `'train' | 'val' | 'test'` with ZERO plan leakage."""
    held = {c.lower() for c in (held_out_cities or set())}
    if city.lower() in held:
        return "test"
    key = f"{seed}:{city.lower()}:{str(plan_id).strip().lower()}".encode("utf-8")
    bucket = int(hashlib.sha256(key).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


def count_plan_leakage(records: Iterable[Dict[str, Any]]) -> int:
    """Return number of `(city, plan_id)` pairs appearing in more than one split (MUST be 0)."""
    plan_splits: Dict[Tuple[str, str], Set[str]] = {}
    for rec in records:
        key = (str(rec["city"]).lower(), str(rec["plan_id"]).strip().lower())
        plan_splits.setdefault(key, set()).add(str(rec["split"]).lower())
    return sum(1 for splits in plan_splits.values() if len(splits) > 1)


def count_spatial_split_leakage(
    records: Sequence[Dict[str, Any]],
    buffer_m: float = 0.0,
) -> Dict[str, int]:
    """Verify ZERO duplicate bboxes and ZERO cross-split spatial overlaps."""
    seen_cells: Dict[Tuple[str, float, int, int], int] = {}
    by_city: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        city = str(rec["city"]).lower()
        key = (city, round(float(rec.get("res_m", 0.0)), 4), int(round(float(rec["minx"]))), int(round(float(rec["miny"]))))
        seen_cells[key] = seen_cells.get(key, 0) + 1
        by_city.setdefault(city, []).append(rec)

    dup_count = sum(c - 1 for c in seen_cells.values() if c > 1)
    overlap_pairs = 0
    buffer_violations = 0

    for city, recs in by_city.items():
        if len(recs) < 2:
            continue
        geoms = [box(float(r["minx"]), float(r["miny"]), float(r["maxx"]), float(r["maxy"])) for r in recs]
        splits = [str(r["split"]).lower() for r in recs]
        tree = STRtree(geoms)

        for i, (g, s) in enumerate(zip(geoms, splits)):
            for j in tree.query(g):
                j_int = int(j)
                if j_int <= i or splits[j_int] == s:
                    continue
                if g.intersection(geoms[j_int]).area > 1e-3:
                    overlap_pairs += 1

            if buffer_m > 0.0 and s == "train":
                g_buf = box(g.bounds[0] - buffer_m, g.bounds[1] - buffer_m, g.bounds[2] + buffer_m, g.bounds[3] + buffer_m)
                for j in tree.query(g_buf):
                    j_int = int(j)
                    if splits[j_int] in ("val", "test") and g_buf.intersection(geoms[j_int]).area > 1e-3:
                        buffer_violations += 1
                        break

    return {
        "duplicate_bbox_count": dup_count,
        "cross_split_overlap_count": overlap_pairs,
        "train_eval_buffer_violation_count": buffer_violations,
    }


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    for cid, color in CLASS_COLORS_RGB.items():
        rgb[mask == cid] = color
    rgb[mask == IGNORE_INDEX] = (40, 40, 40)
    return rgb


def build_alignment_row(
    raster_rgb: np.ndarray,
    class_mask: np.ndarray,
    boundary_mask: np.ndarray,
    label: str,
    panel_size: int = 384,
) -> np.ndarray:
    r_small = cv2.resize(raster_rgb, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    m_small = cv2.resize(class_mask, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST)
    b_small = cv2.resize(boundary_mask, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST)

    mask_rgb = colorize_mask(m_small)
    overlay = cv2.addWeighted(r_small, 0.55, mask_rgb, 0.45, 0)
    overlay[b_small > 127] = (255, 0, 128)
    bound_rgb = np.stack([b_small, b_small, b_small], axis=-1)

    row = np.concatenate([r_small, mask_rgb, overlay, bound_rgb], axis=1)
    header = np.full((34, row.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(
        header,
        f"{label}   |   1: WMS Raster   |   2: WFS Class Mask   |   3: 50% Overlay + Magenta Edges   |   4: Boundary Target",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([header, row], axis=0)


def build_setback_alignment_row(
    raster_rgb: np.ndarray,
    setback_mask: np.ndarray,
    label: str,
    panel_size: int = 448,
) -> np.ndarray:
    r_s = cv2.resize(raster_rgb, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    s_s = cv2.resize(setback_mask, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST)

    mask_rgb = np.zeros((panel_size, panel_size, 3), dtype=np.uint8)
    mask_rgb[s_s == 1] = SETBACK_COLORS_RGB[1]
    mask_rgb[s_s == 2] = SETBACK_COLORS_RGB[2]
    mask_rgb[s_s == IGNORE_INDEX] = (60, 60, 60)

    overlay = r_s.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    lzn_vis = cv2.dilate((s_s == 1).astype(np.uint8), k) > 0
    lzo_vis = cv2.dilate((s_s == 2).astype(np.uint8), k) > 0
    overlay[lzn_vis] = SETBACK_COLORS_RGB[1]
    overlay[lzo_vis] = SETBACK_COLORS_RGB[2]

    row = np.concatenate([r_s, overlay, mask_rgb], axis=1)
    hdr = np.full((32, row.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(
        hdr,
        f"{label}  |  1: WMS Raster  |  2: Overlay (Cyan=Nieprzekraczalna LZN, Gold=Obowiazujaca LZO)  |  3: Setback GT",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([hdr, row], axis=0)
