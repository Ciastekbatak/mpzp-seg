"""Formal property tests for EPSG:2180 geometry math, rasterization & zero plan-ID split leakage."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from mpzp_seg.geometry import (
    BBox2180,
    assign_plan_split,
    count_plan_leakage,
    parse_polygon_geometry,
    rasterize_zones,
)


def test_bbox_pixel_world_roundtrip_submillimeter() -> None:
    bbox = BBox2180(358000.0, 504000.0, 358512.0, 504512.0)
    assert bbox.is_in_poland()
    for col, row in [(0, 0), (512, 512), (1024, 1024), (123.5, 876.25)]:
        wx, wy = bbox.pixel_to_world(col, row, 1024, 1024)
        c2, r2 = bbox.world_to_pixel(wx, wy, 1024, 1024)
        assert abs(c2 - col) < 1e-6
        assert abs(r2 - row) < 1e-6


def test_wms_axis_order_xy_vs_yx() -> None:
    bbox = BBox2180(358000.0, 504000.0, 358512.0, 504512.0)
    assert bbox.to_wms_bbox_str("xy") == "358000.000,504000.000,358512.000,504512.000"
    assert bbox.to_wms_bbox_str("yx") == "504000.000,358000.000,504512.000,358512.000"
    with pytest.raises(ValueError):
        bbox.to_wms_bbox_str("invalid")


def test_rasterize_adjacent_same_class_produces_boundary() -> None:
    """Invariant: two adjacent `MN` zones (`1.MN` and `2.MN`) MUST still emit a boundary edge between them."""
    bbox = BBox2180(358000.0, 504000.0, 358256.0, 504256.0)
    left = box(358000.0, 504000.0, 358128.0, 504256.0)
    right = box(358128.0, 504000.0, 358256.0, 504256.0)
    mask, boundary = rasterize_zones([(left, 1), (right, 1)], bbox, width=256, height=256, boundary_px=3)
    assert mask.shape == (256, 256)
    assert np.all(mask == 1)
    # Vertical 3px seam at cols 126..128 MUST be marked as boundary == 255
    seam = boundary[:, 126:129]
    assert np.mean(seam == 255) == 1.0


def test_arcgis_rings_parser_valid_polygon() -> None:
    ring = [[358000, 504000], [358000, 504100], [358100, 504100], [358100, 504000], [358000, 504000]]
    poly = parse_polygon_geometry({"rings": [ring]})
    assert poly is not None
    assert poly.is_valid
    assert abs(poly.area - 10_000.0) < 1e-3


def test_zero_plan_id_leakage_and_held_out_city() -> None:
    records = []
    for city in ["Poznan", "Krakow", "Wroclaw", "Gdansk", "Bialystok"]:
        for p in range(40):
            plan_id = f"PLAN_{p:03d}"
            split = assign_plan_split(city, plan_id, held_out_cities={"Bialystok"})
            for tile_idx in range(3):
                records.append({"city": city, "plan_id": plan_id, "tile": tile_idx, "split": split})
    assert count_plan_leakage(records) == 0
    # Held-out city Bialystok MUST be 100% test
    bialystok_splits = {r["split"] for r in records if r["city"] == "Bialystok"}
    assert bialystok_splits == {"test"}
    # Non-held-out cities MUST populate all 3 splits
    other_splits = {r["split"] for r in records if r["city"] != "Bialystok"}
    assert other_splits == {"train", "val", "test"}


def test_leakage_detector_catches_leak() -> None:
    leaky = [
        {"city": "Krakow", "plan_id": "PYCHOWICE", "split": "train"},
        {"city": "Krakow", "plan_id": "PYCHOWICE", "split": "val"},
    ]
    assert count_plan_leakage(leaky) == 1
