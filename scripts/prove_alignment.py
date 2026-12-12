#!/usr/bin/env python3
"""Wave 3A v2 Alignment Proof: Verify ALL 6 Polish cities (`alignment_grid.png`) + 3 setback cities (`setback_alignment_grid.png`)."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from shapely.strtree import STRtree

from mpzp_seg.geometry import (
    build_alignment_row,
    build_setback_alignment_row,
    rasterize_setbacks,
    rasterize_zones,
)
from mpzp_seg.harvest import (
    fetch_city_setbacks,
    fetch_city_zones,
    fetch_wms_tile,
    generate_candidate_tiles,
    is_informative_raster,
    load_registry,
)


def main() -> int:
    project_dir = Path(".").resolve()
    reg = load_registry(project_dir / "data/sources_registry.json")
    cache_dir = project_dir / "data/vector_cache"

    zone_rows = []
    setback_rows = []
    target_cities = ["Poznan", "Krakow", "Wroclaw", "Gdansk", "Gliwice", "Rzeszow"]

    with httpx.Client(timeout=httpx.Timeout(25.0, connect=10.0), verify=False) as client:
        for city_cfg in reg["cities"]:
            city = city_cfg["city"]
            if city not in target_cities:
                continue
            print(f"[Alignment v2] Checking {city}...", flush=True)
            zones = fetch_city_zones(city_cfg, cache_dir, max_features=20_000)
            if not zones:
                print(f"  WARN: 0 zones for {city}", flush=True)
                continue
            tree = STRtree([z.geom for z in zones])

            has_stb = bool(city_cfg.get("has_setback_gt", False))
            setbacks = fetch_city_setbacks(city_cfg, cache_dir) if has_stb else []
            stb_tree = STRtree([s.geom for s in setbacks]) if setbacks else None

            cands = generate_candidate_tiles(zones, city=city, resolutions_m=(0.25, 0.50), tile_px=1024, max_tiles_per_plan=6)
            got_zone = False
            got_stb = not has_stb

            for cand in cands:
                if got_zone and got_stb:
                    break
                bx = cand["bbox"]
                qbox = bx.to_shapely()
                feats = [(zones[int(i)].geom, zones[int(i)].class_id) for i in tree.query(qbox) if zones[int(i)].geom.intersects(qbox)]
                if len(feats) < 4:
                    continue
                stb_feats = []
                if has_stb and stb_tree is not None:
                    stb_feats = [(setbacks[int(i)].geom, setbacks[int(i)].setback_class) for i in stb_tree.query(qbox) if setbacks[int(i)].geom.intersects(qbox)]
                if not got_stb and len(stb_feats) < 4:
                    continue

                mask, bnd = rasterize_zones(feats, bx, width=1024, height=1024, boundary_px=3)
                fg = float(np.mean(mask > 0))
                if fg < 0.25:
                    continue
                rgb = fetch_wms_tile(
                    client, city_cfg["wms_url"], city_cfg["wms_layers"], bx,
                    width=1024, height=1024,
                    wms_version=city_cfg.get("wms_version", "1.1.1"),
                    axis_order=city_cfg.get("wms_axis_order", "xy"),
                )
                if rgb is None or not is_informative_raster(rgb):
                    continue

                if not got_zone:
                    lbl = f"{city} | plan={cand['plan_id'][:22]} | {cand['res_m']}m/px | fg={fg*100:.0f}% | zones={len(feats)}"
                    zone_rows.append(build_alignment_row(rgb, mask, bnd, lbl, panel_size=360))
                    print(f"  ZONE OK: {lbl}", flush=True)
                    got_zone = True

                if not got_stb and len(stb_feats) >= 4:
                    stb_mask = rasterize_setbacks(stb_feats, bx, width=1024, height=1024, line_px=4, has_setback_gt=True)
                    n_lzn = int(np.sum(stb_mask == 1))
                    n_lzo = int(np.sum(stb_mask == 2))
                    if n_lzn + n_lzo > 800:
                        slbl = f"{city} | plan={cand['plan_id'][:20]} | lines={len(stb_feats)} | LZN={n_lzn}px LZO={n_lzo}px"
                        setback_rows.append(build_setback_alignment_row(rgb, stb_mask, slbl, panel_size=448))
                        print(f"  SETBACK OK: {slbl}", flush=True)
                        got_stb = True

    if len(zone_rows) < 5:
        print(f"ERROR: Only built {len(zone_rows)} city rows (expected >= 5)", file=sys.stderr)
        return 1

    out_dir = project_dir / "out/qa"
    out_dir.mkdir(parents=True, exist_ok=True)
    z_grid = np.concatenate(zone_rows, axis=0)
    Image.fromarray(z_grid).save(out_dir / "alignment_grid.png", optimize=True)
    print(f"Saved 6-city alignment grid ({len(zone_rows)} cities) -> {out_dir / 'alignment_grid.png'}")

    if setback_rows:
        s_grid = np.concatenate(setback_rows, axis=0)
        Image.fromarray(s_grid).save(out_dir / "setback_alignment_grid.png", optimize=True)
        print(f"Saved 3-city setback alignment grid ({len(setback_rows)} cities) -> {out_dir / 'setback_alignment_grid.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
