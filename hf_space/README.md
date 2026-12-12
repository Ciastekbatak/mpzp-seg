---
title: Polish MPZP Raster-to-Vector (mpzp-seg-base v2)
emoji: 🗺️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "5.12.0"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Turn Polish MPZP zoning rasters into topological GeoJSON polygons & setback centerlines
---

# `mpzp-seg-base` v2 — Live Polish MPZP Raster-to-Vector Demo

Upload any Polish local zoning plan (*rysunek MPZP*) or click one of the real municipal examples below to extract:
- **12 Canonical Polish Zoning Classes** (`MN`, `MW`, `MN_U`, `U`, `P_U`, `KD`, `ZP_ZL`, `R`, `WS`, `IT`, `OTHER`, `BG`)
- **Instance-separated, zero-gap topological GeoJSON polygons** (`watershed` + `shapely.coverage_simplify`)
- **Centerline Building Setback Lines** (*nieprzekraczalne / obowiązujące linie zabudowy* — `LZN` / `LZO`)
