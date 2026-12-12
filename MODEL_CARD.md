---
license: apache-2.0
language:
  - pl
  - en
library_name: pytorch
pipeline_tag: image-segmentation
tags:
  - geospatial
  - gis
  - poland
  - mpzp
  - urban-planning
  - segformer
  - safetensors
  - geojson
  - proptech
metrics:
  - mean_iou
  - f1
---

# Model Card: `mpzp-seg-base` (v2 Tri-Head)

## Model Overview
- **Model Name:** `mpzp-seg-base` (v2 Tri-Head)
- **Format:** `mpzp-seg-base.safetensors` (~248 MB, EMA weights, `fp32` / `bf16`-trained)
- **Task:** Multi-task zoning segmentation, inter-polygon boundary detection, and building setback centerline extraction (*nieprzekraczalne* / *obowiązujące linie zabudowy*) for Polish MPZP rasters -> topological GeoJSON (`Polygon` + `LineString`).
- **Architecture:** Tri-Head `SegFormer-B4` (`mit_b4` encoder, `62.0M` parameters, fused PyTorch SDPA attention, `256`-ch decoder + `H/2` RGB detail skip, Apache-2.0):
  1. `zone_logits` (`12` canonical Polish zoning classes: `BG, MN, MW, MN_U, U, P_U, KD, ZP_ZL, R, WS, IT, OTHER`)
  2. `boundary_logits` (`1` channel inter-polygon dividing borders)
  3. `setback_logits` (`3` classes: `0=NONE`, `1=NIEPRZEKRACZALNA / LZN`, `2=OBOWIAZUJACA / LZO`)
- **License:** Apache-2.0.

## Measured Evaluation (`PL-MPZP-Bench v2` — `1,090` Held-Out Tiles, `1024px`)

Trained on `3,268` tiles (`512px → 1024px` progressive schedule on NVIDIA A100-40GB BF16, EMA decay `0.995`), validated on `642` tiles, and evaluated on `1,090` strictly isolated test tiles (`>= 512.0 m` spatial buffer from all training tiles, `0` duplicate bboxes, `0` cross-split overlaps, `0` shared `plan_id`s):

- **Overall Foreground mIoU (6 cities):** **`61.86%`**
- **Boundary Edge F1 (`3 px`):** **`80.49%`**
- **Building Setback Line F1 (`LZN / LZO`, `4 px` exact-pixel):** **`51.10%`**

| City | Role | Test Tiles | Foreground mIoU |
|---|---|---:|---:|
| **Gdańsk** | Held-out spatial blocks | 150 | **`73.83%`** |
| **Wrocław** | Held-out spatial blocks | 150 | **`73.41%`** |
| **Gliwice** | Held-out spatial blocks | 90 | **`68.36%`** |
| **Poznań** | Held-out spatial blocks | 150 | **`61.41%`** |
| **Rzeszów** | **100% Zero-Shot Unseen City** | **400** | **`60.32%`** |
| **Kraków** | Held-out spatial blocks *(monochrome outlines)* | 150 | `38.20%` |

| Class | `BG` | `MN` | `P_U` | `ZP_ZL` | `U` | `KD` | `MN_U` | `MW` | `R` | `WS` | `OTHER` | `IT` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IoU** | **88.89%** | **82.66%** | **80.89%** | **80.87%** | **80.82%** | **74.45%** | **69.39%** | 54.39% | 51.53% | 50.53% | 31.37% | 23.53% |

## Training Data & Provenance
- **5,000** pixel-aligned `1024×1024` tiles in `EPSG:2180` (`0.25` & `0.50 m/px`) across **1,313 unique Polish MPZP plans** in **6 cities / 6 voivodeships** (Poznań, Kraków, Wrocław, Gdańsk, Gliwice + 100% held-out Rzeszów).
- Vector setback supervision sourced from **28,494 official municipal setback polylines** across Poznań, Wrocław, and Gdańsk, gated **per plan** (`IGNORE_INDEX = 255` on unannotated plans and cities).
- Verified zero-leakage invariants: `plan_id_leakage=0`, `duplicate_bbox=0`, `cross_split_overlap=0`, `min_train_eval_gap=512.0 m`.

## Limitations & Failure Modes
1. **Colorless / Monochrome Contour-Only Plans (e.g., Kraków MSIP `38.20%`):** Plans drawn purely as thin outlines on white paper without color fills require symbol OCR fusion (planned for `v3`) to distinguish visually identical empty interiors (`MN` vs `MW` vs `U`).
2. **Tiny Technical Utility Plots (`IT`: `23.53%`):** Small substation/utility footprints (`E`, `IT`) are sparse (`< 0.9%` of dataset pixels).
3. **Overlapping Conservation / Power-Line Hatches:** Overlapping multi-label constraint layers (strefy konserwatorskie, pasy linii SN/WN) are out of scope for `mpzp-seg-base` single-label zoning masks.

## Intended Use & Legal Disclaimer
- **Intended Use:** Rapid spatial screening, zoning & setback pre-vectorization, PropTech / OZE / BESS site sourcing, and urban-planning GIS research.
- **Not Legally Binding:** Model outputs are **NOT** official extracts (*wypis i wyrys z MPZP*). Always verify permitting or acquisition decisions against the binding municipal resolution (*uchwała Rady Gminy*) and authoritative municipal GIS / Rejestr Urbanistyczny.
