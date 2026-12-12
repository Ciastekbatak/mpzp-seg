# `mpzp-seg` — Polish Local Zoning Plan (MPZP) Raster-to-Vector Segmentation & `PL-MPZP-Bench v2`

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-BF16%20%2B%20SDPA-EE4C2C.svg)](src/mpzp_seg/model.py)
[![Tests](https://img.shields.io/badge/pytest-78%20passed-2ea44f.svg)](tests/)
[![Release](https://img.shields.io/github/v/release/Ciastekbatak/mpzp-seg)](https://github.com/Ciastekbatak/mpzp-seg/releases)

**`mpzp-seg` converts georeferenced Polish local zoning plan rasters (*Miejscowy Plan Zagospodarowania Przestrzennego — MPZP*; GeoTIFF, PNG, or archival municipal scans) into topologically valid GeoJSON zoning polygons (`EPSG:2180` & `EPSG:4326`) and centerline building setback lines.**

---

## Why This Project Exists

Across Poland's 2,477 municipalities, roughly 55,000–60,000 legally binding local zoning plans exist primarily as georeferenced raster drawings (*rysunki aktów planowania przestrzennego*) paired with PDF resolutions rather than unified vector GIS layers. Manually tracing zoning boundaries and building setback lines is a major bottleneck for PropTech, renewable energy (PV / BESS), industrial site sourcing, and urban analytics.

`mpzp-seg` provides:
1. **An open-source Tri-Head segmentation & vectorization pipeline (`mpzp-seg-base`)** that predicts **12 canonical zoning classes**, **instance-separating polygon boundaries**, and **building setback lines** in a single forward pass.
2. **A leak-free, multi-city Polish GIS benchmark (`PL-MPZP-Bench v2`)** built from live open-vector municipal WFS/ArcGIS REST services paired with official WMS plan drawings across **6 Polish cities (6 voivodeships, 1,313 unique plans)**, including a **100% held-out zero-shot test city (Rzeszów)**.
3. **Production-ready GIS post-processing** with zero-gap topological polygon simplification (`watershed` + `shapely.coverage_simplify`) and skeletonized centerline extraction for setback lines.

---

## Official `PL-MPZP-Bench v2` Benchmark Results

Evaluated on **`1,090` strictly held-out `1024×1024` tiles** (`segformer_b4`, `62.0M` parameters, progressive `512px → 1024px` BF16 training, EMA weights). Every split is partitioned into `2048 m × 2048 m` spatial blocks with a **guaranteed `>= 512.0 m` buffer** between training and evaluation tiles (`0` duplicate bounding boxes, `0` cross-split overlaps, `0` shared `plan_id`s), plus **400 zero-shot tiles from Rzeszów** (never seen during training or validation).

### Headline Metrics

| Metric | Score (`1,090` test tiles) | Description |
|---|---:|---|
| **Foreground mIoU (all 6 cities)** | **`61.86%`** | Mean IoU across 11 foreground zoning classes (incl. unseen Rzeszów & monochrome Kraków) |
| **Boundary Edge F1 (`3 px`)** | **`80.49%`** | Precision/recall balance on inter-polygon dividing borders |
| **Building Setback Line F1 (`4 px`)** | **`51.10%`** | Strict exact-pixel F1 on `LZN` (maximum) & `LZO` (mandatory) setback lines |

### Per-City Generalization

| City | Voivodeship | Evaluation Split | Test Tiles | Foreground mIoU | Cartographic Style |
|---|---|---|---:|---:|---|
| **Gdańsk** | Pomeranian | Held-out spatial blocks | 150 | **`73.83%`** | Pastel-filled MPZP + parcel labels + vector setbacks |
| **Wrocław** | Lower Silesian | Held-out spatial blocks | 150 | **`73.41%`** | Rich colored + diagonal-hatched OGC cartography + setbacks |
| **Gliwice** | Silesian | Held-out spatial blocks | 90 | **`68.36%`** | GeoServer multi-layer MPZP + regulatory overlays |
| **Poznań** | Greater Poland | Held-out spatial blocks | 150 | **`61.41%`** | Official archival drawn/scanned plans + setbacks |
| **Rzeszów** | Subcarpathian | **100% Zero-Shot Unseen City** | **400** | **`60.32%`** | QGIS Server cartography — **0 tiles in train/val** |
| **Kraków** | Lesser Poland | Held-out spatial blocks | 150 | `38.20%` | Monochrome pink contours on white paper *(no color fills)* |

### Per-Class Zoning IoU

| ID | Code | Zoning Category | Polish Symbols | Test IoU |
|---:|---|---|---|---:|
| 0 | `BG` | Background / outside plan boundary | — | **`88.89%`** |
| 1 | `MN` | Single-family residential | `MN`, `RM`, `M1` | **`82.66%`** |
| 5 | `P_U` | Industrial, logistics, warehousing & BESS | `P`, `P/U`, `U/P`, `AG` | **`80.89%`** |
| 7 | `ZP_ZL` | Urban greenery, parks, forests & cemeteries | `ZP`, `ZL`, `ZD`, `ZC` | **`80.87%`** |
| 4 | `U` | Commercial & public services | `U`, `UC`, `UO`, `US` | **`80.82%`** |
| 6 | `KD` | Roads, streets & transport corridors | `KDL`, `KDD`, `KDZ`, `KDW` | **`74.45%`** |
| 3 | `MN_U` | Mixed residential–commercial | `MN/U`, `MU`, `MW/U` | **`69.39%`** |
| 2 | `MW` | Multi-family residential | `MW`, `M2` | `54.39%` |
| 8 | `R` | Agricultural land | `R`, `RN` | `51.53%` |
| 9 | `WS` | Surface waters | `WS` | `50.53%` |
| 11 | `OTHER` | Special / mining / railway / other | `PG`, `TZ`, `KK` | `31.37%` |
| 10 | `IT` | Technical infrastructure (substations, utilities) | `IT`, `E`, `K`, `G`, `W` | `23.53%` |

### Error Analysis & Limitations
- **Strong cross-city generalization (`60.32%` on unseen Rzeszów):** Despite never seeing a single Rzeszów tile during training, the model nearly matches its in-distribution archival Poznań score (`61.41%`) and reaches **`73–74%` mIoU** on full-color municipal cartography (Gdańsk, Wrocław).
- **Monochrome contour-only maps (`Kraków: 38.20%`):** Kraków's public MSIP WMS renders plans as thin pink outlines on plain white backgrounds without color fills. Without text OCR reading inline symbols (`1.MN`, `2.MW`, `3.U`), pure pixel segmentation cannot separate visually identical empty white polygons. Fusing a symbol OCR head is the highest-leverage next step.
- **Rare small-footprint utilities (`IT: 23.53%`, `OTHER: 31.37%`):** Small transformer stations and utility squares represent `< 0.9%` of labeled pixels and visually overlap with small service plots.
- **Overlapping constraint layers:** Multi-label overlays (heritage conservation zones, overhead HV/MV power line corridors) are outside the single-label scope of `mpzp-seg-base`.

---

## Visual Verification

*Random samples decoded directly from packed `.tar` dataset shards across all 6 Polish cities (sub-pixel `EPSG:2180` alignment, magenta borders, cyan `LZN` / gold `LZO` building setback lines):*

![Dataset Shard Samples Across 6 Polish Cities](out/qa/shard_samples_grid.png)

*Building setback line alignment (`LZN` = maximum setback line in cyan, `LZO` = mandatory setback line in gold) over official municipal WMS rasters:*

![Building Setback Line Alignment](out/qa/setback_alignment_grid.png)

*Synthetic Polish archival scan-degradation augmentations (aged paper tint, cadastral grid noise, JPEG compression, B&W photocopy transfer) keeping masks & borders pixel-locked:*

![Archival Scan Augmentation Preview](out/qa/augment_preview.png)

---

## Architecture & GIS Pipeline

```mermaid
flowchart LR
    A["Georeferenced MPZP Raster\n(GeoTIFF / PNG + .pgw)"] --> B["SegFormer-B4 Encoder\n(Fused PyTorch SDPA)"]
    B --> C["256-ch Decoder"]
    A --> D["H/2 RGB Detail Stem\n(16 ch)"]
    C --> E["Head 1: Zone Logits\n(12 classes)"]
    C --> F["H/2 Line Fusion\n(96 + 16 ch)"]
    D --> F
    F --> G["Head 2: Polygon Borders\n(3 px)"]
    F --> H["Head 3: Setback Lines\n(NONE / LZN / LZO)"]
    E --> I["Instance Watershed +\nshapely.coverage_simplify"]
    G --> I
    H --> J["Morphological Skeletonize +\nGraph Centerline Tracing"]
    I --> K["Topologically Clean GeoJSON\n(EPSG:2180 or EPSG:4326)"]
    J --> K
```

### Key Engineering Highlights
- **Fused SDPA Attention (`src/mpzp_seg/model.py`):** Patches `segmentation_models_pytorch` `MiTAttention` to use native PyTorch `F.scaled_dot_product_attention`, cutting `1024×1024` attention activation memory by ~10× (exact numerical parity `< 6e-7`) with optional gradient checkpointing.
- **Partially-Supervised Setback Head (`src/mpzp_seg/losses.py`):** Trained on **28,494 real vector setback polylines** across Poznań, Wrocław, and Gdańsk. Unannotated plans and cities without vector setback layers are masked with `IGNORE_INDEX = 255` so zero false-negative gradients corrupt the head.
- **Zero-Gap Topological Polygons (`src/mpzp_seg/polygonize.py`):** Uses per-class instance-marker `watershed` (splitting adjacent same-class zones like `1.MN | 2.MN` while protecting thin confident road/green strips) followed by `shapely.coverage_simplify` for shared edges with zero slivers or overlaps.
- **True Centerline Setbacks:** Skeletonizes predicted setback bands (`skimage.morphology.skeletonize`) and traces open branches and closed rings at exact pixel centers (`transform @ (c + 0.5, r + 0.5)`), achieving `< 0.5%` length error across straight, diagonal, L-shaped, and closed-ring geometries.
- **GDAL / QGIS Compliant CRS Output:** Emits standard `"crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::2180"}}` for Polish metric exports or RFC 7946 `EPSG:4326` via `--wgs84`.
- **Training Engine (`src/mpzp_seg/train.py`):** `BF16` + `TF32`, `fused AdamW`, differential LR (`0.25×` encoder / `1.0×` decoder & heads), `torch.compile`, shared-softmax `CE + Dice + Lovász`, clean Stage 1→2 `--init-from` transfer, native `1024px` validation, per-worker RNG reseeding (`WorkerInitFn`), atomic checkpointing with `last_prev.pt` fallback, and automated VRAM probing.

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/Ciastekbatak/mpzp-seg.git
cd mpzp-seg
pip install -r requirements-gpu.txt
pip install --no-deps -e .
```

### 2. Run Inference & Export GeoJSON (`.safetensors` or `.pt`)
```bash
mpzp-seg predict \
  --checkpoint mpzp-seg-base.safetensors \
  --image path/to/plan.tif \
  --out-geojson predictions.geojson \
  --out-overlay overlay.png \
  --wgs84
```
*Download `mpzp-seg-base.safetensors` (~248 MB) from the [Releases](https://github.com/Ciastekbatak/mpzp-seg/releases) page (or Hugging Face Hub once uploaded).*

### 3. Launch the Interactive Gradio Web App
```bash
pip install -e ".[demo]"
python app_demo.py --checkpoint mpzp-seg-base.safetensors
```
To deploy a free Hugging Face Space, see [`RELEASE_GUIDE.md`](RELEASE_GUIDE.md) and [`hf_space/`](hf_space/).

### 4. Reproduce Training (Google Colab or Linux GPU)
- **Google Colab (H100 / A100):** Open [`notebooks/colab_h100_train.ipynb`](notebooks/colab_h100_train.ipynb) — includes automatic VRAM probing with `A100-40GB` fallback (`bs=8, grad_accum=2, --grad-checkpointing`), 60-second overfit sanity gate, progressive `512px → 1024px` training, official `PL-MPZP-Bench v2` evaluation, and guaranteed `runtime.unassign()` in `finally`.
- **Standalone Linux GPU (RunPod / Lambda / Vast.ai):**
  ```bash
  bash scripts/run_h100.sh dist/dataset_shards out/segformer_b4_h100
  ```

### 5. Run the Test Suite
```bash
pytest -v
```
All **78 unit & regression tests** cover Polish zoning taxonomy parsing, sub-millimeter `EPSG:2180` geometry, spatial-block leakage detection, SDPA numerical parity, multiprocessing DataLoader RNG independence, `--init-from` stage transfer, SafeTensors loading, centerline setback round-tripping, and zero-gap topological polygonization.

---

## Repository Structure

```text
mpzp-seg/
├── src/mpzp_seg/
│   ├── taxonomy.py       # 12 canonical Polish MPZP zoning classes + LZN/LZO setback mapping
│   ├── geometry.py       # EPSG:2180 transforms, sub-pixel rasterization & spatial-block splitting
│   ├── harvest.py        # Resumable ArcGIS REST + WFS GeoJSON + WMS harvester (6 cities + OOD)
│   ├── augment.py        # Pixel-locked archival scan-degradation augmentations
│   ├── dataset.py        # Manifest-strict PyTorch Dataset & .tar shard unpacker
│   ├── model.py          # Tri-Head SegFormer-B4 (fused SDPA + 256-ch decoder + H/2 detail stem)
│   ├── losses.py         # Shared-softmax CE + Dice + Lovász + Boundary + masked Setback loss
│   ├── train.py          # BF16/TF32 H100/A100 trainer (fused AdamW, EMA, --init-from, VRAM probe)
│   ├── eval.py           # Official PL-MPZP-Bench v2 evaluator
│   └── polygonize.py     # Sliding-window inference, instance watershed & centerline setbacks
├── configs/              # H100 / A100 YAML training configuration
├── notebooks/            # Turnkey Google Colab training notebook
├── scripts/              # Dataset packing, integrity auditing, alignment QA & HF Space staging
├── hf_space/             # Turnkey Hugging Face Spaces Gradio app + clickable Polish MPZP examples
├── tests/                # 78 unit & regression tests
├── data/                 # Live-verified municipal sources registry & dataset statistics
├── out/qa/               # Visual alignment, shard-sample & augmentation QA proofs
├── MODEL_CARD.md         # Hugging Face compatible model card
└── LICENSE               # Apache License 2.0
```

---

## Acknowledgments

- Open municipal GIS datasets provided by the cities of **Poznań**, **Kraków**, **Wrocław**, **Gdańsk**, **Gliwice**, **Rzeszów**, **Warszawa**, **Gdynia**, **Katowice**, and **GUGiK (KIMPZP)**.
- AI engineering assistance (including **Gemini 4 Neon**) was used during data pipeline development, training optimization, and test automation.

---

## Legal Disclaimer & License

- **Not Legally Binding:** Model outputs are automated machine-learning approximations intended for spatial screening, PropTech/OZE/BESS site sourcing, and GIS research. They are **not** official extracts (*wypis i wyrys z MPZP*). Always verify acquisition, permitting, or development decisions against the legally binding municipal resolution (*uchwała Rady Gminy*) and authoritative municipal GIS / Rejestr Urbanistyczny.
- **License:** Released under the [Apache License 2.0](LICENSE).
