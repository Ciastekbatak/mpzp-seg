# GPU Training Handoff (`mpzp-seg-base` v2 Tri-Head)

Turnkey guide for reproducing `mpzp-seg-base` training on Google Colab (H100 80GB or A100 40GB) or standalone Linux GPU servers.

---

## Verified Dataset Ready to Train (`dist/dataset_shards/`)
- **5,000 pixel-locked `1024×1024` aligned tiles** (`20,000` files, `0` corrupt, `0` untracked stray files) across **1,313 unique Polish MPZP plans** & **6 Polish cities (6 voivodeships)** — **5.21 billion labeled pixels**:
  - **Zero-Leakage Invariants:** `plan_id_leakage_count = 0`, `duplicate_bbox_count = 0`, `cross_split_overlap_count = 0`, `min_train_eval_gap = 512.0 m` (`2048 m` stratified spatial blocks).
  - **Splits:**
    - `train`: **3,268 tiles** (Poznań 700, Kraków 700, Wrocław 700, Gdańsk 700, Gliwice 468)
    - `val`: **642 tiles** (Poznań 150, Kraków 150, Wrocław 150, Gdańsk 150, Gliwice 42)
    - `test` (`PL-MPZP-Bench v2`): **1,090 tiles** (Poznań 150, Kraków 150, Wrocław 150, Gdańsk 150, Gliwice 90 + **400 100% unseen cross-city Rzeszów tiles**)
- **Building Setback Head (`LZN / LZO`):** **2,715 tiles with per-plan verified vector setback GT** (`2,278` positive tiles across Poznań, Wrocław, Gdańsk; unannotated plans and cities masked via `IGNORE_INDEX=255`).
- **32 real unseen OOD archival hard scans** (Warszawa MSIP, Gdynia, Katowice B&W, KIMPZP small/suburban municipalities) packed into `ood_hard_scans.tar` (`18.8 MB`).
- **6 packed shards (`~978 MB` total)** with `SHA256SUMS.txt`, embedded `manifest_{train,val,test}.json`, and `dataset_card.json`.

---

## 3-Step Launch on Google Colab (H100 / A100)

1. **Upload to Google Drive (`/MyDrive/mpzp_seg/`):**
   - Upload `dist/dataset_shards/*` -> `/MyDrive/mpzp_seg/dataset_shards/`
   - Upload the clean repo -> `/MyDrive/mpzp_seg/repo/` (or `git clone https://github.com/Ciastekbatak/mpzp-seg.git /content/mpzp-seg` in Cell 1).
2. **Open [`notebooks/colab_h100_train.ipynb`](notebooks/colab_h100_train.ipynb) in Google Colab:**
   - Select **Runtime -> Change runtime type -> H100 GPU** (or **A100 GPU** — automatic fallback adjusts batch size cleanly).
3. **Click `Runtime -> Run all`:**
   - **Cell 1:** Verifies GPU, mounts Drive, stages shards to local NVMe SSD (`/content/shards`), verifies `SHA256SUMS.txt`.
   - **Cell 2:** Installs pinned `requirements-gpu.txt` and `mpzp_seg`.
   - **Cell 3 (Fault-Tolerant Turnkey Driver in `try ... finally`):**
     1. Idempotently extracts shards to `/content/mpzp_data`.
     2. Runs an exact **Stage-2 VRAM Probe** (`1024px`, `bs=14`, 90% headroom check + automatic `bs=8, grad_accum=2, --grad-checkpointing` fallback on 40GB A100).
     3. Runs a **60-second overfit sanity gate** on 32 tiles.
     4. Trains **Stage 1 (`15 ep @ 512px`, native `1024px` val, `lr=3e-4`, `0.25×` encoder LR)** -> clean **`--init-from` Stage 2 (`15 ep @ 1024px`, `lr=1.2e-4`)** with local NVMe staging + atomic sync to Google Drive.
     5. Evaluates **`PL-MPZP-Bench v2`** and exports topological GeoJSON + overlays on unseen OOD scans.
     6. **`finally:`** always flushes Google Drive and calls `google.colab.runtime.unassign()` so zero idle Compute Units are burned.

## Standalone Linux GPU (RunPod / Lambda Labs / Vast.ai)
```bash
bash scripts/run_h100.sh dist/dataset_shards out/segformer_b4_h100
```
