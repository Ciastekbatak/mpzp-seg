#!/usr/bin/env python3
"""Programmatically build & validate turnkey 1-click Google Colab H100/A100 training notebook.

Key reliability safeguards:
- Stage 2 uses explicit `--init-from <stage1>/best_miou.pt` (fresh AdamW 1.2e-4 + warmup + epoch 0),
  failing hard if Stage 1 checkpoint is missing.
- Runs an explicit Stage-2 VRAM probe (`--vram-probe --img-size 1024 --batch-size 14 --compile`)
  BEFORE launching Stage 1, with automatic fallback to `bs=8, grad_accum=2, --grad-checkpointing` if OOM.
- Wraps the entire Sanity -> VRAM Probe -> Stage 1 -> Stage 2 -> Eval -> OOD driver in `try ... finally`
  so `drive.flush_and_unmount(); runtime.unassign()` ALWAYS executes even on failure (`UNASSIGN_ON_FAILURE=True`).
- Self-contained imports (`os`, `sys`, `time`, `Path`) + idempotent `unpack_tar_shards()` inside the
  driver cell so re-running after a kernel disconnect works cleanly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def main() -> int:
    nb = new_notebook()
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {
        "name": "mpzp-seg-base v2 (Tri-Head) — Google Colab Ultra H100 Training",
        "provenance": [],
        "gpuType": "H100",
    }

    nb.cells = [
        new_markdown_cell(
            "# `mpzp-seg-base` v2 (Tri-Head) — Turnkey 1-Click Training on Google Colab Ultra H100 (80GB)\n\n"
            "**What this model learns (Tri-Head Multi-Task Architecture with Fused SDPA + H/2 Detail Skip):**\n"
            "- **Head 1 (`zone_logits`):** 12 canonical Polish MPZP zoning classes (`BG`, `MN`, `MW`, `MN_U`, `U`, `P_U`, `KD`, `ZP_ZL`, `R`, `WS`, `IT`, `OTHER`).\n"
            "- **Head 2 (`boundary_logits`):** Crisp instance-aware polygon dividing borders (`3 px`), vectorized via watershed + topological `shapely.coverage_simplify`.\n"
            "- **Head 3 (`setback_logits`):** Building setback lines — *nieprzekraczalna linia zabudowy* (`LZN=1`) vs *obowiązująca linia zabudowy* (`LZO=2`), per-plan partially supervised (`IGNORE_INDEX=255` on unannotated plans/cities) and vectorized to centerlines via morphological skeletonization.\n\n"
            "**Dataset (`PL-MPZP-Bench v2` — 100% Spatially Leak-Free):** 5,000 pixel-locked `1024×1024` tiles across **6 Polish cities / 6 voivodeships** (Poznań, Kraków, Wrocław, Gdańsk, Gliwice + **100% held-out cross-city Rzeszów**), split by `2048 m` spatial blocks with a `512 m` train/eval buffer (`0` duplicate bboxes, `0` cross-split overlaps, `0` plan leakage) + 32 unseen archival OOD scans.\n\n"
            "**Before clicking *Run All*:**\n"
            "1. Select **Runtime -> Change runtime type -> H100 GPU**.\n"
            "2. Upload this repo folder to `/MyDrive/mpzp_seg/repo/` and upload `dist/dataset_shards/` to `/MyDrive/mpzp_seg/dataset_shards/`.\n"
            "3. Click **Runtime -> Run all** — verifies SHA-256, runs a **60s overfit sanity gate + exact Stage-2 (`1024px`, `bs=14`) VRAM probe**, trains `BF16 + fused SDPA + torch.compile` (Stage 1 `512px` -> clean `--init-from` Stage 2 `1024px`, validating at native `1024px`), evaluates `PL-MPZP-Bench v2`, exports SafeTensors & topological GeoJSON, and **ALWAYS calls `runtime.unassign()` in `finally` (even on error!)**."
        ),
        new_code_cell(
            "# Cell 1: Verify H100 GPU, mount Google Drive, stage dataset shards to local NVMe SSD & verify SHA-256\n"
            "import os, subprocess, sys\n"
            "from pathlib import Path\n"
            "import torch\n\n"
            "assert torch.cuda.is_available(), 'No GPU attached! Switch Runtime -> H100 GPU.'\n"
            "gpu_name = torch.cuda.get_device_name(0)\n"
            "vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)\n"
            "print(f'GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | BF16: {torch.cuda.is_bf16_supported()}')\n\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/mpzp_seg')\n"
            "SHARDS_DRIVE = DRIVE_ROOT / 'dataset_shards'\n"
            "REPO_DRIVE = DRIVE_ROOT / 'repo'\n\n"
            "LOCAL_REPO = Path('/content/mpzp-seg')\n"
            "LOCAL_SHARDS = Path('/content/shards')\n\n"
            "if not LOCAL_REPO.exists():\n"
            "    assert REPO_DRIVE.exists(), f'Upload mpzp-seg repo to {REPO_DRIVE} (or git clone it to /content/mpzp-seg)'\n"
            "    subprocess.run(['cp', '-r', str(REPO_DRIVE), str(LOCAL_REPO)], check=True)\n\n"
            "LOCAL_SHARDS.mkdir(parents=True, exist_ok=True)\n"
            "subprocess.run(f'cp -u {SHARDS_DRIVE}/* {LOCAL_SHARDS}/', shell=True, check=True)\n"
            "subprocess.run(['sha256sum', '-c', 'SHA256SUMS.txt'], cwd=str(LOCAL_SHARDS), check=True)\n"
            "print('SHA-256 verification PASSED! Staging complete on local NVMe SSD.')\n"
        ),
        new_code_cell(
            "# Cell 2: Install strictly pinned GPU dependencies & editable mpzp_seg package (< 90s)\n"
            "import importlib, subprocess, sys\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', '/content/mpzp-seg/requirements-gpu.txt'], check=True)\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '-e', '/content/mpzp-seg'], check=True)\n"
            "# Live Jupyter kernels only process .pth files at startup, so add src/ explicitly.\n"
            "if '/content/mpzp-seg/src' not in sys.path:\n"
            "    sys.path.insert(0, '/content/mpzp-seg/src')\n"
            "importlib.invalidate_caches()\n"
            "import mpzp_seg, timm, segmentation_models_pytorch as smp, albumentations as A, rasterio, skimage\n"
            "subprocess.run([sys.executable, '-c', 'import mpzp_seg; print(\"subprocess import OK:\", mpzp_seg.__file__)'], check=True)\n"
            "print('Ready | smp:', smp.__version__, '| albumentations:', A.__version__, '| timm:', timm.__version__)\n"
        ),
        new_code_cell(
            "# Cell 3: Fault-Tolerant Turnkey Driver (Sanity + Stage-2 VRAM Probe + Stage 1 + Stage 2 + Eval + Guaranteed Unassign)\n"
            "# Self-contained imports + idempotent shard extraction so re-running after a disconnect works seamlessly.\n"
            "import importlib, os, subprocess, sys, tarfile, time\n"
            "from pathlib import Path\n"
            "from google.colab import drive, runtime\n\n"
            "UNASSIGN_ON_FAILURE = True  # Protects Colab Ultra H100 Compute Units even if any step raises!\n"
            "LOCAL_REPO = Path('/content/mpzp-seg')\n"
            "LOCAL_SHARDS = Path('/content/shards')\n"
            "LOCAL_DATA = Path('/content/mpzp_data')\n"
            "DRIVE_RUNS = Path('/content/drive/MyDrive/mpzp_seg/runs')\n"
            "S1_DIR = DRIVE_RUNS / 'segformer_b4_h100_512'\n"
            "S2_DIR = DRIVE_RUNS / 'segformer_b4_h100_1024'\n"
            "EVAL_OUT = S2_DIR / 'eval'\n"
            "os.makedirs(S1_DIR, exist_ok=True)\n"
            "os.makedirs(S2_DIR, exist_ok=True)\n\n"
            "run_succeeded = False\n"
            "try:\n"
            "    # 1. Ensure /content/mpzp-seg/src is on sys.path before in-kernel import & extract shards idempotently\n"
            "    if str(LOCAL_REPO / 'src') not in sys.path:\n"
            "        sys.path.insert(0, str(LOCAL_REPO / 'src'))\n"
            "    importlib.invalidate_caches()\n"
            "    from mpzp_seg.dataset import unpack_tar_shards\n"
            "    unpack_tar_shards(LOCAL_SHARDS, LOCAL_DATA)\n\n"
            "    # 2. Exact Stage-2 VRAM Probe (1024px, bs=14, BF16 + fused SDPA + torch.compile) BEFORE spending CUs!\n"
            "    stage2_bs, stage2_accum, stage2_extra = 14, 1, []\n"
            "    probe_cmd = [\n"
            "        sys.executable, '-m', 'mpzp_seg.train',\n"
            "        '--config', str(LOCAL_REPO / 'configs/segformer_b4_h100.yaml'),\n"
            "        '--vram-probe', '--img-size', '1024', '--batch-size', '14', '--compile'\n"
            "    ]\n"
            "    probe = subprocess.run(probe_cmd, cwd=str(LOCAL_REPO))\n"
            "    if probe.returncode != 0:\n"
            "        print('[VRAM Probe] bs=14 failed -> falling back to bs=8, grad_accum=2, grad_checkpointing=True')\n"
            "        stage2_bs, stage2_accum, stage2_extra = 8, 2, ['--grad-checkpointing']\n"
            "        subprocess.run([\n"
            "            sys.executable, '-m', 'mpzp_seg.train',\n"
            "            '--config', str(LOCAL_REPO / 'configs/segformer_b4_h100.yaml'),\n"
            "            '--vram-probe', '--img-size', '1024', '--batch-size', '8', '--grad-checkpointing', '--compile'\n"
            "        ], cwd=str(LOCAL_REPO), check=True)\n\n"
            "    # 3. 60-Second Overfit Sanity Gate on 32 real tiles\n"
            "    subprocess.run([\n"
            "        sys.executable, '-m', 'mpzp_seg.train',\n"
            "        '--config', str(LOCAL_REPO / 'configs/segformer_b4_h100.yaml'),\n"
            "        '--data-dir', str(LOCAL_DATA),\n"
            "        '--out-dir', '/content/overfit_sanity',\n"
            "        '--overfit-sanity', '--max-steps', '25', '--batch-size', '8', '--img-size', '512'\n"
            "    ], cwd=str(LOCAL_REPO), check=True)\n\n"
            "    # 4. Stage 1: 15 epochs @ 512x512 crops (validated at native 1024x1024!, local NVMe ckpt staging -> Drive)\n"
            "    subprocess.run([\n"
            "        sys.executable, '-m', 'mpzp_seg.train',\n"
            "        '--config', str(LOCAL_REPO / 'configs/segformer_b4_h100.yaml'),\n"
            "        '--data-dir', str(LOCAL_DATA),\n"
            "        '--out-dir', str(S1_DIR), '--checkpoint-dir', str(S1_DIR),\n"
            "        '--local-ckpt-dir', '/content/ckpts/s1',\n"
            "        '--epochs', '15', '--batch-size', '28', '--img-size', '512', '--val-img-size', '1024',\n"
            "        '--lr', '3e-4', '--encoder-lr-mult', '0.25', '--resume', 'auto', '--compile'\n"
            "    ], cwd=str(LOCAL_REPO), check=True)\n\n"
            "    s1_best = S1_DIR / 'best_miou.pt'\n"
            "    assert s1_best.exists(), f'Stage 1 best checkpoint missing: {s1_best}'\n\n"
            "    # 5. Stage 2: 15 fresh epochs @ 1024x1024 via --init-from (fresh fused AdamW 1.2e-4 + 0.25x encoder LR + warmup)\n"
            "    subprocess.run([\n"
            "        sys.executable, '-m', 'mpzp_seg.train',\n"
            "        '--config', str(LOCAL_REPO / 'configs/segformer_b4_h100.yaml'),\n"
            "        '--data-dir', str(LOCAL_DATA),\n"
            "        '--out-dir', str(S2_DIR), '--checkpoint-dir', str(S2_DIR),\n"
            "        '--local-ckpt-dir', '/content/ckpts/s2',\n"
            "        '--init-from', str(s1_best),\n"
            "        '--epochs', '15', '--batch-size', str(stage2_bs), '--grad-accum', str(stage2_accum),\n"
            "        '--img-size', '1024', '--val-img-size', '1024', '--lr', '1.2e-4', '--encoder-lr-mult', '0.25',\n"
            "        '--resume', 'auto', '--compile', *stage2_extra\n"
            "    ], cwd=str(LOCAL_REPO), check=True)\n\n"
            "    s2_best = S2_DIR / 'best_miou.pt'\n"
            "    assert s2_best.exists(), f'Stage 2 best checkpoint missing: {s2_best}'\n\n"
            "    # 6. Official PL-MPZP-Bench v2 Evaluation (Held-out Test + Cross-City Rzeszow)\n"
            "    subprocess.run([\n"
            "        sys.executable, '-m', 'mpzp_seg.eval',\n"
            "        '--checkpoint', str(s2_best),\n"
            "        '--data-dir', str(LOCAL_DATA),\n"
            "        '--split', 'test',\n"
            "        '--out-dir', str(EVAL_OUT)\n"
            "    ], cwd=str(LOCAL_REPO), check=True)\n\n"
            "    # 7. Unseen OOD Archival Scan Topological Polygonization + Centerline Setback GeoJSON\n"
            "    ood_tar = LOCAL_SHARDS / 'ood_hard_scans.tar'\n"
            "    if ood_tar.exists():\n"
            "        with tarfile.open(ood_tar, 'r') as tf:\n"
            "            tf.extractall('/content/mpzp_ood', filter='data')\n"
            "        for img in sorted(Path('/content/mpzp_ood').rglob('*.png'))[:6]:\n"
            "            subprocess.run([\n"
            "                sys.executable, '-m', 'mpzp_seg.polygonize',\n"
            "                '--checkpoint', str(s2_best),\n"
            "                '--image', str(img),\n"
            "                '--out-geojson', str(EVAL_OUT / f'ood_{img.stem}.geojson'),\n"
            "                '--out-overlay', str(EVAL_OUT / f'ood_{img.stem}_overlay.png'),\n"
            "                '--wgs84'\n"
            "            ], cwd=str(LOCAL_REPO), check=True)\n"
            "    print((EVAL_OUT / 'benchmark_table.md').read_text(encoding='utf-8'))\n"
            "    run_succeeded = True\n"
            "finally:\n"
            "    if run_succeeded or UNASSIGN_ON_FAILURE:\n"
            "        print(f'[Colab H100 Guard] run_succeeded={run_succeeded} -> flushing Drive & unassigning runtime!')\n"
            "        try:\n"
            "            drive.flush_and_unmount()\n"
            "        except Exception as exc:\n"
            "            print('Drive flush warning:', exc)\n"
            "        time.sleep(3)\n"
            "        runtime.unassign()\n"
        ),
    ]

    nbformat.validate(nb)
    out = Path("notebooks/colab_h100_train.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    print(f"Generated and validated {out} ({len(nb.cells)} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
