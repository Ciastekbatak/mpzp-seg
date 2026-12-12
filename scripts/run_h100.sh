#!/usr/bin/env bash
# Standalone 1-command H100 80GB launcher (RunPod / Lambda Labs / Vast.ai / bare-metal Linux)
# Includes Stage-2 VRAM probe, clean --init-from Stage 1->2 transfer, and native 1024px validation.
set -euo pipefail

SHARDS_DIR="${1:-dist/dataset_shards}"
OUT_DIR="${2:-out/segformer_b4_h100}"
LOCAL_DATA="${LOCAL_DATA:-/tmp/mpzp_data}"

echo "[1/6] Verifying dataset shard SHA-256 checksums..."
(cd "$SHARDS_DIR" && sha256sum -c SHA256SUMS.txt)

echo "[2/6] Installing strictly pinned GPU requirements..."
python3 -m pip install -q -r requirements-gpu.txt
python3 -m pip install -q --no-deps -e .

echo "[3/6] Running exact Stage-2 VRAM probe (1024px, bs=14, BF16 + SDPA + compile)..."
STAGE2_BS=14
STAGE2_ACCUM=1
STAGE2_EXTRA=""
if ! python3 -m mpzp_seg.train \
  --config configs/segformer_b4_h100.yaml \
  --vram-probe --img-size 1024 --batch-size 14 --compile; then
  echo "  bs=14 exceeded VRAM; probing fallback bs=8, grad_accum=2, grad_checkpointing..."
  STAGE2_BS=8
  STAGE2_ACCUM=2
  STAGE2_EXTRA="--grad-checkpointing"
  python3 -m mpzp_seg.train \
    --config configs/segformer_b4_h100.yaml \
    --vram-probe --img-size 1024 --batch-size 8 --grad-checkpointing --compile
fi

echo "[4/6] Running 60-second overfit sanity gate (32 tiles)..."
python3 -m mpzp_seg.train \
  --config configs/segformer_b4_h100.yaml \
  --shards-dir "$SHARDS_DIR" \
  --local-cache-dir "$LOCAL_DATA" \
  --out-dir "$OUT_DIR/sanity" \
  --overfit-sanity --max-steps 25 --batch-size 8 --img-size 512

echo "[5/6] Running Stage 1 (512px -> val 1024px) -> clean --init-from Stage 2 (1024px) H100 BF16 training..."
python3 -m mpzp_seg.train \
  --config configs/segformer_b4_h100.yaml \
  --data-dir "$LOCAL_DATA" \
  --out-dir "$OUT_DIR/stage1_512" \
  --checkpoint-dir "$OUT_DIR/stage1_512" \
  --epochs 15 --batch-size 28 --img-size 512 --val-img-size 1024 --lr 3e-4 --encoder-lr-mult 0.25 --resume auto --compile

S1_BEST="$OUT_DIR/stage1_512/best_miou.pt"
if [ ! -f "$S1_BEST" ]; then
  echo "ERROR: Stage 1 best checkpoint missing: $S1_BEST" >&2
  exit 1
fi

python3 -m mpzp_seg.train \
  --config configs/segformer_b4_h100.yaml \
  --data-dir "$LOCAL_DATA" \
  --out-dir "$OUT_DIR/stage2_1024" \
  --checkpoint-dir "$OUT_DIR/stage2_1024" \
  --init-from "$S1_BEST" \
  --epochs 15 --batch-size "$STAGE2_BS" --grad-accum "$STAGE2_ACCUM" \
  --img-size 1024 --val-img-size 1024 --lr 1.2e-4 --encoder-lr-mult 0.25 --resume auto --compile $STAGE2_EXTRA

echo "[6/6] Evaluating on PL-MPZP-Bench v2..."
python3 -m mpzp_seg.eval \
  --checkpoint "$OUT_DIR/stage2_1024/best_miou.pt" \
  --data-dir "$LOCAL_DATA" \
  --split test \
  --out-dir "$OUT_DIR/eval"

echo "DONE! Best weights: $OUT_DIR/stage2_1024/mpzp-seg-base.safetensors"
