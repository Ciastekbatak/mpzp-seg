# Release Guide: GitHub + Hugging Face Model + Live Hugging Face Space

Step-by-step instructions to publish **`mpzp-seg-base` v0.2.0** weights and a free live demo alongside [`Ciastekbatak/mpzp-seg`](https://github.com/Ciastekbatak/mpzp-seg).

---

## Step 1 — Download Trained Artifacts from Google Drive
From `/MyDrive/mpzp_seg/runs/segformer_b4_h100_1024/`, download:
1. **`mpzp-seg-base.safetensors`** (~248 MB) -> `dist/release/mpzp-seg-base.safetensors`
2. **`eval/bench_test_preview.png`** -> `assets/bench_test_preview.png`
3. **`eval/ood_*_overlay.png`** (2–3 clean OOD overlays) -> `assets/`
4. **`eval/benchmark_results.json`** -> `assets/benchmark_results.json`

## Step 2 — Attach SafeTensors Weights to GitHub Release `v0.2.0`
```bash
gh release upload v0.2.0 dist/release/mpzp-seg-base.safetensors --repo Ciastekbatak/mpzp-seg --clobber
```

## Step 3 — Publish Weights on Hugging Face Hub (`Ciastekbatak/mpzp-seg-base`)
1. Create a public **Model** repo `mpzp-seg-base` (Apache-2.0) on [huggingface.co/new](https://huggingface.co/new).
2. Upload weights + model card + official benchmark JSON:
```bash
pip install -U huggingface_hub
hf auth login
hf upload Ciastekbatak/mpzp-seg-base dist/release/mpzp-seg-base.safetensors mpzp-seg-base.safetensors
hf upload Ciastekbatak/mpzp-seg-base MODEL_CARD.md README.md
hf upload Ciastekbatak/mpzp-seg-base assets/benchmark_results.json benchmark_results.json
```

## Step 4 — Launch Free Live Interactive Demo on Hugging Face Spaces (`Ciastekbatak/mpzp-seg-demo`)
1. Create a public **Gradio Space** (`CPU basic — Free`) on [huggingface.co/new-space](https://huggingface.co/new-space).
2. In Space **Settings → Variables and secrets**, add:
   - `MPZP_HF_REPO` = `Ciastekbatak/mpzp-seg-base`
3. Stage and push the self-contained Space bundle (`2.82 MB`, includes 3 real clickable Polish MPZP examples):
```bash
python scripts/stage_hf_space.py
cd dist/hf_space_stage
git init && git remote add origin https://huggingface.co/spaces/Ciastekbatak/mpzp-seg-demo
git add . && git commit -m "Launch mpzp-seg-base v0.2.0 live Gradio demo"
git push -u origin main --force
```
