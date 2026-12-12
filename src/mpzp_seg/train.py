"""H100/A100-optimized PyTorch Tri-Head Training Engine for Polish MPZP Raster-to-Vector Segmentation.

Key training safeguards:
- Explicit `--init-from <ckpt>` loads only model+EMA weights with fresh AdamW, fresh Cosine warmup,
  `start_epoch=0`, `best_miou=-1.0`, and writes `best_miou.pt` on the first epoch.
  `--resume auto` is reserved strictly for intra-stage crash recovery.
- Built-in `--vram-probe` runs 2 fwd/bwd steps (+ EMA copy) at the target config (1024px, bs=14, compile)
  and asserts >=10% VRAM headroom before committing GPU hours. Supports `--grad-accum` and `--grad-checkpointing`.
- `worker_init_fn` re-seeds both NumPy and Albumentations 2.x RNGs per worker + seeded Generator.
- Validation always runs at native 1:1 pixel scale (`val_img_size=1024` in full runs; native CenterCrop
  in dry-run/sanity) with zero 2x downscale distortion.
- Atomic checkpoint saving (temp file + `os.replace`, rotating `last_prev.pt` backup, corrupted-resume fallback).
- Adaptive `num_workers = min(max(2, cpu_count - 2), 16)` + `prefetch_factor=4` on GPU.
- Fails loudly if `val` split is missing in non-dry-run mode (never silently falls back to `train`).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from safetensors.torch import save_file as save_safetensors
from torch.utils.data import DataLoader

from mpzp_seg.dataset import (
    MPZPTileDataset,
    compute_class_weights_from_stats,
    unpack_tar_shards,
)
from mpzp_seg.geometry import colorize_mask
from mpzp_seg.losses import MPZPTriHeadLoss
from mpzp_seg.model import build_model
from mpzp_seg.taxonomy import CLASS_ID_TO_CODE, IGNORE_INDEX, NUM_CLASSES, SETBACK_COLORS_RGB


class WorkerInitFn:
    """Picklable DataLoader worker_init_fn ensuring distinct NumPy + Albumentations 2.x RNG streams per worker."""

    def __init__(self, base_seed: int) -> None:
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        info = torch.utils.data.get_worker_info()
        worker_seed = (int(torch.initial_seed()) + self.base_seed + worker_id * 1009) % (2**31 - 1)
        np.random.seed(worker_seed)
        if info is not None and hasattr(info.dataset, "transform") and hasattr(info.dataset.transform, "reseed"):
            info.dataset.transform.reseed(worker_seed)


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    return WorkerInitFn(base_seed)


def atomic_torch_save(
    payload: Dict[str, Any],
    target_path: Path,
    backup_path: Optional[Path] = None,
    stage_dir: Optional[Path] = None,
) -> None:
    """Write checkpoint on fast local SSD first (when `stage_dir` is set), then atomically sync to `target_path`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if stage_dir is not None and stage_dir.resolve() != target_path.parent.resolve():
        stage_dir.mkdir(parents=True, exist_ok=True)
        local_tmp = stage_dir / f".{target_path.name}.tmp.{os.getpid()}"
        local_final = stage_dir / target_path.name
        torch.save(payload, local_tmp)
        os.replace(local_tmp, local_final)
        remote_tmp = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
        shutil.copy2(local_final, remote_tmp)
        if backup_path is not None and target_path.exists():
            try:
                shutil.copy2(target_path, backup_path)
            except Exception:
                pass
        os.replace(remote_tmp, target_path)
        return

    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    if backup_path is not None and target_path.exists():
        try:
            shutil.copy2(target_path, backup_path)
        except Exception:
            pass
    os.replace(tmp_path, target_path)


def atomic_save_safetensors(
    tensors: Dict[str, torch.Tensor],
    target_path: Path,
    stage_dir: Optional[Path] = None,
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if stage_dir is not None and stage_dir.resolve() != target_path.parent.resolve():
        stage_dir.mkdir(parents=True, exist_ok=True)
        local_tmp = stage_dir / f".{target_path.name}.tmp.{os.getpid()}"
        local_final = stage_dir / target_path.name
        save_safetensors(tensors, str(local_tmp))
        os.replace(local_tmp, local_final)
        remote_tmp = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
        shutil.copy2(local_final, remote_tmp)
        os.replace(remote_tmp, target_path)
        return
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    save_safetensors(tensors, str(tmp_path))
    os.replace(tmp_path, target_path)


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    encoder_lr_mult: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Create H100-fused AdamW with differential LR (heads/decoder at 1.0x LR, pretrained encoder at `encoder_lr_mult`x LR)."""
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    head_params = []
    enc_params = []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone.encoder."):
            enc_params.append(p)
        else:
            head_params.append(p)

    param_groups: List[Dict[str, Any]] = []
    if head_params:
        param_groups.append({"params": head_params, "lr": float(lr)})
    if enc_params:
        param_groups.append({"params": enc_params, "lr": float(lr) * float(encoder_lr_mult)})
    if not param_groups:
        param_groups = [{"params": list(raw_model.parameters()), "lr": float(lr)}]

    opt_kwargs: Dict[str, Any] = {"weight_decay": float(weight_decay)}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    return torch.optim.AdamW(param_groups, **opt_kwargs)


def update_confusion_matrix(
    cm: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> None:
    valid = (targets >= 0) & (targets < num_classes) & (targets != IGNORE_INDEX)
    if not np.any(valid):
        return
    p = preds[valid].astype(np.int64)
    t = targets[valid].astype(np.int64)
    cm += np.bincount(t * num_classes + p, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def compute_iou_metrics(cm: np.ndarray) -> Tuple[float, Dict[str, float]]:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn
    per_class: Dict[str, float] = {}
    valid_ious: List[float] = []
    for cid in range(cm.shape[0]):
        code = CLASS_ID_TO_CODE[cid]
        if denom[cid] > 0:
            iou = float(tp[cid] / denom[cid])
            per_class[code] = round(iou, 4)
            if cid > 0:
                valid_ious.append(iou)
        else:
            per_class[code] = float("nan")
    miou = float(np.mean(valid_ious)) if valid_ious else 0.0
    return round(miou, 4), per_class


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
        for eb, mb in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(mb)


def render_val_visual(
    images: torch.Tensor,
    masks: torch.Tensor,
    preds: torch.Tensor,
    bnd_preds: torch.Tensor,
    out_path: Path,
    setback_preds: Optional[torch.Tensor] = None,
    max_rows: int = 4,
) -> None:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    rows = []
    n = min(max_rows, images.shape[0])
    for i in range(n):
        img = images[i].detach().cpu().numpy().transpose(1, 2, 0)
        img = np.clip((img * std + mean) * 255.0, 0, 255).astype(np.uint8)
        gt = colorize_mask(masks[i].detach().cpu().numpy().astype(np.uint8))
        pr = colorize_mask(preds[i].detach().cpu().numpy().astype(np.uint8))
        bp = (bnd_preds[i, 0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        bp_rgb = np.stack([bp, bp, bp], axis=-1)
        items = [img, gt, pr, bp_rgb]
        if setback_preds is not None:
            sp = setback_preds[i].detach().cpu().numpy().astype(np.uint8)
            sp_rgb = np.zeros((*sp.shape, 3), dtype=np.uint8)
            sp_rgb[sp == 1] = SETBACK_COLORS_RGB[1]
            sp_rgb[sp == 2] = SETBACK_COLORS_RGB[2]
            items.append(sp_rgb)
        sz = 256
        panels = [cv2.resize(x, (sz, sz), interpolation=cv2.INTER_NEAREST if idx > 0 else cv2.INTER_AREA) for idx, x in enumerate(items)]
        rows.append(np.concatenate(panels, axis=1))
    if rows:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_path, optimize=True)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: MPZPTriHeadLoss,
    device: torch.device,
    use_bf16: bool,
    vis_path: Optional[Path] = None,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    total_loss = 0.0
    n_batches = 0
    bnd_tp = bnd_fp = bnd_fn = 0.0
    stb_tp = stb_fp = stb_fn = 0.0
    saved_vis = False

    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        imgs = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        bnds = batch["boundary"].to(device, non_blocking=True)
        stbs = batch["setback"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(imgs)
            losses = criterion(out, masks, bnds, stbs)

        total_loss += float(losses["loss"].item())
        n_batches += 1

        preds = out["zone_logits"].argmax(dim=1)
        update_confusion_matrix(cm, preds.cpu().numpy(), masks.cpu().numpy())

        bnd_probs = torch.sigmoid(out["boundary_logits"].float())
        bnd_bin = (bnd_probs >= 0.45) & (masks.unsqueeze(1) != IGNORE_INDEX)
        bnd_gt = (bnds >= 0.5) & (masks.unsqueeze(1) != IGNORE_INDEX)
        bnd_tp += float((bnd_bin & bnd_gt).sum().item())
        bnd_fp += float((bnd_bin & ~bnd_gt).sum().item())
        bnd_fn += float((~bnd_bin & bnd_gt).sum().item())

        stb_preds = out["setback_logits"].argmax(dim=1)
        stb_valid = stbs != IGNORE_INDEX
        if bool(stb_valid.any()):
            stb_p_fg = (stb_preds > 0) & stb_valid
            stb_g_fg = (stbs > 0) & stb_valid
            stb_tp += float(((stb_preds == stbs) & stb_g_fg).sum().item())
            stb_fp += float((stb_p_fg & (stb_preds != stbs)).sum().item())
            stb_fn += float((stb_g_fg & (stb_preds != stbs)).sum().item())

        if vis_path is not None and not saved_vis:
            render_val_visual(imgs, masks, preds, bnd_probs, vis_path, setback_preds=stb_preds)
            saved_vis = True

    miou, per_class = compute_iou_metrics(cm)
    bnd_f1 = (2.0 * bnd_tp) / max(1e-6, 2.0 * bnd_tp + bnd_fp + bnd_fn)
    stb_f1 = (2.0 * stb_tp) / max(1e-6, 2.0 * stb_tp + stb_fp + stb_fn)
    return {
        "val_loss": round(total_loss / max(1, n_batches), 4),
        "val_miou": miou,
        "val_boundary_f1": round(bnd_f1, 4),
        "val_setback_f1": round(stb_f1, 4),
        "per_class_iou": per_class,
    }


def maybe_unassign_colab(enabled: bool) -> None:
    if not enabled:
        return
    try:
        from google.colab import runtime  # type: ignore

        print("[Colab Guard] Flushing complete -> calling google.colab.runtime.unassign()...", flush=True)
        time.sleep(2.0)
        runtime.unassign()
    except Exception as exc:
        print(f"[Colab Guard] Not running inside Google Colab ({exc}); skipping unassign.", flush=True)


def run_vram_probe(cfg: Dict[str, Any], device: torch.device, use_bf16: bool) -> Dict[str, Any]:
    """Run 2 real fwd/bwd/opt steps (+ EMA copy) at target config and assert >=10% VRAM headroom."""
    arch = str(cfg.get("arch", "segformer_b4"))
    img_size = int(cfg.get("img_size", 1024))
    batch_size = int(cfg.get("batch_size", 14))
    grad_ckpt = bool(cfg.get("grad_checkpointing", False))

    model = build_model(arch=arch, num_classes=NUM_CLASSES, pretrained=False, grad_checkpointing=grad_ckpt).to(device)
    ema_model = copy.deepcopy(model).eval()
    if bool(cfg.get("compile", False)) and device.type == "cuda":
        model = torch.compile(model)  # type: ignore
    criterion = MPZPTriHeadLoss().to(device)
    optimizer = build_optimizer(model, lr=1e-4, weight_decay=1e-2, encoder_lr_mult=0.25, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(2):
        imgs = torch.randn(batch_size, 3, img_size, img_size, device=device)
        masks = torch.randint(0, NUM_CLASSES, (batch_size, img_size, img_size), device=device)
        bnds = torch.randint(0, 2, (batch_size, 1, img_size, img_size), device=device).float()
        stbs = torch.randint(0, 3, (batch_size, img_size, img_size), device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(imgs)
            loss = criterion(out, masks, bnds, stbs)["loss"]
        loss.backward()
        optimizer.step()
        raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
        update_ema(ema_model, raw_m, decay=0.995)

    peak_alloc_gb = 0.0
    peak_res_gb = 0.0
    total_gb = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if total_gb > 0 and peak_res_gb > 0.90 * total_gb:
            raise RuntimeError(
                f"[VRAM Probe] FAIL: reserved {peak_res_gb:.2f} GB exceeds 90% of {total_gb:.1f} GB VRAM -> trigger fallback!"
            )

    res = {
        "mode": "vram_probe",
        "arch": arch,
        "img_size": img_size,
        "batch_size": batch_size,
        "compile": bool(cfg.get("compile", False)),
        "grad_checkpointing": grad_ckpt,
        "peak_vram_gb": round(peak_alloc_gb, 2),
        "peak_reserved_gb": round(peak_res_gb, 2),
        "total_vram_gb": round(total_gb, 2),
        "status": "PASS",
    }
    print(f"[VRAM Probe] PASS | {res}", flush=True)
    return res


def _load_resume_checkpoint(last_ckpt: Path, prev_ckpt: Path, device: torch.device) -> Optional[Dict[str, Any]]:
    """Load `last.pt` with automatic fallback to `last_prev.pt` if `last.pt` was truncated mid-write."""
    for candidate in (last_ckpt, prev_ckpt):
        if not candidate.exists():
            continue
        try:
            state = torch.load(candidate, map_location=device, weights_only=False)
            if isinstance(state, dict) and "model" in state and "optimizer" in state:
                return state
        except Exception as exc:
            print(f"[Resume Warning] Failed loading {candidate.name} ({exc}); trying fallback...", flush=True)
    return None


def run_training(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg.get("checkpoint_dir") or out_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device_str = cfg.get("device", "auto")
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    if bool(cfg.get("vram_probe", False)):
        return run_vram_probe(cfg, device, use_bf16)

    # Resolve data directory (unpack tar shards to fast local SSD if provided!)
    if cfg.get("shards_dir"):
        local_data = Path(cfg.get("local_cache_dir", "/content/mpzp_data")).resolve()
        data_root = unpack_tar_shards(Path(cfg["shards_dir"]).resolve(), local_data)
    else:
        data_root = Path(cfg["data_dir"]).resolve()

    dry_run = bool(cfg.get("dry_run", False))
    overfit_sanity = bool(cfg.get("overfit_sanity", False))
    img_size = int(cfg.get("img_size", 512))
    # F6: Validate at native full 1024px resolution in full training runs (or native CenterCrop in dry-run)
    val_img_size = int(cfg.get("val_img_size") or (img_size if (dry_run or overfit_sanity) else 1024))
    batch_size = int(cfg.get("batch_size", 16))
    val_batch_size = int(cfg.get("val_batch_size") or max(1, batch_size // 2 if val_img_size > img_size else batch_size))
    grad_accum = max(1, int(cfg.get("grad_accum", 1)))
    epochs = 1 if (dry_run or overfit_sanity) else int(cfg.get("epochs", 15))
    max_steps = cfg.get("max_steps")
    if dry_run and max_steps is None:
        max_steps = 4
    if overfit_sanity and max_steps is None:
        max_steps = 25

    seed = int(cfg.get("seed", 42))
    train_max = 32 if overfit_sanity else (max_steps * batch_size * 2 if dry_run else None)
    val_max = 16 if (dry_run or overfit_sanity) else None

    train_ds = MPZPTileDataset(
        data_root,
        split="train",
        img_size=img_size,
        is_train=not overfit_sanity,
        seed=seed,
        max_samples=train_max,
        strict_validate=dry_run or overfit_sanity,
    )

    # F20: Never silently fall back to `train` split during real training!
    has_val = (data_root / "val").exists() and any((data_root / "val").rglob("*_img.jpg"))
    if not has_val:
        if dry_run or overfit_sanity:
            val_split = "train"
        else:
            raise FileNotFoundError(
                f"Validation split missing under {data_root / 'val'}! Refusing silent fallback to train split."
            )
    else:
        val_split = "val"

    val_ds = MPZPTileDataset(
        data_root,
        split=val_split,
        img_size=val_img_size,
        is_train=False,
        seed=seed + 1,
        max_samples=val_max,
        strict_validate=dry_run or overfit_sanity,
        native_val_scale=True,
    )

    # F15: Adaptive CPU worker count + prefetch_factor on GPU
    cfg_nw = cfg.get("num_workers", "auto")
    if dry_run or device.type == "cpu":
        num_workers = 0
    elif cfg_nw == "auto" or cfg_nw is None:
        num_workers = min(max(2, (os.cpu_count() or 4) - 2), 16)
    else:
        num_workers = int(cfg_nw)
    val_workers = min(4, num_workers)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) >= batch_size),
        persistent_workers=(num_workers > 0),
        prefetch_factor=(4 if num_workers > 0 else None),
        worker_init_fn=make_worker_init_fn(seed) if num_workers > 0 else None,
        generator=dl_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(val_workers > 0),
        prefetch_factor=(2 if val_workers > 0 else None),
        worker_init_fn=make_worker_init_fn(seed + 10_000) if val_workers > 0 else None,
    )

    arch = "resnet18_unet" if (dry_run and cfg.get("arch_dry_run_override", True)) else str(cfg.get("arch", "segformer_b4"))
    pretrained = False if dry_run else bool(cfg.get("pretrained", True))
    grad_ckpt = bool(cfg.get("grad_checkpointing", False))
    model = build_model(arch=arch, num_classes=NUM_CLASSES, pretrained=pretrained, grad_checkpointing=grad_ckpt).to(device)
    ema_model = copy.deepcopy(model).eval()

    stats_path = Path(cfg.get("stats_path", "data/dataset_stats.json"))
    class_weights = compute_class_weights_from_stats(stats_path).to(device)
    criterion = MPZPTriHeadLoss(class_weights=class_weights).to(device)

    lr = float(cfg.get("lr", 3e-4))
    wd = float(cfg.get("weight_decay", 1e-2))
    enc_lr_mult = float(cfg.get("encoder_lr_mult", 0.25))
    optimizer = build_optimizer(model, lr=lr, weight_decay=wd, encoder_lr_mult=enc_lr_mult, device=device)

    steps_per_epoch = max(1, min(len(train_loader), int(max_steps)) if max_steps else len(train_loader))
    opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch / grad_accum))
    total_opt_steps = max(1, epochs * opt_steps_per_epoch)
    warmup_steps = max(1, int(0.08 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    best_miou = -1.0
    global_step = 0
    last_ckpt = ckpt_dir / "last.pt"
    prev_ckpt = ckpt_dir / "last_prev.pt"
    best_ckpt = ckpt_dir / "best_miou.pt"

    # F2: Intra-stage crash recovery (`--resume auto`) vs clean inter-stage weight transfer (`--init-from`)
    resumed = False
    if cfg.get("resume") == "auto":
        state = _load_resume_checkpoint(last_ckpt, prev_ckpt, device)
        if state is not None:
            model.load_state_dict(state["model"])
            ema_model.load_state_dict(state["ema_model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start_epoch = int(state["epoch"]) + 1
            best_miou = float(state.get("best_miou", -1.0))
            global_step = int(state.get("global_step", 0))
            resumed = True
            print(f"[Resume] Loaded {last_ckpt} at epoch {start_epoch} (best_miou={best_miou:.4f})", flush=True)

    init_from = cfg.get("init_from")
    if not resumed and init_from:
        init_path = Path(init_from)
        if not init_path.exists():
            raise FileNotFoundError(f"--init-from checkpoint not found: {init_path}")
        init_state = torch.load(init_path, map_location=device, weights_only=False)
        weights = init_state.get("ema_model") or init_state.get("model") or init_state
        model.load_state_dict(weights, strict=True)
        ema_model.load_state_dict(weights, strict=True)
        start_epoch = 0
        best_miou = -1.0
        global_step = 0
        print(
            f"[Init-From] Loaded clean weights from {init_path} -> fresh AdamW(lr={lr:.2e}), "
            f"fresh cosine warmup ({warmup_steps}/{total_opt_steps} steps), epochs=0..{epochs}",
            flush=True,
        )

    if bool(cfg.get("compile", False)) and device.type == "cuda" and not dry_run:
        print("[H100] Compiling model with torch.compile(mode='default')...", flush=True)
        model = torch.compile(model)  # type: ignore

    local_ckpt_dir = Path(cfg["local_ckpt_dir"]).resolve() if cfg.get("local_ckpt_dir") else None
    print(
        f"[Train] arch={arch} | device={device} | bf16={use_bf16} | fused_adamw={device.type == 'cuda'} | "
        f"img={img_size} | val_img={val_img_size} | bs={batch_size}x{grad_accum} | workers={num_workers} | "
        f"train={len(train_ds)} | val({val_split})={len(val_ds)} | epochs={start_epoch}->{epochs} | "
        f"head_lr={lr:.2e} | enc_lr={lr*enc_lr_mult:.2e} | dry_run={dry_run}",
        flush=True,
    )

    metrics_csv = out_dir / "metrics.csv"
    write_hdr = not metrics_csv.exists()
    step_losses: List[float] = []

    try:
        for epoch in range(start_epoch, epochs):
            t0 = time.time()
            model.train()
            ep_loss = 0.0
            ep_steps = 0
            optimizer.zero_grad(set_to_none=True)

            step_iter = enumerate(train_loader)
            if overfit_sanity:
                def _repeat_loader():
                    s = 0
                    while s < int(max_steps):
                        for b in train_loader:
                            yield s, b
                            s += 1
                            if s >= int(max_steps):
                                break
                step_iter = _repeat_loader()

            for step, batch in step_iter:
                if max_steps is not None and step >= int(max_steps):
                    break
                imgs = batch["image"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)
                bnds = batch["boundary"].to(device, non_blocking=True)
                stbs = batch["setback"].to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(imgs)
                    losses = criterion(out, masks, bnds, stbs)
                    loss = losses["loss"]

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss encountered at epoch {epoch} step {step}: {loss.item()}")

                (loss / float(grad_accum)).backward()

                is_last_step = (step + 1) >= steps_per_epoch
                if (step + 1) % grad_accum == 0 or is_last_step:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
                    update_ema(ema_model, raw_model, decay=0.995)
                    global_step += 1

                lv = float(loss.item())
                step_losses.append(lv)
                ep_loss += lv
                ep_steps += 1

                if dry_run or overfit_sanity or step % 20 == 0:
                    print(
                        f"  ep {epoch+1}/{epochs} step {step+1}/{steps_per_epoch} | "
                        f"loss={lv:.4f} (ce={losses['loss_ce']:.3f}, dice={losses['loss_dice']:.3f}, "
                        f"lov={losses['loss_lovasz']:.3f}, bnd={losses['loss_boundary']:.3f}, "
                        f"stb={losses['loss_setback']:.3f}) | lr={scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

            avg_train_loss = round(ep_loss / max(1, ep_steps), 4)
            eval_target = ema_model if not overfit_sanity else (model._orig_mod if hasattr(model, "_orig_mod") else model)
            val_metrics = validate(
                eval_target,
                val_loader,
                criterion,
                device,
                use_bf16=use_bf16,
                vis_path=out_dir / f"val_epoch_{epoch+1:02d}.png",
                max_steps=2 if dry_run else None,
            )
            dt = time.time() - t0
            print(
                f"[Epoch {epoch+1}/{epochs}] train_loss={avg_train_loss:.4f} | "
                f"val_loss={val_metrics['val_loss']:.4f} | val_mIoU={val_metrics['val_miou']:.4f} | "
                f"bnd_F1={val_metrics['val_boundary_f1']:.4f} | stb_F1={val_metrics['val_setback_f1']:.4f} | {dt:.1f}s",
                flush=True,
            )

            raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            is_best = (val_metrics["val_miou"] > best_miou) or (not best_ckpt.exists())
            if is_best:
                best_miou = max(best_miou, val_metrics["val_miou"])

            payload = {
                "arch": arch,
                "num_classes": NUM_CLASSES,
                "img_size": img_size,
                "val_img_size": val_img_size,
                "epoch": epoch,
                "global_step": global_step,
                "best_miou": best_miou,
                "model": raw_model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "val_metrics": val_metrics,
            }
            atomic_torch_save(payload, last_ckpt, backup_path=prev_ckpt, stage_dir=local_ckpt_dir)
            if is_best:
                atomic_torch_save(payload, best_ckpt, stage_dir=local_ckpt_dir)
                atomic_save_safetensors(
                    {k: v.detach().cpu().contiguous() for k, v in ema_model.state_dict().items()},
                    ckpt_dir / "mpzp-seg-base.safetensors",
                    stage_dir=local_ckpt_dir,
                )

            with metrics_csv.open("a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if write_hdr:
                    w.writerow(["epoch", "train_loss", "val_loss", "val_miou", "val_boundary_f1", "val_setback_f1", "seconds"])
                    write_hdr = False
                w.writerow([epoch + 1, avg_train_loss, val_metrics["val_loss"], val_metrics["val_miou"], val_metrics["val_boundary_f1"], val_metrics["val_setback_f1"], round(dt, 1)])

        summary = {
            "arch": arch,
            "device": str(device),
            "bf16": use_bf16,
            "img_size": img_size,
            "val_img_size": val_img_size,
            "steps_run": len(step_losses),
            "first_loss": round(step_losses[0], 4) if step_losses else None,
            "last_loss": round(step_losses[-1], 4) if step_losses else None,
            "final_lr": float(scheduler.get_last_lr()[0]),
            "best_miou": round(best_miou, 4),
            "last_ckpt": str(last_ckpt),
            "best_ckpt": str(best_ckpt),
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if overfit_sanity and len(step_losses) >= 2:
            drop_pct = (step_losses[0] - step_losses[-1]) / max(1e-6, step_losses[0]) * 100.0
            print(f"[Overfit Sanity] loss {step_losses[0]:.4f} -> {step_losses[-1]:.4f} ({drop_pct:.1f}% drop)", flush=True)
            if drop_pct < 15.0:
                raise RuntimeError(f"Overfit sanity gate FAILED: only {drop_pct:.1f}% loss drop on 32 tiles!")

        return summary
    finally:
        maybe_unassign_colab(bool(cfg.get("auto_unassign", False)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Polish MPZP Tri-Head segmentation model")
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--shards-dir", type=str, default=None)
    parser.add_argument("--local-cache-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--local-ckpt-dir", type=str, default=None, help="Fast local SSD staging dir before syncing to Drive")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--val-img-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--encoder-lr-mult", type=float, default=None, help="LR multiplier for pretrained encoder (default 0.25)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None, help="Load clean weights from prior stage with fresh LR/scheduler")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=str, default=None)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--vram-probe", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overfit-sanity", action="store_true")
    parser.add_argument("--auto-unassign", action="store_true")
    args = parser.parse_args()

    cfg: Dict[str, Any] = {
        "arch": "segformer_b4",
        "data_dir": "data/tiles",
        "out_dir": "out/run",
        "epochs": 15,
        "batch_size": 28,
        "grad_accum": 1,
        "img_size": 512,
        "val_img_size": 1024,
        "lr": 3e-4,
        "encoder_lr_mult": 0.25,
        "weight_decay": 1e-2,
        "num_workers": "auto",
        "device": "auto",
        "pretrained": True,
        "seed": 42,
    }
    if args.config:
        loaded = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cfg.update(loaded)

    for k in [
        "arch", "data_dir", "shards_dir", "local_cache_dir", "out_dir",
        "checkpoint_dir", "local_ckpt_dir", "epochs", "batch_size", "grad_accum", "img_size",
        "val_img_size", "lr", "encoder_lr_mult", "device", "resume", "init_from", "max_steps", "num_workers",
    ]:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    if args.compile:
        cfg["compile"] = True
    if args.grad_checkpointing:
        cfg["grad_checkpointing"] = True
    if args.vram_probe:
        cfg["vram_probe"] = True
    if args.dry_run:
        cfg["dry_run"] = True
    if args.overfit_sanity:
        cfg["overfit_sanity"] = True
    if args.auto_unassign:
        cfg["auto_unassign"] = True

    summary = run_training(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
