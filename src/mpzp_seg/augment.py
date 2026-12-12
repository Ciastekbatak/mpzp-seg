"""Polish archival MPZP scan-degradation augmentations (Albumentations 2.x + fast OpenCV scan simulator).

Design details:
- Exposes `reseed(seed)` so DataLoader `worker_init_fn` gives every forked worker independent
  NumPy + Albumentations 2.x RNG streams.
- Validation (`is_train=False`) never downscales 1024px tiles to 512px (which would distort scale &
  alias thin lines). Uses native 1:1 scale (full tile or native CenterCrop).
- Crops a compact pre-affine window before `A.Affine` (~2.6x faster at 512px) and uses fast
  integer noise instead of float64 `rng.normal` over 1024x1024x3.
- Preserves semantic Polish MPZP color fills (sepia cast applied strictly to bright paper > 195,
  subtle hue_shift <= 3), limits Stage-2 affine border waste, and adds `ToGray(p=0.14)` for real
  1990s B&W archival municipal photocopies.
"""

from __future__ import annotations

from typing import Tuple

import albumentations as A
import cv2
import numpy as np

from mpzp_seg.geometry import colorize_mask
from mpzp_seg.taxonomy import IGNORE_INDEX

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def simulate_polish_archival_scan(
    image: np.ndarray,
    rng: np.random.Generator,
    strength: float = 1.0,
) -> np.ndarray:
    """Apply realistic archival paper-scan artifacts while preserving semantic MPZP zoning colors."""
    out = image.astype(np.float32)
    h, w, _ = out.shape

    # 1. Aged paper sepia cast strictly on near-white paper pixels (keeps MN yellow / MN_U orange / U pink intact!)
    if rng.random() < 0.50 * strength:
        luma = 0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]
        paper_weight = np.clip((luma - 195.0) / 60.0, 0.0, 1.0)[:, :, None]
        tint = np.array(
            [
                rng.uniform(0.98, 1.01),
                rng.uniform(0.95, 0.99),
                rng.uniform(0.86, 0.94),
            ],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        out = out * (1.0 - paper_weight) + (out * tint) * paper_weight

    # 2. Faint synthetic cadastral parcel-grid / mapa zasadnicza line noise
    if rng.random() < 0.40 * strength:
        grid = np.zeros((h, w), dtype=np.uint8)
        step = int(rng.integers(56, 128))
        angle = float(rng.uniform(-22.0, 22.0))
        grid[::step, :] = 1
        grid[:, ::step] = 1
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        grid = cv2.warpAffine(grid, M, (w, h), flags=cv2.INTER_NEAREST)
        alpha = float(rng.uniform(0.08, 0.20))
        mask_g = grid > 0
        out[mask_g] = out[mask_g] * (1.0 - alpha) + 85.0 * alpha

    # 3. Mild scanner illumination vignette / uneven fold shading (computed at 1/8 res -> super fast!)
    if rng.random() < 0.35 * strength:
        sh, sw = max(8, h // 8), max(8, w // 8)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        cx = float(rng.uniform(0.2, 0.8)) * sw
        cy = float(rng.uniform(0.2, 0.8)) * sh
        dist = np.sqrt(((xx - cx) / max(sw, 1)) ** 2 + ((yy - cy) / max(sh, 1)) ** 2)
        shade_small = 1.0 - float(rng.uniform(0.05, 0.14)) * np.clip(dist, 0.0, 1.2)
        shade = cv2.resize(shade_small, (w, h), interpolation=cv2.INTER_LINEAR)
        out *= shade[:, :, None]

    # 4. Fast integer scanner grain (avoids slow float64 rng.normal over 1024x1024x3)
    if rng.random() < 0.45 * strength:
        amp = int(rng.integers(4, 12))
        noise = rng.integers(-amp, amp + 1, size=out.shape, dtype=np.int16)
        out += noise.astype(np.float32)

    return np.clip(out, 0, 255).astype(np.uint8)


class ArchivalScanTransform:
    """Albumentations 2.x callable applying pixel-locked geometric + archival scan transforms."""

    def __init__(
        self,
        img_size: int = 512,
        is_train: bool = True,
        seed: int = 42,
        native_val_scale: bool = True,
    ) -> None:
        self.img_size = int(img_size)
        self.is_train = bool(is_train)
        self.native_val_scale = bool(native_val_scale)
        self.rng = np.random.default_rng(int(seed))

        if self.is_train:
            # Stage 2 (1024px == full tile): lower affine prob & tighter scale/angle to avoid excessive border padding
            is_full_tile = self.img_size >= 1024
            aff_p = 0.35 if is_full_tile else 0.60
            aff_scale = (0.94, 1.15) if is_full_tile else (0.86, 1.16)
            aff_rot = (-4.0, 4.0) if is_full_tile else (-6.0, 6.0)

            self.geo = A.Compose(
                [
                    A.RandomRotate90(p=0.5),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.Affine(
                        scale=aff_scale,
                        rotate=aff_rot,
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=255,
                        fill_mask=IGNORE_INDEX,
                        p=aff_p,
                    ),
                    A.RandomCrop(height=self.img_size, width=self.img_size, p=1.0),
                ],
                additional_targets={"boundary": "mask", "setback": "mask"},
                seed=int(seed),
            )
            self.photo = A.Compose(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.16, p=0.55),
                    A.HueSaturationValue(hue_shift_limit=3, sat_shift_limit=12, val_shift_limit=10, p=0.40),
                    A.ToGray(p=0.14),
                    A.ImageCompression(quality_range=(40, 88), p=0.50),
                    A.OneOf(
                        [
                            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                            A.Sharpen(alpha=(0.15, 0.35), lightness=(0.8, 1.0), p=1.0),
                        ],
                        p=0.30,
                    ),
                ],
                seed=int(seed) + 1,
            )
        else:
            # F6: Never resize a 1024px tile down to 512px during validation — preserve exact 1:1 native pixel scale!
            if self.native_val_scale:
                self.geo = A.Compose(
                    [A.CenterCrop(height=self.img_size, width=self.img_size, p=1.0)],
                    additional_targets={"boundary": "mask", "setback": "mask"},
                    seed=int(seed),
                )
            else:
                self.geo = A.Compose(
                    [A.Resize(height=self.img_size, width=self.img_size, interpolation=cv2.INTER_AREA)],
                    additional_targets={"boundary": "mask", "setback": "mask"},
                    seed=int(seed),
                )
            self.photo = None

    def reseed(self, seed: int) -> None:
        """Re-seed both NumPy and Albumentations 2.x internal RNGs (required per forked DataLoader worker!)."""
        s = int(seed) % (2**31 - 1)
        self.rng = np.random.default_rng(s)
        self.geo.set_random_seed(s)
        if self.photo is not None:
            self.photo.set_random_seed(s + 1)

    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        boundary: np.ndarray,
        setback: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if setback is None:
            setback = np.full(mask.shape, IGNORE_INDEX, dtype=np.uint8)
        h, w = image.shape[:2]

        # F15: Pre-crop a compact window before Affine when img_size < tile size (avoids 4x wasted Affine compute!)
        if self.is_train and h > self.img_size + 128 and w > self.img_size + 128:
            win = min(h, w, int(self.img_size * 1.25))
            y0 = int(self.rng.integers(0, h - win + 1))
            x0 = int(self.rng.integers(0, w - win + 1))
            image = image[y0 : y0 + win, x0 : x0 + win]
            mask = mask[y0 : y0 + win, x0 : x0 + win]
            boundary = boundary[y0 : y0 + win, x0 : x0 + win]
            setback = setback[y0 : y0 + win, x0 : x0 + win]
            h, w = win, win

        if h < self.img_size or w < self.img_size:
            pad_h = max(0, self.img_size - h)
            pad_w = max(0, self.img_size - w)
            image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=IGNORE_INDEX)
            boundary = cv2.copyMakeBorder(boundary, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            setback = cv2.copyMakeBorder(setback, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=IGNORE_INDEX)

        out = self.geo(image=image, mask=mask, boundary=boundary, setback=setback)
        img_out = out["image"]
        mask_out = out["mask"]
        bnd_out = out["boundary"]
        stb_out = out["setback"]

        # Ensure padding from Affine (IGNORE_INDEX=255) is converted cleanly to 0 on boundary & 255 on setback
        bnd_out = np.where(mask_out == IGNORE_INDEX, 0, bnd_out).astype(np.uint8)
        stb_out = np.where(mask_out == IGNORE_INDEX, IGNORE_INDEX, stb_out).astype(np.uint8)

        if self.is_train and self.photo is not None:
            img_out = simulate_polish_archival_scan(img_out, self.rng, strength=1.0)
            img_out = self.photo(image=img_out)["image"]

        return img_out, mask_out, bnd_out, stb_out


def normalize_image_tensor(image: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (H, W, 3) to float32 CHW ImageNet-normalized array."""
    arr = image.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def build_augment_preview_grid(
    samples: list[Tuple[np.ndarray, np.ndarray, np.ndarray, str]],
    img_size: int = 512,
    panel_size: int = 288,
) -> np.ndarray:
    """Render visual QA sheet: [Original | Scan Aug 1 + Mask | Scan Aug 2 + Mask | Scan Aug 3 + Edges]."""
    tf = ArchivalScanTransform(img_size=img_size, is_train=True, seed=1337)
    rows = []
    for img, msk, bnd, title in samples:
        orig_p = cv2.resize(img, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
        panels = [orig_p]
        for k in range(3):
            ai, am, ab, _ = tf(img, msk, bnd)
            ai_s = cv2.resize(ai, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
            am_s = cv2.resize(am, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST)
            ab_s = cv2.resize(ab, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST)
            if k == 2:
                vis = ai_s.copy()
                vis[ab_s > 127] = (255, 0, 128)
                panels.append(vis)
            else:
                ov = cv2.addWeighted(ai_s, 0.72, colorize_mask(am_s), 0.28, 0)
                panels.append(ov)
        row = np.concatenate(panels, axis=1)
        hdr = np.full((28, row.shape[1], 3), 24, dtype=np.uint8)
        cv2.putText(
            hdr,
            f"{title}  |  Orig  |  Aug 1 (Scan+Overlay)  |  Aug 2 (Scan+Overlay)  |  Aug 3 (Degraded Scan + Magenta Synced Edges)",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        rows.append(np.concatenate([hdr, row], axis=0))
    return np.concatenate(rows, axis=0)
