"""Mask, midline, crop, breast region and contact sheets for one picture."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import List, Tuple

import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.filters import threshold_otsu
from skimage.transform import resize

PICTURE_W = 320
SIZE = 224
HALF = SIZE // 2
MIN_TORSO_COLUMNS = 100
MIN_HALF_WIDTH = 80
MAX_HALF_WIDTH = 140
MIN_BACKGROUND_PIXELS = 50
REGION_ROWS = (70, 180)
PER_SHEET = 12
TORSO_ROWS = (60, 220)
TORSO_FRACTION = 0.5
TOP_CROP = 10
MASK_LEVEL = 0.5   # resized mask values above this count as torso


@dataclass
class Prepared:
    woman: str
    temp: np.ndarray          # 224x224 float32, degrees C
    mask: np.ndarray          # 224x224 bool, torso
    mid_x: float              # edge coordinate in the original 320-wide picture
    background: Tuple[float, float]  # picture-left, picture-right mean degrees C


def _background(temp: np.ndarray, mask: np.ndarray, mid_x: float) -> Tuple[float, float]:
    cols = np.arange(temp.shape[1]) + 0.5
    free = ~mask
    sides = []
    for side in (cols < mid_x, cols > mid_x):
        sel = free & side[None, :]
        sides.append(temp[sel])
    if min(len(s) for s in sides) < MIN_BACKGROUND_PIXELS:
        both = temp[free]
        return float(both.mean()), float(both.mean())
    return float(sides[0].mean()), float(sides[1].mean())


def prepare(woman: str, temp: np.ndarray) -> Prepared:
    temp = np.asarray(temp, dtype=np.float64)
    mask = binary_fill_holes(temp > threshold_otsu(temp))
    torso_cols = np.flatnonzero(mask[TORSO_ROWS[0]:TORSO_ROWS[1]].mean(axis=0) > TORSO_FRACTION)
    if len(torso_cols) < MIN_TORSO_COLUMNS:
        raise ValueError(f'{woman}: too few torso columns ({len(torso_cols)} < '
                         f'{MIN_TORSO_COLUMNS}); the torso is cut off or missing')
    mid_x = (torso_cols[0] + torso_cols[-1] + 1) / 2
    h = min(mid_x, PICTURE_W - mid_x, MAX_HALF_WIDTH)
    if h < MIN_HALF_WIDTH:
        raise ValueError(f'{woman}: midline {mid_x} too close to the picture edge '
                         f'(half-width {h} < {MIN_HALF_WIDTH}); one breast is cut off')
    lo, hi = int(round(mid_x - h)), int(round(mid_x + h))
    lo, hi = max(lo, 0), min(hi, PICTURE_W)
    crop_t = temp[TOP_CROP:, lo:hi]
    crop_m = mask[TOP_CROP:, lo:hi].astype(np.float64)
    out_t = resize(crop_t, (SIZE, SIZE), order=1, mode='edge', anti_aliasing=False)
    out_m = resize(crop_m, (SIZE, SIZE), order=1, mode='edge', anti_aliasing=False) > MASK_LEVEL
    return Prepared(woman=woman, temp=out_t.astype(np.float32), mask=out_m,
                    mid_x=float(mid_x), background=_background(temp, mask, mid_x))


def mirror(p: Prepared) -> Prepared:
    return replace(p, temp=np.ascontiguousarray(p.temp[:, ::-1]),
                   mask=np.ascontiguousarray(p.mask[:, ::-1]),
                   mid_x=PICTURE_W - p.mid_x, background=(p.background[1], p.background[0]))


def breast_region(p: Prepared) -> np.ndarray:
    """Tissue in both a pixel and its mirror, rows 70-179, half-picture coordinates.

    Column 111 is next to the midline.
    """
    left = p.mask[:, :HALF]
    right = p.mask[:, HALF:][:, ::-1]
    region = left & right
    region[:REGION_ROWS[0]] = False
    region[REGION_ROWS[1]:] = False
    return region


def contact_sheet(items: List[Prepared], out_dir: str) -> List[str]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for n, start in enumerate(range(0, len(items), PER_SHEET), start=1):
        chunk = items[start:start + PER_SHEET]
        fig, axes = plt.subplots(3, 4, figsize=(12, 9.6))
        for ax in axes.ravel():
            ax.axis('off')
        for ax, p in zip(axes.ravel(), chunk):
            region = breast_region(p)
            full = np.concatenate([region, region[:, ::-1]], axis=1).astype(float)
            ax.imshow(p.temp, cmap='gray', vmin=np.percentile(p.temp, 1),
                      vmax=np.percentile(p.temp, 99))
            ax.contour(p.mask.astype(float), levels=[0.5], colors='lime', linewidths=1.0)
            ax.contour(full, levels=[0.5], colors='red', linewidths=1.0)
            ax.axvline(HALF, color='magenta', linewidth=1.0)
            ax.set_title(p.woman, fontsize=11)
        fig.tight_layout()
        path = os.path.join(out_dir, f'sheet_{n:02d}.png')
        fig.savefig(path, dpi=100)
        plt.close(fig)
        paths.append(path)
    return paths
