"""Mask, midline, crop, breast region and contact sheets for one picture."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import List, Tuple

import numpy as np
from skimage.transform import resize

from side.outline import find_outline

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
WALL_MARGIN = 0.3  # degrees C; tissue no warmer than the wall plus this is listed as possible wall
WARM_MARGIN = 2.0  # degrees C; outside the outline, anything warmer than the wall plus this is not background


@dataclass
class Prepared:
    woman: str
    temp: np.ndarray          # 224x224 float32, degrees C
    mask: np.ndarray          # 224x224 bool, torso
    mid_x: float              # edge coordinate in the original 320-wide picture
    background: Tuple[float, float]  # picture-left, picture-right mean degrees C, without warm things


@dataclass
class PictureCheck:
    """Label-free numbers for the visual check. They describe one picture and change nothing in it."""
    woman: str
    wall_pixels: int      # picture pixels in the breast region, either side, that may be wall inside the
                          # outline: no warmer than the estimated wall there plus WALL_MARGIN
    mid_x: float          # as in Prepared
    torso_columns: int    # first to last torso column, both included
    touches_edge: bool    # the torso reaches the first or last picture column


def _background(temp: np.ndarray, mask: np.ndarray, wall: np.ndarray, mid_x: float) -> Tuple[float, float]:
    """Mean temperature left and right of the midline, outside the outline.

    Skin that is not joined to the outline (neck or face behind a collar), warmed clothes and the
    blurred rim of the body are left out: they are clearly warmer than the wall there."""
    cols = np.arange(temp.shape[1]) + 0.5
    free = ~mask & (temp <= wall + WARM_MARGIN)
    sides = []
    for side in (cols < mid_x, cols > mid_x):
        sel = free & side[None, :]
        sides.append(temp[sel])
    if min(len(s) for s in sides) < MIN_BACKGROUND_PIXELS:
        both = temp[free]
        return float(both.mean()), float(both.mean())
    return float(sides[0].mean()), float(sides[1].mean())


def prepare(woman: str, temp: np.ndarray) -> Prepared:
    return prepare_and_check(woman, temp)[0]


def prepare_and_check(woman: str, temp: np.ndarray) -> Tuple[Prepared, PictureCheck]:
    """The body outline comes from side/outline.py, whose docstring names the weaker rules it may use.

    Without a wall, a body or enough of the torso, a ValueError names the woman; there is no other rule
    to fall back on.
    """
    temp = np.asarray(temp, dtype=np.float64)
    try:
        found = find_outline(temp)
    except ValueError as e:
        raise ValueError(f'{woman}: {e}') from e
    mask = found.mask
    torso_cols = np.flatnonzero(mask[TORSO_ROWS[0]:TORSO_ROWS[1]].mean(axis=0) > TORSO_FRACTION)
    if len(torso_cols) < MIN_TORSO_COLUMNS:
        raise ValueError(f'{woman}: too few torso columns ({len(torso_cols)} < '
                         f'{MIN_TORSO_COLUMNS}); the torso is cut off or missing')
    mid_x = (torso_cols[0] + torso_cols[-1] + 1) / 2
    h = min(mid_x, PICTURE_W - mid_x, MAX_HALF_WIDTH)
    if h < MIN_HALF_WIDTH:
        raise ValueError(f'{woman}: midline {mid_x} too close to the picture edge '
                         f'(half-width {h} < {MIN_HALF_WIDTH}); one breast is cut off')
    if h == MAX_HALF_WIDTH and mid_x % 1:
        h -= 0.5   # a midline between two columns: whole-column bounds that stay centred on it
    lo, hi = int(round(mid_x - h)), int(round(mid_x + h))
    lo, hi = max(lo, 0), min(hi, PICTURE_W)
    crop_t = temp[TOP_CROP:, lo:hi]
    crop_m = mask[TOP_CROP:, lo:hi].astype(np.float64)
    out_t = resize(crop_t, (SIZE, SIZE), order=1, mode='edge', anti_aliasing=False)
    out_m = resize(crop_m, (SIZE, SIZE), order=1, mode='edge', anti_aliasing=False) > MASK_LEVEL
    prepared = Prepared(woman=woman, temp=out_t.astype(np.float32), mask=out_m,
                        mid_x=float(mid_x), background=_background(temp, mask, found.wall, mid_x))
    maybe_wall = mask & (temp <= found.wall + WALL_MARGIN)
    check = PictureCheck(woman=woman, wall_pixels=_count_in_region(maybe_wall, lo, hi, prepared),
                         mid_x=float(mid_x), torso_columns=int(torso_cols[-1] - torso_cols[0] + 1),
                         touches_edge=bool(torso_cols[0] == 0 or torso_cols[-1] == PICTURE_W - 1))
    return prepared, check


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


def _both_sides(region: np.ndarray) -> np.ndarray:
    """The breast region of both halves on the full 224x224 grid."""
    return np.concatenate([region, region[:, ::-1]], axis=1)


def _count_in_region(pixels: np.ndarray, lo: int, hi: int, p: Prepared) -> int:
    """How many of the picture `pixels` have their centre in the breast region of `p`."""
    rows, cols = np.nonzero(pixels[TOP_CROP:, lo:hi])
    r = ((rows + 0.5) * SIZE / (pixels.shape[0] - TOP_CROP)).astype(int)
    c = ((cols + 0.5) * SIZE / (hi - lo)).astype(int)
    return int(_both_sides(breast_region(p))[r, c].sum())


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
            full = _both_sides(breast_region(p)).astype(float)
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
