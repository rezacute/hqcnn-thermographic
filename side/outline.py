"""Outline of the body in one thermal picture: a seeded watershed that follows the temperature edges.

An Otsu threshold is not used as the outline, because it puts breast skin that is only a few degrees
warmer than the wall on the wall side. Steps:

1. Wall temperature. A plane through the smooth area at the picture border that is clearly cooler than
   skin. Its level is the warmest large plateau, because chairs and clothes can be cooler than the wall.
   Skin can be smooth and cool too, so an area that is parted from warmer skin by soft shading only
   is not used as wall.
2. Certain wall. Not warmer than the plane and joined to the picture border, or a pocket (between arm
   and neck, for example) with a sharp edge all round.
3. Certain body. The inside of the filled Otsu mask.
4. Between the two, a watershed on the temperature gradient puts the line on the strongest edge.
5. An area outside the line that is warmer than the wall, and parted from the body by soft shading
   only, is given back to the body: a cool arm, or the cool side of a breast.

The whole method runs on the picture and on its mirror image and the two outlines are joined, so
the outline of a flipped picture is exactly the flipped outline. Nothing here knows a side label.

Weaker rules used on purpose, each only when the rule before it finds too little:

- wall area (step 1): smooth and cool area at the border, then smooth and cool area anywhere, then
  every cool pixel;
- certain body (step 3): the shrunken mask, then the mask itself when shrinking leaves nothing.

There is no other fallback: without a wall or without a body, a ValueError says which is missing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed

# Temperatures in degrees C, gradients in degrees C per pixel, lengths in pixels, areas in pixels.
SMOOTH_SIGMA = 1.0              # picture compared with the wall
EDGE_SIGMA = 1.2                # gradient that the line follows

# step 1, wall temperature
WALL_SMOOTH_SIGMA = 1.5
FLAT_SIGMA = 3
FLAT_GRADIENT = 0.05            # smooth means a gradient below this
COOL_MARGIN = 0.25              # wall is below Otsu by this share of the distance from Otsu to median skin
WALL_ERODE = (2, 1)             # border area; area anywhere
MIN_BORDER_WALL = 300           # fewer pixels: look for wall anywhere
MIN_FLAT_WALL = 50              # fewer pixels: use every cool pixel
SOFT_RIM = 12                   # an area with warm pixels this near ...
SOFT_RIM_PIXELS = 20            # ... at least this many of them ...
SOFT_RIM_GRADIENT = 0.15        # ... and a median gradient there below this is skin, not wall
PLATEAU_BIN = 0.25
PLATEAU_SHARE = 0.25            # a plateau: three neighbouring bins with this share of the wall area
PLANE_ROUNDS = 8
PLANE_TOLERANCE = (1.0, 0.85, 0.5)   # first distance from the plane, factor per round, last distance
PLANE_MIN_PIXELS = 50
PLANE_RIDGE = (0.02, 0.05)      # keeps the left-right and up-down slope tame when little wall is seen
LOCAL_SIGMA = 20                # local correction where the wall lies a little off the plane
LOCAL_TOLERANCE = 1.1
LOCAL_WEIGHT = 0.02

# step 2, certain wall
WALL_RISE = 0.35                # not warmer than the wall by more than this
WALL_OPENING = 2
POCKET_RISE = 1.0
POCKET_MIN_PIXELS = 150
POCKET_BORDER = (3, 1)          # ring around the pocket: this far outside, this far inside
POCKET_EDGE_WINDOW = 5
POCKET_EDGE_PERCENTILE = 15
POCKET_EDGE_GRADIENT = 0.6
WALL_SEED_ERODE = 1

# step 3, certain body
BODY_SEED_ERODE = 3

# step 5, body behind soft shading
WARM_RISE = 0.5                 # warmer than the wall by more than this
WARM_OPENING = 1
WARM_MIN_PIXELS = 40
EDGE_WINDOW = 3
SOFT_EDGE = 0.28                # an inner edge below this is shading ...
UNCLEAR_EDGE = 0.45             # ... and so is one below this ...
UNCLEAR_RATIO = 0.65            # ... when the outer edge is stronger than this share of it
JOIN_REACH = 5
JOIN_RISE = 0.3

# final outline
FINAL_OPENING = 2
FINAL_PAD = 4
MAX_FILLED_GAP = 150            # smaller gaps inside the body are filled; larger ones stay open


@dataclass
class Outline:
    mask: np.ndarray   # bool, body
    wall: np.ndarray   # estimated local wall temperature in degrees C, for every pixel


def _disk(r: int) -> np.ndarray:
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r + r


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    return ndi.binary_erosion(m, _disk(r), border_value=1)


def _touching(m: np.ndarray, bottom: bool) -> np.ndarray:
    """The parts of `m` that reach the left, right or top picture border, or the bottom one if asked."""
    lab, n = ndi.label(m)
    keep = np.zeros(n + 1, bool)
    for border in (lab[:, 0], lab[:, -1], lab[0]) + ((lab[-1],) if bottom else ()):
        keep[border] = True
    keep[0] = False
    return keep[lab]


def _wall_area(t: np.ndarray, s: np.ndarray, edge: np.ndarray, otsu: float) -> np.ndarray:
    """Pixels that show the wall; at least one. Smooth cool skin further than SOFT_RIM from warm skin
    cannot be told from wall here; the visual check of every picture is what guards against that."""
    warm = t > otsu
    cool = s < otsu - COOL_MARGIN * (np.median(t[warm]) - otsu)
    flat = (ndi.gaussian_gradient_magnitude(t, FLAT_SIGMA) < FLAT_GRADIENT) & cool
    area = _touching(_erode(flat, WALL_ERODE[0]), bottom=False)
    lab, n = ndi.label(area)
    for k in range(1, n + 1):
        rim = (ndi.distance_transform_edt(lab != k) <= SOFT_RIM + 0.5) & warm   # same reach as _disk
        if rim.sum() >= SOFT_RIM_PIXELS and np.median(edge[rim]) < SOFT_RIM_GRADIENT:
            area = area & (lab != k)
    if area.sum() < MIN_BORDER_WALL:
        area = _erode(flat, WALL_ERODE[1])
    if area.sum() < MIN_FLAT_WALL:
        area = cool
    if not area.any():
        raise ValueError('no wall found: nothing in the picture is clearly cooler than skin')
    return area


def _wall_temperature(t: np.ndarray, edge: np.ndarray, otsu: float) -> np.ndarray:
    """Local wall temperature for every pixel: a plane plus a small local correction."""
    s = ndi.gaussian_filter(t, WALL_SMOOTH_SIGMA)
    area = _wall_area(t, s, edge, otsu)
    v = s[area]
    share, bins = np.histogram(v, bins=np.arange(v.min() - 2 * PLATEAU_BIN, v.max() + 3 * PLATEAU_BIN, PLATEAU_BIN))
    share = np.convolve(share, [1, 1, 1], 'same') / v.size
    plateaus = np.flatnonzero(share >= PLATEAU_SHARE)
    if not len(plateaus):
        raise ValueError('no wall found: the cool area has no even temperature')
    level = bins[plateaus[-1]] + PLATEAU_BIN / 2      # the warmest one

    rows, cols = t.shape
    yy, xx = np.mgrid[:rows, :cols]
    x, y = (xx - (cols - 1) / 2) / (cols / 2), (yy - (rows - 1) / 2) / (rows / 2)
    wall = np.full(t.shape, level)
    tolerance, shrink, last = PLANE_TOLERANCE
    for _ in range(PLANE_ROUNDS):
        use = area & (np.abs(s - wall) < tolerance)
        if use.sum() < PLANE_MIN_PIXELS:
            break
        A = np.stack([x[use], y[use], np.ones(use.sum())], 1)
        ridge = np.diag([*PLANE_RIDGE, 0.0]) * use.sum()
        c = np.linalg.solve(A.T @ A + ridge, A.T @ s[use])
        wall = c[0] * x + c[1] * y + c[2]
        tolerance = max(last, tolerance * shrink)
    near = area & (np.abs(s - wall) < LOCAL_TOLERANCE)
    weight = ndi.gaussian_filter(near.astype(float), LOCAL_SIGMA)
    return wall + ndi.gaussian_filter(np.where(near, s - wall, 0.0), LOCAL_SIGMA) / (weight + LOCAL_WEIGHT)


def _certain_wall(rise: np.ndarray, grad: np.ndarray) -> np.ndarray:
    opening = _disk(WALL_OPENING)
    wall = _touching(ndi.binary_opening(rise < WALL_RISE, opening), bottom=True)
    lab, n = ndi.label(ndi.binary_opening((rise < POCKET_RISE) & ~wall, opening))
    strongest = ndi.maximum_filter(grad, POCKET_EDGE_WINDOW)
    for k in range(1, n + 1):
        pocket = lab == k
        if pocket.sum() < POCKET_MIN_PIXELS or (pocket & ndi.binary_dilation(wall, opening)).any():
            continue
        ring = ndi.binary_dilation(pocket, _disk(POCKET_BORDER[0])) & ~_erode(pocket, POCKET_BORDER[1])
        if np.percentile(strongest[ring], POCKET_EDGE_PERCENTILE) > POCKET_EDGE_GRADIENT:
            wall |= pocket
    return wall


def _behind_soft_shading(body: np.ndarray, rise: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Pixels outside `body` that belong to it: warmer than the wall, with no real edge in between."""
    lab, n = ndi.label(ndi.binary_opening(~body & (rise > WARM_RISE), _disk(WARM_OPENING)))
    wall_side = ~body & (rise <= WARM_RISE)
    joined = np.zeros(body.shape, bool)
    for k in range(1, n + 1):
        part = lab == k
        if part.sum() < WARM_MIN_PIXELS:
            continue
        rim = ndi.binary_dilation(part, _disk(1)) & ~part
        inner, outer = rim & body, rim & wall_side
        if not inner.any() or not outer.any():
            continue
        g_in, g_out = np.median(edge[inner]), np.median(edge[outer])
        if g_in < SOFT_EDGE or (g_in < UNCLEAR_EDGE and g_out > UNCLEAR_RATIO * g_in):
            joined |= ndi.binary_dilation(part, _disk(JOIN_REACH)) & ~body & (rise > JOIN_RISE)
    return joined


def _one_way(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(body, wall temperature) of the picture as given; the watershed is not exactly symmetric."""
    otsu = threshold_otsu(t)
    if not (t > otsu).any():
        raise ValueError('no body found: the picture has one temperature')
    grad = ndi.gaussian_gradient_magnitude(t, EDGE_SIGMA)
    edge = ndi.maximum_filter(grad, EDGE_WINDOW)
    wall_t = _wall_temperature(t, edge, otsu)
    rise = ndi.gaussian_filter(t, SMOOTH_SIGMA) - wall_t

    wall = _certain_wall(rise, grad)
    wall_seed = _erode(wall, WALL_SEED_ERODE)
    if not wall_seed.any():
        raise ValueError('no wall found: no area at wall temperature reaches the picture border')
    hot = ndi.binary_fill_holes(t > otsu) & ~wall
    body_seed = _erode(hot, BODY_SEED_ERODE)
    if not body_seed.any():
        body_seed = hot
    if not body_seed.any():
        raise ValueError('no body found: nothing is warmer than the wall')
    seeds = np.zeros(t.shape, np.int32)
    seeds[body_seed] = 1
    seeds[wall_seed] = 2
    body = watershed(grad, seeds) == 1
    return body | _behind_soft_shading(body, rise, edge), wall_t


def find_outline(temp: np.ndarray) -> Outline:
    """Body and wall temperature of one picture in degrees C. Raises ValueError without a wall or a body."""
    t = np.array(temp, dtype=np.float64, order='C')
    body, wall = _one_way(t)
    flipped_body, flipped_wall = _one_way(np.ascontiguousarray(t[:, ::-1]))
    body = body | flipped_body[:, ::-1]
    wall = (wall + flipped_wall[:, ::-1]) / 2

    pad = FINAL_PAD
    body = ndi.binary_opening(np.pad(body, pad, 'edge'), _disk(FINAL_OPENING))[pad:-pad, pad:-pad]
    lab, n = ndi.label(body)
    if n == 0:
        raise ValueError('no body found: only thin or tiny areas are warmer than the wall')
    size = np.bincount(lab.ravel())[1:]
    body = np.isin(lab, 1 + np.flatnonzero(size == size.max()))   # both, when two are equally large
    gaps, _ = ndi.label(~body)
    small = np.bincount(gaps.ravel()) < MAX_FILLED_GAP
    small[0] = False
    small[np.unique(np.concatenate([gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1]]))] = False
    return Outline(mask=body | small[gaps], wall=wall)


def body_mask(temp: np.ndarray) -> np.ndarray:
    return find_outline(temp).mask
