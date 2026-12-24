"""Planted-warmth acceptance: can the main test find a known effect, and stay quiet without one?

Warmth is added to a randomly chosen side of prepared pictures, so no real side label is used.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import numpy as np
from scipy.ndimage import gaussian_filter

from side.main_test import permutation_p
from side.measure import breast_difference
from side.prepare import HALF, REGION_ROWS, Prepared

PLANT_COLS = (5, 107)     # half-picture columns 5-106, counted from the outer edge of the breast
SMOOTH_SIGMA = 6.0
WOMEN_PER_RUN = 35
PLANTED_C = 0.3
ALPHA = 0.05
N_PERM = 999
MIN_DETECTED = 0.80
MAX_FALSE_ALARMS = 0.07


def plant(p: Prepared, left: bool, amount_c: float) -> Prepared:
    """Copy of `p` with `amount_c` degrees added to one breast. The patient's left breast is the
    right half of the picture; half-picture column 111 is next to the midline."""
    half = np.zeros((p.temp.shape[0], HALF))
    half[REGION_ROWS[0]:REGION_ROWS[1], PLANT_COLS[0]:PLANT_COLS[1]] = amount_c
    half = gaussian_filter(half, SMOOTH_SIGMA, mode='constant')
    add = np.zeros(p.temp.shape)
    if left:
        add[:, HALF:] = half[:, ::-1]
    else:
        add[:, :HALF] = half
    return replace(p, temp=(p.temp.astype(np.float64) + add).astype(np.float32))


def acceptance(items: List[Prepared], n_runs: int = 1000, seed: int = 0) -> Dict[str, object]:
    if len(items) < WOMEN_PER_RUN:
        raise ValueError('acceptance needs at least %d pictures, got %d' % (WOMEN_PER_RUN, len(items)))
    # breast_difference is linear in temperature: compute each value once per woman.
    base = np.array([breast_difference(p) for p in items])
    warm_left = np.array([breast_difference(plant(p, True, PLANTED_C)) for p in items])
    warm_right = np.array([breast_difference(plant(p, False, PLANTED_C)) for p in items])
    detected = alarms = 0
    for run in range(n_runs):
        rng = np.random.default_rng([seed, run])
        women = rng.choice(len(items), size=WOMEN_PER_RUN, replace=False)
        sides = rng.integers(0, 2, size=WOMEN_PER_RUN)
        while sides.min() == sides.max():
            sides = rng.integers(0, 2, size=WOMEN_PER_RUN)
        perm_seed = seed * 1_000_003 + run
        planted = np.where(sides == 1, warm_left[women], warm_right[women])
        detected += permutation_p(planted, sides, n_perm=N_PERM, seed=perm_seed) < ALPHA
        alarms += permutation_p(base[women], sides, n_perm=N_PERM, seed=perm_seed) < ALPHA
    share_detected = float(detected) / n_runs
    share_alarms = float(alarms) / n_runs
    return {'detected_at_0_3': share_detected, 'false_alarms': share_alarms,
            'passed': bool(share_detected >= MIN_DETECTED and share_alarms <= MAX_FALSE_ALARMS),
            'n_runs': int(n_runs), 'n_women': len(items)}
