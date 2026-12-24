"""Per-woman numbers. Every left-minus-right quantity changes sign when the breasts are
exchanged. L is the patient's left breast, which is the RIGHT half of the picture. No labels."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

from bilateral.pooling import pool_exam
from bilateral.trunk import cell_features
from side.prepare import HALF, Prepared, breast_region

MIN_REGION_PIXELS = 50
ROW_SPLIT = 125
REGION_TOP, REGION_BOTTOM = 70, 180   # rows of the four regions
AREA_ROWS = (70, 180)                  # rows of the nuisance area
NOMINAL_MID = 160.0                    # picture centre column used for the midline offset
OUTER_COLS = (10, 61)
INNER_COLS = (61, 112)
WIDTH_ROWS = (80, 100, 120, 140, 160)
BATCH = 32
REGION_NAMES = ('upper-outer', 'upper-inner', 'lower-outer', 'lower-inner')


@dataclass
class SideData:
    women: List[str]
    carcinoma: np.ndarray   # [N] bool
    hot: np.ndarray         # [N]
    L: np.ndarray           # [N,4]
    R: np.ndarray           # [N,4]
    net: np.ndarray         # [N,256]
    nuisance: np.ndarray    # [N,8]
    shared: np.ndarray      # [N,7]


def _halves(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(patient's left, patient's right) in half-picture coordinates; column 111 is at the midline."""
    return a[:, HALF:][:, ::-1], a[:, :HALF]


def breast_difference(p: Prepared) -> float:
    left, right = _halves(p.temp.astype(np.float64))
    region = breast_region(p)
    return float((left - right)[region].mean())


def regional_temperatures(p: Prepared) -> Tuple[np.ndarray, np.ndarray]:
    left, right = _halves(p.temp.astype(np.float64))
    region = breast_region(p)
    tissue = float(p.temp[p.mask].astype(np.float64).mean())
    out_l, out_r = [], []
    boxes = [((REGION_TOP, ROW_SPLIT), OUTER_COLS), ((REGION_TOP, ROW_SPLIT), INNER_COLS),
             ((ROW_SPLIT, REGION_BOTTOM), OUTER_COLS), ((ROW_SPLIT, REGION_BOTTOM), INNER_COLS)]
    for name, ((r0, r1), (c0, c1)) in zip(REGION_NAMES, boxes):
        sel = np.zeros_like(region)
        sel[r0:r1, c0:c1] = region[r0:r1, c0:c1]
        n = int(sel.sum())
        if n < MIN_REGION_PIXELS:
            raise ValueError(f'{p.woman}: region {name} has only {n} tissue pixels '
                             f'(< {MIN_REGION_PIXELS})')
        out_l.append(left[sel].mean() - tissue)
        out_r.append(right[sel].mean() - tissue)
    return np.array(out_l), np.array(out_r)


def side_nuisance(p: Prepared) -> np.ndarray:
    left, right = _halves(p.mask.astype(np.float64))
    area = left[AREA_ROWS[0]:AREA_ROWS[1]].sum() - right[AREA_ROWS[0]:AREA_ROWS[1]].sum()
    widths = [left[r].sum() - right[r].sum() for r in WIDTH_ROWS]
    # picture-right background is the patient's left side
    return np.array([area, *widths, NOMINAL_MID - p.mid_x, p.background[1] - p.background[0]])


def network_difference(items: List[Prepared], trunk) -> np.ndarray:
    out = []
    for start in range(0, len(items), BATCH):
        chunk = items[start:start + BATCH]
        frames = np.zeros((len(chunk), 1, 224, 224), np.float32)
        masks = np.zeros((len(chunk), 1, 224, 224), bool)
        for i, p in enumerate(chunk):
            t = p.temp.astype(np.float64)
            vals = t[p.mask]
            frames[i, 0] = np.where(p.mask, (t - vals.mean()) / (vals.std() + 1e-8), 0.0)
            masks[i, 0] = p.mask
        with torch.no_grad():
            cf = cell_features(torch.from_numpy(frames), torch.from_numpy(masks), trunk)
            d = cf.fR - cf.fL   # picture-right half is the patient's left
            for i in range(len(chunk)):
                v = cf.valid[i:i + 1]
                out.append((pool_exam(d[i:i + 1], v) - pool_exam(-d[i:i + 1], v)).numpy())
    return np.stack(out) if out else np.zeros((0, 256), np.float32)


def _id_number(woman: str) -> int:
    m = re.search(r'\d+', woman)
    if m is None:
        raise ValueError(f'{woman}: the ID has no digits, so it has no ID number')
    return int(m.group())


def measure_all(items: List[Prepared], cohort: pd.DataFrame, trunk) -> SideData:
    if [p.woman for p in items] != list(cohort.index):
        raise ValueError('items and cohort must cover the same women in the same order')
    ids = [_id_number(p.woman) for p in items]
    pairs = [regional_temperatures(p) for p in items]
    shared = np.array([[cohort.loc[p.woman, 'age'], cohort.loc[p.woman, 'weight'],
                        cohort.loc[p.woman, 'height'], cohort.loc[p.woman, 'listed_temp'],
                        float(p.temp[p.mask].astype(np.float64).mean()),
                        (p.background[0] + p.background[1]) / 2.0, n]
                       for p, n in zip(items, ids)], dtype=np.float64).reshape(len(items), 7)
    return SideData(
        women=[p.woman for p in items],
        carcinoma=cohort['carcinoma'].to_numpy().astype(bool),
        hot=np.array([breast_difference(p) for p in items]),
        L=np.array([a for a, _ in pairs]).reshape(len(items), 4),
        R=np.array([b for _, b in pairs]).reshape(len(items), 4),
        net=network_difference(items, trunk),
        nuisance=np.array([side_nuisance(p) for p in items]).reshape(len(items), 8),
        shared=shared)
