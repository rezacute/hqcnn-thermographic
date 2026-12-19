"""Rebuild the radiometric cache: one Exam per patient with ordered dynamic frames and tissue masks."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_fill_holes
from skimage.filters import threshold_otsu

ARCHIVE_ROOT = 'dataset/dataset/Imagens e Matrizes da Tese de Thiago Alves Elias da Silva'
CACHE_PATH = 'dataset/dmrir_radiometric_v2.pt'

SUBSETS = [('Desenvolvimento da Metodologia', 'dev'), ('12 Novos Casos de Testes', 'test')]
_DN_RE = re.compile(r'_DN(\d+)\.txt$')


@dataclass
class Exam:
    patient_id: str
    case_id: str
    subset: str
    malignant: int
    frames: torch.Tensor  # [T,1,224,224] float32
    masks: torch.Tensor  # [T,1,224,224] bool
    dn: List[int]
    had_static_frame: bool
    mu_celsius: np.ndarray
    sigma_celsius: np.ndarray
    t_min: np.ndarray
    t_max: np.ndarray
    mid_x: np.ndarray


def _crop_resize(a: np.ndarray, mid_x: int) -> torch.Tensor:
    """Same crop as prepare_radiometric_dataset.process_matrix, then resize to 224x224."""
    half_w = min(mid_x, 640 - mid_x, 280)
    if half_w < 120:
        pad_w = 280
        a_pad = np.pad(a, ((0, 0), (pad_w, pad_w)), mode='constant', constant_values=0.0)
        mid_pad = mid_x + pad_w
        crop = a_pad[30:460, mid_pad - 260:mid_pad + 260]
    else:
        crop = a[30:460, mid_x - half_w:mid_x + half_w]
    return F.interpolate(
        torch.from_numpy(np.ascontiguousarray(crop))[None, None, ...],
        size=(224, 224), mode='bilinear', align_corners=False,
    ).squeeze(0)


def process_matrix_with_mask(txt_path: str) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Copy of prepare_radiometric_dataset.process_matrix (kept duplicated on purpose),
    additionally returning the tissue mask cropped identically and thresholded at 0.5."""
    with open(txt_path, 'r', encoding='latin1') as fp:
        raw_txt = fp.read().replace(',', '.')
    m = np.fromstring(raw_txt, sep=' ', dtype=np.float32)
    if m.size == 480 * 640:
        m = m.reshape(480, 640)
    elif m.size == 240 * 320:
        m = m.reshape(240, 320)
    else:
        rows = [np.fromstring(line, sep=' ', dtype=np.float32) for line in raw_txt.splitlines() if line.strip()]
        m = np.vstack(rows)
    t_otsu = float(threshold_otsu(m))
    fg_raw = (m > t_otsu)

    col_profile = fg_raw[60:440, :].mean(axis=0)
    valid_cols = np.where(col_profile > 0.20)[0]
    if len(valid_cols) >= 20:
        x_left, x_right = int(valid_cols[0]), int(valid_cols[-1])
        mid_x = int(0.5 * (x_left + x_right))
    else:
        mid_x = 320

    fg_filled = binary_fill_holes(fg_raw)
    sternal_box = np.zeros_like(fg_raw, dtype=bool)
    sternal_box[240:470, max(0, mid_x - 55):min(640, mid_x + 55)] = True
    torso_median = float(np.median(m[fg_raw]))
    fiducial_mask = (fg_filled & ~fg_raw) | (sternal_box & (m < torso_median - 1.2))
    fiducial_mask = binary_dilation(fiducial_mask, iterations=3)

    tissue_mask = fg_raw & ~fiducial_mask
    if tissue_mask.sum() < 100:
        tissue_mask = fg_raw

    mu_fg = float(m[tissue_mask].mean())
    sigma_fg = float(m[tissue_mask].std()) + 1e-6

    z = np.where(tissue_mask, (m - mu_fg) / sigma_fg, 0.0).astype(np.float32)

    frame = _crop_resize(z, mid_x)
    mask = _crop_resize(tissue_mask.astype(np.float32), mid_x) > 0.5
    meta = {'mid_x': mid_x, 'mu_celsius': mu_fg, 'sigma_celsius': sigma_fg,
            't_min': float(m.min()), 't_max': float(m.max())}
    return frame, mask, meta


def _case_files(case_path: str) -> Tuple[List[Tuple[int, str]], bool]:
    """Return ([(dn, path)] sorted numerically, had_static) for a case folder."""
    dyn, static = [], []
    for sub in sorted(os.listdir(case_path)):
        sub_path = os.path.join(case_path, sub)
        if not (os.path.isdir(sub_path) and sub.startswith('Matrizes')):
            continue
        for f in sorted(os.listdir(sub_path)):
            if not f.endswith('.txt'):
                continue
            mt = _DN_RE.search(f)
            if mt:
                dyn.append((int(mt.group(1)), os.path.join(sub_path, f)))
            else:
                static.append(os.path.join(sub_path, f))
    if not dyn:
        raise ValueError(f'no dynamic matrices (*_DN<k>.txt in a Matrizes* folder) in case folder: {case_path}')
    dyn.sort()
    return dyn, bool(static)


def _file_hash(path: str) -> str:
    with open(path, 'rb') as fp:
        return hashlib.sha256(fp.read()).hexdigest()


def build_cache(root: str = ARCHIVE_ROOT, out_path: str = CACHE_PATH) -> List[Exam]:
    exams: List[Exam] = []
    seen_hash = {}
    seen_pid = {}
    for subset_dir, subset_tag in SUBSETS:
        sub_path = os.path.join(root, subset_dir)
        for grp_name in sorted(os.listdir(sub_path)):
            grp_path = os.path.join(sub_path, grp_name)
            if not os.path.isdir(grp_path):
                continue
            malignant = 1 if 'DOENTE' in grp_name.upper() else 0
            for case_id in sorted(os.listdir(grp_path)):
                case_path = os.path.join(grp_path, case_id)
                if not os.path.isdir(case_path):
                    continue
                dyn, had_static = _case_files(case_path)
                first_path = dyn[0][1]
                parts = os.path.basename(first_path).split('_')
                pac_id = f'{parts[0]}_{parts[1]}' if len(parts) >= 2 else case_id
                patient_id = f"{'MAL' if malignant else 'NORM'}_{case_id}_{pac_id}"
                h = _file_hash(first_path)
                if h in seen_hash:
                    raise ValueError(f'duplicate exam: {seen_hash[h]} and {case_path} have identical first matrices')
                if patient_id in seen_pid:
                    raise ValueError(f'duplicate exam: patient id {patient_id} for {seen_pid[patient_id]} and {case_path}')
                seen_hash[h] = case_path
                seen_pid[patient_id] = case_path
                fr, mk, metas = [], [], []
                for _, p in dyn:
                    f, k, meta = process_matrix_with_mask(p)
                    fr.append(f)
                    mk.append(k)
                    metas.append(meta)
                exams.append(Exam(
                    patient_id=patient_id, case_id=case_id, subset=subset_tag, malignant=malignant,
                    frames=torch.stack(fr).float(), masks=torch.stack(mk).bool(),
                    dn=[d for d, _ in dyn], had_static_frame=had_static,
                    mu_celsius=np.array([x['mu_celsius'] for x in metas], dtype=np.float64),
                    sigma_celsius=np.array([x['sigma_celsius'] for x in metas], dtype=np.float64),
                    t_min=np.array([x['t_min'] for x in metas], dtype=np.float64),
                    t_max=np.array([x['t_max'] for x in metas], dtype=np.float64),
                    mid_x=np.array([x['mid_x'] for x in metas], dtype=np.int64),
                ))
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(exams, out_path)
    return exams


def load_cache(path: str = CACHE_PATH) -> List[Exam]:
    return torch.load(path, weights_only=False)
