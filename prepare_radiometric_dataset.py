#!/usr/bin/env python3
"""
Prepare and cache the true full-frame 480x640 radiometric Celsius matrices
from Thiago Alves Elias da Silva's DMR-IR dataset (56 patients, 1,107 frames).

Performs:
1. Otsu foreground torso segmentation on raw Celsius temperatures T(y,x).
2. Identification of the patient's horizontal anatomical torso bounds [x_left, x_right]
   and sternal midline x_mid = (x_left + x_right) / 2.
3. Removal of the interior xiphoid styrofoam fiducial marker mask (interior cold holes
   within the torso silhouette) so foreground statistics mu_fg, sigma_fg are computed
   purely over biological tissue.
4. Centering of the torso around x_mid and resizing to 224x224 float32 standardized
   thermal tensors, ensuring the anatomical midline x_mid maps to column W/2 = 112.
"""

import os
import glob
import torch
import torch.nn.functional as F
import numpy as np
from skimage.filters import threshold_otsu
from scipy.ndimage import binary_fill_holes, binary_dilation


def process_matrix(txt_path):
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

    # Identify horizontal torso extent from rows with substantial foreground
    col_profile = fg_raw[60:440, :].mean(axis=0)
    valid_cols = np.where(col_profile > 0.20)[0]
    if len(valid_cols) >= 20:
        x_left, x_right = int(valid_cols[0]), int(valid_cols[-1])
        mid_x = int(0.5 * (x_left + x_right))
    else:
        mid_x = 320

    # Detect interior cold fiducial marker (styrofoam square at xiphoid) to exclude from tissue stats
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

    # Standardized biological tissue temperature z-score; background & fiducial set to 0.0
    z = np.where(tissue_mask, (m - mu_fg) / sigma_fg, 0.0).astype(np.float32)

    # Extract symmetric bilateral crop centered at mid_x
    half_w = min(mid_x, 640 - mid_x, 280)
    if half_w < 120:
        # Pad symmetrically if patient is near frame border
        pad_w = 280
        z_pad = np.pad(z, ((0, 0), (pad_w, pad_w)), mode='constant', constant_values=0.0)
        mid_pad = mid_x + pad_w
        crop = z_pad[30:460, mid_pad - 260:mid_pad + 260]
    else:
        crop = z[30:460, mid_x - half_w:mid_x + half_w]

    # Resize to (1, 224, 224)
    tensor_2d = F.interpolate(
        torch.from_numpy(crop)[None, None, ...],
        size=(224, 224),
        mode='bilinear',
        align_corners=False
    ).squeeze(0)  # (1, 224, 224)

    return tensor_2d, mid_x, mu_fg, sigma_fg, float(m.min()), float(m.max())


def main():
    root = 'dataset/dataset/Imagens e Matrizes da Tese de Thiago Alves Elias da Silva'
    records = []

    for subset_dir, subset_tag in [
        ('Desenvolvimento da Metodologia', 'dev'),
        ('12 Novos Casos de Testes', 'test')
    ]:
        sub_path = os.path.join(root, subset_dir)
        for grp_name in sorted(os.listdir(sub_path)):
            grp_path = os.path.join(sub_path, grp_name)
            if not os.path.isdir(grp_path):
                continue
            # Label: 0 = malignant (DOENTES), 1 = normal (SAUDAVEIS)
            label = 0 if 'DOENTE' in grp_name.upper() else 1
            for case_id in sorted(os.listdir(grp_path)):
                case_path = os.path.join(grp_path, case_id)
                if not os.path.isdir(case_path):
                    continue
                txt_files = sorted(glob.glob(os.path.join(case_path, 'Matrizes', '*.txt')))
                for tf in txt_files:
                    fname = os.path.basename(tf)
                    # Extract PAC_XX identifier
                    parts = fname.split('_')
                    pac_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else case_id
                    unique_patient_id = f"{ 'MAL' if label==0 else 'NORM' }_{case_id}_{pac_id}"
                    tensor_2d, mid_x, mu_fg, sigma_fg, t_min, t_max = process_matrix(tf)
                    records.append({
                        'tensor': tensor_2d,  # (1, 224, 224)
                        'label': label,
                        'patient_id': unique_patient_id,
                        'case_id': case_id,
                        'pac_id': pac_id,
                        'subset': subset_tag,
                        'mid_x': mid_x,
                        'mu_celsius': mu_fg,
                        'sigma_celsius': sigma_fg,
                        't_min': t_min,
                        't_max': t_max,
                        'path': tf
                    })

    print(f"Processed {len(records)} radiometric frames.")
    patients = {}
    for r in records:
        pid = r['patient_id']
        if pid not in patients:
            patients[pid] = {'label': r['label'], 'subset': r['subset'], 'count': 0}
        patients[pid]['count'] += 1

    n_mal_p = sum(1 for v in patients.values() if v['label'] == 0)
    n_norm_p = sum(1 for v in patients.values() if v['label'] == 1)
    print(f"Unique patients: {len(patients)} (Malignant={n_mal_p}, Normal={n_norm_p})")

    out_path = 'dataset/dmrir_radiometric_56patients.pt'
    torch.save(records, out_path)
    print(f"Saved cached radiometric dataset to {out_path}")


if __name__ == '__main__':
    main()
