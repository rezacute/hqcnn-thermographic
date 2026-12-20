"""Test helpers: a tiny fake archive on disk and synthetic Exam objects."""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch

from bilateral.data import Exam


def _matrix(rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:480, 0:640]
    inside = ((yy - 240) / 200.0) ** 2 + ((xx - 320) / 180.0) ** 2 < 1.0
    m = np.where(inside, 30.0, 22.0) + rng.normal(0, 0.1, (480, 640))
    return m.astype(np.float32)


def _write(path: Path, m: np.ndarray, comma: bool = False) -> None:
    txt = '\n'.join(' '.join(f'{v:.4f}' for v in row) for row in m)
    if comma:
        txt = txt.replace('.', ',')
    path.write_text(txt, encoding='latin1')


def write_fake_archive(root: Path) -> None:
    rng = np.random.default_rng(0)
    root = Path(root)
    cases = [
        ('Desenvolvimento da Metodologia/DOENTES/240', 'Matrizes', 'PAC_24', True),
        ('Desenvolvimento da Metodologia/DOENTES/241', 'Matrizes de Temperatura', 'PAC_25', False),
        ('12 Novos Casos de Testes/SAUDÁVEIS/42', 'Matrizes', 'PAC_60', False),
    ]
    for rel, sub, pac, static in cases:
        case = root / rel
        (case / sub).mkdir(parents=True)
        (case / 'Segmentadas').mkdir()
        for k in range(12):
            _write(case / sub / f'{pac}_DN{k}.txt', _matrix(rng), comma=(pac == 'PAC_24' and k == 3))
        if static:
            _write(case / sub / f'{pac}_ESTATICO.txt', _matrix(rng))


def wide_range(shape, seed: int) -> torch.Tensor:
    """Values spanning many orders of magnitude, so a float sum rounds differently when the
    reduction is split across a different number of threads."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen) * torch.exp(4 * torch.randn(*shape, generator=gen))


def fake_exams(n_mal: int, n_norm: int, T: int = 2, seed: int = 0) -> List[Exam]:
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    exams = []
    for i in range(n_mal + n_norm):
        mal = int(i < n_mal)
        case_id = str(1000 + i)
        frames = torch.randn(T, 1, 224, 224, generator=gen)
        if mal:
            frames[..., :112] += 1.0
        exams.append(Exam(
            patient_id=f"{'MAL' if mal else 'NORM'}_{case_id}_PAC_{i}",
            case_id=case_id, subset='dev', malignant=mal,
            frames=frames, masks=torch.ones(T, 1, 224, 224, dtype=torch.bool),
            dn=list(range(T)), had_static_frame=False,
            mu_celsius=rng.normal(30, 0.5, T), sigma_celsius=rng.normal(1.2, 0.1, T),
            t_min=rng.normal(21, 0.5, T), t_max=rng.normal(35, 0.5, T),
            mid_x=rng.normal(320, 5, T),
        ))
    return exams
