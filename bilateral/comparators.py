"""Classical and Fourier comparators on a shared 8-component reduction.

Every comparator gives the same output when left and right are exchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch

_EPS = 1e-8


def asym_full(fL: torch.Tensor, fR: torch.Tensor) -> torch.Tensor:
    return (fL - fR).abs()


def uni_full(fL: torch.Tensor, fR: torch.Tensor) -> torch.Tensor:
    return (fL + fR) / 2


@dataclass
class Reduction:
    basis: torch.Tensor   # [256, K]
    c_mean: torch.Tensor  # [K]
    c_std: torch.Tensor   # [K]
    d_rms: torch.Tensor   # [K]


def fit_reduction(fL: torch.Tensor, fR: torch.Tensor, n_components: int = 8) -> Reduction:
    """Fit the shared reduction on training cells (float64 arithmetic, float32 storage)."""
    L, R = fL.detach().double(), fR.detach().double()
    d = L - R
    second_moment = d.T @ d / d.shape[0]
    _, vecs = torch.linalg.eigh(second_moment)  # ascending eigenvalues
    basis = vecs.flip(-1)[:, :n_components].clone()
    top = basis.abs().argmax(dim=0)
    sign = torch.sign(basis[top, torch.arange(basis.shape[1])])
    basis = basis * torch.where(sign == 0, torch.ones_like(sign), sign)
    uL, uR = L @ basis, R @ basis
    c = (uL + uR) / 2
    c_std = c.std(dim=0, unbiased=False)
    d_rms = (uL - uR).pow(2).mean(dim=0).sqrt()
    c_std = torch.where(c_std < _EPS, torch.ones_like(c_std), c_std)
    d_rms = torch.where(d_rms < _EPS, torch.ones_like(d_rms), d_rms)
    return Reduction(basis=basis.float(), c_mean=c.mean(dim=0).float(),
                     c_std=c_std.float(), d_rms=d_rms.float())


def apply_reduction(red: Reduction, fL: torch.Tensor, fR: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    basis = red.basis.to(fL.dtype)
    uL, uR = fL @ basis, fR @ basis
    c = ((uL + uR) / 2 - red.c_mean.to(fL.dtype)) / red.c_std.to(fL.dtype)
    d = (uL - uR) / red.d_rms.to(fL.dtype)
    root2 = math.sqrt(2.0)
    return (c + d) / root2, (c - d) / root2


def pair_classical(aL: torch.Tensor, aR: torch.Tensor) -> torch.Tensor:
    return torch.cat([(aL + aR) / 2, (aL - aR).abs(), aL * aR, (aL - aR) ** 2], dim=-1)


def harmonic_set() -> List[Tuple[int, int, str]]:
    """One representative per class (m,n)~(n,m)~(-m,-n): 24 cos then 20 sin."""
    reps = set()
    for m in range(-4, 5):
        for n in range(-4, 5):
            if (m, n) != (0, 0):
                reps.add(min((m, n), (n, m), (-m, -n), (-n, -m)))
    reps = sorted(reps)
    cos = [(m, n, "cos") for m, n in reps]
    sin = [(m, n, "sin") for m, n in reps if n != -m]
    return cos + sin


def pair_fourier_full(aL: torch.Tensor, aR: torch.Tensor) -> torch.Tensor:
    pL, pR = (math.pi / 2) * torch.tanh(aL), (math.pi / 2) * torch.tanh(aR)
    feats = []
    for m, n, kind in harmonic_set():
        fn = torch.cos if kind == "cos" else torch.sin
        feats.append(fn(m * pL + n * pR) + fn(n * pL + m * pR))
    return torch.cat(feats, dim=-1)


def pair_fourier(aL: torch.Tensor, aR: torch.Tensor, draw: int) -> torch.Tensor:
    """4 harmonics drawn without replacement and shared by every component, like the frozen
    circuit's one parameter set; depends only on `draw`.

    Columns: for each drawn harmonic in draw order, all components, so the result is a
    column subset of pair_fourier_full.
    """
    k = aL.shape[-1]
    n_harm = len(harmonic_set())
    picks = np.random.default_rng(1000 + draw).choice(n_harm, size=4, replace=False)
    full = pair_fourier_full(aL, aR).reshape(*aL.shape[:-1], n_harm, k)
    chosen = full.index_select(-2, torch.as_tensor(picks, dtype=torch.long))
    return chosen.reshape(*aL.shape[:-1], len(picks) * k)
