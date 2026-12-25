"""Patient-level training of the mirror-pair circuit, with inner-fold epoch choice."""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bilateral.circuit import MirrorPairCircuit
from bilateral.folds import inner_folds
from bilateral.pooling import pool_exam, pool_exams

EPOCH_GRID = (50, 100, 200)
LR = 0.05


def _cell_features(circuit: MirrorPairCircuit, aL: torch.Tensor, aR: torch.Tensor,
                   valid: torch.Tensor) -> torch.Tensor:
    """[T,14,7,32] features; only valid cells are evaluated, the rest stay zero."""
    out = aL.new_zeros(aL.shape[:-1] + (32,))
    out[valid] = circuit(aL[valid], aR[valid])
    return out


def _new_head(seed: int) -> nn.Linear:
    """Linear(32, 1) initialised from a local generator; global RNG is left untouched."""
    with torch.random.fork_rng(devices=[]):
        head = nn.Linear(32, 1)
    g = torch.Generator().manual_seed(int(seed))
    bound = 1.0 / math.sqrt(32)
    with torch.no_grad():
        head.weight.copy_((torch.rand(1, 32, generator=g) * 2 - 1) * bound)
        head.bias.copy_((torch.rand(1, generator=g) * 2 - 1) * bound)
    return head


def _logits(circuit, head, aL, aR, valid, idx) -> torch.Tensor:
    pooled = torch.stack([pool_exam(_cell_features(circuit, aL[i], aR[i], valid[i]), valid[i])
                          for i in idx])
    return head(pooled).squeeze(-1)


def _fit(aL, aR, valid, y, train_idx, seed, entangle, epochs, lr, record=None):
    """Train a fresh circuit and head on train_idx; record(epoch, circuit, head) after each epoch."""
    circuit = MirrorPairCircuit(seed, entangle)
    head = _new_head(seed)
    yt = torch.as_tensor(np.asarray(y)[train_idx], dtype=torch.float32)
    n_pos = float(yt.sum()); n_neg = float(len(yt)) - n_pos
    pos_weight = torch.tensor(n_neg / n_pos)
    opt = torch.optim.Adam(list(circuit.parameters()) + list(head.parameters()), lr=lr)
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            _logits(circuit, head, aL, aR, valid, train_idx), yt, pos_weight=pos_weight)
        loss.backward()
        opt.step()
        if record is not None:
            record(epoch, circuit, head)
    return circuit


def train_circuit(aL: List[torch.Tensor], aR: List[torch.Tensor], valid: List[torch.Tensor],
                  y: np.ndarray, seed: int, entangle: bool,
                  epoch_grid: Tuple[int, ...] = EPOCH_GRID, lr: float = LR) -> MirrorPairCircuit:
    """Train on the patients given (training patients only) and return a frozen circuit.

    The epoch count is the grid value with the lowest mean held-out log loss over
    3 inner splits; ties go to the smallest value.
    """
    y = np.asarray(y)
    grid = tuple(sorted(epoch_grid))
    losses = {e: [] for e in grid}
    for tr, va in inner_folds(y, 3, seed):
        yv = torch.as_tensor(y[va], dtype=torch.float32)

        def record(epoch, circuit, head, va=va, yv=yv):
            if epoch in losses:
                with torch.no_grad():
                    losses[epoch].append(float(F.binary_cross_entropy_with_logits(
                        _logits(circuit, head, aL, aR, valid, va), yv)))

        _fit(aL, aR, valid, y, tr, seed, entangle, grid[-1], lr, record)
    best = min(grid, key=lambda e: (float(np.mean(losses[e])), e))
    circuit = _fit(aL, aR, valid, y, np.arange(len(y)), seed, entangle, best, lr)
    for p in circuit.parameters():
        p.requires_grad_(False)
    return circuit


def circuit_features(circuit: MirrorPairCircuit, aL: List[torch.Tensor], aR: List[torch.Tensor],
                     valid: List[torch.Tensor], patient_ids: List[str]) -> np.ndarray:
    """Pooled [N,32] circuit features, computed without gradient."""
    with torch.no_grad():
        cells = [_cell_features(circuit, a, b, v) for a, b, v in zip(aL, aR, valid)]
        return pool_exams(cells, valid, patient_ids).numpy().astype(float)
