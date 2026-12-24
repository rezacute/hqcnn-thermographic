"""Mirror-pair circuit with sign-flipping readouts, and its patient-level training.

The circuit and its parameters are those of bilateral.circuit.MirrorPairCircuit
(both breasts treated alike). Only the readouts differ: each one changes sign
when the two breasts are exchanged, so the model is antisymmetric end to end.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bilateral.circuit import MirrorPairCircuit
from bilateral.folds import inner_folds
from bilateral.train_circuit import EPOCH_GRID, LR

N_READOUTS = 4
EPOCH_INNER_FOLDS = 3   # inner folds that choose the epoch count

_PAULI = {
    'Z': torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128),
    'X': torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128),
    'Y': torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128),
}


def _apply(pauli: str, qubit: int, state: torch.Tensor) -> torch.Tensor:
    u = _PAULI[pauli].to(state.dtype)
    if qubit == 0:
        return torch.einsum('ik,...kj->...ij', u, state)
    return torch.einsum('jk,...ik->...ij', u, state)


def _expval(state: torch.Tensor, *ops: Tuple[str, int]) -> torch.Tensor:
    out = state
    for pauli, qubit in ops:
        out = _apply(pauli, qubit, out)
    return (state.conj() * out).sum((-2, -1)).real


class OddMirrorCircuit(MirrorPairCircuit):
    def expectations(self, aL: torch.Tensor, aR: torch.Tensor) -> torch.Tensor:
        """(Z_L-Z_R)/2, (X_L-X_R)/2, (Y_L-Y_R)/2, (Z_L X_R - X_L Z_R)/2; shape aL.shape + (4,)."""
        s = self._state(aL, aR)
        z = (_expval(s, ('Z', 0)) - _expval(s, ('Z', 1))) / 2
        x = (_expval(s, ('X', 0)) - _expval(s, ('X', 1))) / 2
        y = (_expval(s, ('Y', 0)) - _expval(s, ('Y', 1))) / 2
        zx = (_expval(s, ('Z', 0), ('X', 1)) - _expval(s, ('X', 0), ('Z', 1))) / 2
        return torch.stack([z, x, y, zx], -1).to(aL.dtype)

    def forward(self, aL: torch.Tensor, aR: torch.Tensor) -> torch.Tensor:
        e = self.expectations(aL, aR)  # [n, K, 4]
        return e.transpose(-1, -2).reshape(e.shape[:-2] + (-1,))


def _new_linear(n_in: int, seed: int) -> nn.Linear:
    with torch.random.fork_rng(devices=[]):
        head = nn.Linear(n_in, 1, bias=False)
    g = torch.Generator().manual_seed(int(seed))
    bound = 1.0 / math.sqrt(n_in)
    with torch.no_grad():
        head.weight.copy_((torch.rand(1, n_in, generator=g) * 2 - 1) * bound)
    return head


def _fit(aL, aR, y, train_idx, seed, entangle, epochs, lr, record=None) -> OddMirrorCircuit:
    circuit = OddMirrorCircuit(seed, entangle)
    head = _new_linear(N_READOUTS * aL.shape[-1], seed)
    idx = torch.as_tensor(np.asarray(train_idx), dtype=torch.long)
    yt = y[idx]
    opt = torch.optim.Adam(list(circuit.parameters()) + list(head.parameters()), lr=lr)
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        logits = head(circuit(aL[idx], aR[idx])).squeeze(-1)
        F.binary_cross_entropy_with_logits(logits, yt).backward()
        opt.step()
        if record is not None:
            record(epoch, circuit, head)
    return circuit


def train_odd_circuit(aL: torch.Tensor, aR: torch.Tensor, y, strata, seed: int, entangle: bool,
                      epoch_grid: Tuple[int, ...] = EPOCH_GRID, lr: float = LR) -> OddMirrorCircuit:
    """Train on the women given and return a frozen circuit.

    The epoch count is the grid value with the lowest mean held-out loss over 3
    inner splits; ties go to the smallest value. The final circuit restarts from
    the same seed on all women.
    """
    yt = torch.as_tensor(np.asarray(y), dtype=aL.dtype)
    grid = tuple(sorted(epoch_grid))
    losses: Dict[int, List[float]] = {e: [] for e in grid}
    for tr, va in inner_folds(np.asarray(strata), EPOCH_INNER_FOLDS, seed):
        va_t = torch.as_tensor(va, dtype=torch.long)

        def record(epoch, circuit, head, va_t=va_t):
            if epoch in losses:
                with torch.no_grad():
                    logits = head(circuit(aL[va_t], aR[va_t])).squeeze(-1)
                    losses[epoch].append(float(F.binary_cross_entropy_with_logits(logits, yt[va_t])))

        _fit(aL, aR, yt, tr, seed, entangle, grid[-1], lr, record)
    best = min(grid, key=lambda e: (float(np.mean(losses[e])), e))
    circuit = _fit(aL, aR, yt, np.arange(len(yt)), seed, entangle, best, lr)
    for p in circuit.parameters():
        p.requires_grad_(False)
    return circuit
