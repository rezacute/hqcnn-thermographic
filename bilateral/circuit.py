"""Swap-symmetric 2-qubit mirror-pair circuit, simulated exactly in torch.

Qubit 0 is the left side, qubit 1 the right side, start state |00>. Two layers,
each: RY data gates, Rot on both qubits (same angles), IsingZZ, IsingXX.
The state is a batched [..., 2, 2] tensor (axis -2 is qubit 0, axis -1 qubit 1).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import nn

N_LAYERS = 2


def _complex_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if dtype == torch.float64 else torch.complex64


def _ry(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle / 2), torch.sin(angle / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(_complex_dtype(angle.dtype))


def _rot(omega: torch.Tensor) -> torch.Tensor:
    """PennyLane Rot(phi, theta, om) = RZ(om) RY(theta) RZ(phi); omega is [3]."""
    phi, theta, om = omega[0], omega[1], omega[2]
    cdt = _complex_dtype(omega.dtype)
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    e = lambda x: torch.polar(torch.ones_like(x), x).to(cdt)  # exp(i x)
    row0 = torch.stack([e(-(phi + om) / 2) * c, -e((phi - om) / 2) * s])
    row1 = torch.stack([e(-(phi - om) / 2) * s, e((phi + om) / 2) * c])
    return torch.stack([row0, row1])


def _on_qubit0(u: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    return torch.einsum('...ik,...kj->...ij', u, state)


def _on_qubit1(u: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    return torch.einsum('...jk,...ik->...ij', u, state)


class MirrorPairCircuit(nn.Module):
    def __init__(self, seed: int, entangle: bool = True) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.scales = nn.Parameter(torch.tensor([1.0, 3.0]))
        self.omega = nn.Parameter((torch.rand(N_LAYERS, 3, generator=g) * 2 - 1) * math.pi)
        if entangle:
            self.gamma: Optional[nn.Parameter] = nn.Parameter((torch.rand(N_LAYERS, 2, generator=g) * 2 - 1) * math.pi)
        else:
            self.gamma = None

    def _state(self, aL: torch.Tensor, aR: torch.Tensor) -> torch.Tensor:
        dtype = aL.dtype
        cdt = _complex_dtype(dtype)
        state = torch.zeros(aL.shape + (2, 2), dtype=cdt, device=aL.device)
        state[..., 0, 0] = 1
        for l in range(N_LAYERS):
            k = self.scales[l].to(dtype) * (math.pi / 2)
            state = _on_qubit0(_ry(k * torch.tanh(aL)), state)
            state = _on_qubit1(_ry(k * torch.tanh(aR)), state)
            rot = _rot(self.omega[l].to(dtype))
            state = _on_qubit1(rot, _on_qubit0(rot, state))
            if self.gamma is not None:
                gzz, gxx = self.gamma[l, 0].to(dtype), self.gamma[l, 1].to(dtype)
                # IsingZZ: phase exp(-i g/2) on even parity, exp(+i g/2) on odd parity.
                phase = torch.polar(torch.ones_like(gzz), -gzz / 2).to(cdt)
                even = torch.tensor([[True, False], [False, True]], device=aL.device)
                state = state * torch.where(even, phase, phase.conj())
                # IsingXX: cos(g/2) I - i sin(g/2) X(x)X
                state = (torch.cos(gxx / 2).to(cdt) * state
                         - 1j * torch.sin(gxx / 2).to(cdt) * state.flip(-1, -2))
        return state

    def expectations(self, aL: torch.Tensor, aR: torch.Tensor) -> torch.Tensor:
        """Z_L, Z_R, Z_L Z_R, X_L X_R, shape aL.shape + (4,)."""
        s = self._state(aL, aR)
        p = s.real ** 2 + s.imag ** 2
        zl = p[..., 0, :].sum(-1) - p[..., 1, :].sum(-1)
        zr = p[..., :, 0].sum(-1) - p[..., :, 1].sum(-1)
        zz = p[..., 0, 0] + p[..., 1, 1] - p[..., 0, 1] - p[..., 1, 0]
        xx = 2 * (s[..., 0, 0].conj() * s[..., 1, 1] + s[..., 0, 1].conj() * s[..., 1, 0]).real
        return torch.stack([zl, zr, zz, xx], -1)

    def forward(self, aL: torch.Tensor, aR: torch.Tensor) -> torch.Tensor:
        e = self.expectations(aL, aR)
        zl, zr, zz, xx = e.unbind(-1)
        return torch.cat([(zl + zr) / 2, zz, xx, ((zl - zr) / 2) ** 2], dim=-1)


def pennylane_reference(aL: float, aR: float, scales, omega, gamma) -> np.ndarray:
    """Independent PennyLane evaluation of the same circuit (used by tests only)."""
    import pennylane as qml

    def arr(x):
        return None if x is None else x.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)

    scales, omega, gamma = arr(scales), arr(omega), arr(gamma)
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        for l in range(N_LAYERS):
            qml.RY(scales[l] * (np.pi / 2) * np.tanh(aL), wires=0)
            qml.RY(scales[l] * (np.pi / 2) * np.tanh(aR), wires=1)
            for w in (0, 1):
                qml.Rot(omega[l, 0], omega[l, 1], omega[l, 2], wires=w)
            if gamma is not None:
                qml.IsingZZ(gamma[l, 0], wires=[0, 1])
                qml.IsingXX(gamma[l, 1], wires=[0, 1])
        Z0, Z1 = qml.PauliZ(0), qml.PauliZ(1)
        return [qml.expval(Z0), qml.expval(Z1), qml.expval(Z0 @ Z1),
                qml.expval(qml.PauliX(0) @ qml.PauliX(1))]

    return np.array([float(v) for v in circuit()])
