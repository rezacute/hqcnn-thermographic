from __future__ import annotations

import numpy as np
import pytest
import torch

from bilateral.circuit import MirrorPairCircuit, pennylane_reference


@pytest.mark.parametrize('entangle', [True, False])
def test_matches_pennylane(entangle):
    g = torch.Generator().manual_seed(0)
    for seed in range(3):
        c = MirrorPairCircuit(seed, entangle)
        a = torch.randn(50, 2, generator=g) * 2
        ref = np.stack([pennylane_reference(float(x), float(y), c.scales, c.omega, c.gamma) for x, y in a])
        assert np.allclose(c.expectations(a[:, 0], a[:, 1]).detach().numpy(), ref, atol=1e-5)


def test_parameter_counts_and_shared_draw():
    full, noent = MirrorPairCircuit(3, True), MirrorPairCircuit(3, False)
    assert sum(p.numel() for p in full.parameters()) == 12
    assert sum(p.numel() for p in noent.parameters()) == 8
    assert torch.equal(full.omega, noent.omega) and full.scales.tolist() == [1.0, 3.0]


def test_features_ignore_which_side_is_left():
    c = MirrorPairCircuit(0)
    aL, aR = torch.randn(4, 14, 7, 8), torch.randn(4, 14, 7, 8)
    out = c(aL, aR)
    assert out.shape == (4, 14, 7, 32) and torch.allclose(out, c(aR, aL), atol=1e-5)


def test_gradients_reach_every_parameter():
    c = MirrorPairCircuit(0)
    c(torch.randn(10, 8), torch.randn(10, 8)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in c.parameters())


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_large_inputs_stay_physical(dtype):
    c = MirrorPairCircuit(1)
    a = torch.tensor([-50.0, -5.0, 0.0, 5.0, 50.0], dtype=dtype)
    aL, aR = torch.meshgrid(a, a, indexing='ij')
    out = c.expectations(aL, aR)
    assert out.dtype == dtype and out.shape == (5, 5, 4)
    assert torch.isfinite(out).all() and out.abs().max() <= 1 + 1e-5
    state = c._state(aL, aR)
    norm = (state.abs() ** 2).sum(dim=(-1, -2))
    assert torch.allclose(norm, torch.ones_like(norm), atol=1e-5)


def test_seed_reproducible():
    a, b, other = MirrorPairCircuit(5), MirrorPairCircuit(5), MirrorPairCircuit(6)
    for name in ['scales', 'omega', 'gamma']:
        assert torch.equal(getattr(a, name), getattr(b, name))
    assert not torch.equal(a.omega, other.omega) and not torch.equal(a.gamma, other.gamma)
    assert MirrorPairCircuit(5, False).gamma is None
