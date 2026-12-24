import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from bilateral.circuit import MirrorPairCircuit
from bilateral.folds import inner_folds
from side.odd_circuit import OddMirrorCircuit, _fit, train_odd_circuit
from side.odd_models import fit_odd_readout


def odd_reference(aL, aR, scales, omega, gamma):
    """Independent PennyLane evaluation of the four sign-flipping readouts."""
    import pennylane as qml

    def arr(x):
        return None if x is None else x.detach().cpu().numpy().astype(np.float64)

    scales, omega, gamma = arr(scales), arr(omega), arr(gamma)
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        for l in range(2):
            qml.RY(scales[l] * (np.pi / 2) * np.tanh(aL), wires=0)
            qml.RY(scales[l] * (np.pi / 2) * np.tanh(aR), wires=1)
            for w in (0, 1):
                qml.Rot(omega[l, 0], omega[l, 1], omega[l, 2], wires=w)
            if gamma is not None:
                qml.IsingZZ(gamma[l, 0], wires=[0, 1])
                qml.IsingXX(gamma[l, 1], wires=[0, 1])
        return [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1)),
                qml.expval(qml.PauliX(0)), qml.expval(qml.PauliX(1)),
                qml.expval(qml.PauliY(0)), qml.expval(qml.PauliY(1)),
                qml.expval(qml.PauliZ(0) @ qml.PauliX(1)), qml.expval(qml.PauliX(0) @ qml.PauliZ(1))]

    zl, zr, xl, xr, yl, yr, zx, xz = (float(v) for v in circuit())
    return np.array([(zl - zr) / 2, (xl - xr) / 2, (yl - yr) / 2, (zx - xz) / 2])


@pytest.mark.filterwarnings('ignore:PennyLane is not yet compatible with JAX:RuntimeWarning')
@pytest.mark.parametrize('entangle', [True, False])
def test_matches_pennylane(entangle):
    a = torch.randn(20, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for seed in range(3):
        c = OddMirrorCircuit(seed, entangle)
        ref = np.stack([odd_reference(float(x), float(z), c.scales, c.omega, c.gamma) for x, z in a])
        assert np.allclose(c.expectations(a[:, 0], a[:, 1]).detach().numpy(), ref, atol=1e-6)

def test_flips_sign_and_keeps_the_same_parameters():
    c = OddMirrorCircuit(1); a, b = torch.randn(2, 10, 4)
    assert torch.allclose(c(b, a), -c(a, b), atol=1e-5) and c(a, b).shape == (10, 16)
    assert torch.equal(c.omega, MirrorPairCircuit(1).omega) and sum(p.numel() for p in c.parameters()) == 12
    assert sum(p.numel() for p in OddMirrorCircuit(1, False).parameters()) == 8

def test_training_is_repeatable_frozen_and_learns():
    g = torch.Generator().manual_seed(0); y = np.array([1, 0] * 20); a, b = torch.randn(2, 40, 4, generator=g) * .3
    a = a + torch.tensor(y)[:, None]; b = b + torch.tensor(1 - y)[:, None]
    c1, c2 = (train_odd_circuit(a, b, y, y, 0, True, epoch_grid=(20, 40)) for _ in range(2))
    assert torch.equal(c1.omega, c2.omega) and not any(p.requires_grad for p in c1.parameters())
    X = c1(a, b).numpy(); assert roc_auc_score(y, fit_odd_readout(X, y, y).decision(X)) > .9

def _data():
    g = torch.Generator().manual_seed(0); y = np.array([1, 0] * 20); a, b = torch.randn(2, 40, 4, generator=g) * .3
    return a + torch.tensor(y)[:, None], b + torch.tensor(1 - y)[:, None], y

def test_training_does_not_depend_on_global_random_state():
    a, b, y = _data(); out = []
    for s in (1, 2):
        torch.manual_seed(s); out.append(train_odd_circuit(a, b, y, y, 0, True, epoch_grid=(5, 10)))
    assert all(torch.equal(p, q) for p, q in zip(out[0].parameters(), out[1].parameters()))

def test_mirrored_training_data_gives_the_same_circuit():
    a, b, y = _data()
    c1 = train_odd_circuit(a, b, y, y, 0, True, epoch_grid=(5, 10))
    c2 = train_odd_circuit(b, a, 1 - y, y, 0, True, epoch_grid=(5, 10))
    assert all(torch.allclose(p, q, atol=1e-4) for p, q in zip(c1.parameters(), c2.parameters()))

@pytest.mark.parametrize('learnable, longest_wins', [(True, True), (False, False)])
def test_the_epoch_count_with_the_lowest_held_out_loss_is_used(learnable, longest_wins):
    a, b, y = _data()
    if not learnable:   # labels unrelated to the pictures: more training only makes held-out loss worse
        a, b = torch.randn(2, 40, 4, generator=torch.Generator().manual_seed(1))
    grid = (2, 10, 60); yt = torch.as_tensor(y, dtype=a.dtype); held_out = {e: [] for e in grid}
    for tr, va in inner_folds(y, 3, 0):
        def record(epoch, circuit, head, va=va):
            if epoch in grid:
                with torch.no_grad():
                    z = head(circuit(a[va], b[va])).squeeze(-1)
                    held_out[epoch].append(float(F.binary_cross_entropy_with_logits(z, yt[va])))
        _fit(a, b, yt, tr, 0, True, max(grid), 0.05, record)
    mean = {e: np.mean(v) for e, v in held_out.items()}; best = min(mean, key=mean.get)
    assert (best == max(grid)) is longest_wins and best != max(mean, key=mean.get)
    want = _fit(a, b, yt, np.arange(40), 0, True, best, 0.05)
    got = train_odd_circuit(a, b, y, y, 0, True, epoch_grid=grid)
    assert all(torch.equal(p, q) for p, q in zip(got.parameters(), want.parameters()))
