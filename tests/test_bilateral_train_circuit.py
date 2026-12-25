import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from bilateral.circuit import MirrorPairCircuit
from bilateral.readout import fit_readout
from bilateral.train_circuit import circuit_features, train_circuit


def _patients(n=12, seed=0):
    g = torch.Generator().manual_seed(seed); y = np.array([1] * (n // 2) + [0] * (n // 2))
    aL = [torch.randn(2, 14, 7, 8, generator=g) * 0.3 for _ in range(n)]
    aR = [a.clone() for a in aL]
    for i in range(n):
        if y[i]: aL[i][:, :3, :3, :] += 1.5
    return aL, aR, [torch.ones(2, 14, 7, dtype=torch.bool)] * n, y


def test_training_is_deterministic_and_freezes_the_circuit():
    aL, aR, valid, y = _patients()
    a = train_circuit(aL, aR, valid, y, seed=0, entangle=True, epoch_grid=(5, 10))
    b = train_circuit(aL, aR, valid, y, seed=0, entangle=True, epoch_grid=(5, 10))
    assert torch.equal(a.omega, b.omega) and not any(p.requires_grad for p in a.parameters())
    assert not torch.equal(a.omega, MirrorPairCircuit(0).omega)


def test_trained_features_separate_asymmetric_patients():
    aL, aR, valid, y = _patients()
    c = train_circuit(aL, aR, valid, y, seed=0, entangle=True, epoch_grid=(20, 40))
    X = circuit_features(c, aL, aR, valid, [str(i) for i in range(12)])
    assert X.shape == (12, 32) and roc_auc_score(y, fit_readout(X, y).predict(X)) >= 0.9


def test_without_mirror_coupling_has_eight_frozen_parameters():
    aL, aR, valid, y = _patients()
    c = train_circuit(aL, aR, valid, y, seed=0, entangle=False, epoch_grid=(3, 6))
    assert c.gamma is None
    assert sum(p.numel() for p in c.parameters()) == 8
    assert not any(p.requires_grad for p in c.parameters())


def test_invalid_cells_have_no_influence():
    aL, aR, valid, y = _patients(n=4)
    g = torch.Generator().manual_seed(5)
    valid = [torch.rand(2, 14, 7, generator=g) > 0.4 for _ in range(4)]
    for v in valid: v[:, 0, 0] = True  # every exam keeps a valid cell
    c = MirrorPairCircuit(0)
    ids = [str(i) for i in range(4)]
    before = circuit_features(c, aL, aR, valid, ids)
    aL2 = [a.clone() for a in aL]; aR2 = [a.clone() for a in aR]
    for a, b, v in zip(aL2, aR2, valid):
        a[~v] = 7.0; b[~v] = -9.0
    assert np.array_equal(before, circuit_features(c, aL2, aR2, valid, ids))


def test_circuit_features_names_patient_without_valid_cell():
    aL, aR, valid, y = _patients(n=2)
    valid = [valid[0], torch.zeros(2, 14, 7, dtype=torch.bool)]
    with pytest.raises(ValueError, match='patient p1'):
        circuit_features(MirrorPairCircuit(0), aL, aR, valid, ['p0', 'p1'])


def test_training_does_not_depend_on_global_random_state():
    aL, aR, valid, y = _patients()
    torch.manual_seed(123)
    a = train_circuit(aL, aR, valid, y, seed=0, entangle=True, epoch_grid=(3, 6))
    torch.manual_seed(456)
    b = train_circuit(aL, aR, valid, y, seed=0, entangle=True, epoch_grid=(3, 6))
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
