import pickle

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from bilateral.readout import C_GRID
from side.odd_models import (fit_odd_readout, fit_scaler, odd_classical, odd_fourier,
                             odd_fourier_full, odd_harmonic_set)


def _lr(n=60, seed=0): g = np.random.default_rng(seed); return g.normal(size=(n, 4)), g.normal(size=(n, 4))

def test_every_feature_flips_sign_on_exchange():
    L, R = _lr(); s = fit_scaler(L, R); c, d = s.cd(L, R); cs, ds = s.cd(R, L)
    assert np.allclose(c, cs) and np.allclose(d, -ds) and np.allclose(odd_classical(cs, ds), -odd_classical(c, d))
    a, b = s.inputs(L, R)
    for f in (odd_fourier_full, lambda x, z: odd_fourier(x, z, 2)): assert np.allclose(f(b, a), -f(a, b))

def test_harmonics_are_36_and_independent():
    kinds = [k for _, _, k in odd_harmonic_set()]; assert kinds == ['cos'] * 16 + ['sin'] * 20
    a, b = np.random.default_rng(0).normal(size=(2, 4000, 1)); assert np.linalg.matrix_rank(odd_fourier_full(a, b)) == 36

def test_drawn_harmonics_are_shared_by_all_regions():
    L, R = _lr(); a, b = fit_scaler(L, R).inputs(L, R); full = odd_fourier_full(a, b).reshape(60, 36, 4)
    picks = np.random.default_rng(1003).choice(36, size=4, replace=False)
    assert np.array_equal(odd_fourier(a, b, 3), full[:, picks].reshape(60, 16))

def test_readout_is_exactly_antisymmetric_and_survives_a_constant_column():
    X, _ = _lr(); y = (X[:, 0] + np.random.default_rng(1).normal(0, .5, 60) > 0).astype(int); X[:, 2] = 0.0
    r = fit_odd_readout(X, y, y); assert r.C_ in C_GRID and np.isfinite(r.decision(X)).all()
    assert np.array_equal(r.decision(-X), -r.decision(X)) and roc_auc_score(y, r.decision(X)) > .85

def test_mirrored_training_data_gives_the_same_classifier():
    X, _ = _lr(); y = (X[:, 0] + np.random.default_rng(1).normal(0, .5, 60) > 0).astype(int)
    a = fit_odd_readout(X, y, y); b = fit_odd_readout(-X, 1 - y, y)
    assert np.allclose(a.coef_, b.coef_, atol=1e-6) and a.C_ == b.C_

def test_identical_region_gives_finite_features_and_exact_zero_d():
    L, R = _lr(); R[:, 1] = L[:, 1]; s = fit_scaler(L, R); c, d = s.cd(L, R)
    assert np.isfinite(c).all() and np.isfinite(d).all() and np.all(d[:, 1] == 0)
    a, b = s.inputs(L, R); assert np.isfinite(odd_fourier_full(a, b)).all()

def test_bad_inputs_are_refused_and_objects_pickle():
    X, _ = _lr(); y = (X[:, 0] > 0).astype(int)
    with pytest.raises(ValueError): fit_odd_readout(X, y + 1, y)
    Xn = X.copy(); Xn[0, 0] = np.nan
    with pytest.raises(ValueError): fit_odd_readout(Xn, y, y)
    r = fit_odd_readout(X, y, y); r2 = pickle.loads(pickle.dumps(r))
    assert np.array_equal(r.decision(X), r2.decision(X))
    s = fit_scaler(*_lr()); assert np.array_equal(pickle.loads(pickle.dumps(s)).d_rms, s.d_rms)

@pytest.mark.parametrize('n_x, n_y, n_strata', [(59, 60, 60), (60, 59, 60), (60, 60, 59), (60, 60, 61)])
def test_inputs_of_different_length_are_refused(n_x, n_y, n_strata):
    X, _ = _lr(61); y = np.arange(61) % 2
    with pytest.raises(ValueError, match='differ in length'): fit_odd_readout(X[:n_x], y[:n_y], y[:n_strata])
