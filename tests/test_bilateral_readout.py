import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from bilateral.readout import C_GRID, fit_readout


def _data(n_mal=37, n_norm=19, p=6, seed=0):
    rng = np.random.default_rng(seed); y = np.array([1] * n_mal + [0] * n_norm)
    X = rng.normal(size=(len(y), p)); X[:, 0] += 3.0 * y
    return X, y


def test_separates_and_is_deterministic():
    X, y = _data(); Xt, yt = _data(seed=1)
    a, b = fit_readout(X, y), fit_readout(X, y)
    assert roc_auc_score(yt, a.predict(Xt)) > 0.95
    assert a.C_ in C_GRID and np.array_equal(a.coef_, b.coef_)


def test_constant_column_gives_finite_output():
    X, y = _data(); X[:, 2] = 7.0
    r = fit_readout(X, y)
    assert np.isfinite(r.predict(X)).all() and r.coef_[2] == pytest.approx(0.0, abs=1e-8)


def test_more_features_than_patients():
    rng = np.random.default_rng(0); y = np.array([1] * 30 + [0] * 15)
    assert np.isfinite(fit_readout(rng.normal(size=(45, 352)), y).predict(rng.normal(size=(5, 352)))).all()


def test_near_constant_column_is_ignored():
    X, y = _data(); X[:, 2] = 0.1
    r = fit_readout(X, y)
    assert r.scale_[2] == 1.0 and r.coef_[2] == pytest.approx(0.0, abs=1e-8)
    Xt, _ = _data(seed=1); Xt[:, 2] = 0.1 + 1e-3
    Xb = Xt.copy(); Xb[:, 2] = 0.1
    p = r.predict(Xt)
    assert np.isfinite(p).all() and np.allclose(p, r.predict(Xb))
