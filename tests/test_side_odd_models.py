import pickle

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from bilateral.folds import inner_folds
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


# ---- the readout is unweighted, has no intercept, and its penalty is chosen on held-out women ----

def _uneven(n=60, k=16, effect=0.0, seed=0):
    """Two thirds of the women in class 1; the first column is shifted by `effect` toward the class."""
    g = np.random.default_rng(seed); y = (np.arange(n) % 3 > 0).astype(int); X = g.normal(size=(n, k)) + 0.4
    X[:, 0] += effect * (2 * y - 1)
    return X, y

@pytest.mark.parametrize('effect', [0.0, 0.5])
def test_the_readout_solves_the_unweighted_problem_without_intercept(effect):
    from scipy.optimize import minimize
    X, y = _uneven(effect=effect); r = fit_odd_readout(X, y, y); Z = X / r.scale_

    def loss(w):   # penalised log-loss with no intercept and the same weight for every woman
        z = Z @ w; q = 1 / (1 + np.exp(-z))
        return (r.C_ * np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z)).sum() + w @ w / 2,
                r.C_ * Z.T @ (q - y) + w)
    best = minimize(loss, np.zeros(16), jac=True, method='BFGS', options={'gtol': 1e-9}).x
    assert np.allclose(r.coef_, best, atol=1e-2 * np.abs(best).max())
    assert np.allclose(r.decision(np.zeros((1, 16))), 0.0)

@pytest.mark.parametrize('effect', [0.0, 0.5, 1.0])
def test_the_penalty_is_the_one_with_the_lowest_held_out_loss(effect):
    from sklearn.linear_model import LogisticRegression
    X, y = _uneven(effect=effect); held_out, seen = [], []
    for C in C_GRID:
        z_out, z_in = np.zeros(len(y)), []
        for tr, va in inner_folds(y, 5, 0):
            s = np.sqrt((X[tr] ** 2).mean(axis=0))
            clf = LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(X[tr] / s, y[tr])
            z_out[va] = clf.decision_function(X[va] / s)
            z_in.append(np.logaddexp(0, -(2 * y[tr] - 1) * clf.decision_function(X[tr] / s)).mean())
        held_out.append(np.logaddexp(0, -(2 * y - 1) * z_out).mean()); seen.append(np.mean(z_in))
    assert np.argmin(held_out) != np.argmin(seen)   # the two rules disagree here
    assert fit_odd_readout(X, y, y).C_ == C_GRID[int(np.argmin(held_out))]
