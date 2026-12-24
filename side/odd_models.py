"""Sign-flipping features and a no-intercept readout for the affected-side task.

Every feature changes sign when the two breasts are exchanged, and the readout
has no intercept, so exchanging the breasts turns a score into its negative.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from bilateral.folds import inner_folds
from bilateral.readout import C_GRID

_TINY = 1e-8
_SCALE_FLOOR = 1e-12
PENALTY_INNER_FOLDS = 5   # inner folds that choose the penalty
HARMONIC_SEED = 1000      # base seed of the harmonic draw
N_HARMONICS = 36
HARMONICS_DRAWN = 4
MAX_ORDER = 4             # largest |m|, |n| of the harmonics
MAX_ITER = 5000           # limit for the logistic regression solver


def _guard(v: np.ndarray) -> np.ndarray:
    return np.where(v < _TINY, 1.0, v)


@dataclass
class PairScaler:
    c_mean: np.ndarray
    c_std: np.ndarray
    d_rms: np.ndarray

    def cd(self, L: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        L = np.asarray(L, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64)
        c = ((L + R) / 2.0 - self.c_mean) / self.c_std
        d = (L - R) / self.d_rms
        return c, d

    def inputs(self, L: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c, d = self.cd(L, R)
        return (c + d) / np.sqrt(2.0), (c - d) / np.sqrt(2.0)


def fit_scaler(L: np.ndarray, R: np.ndarray) -> PairScaler:
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    mid = (L + R) / 2.0
    d_rms = np.sqrt(np.mean((L - R) ** 2, axis=0))
    return PairScaler(mid.mean(axis=0), _guard(mid.std(axis=0)), _guard(d_rms))


def odd_classical(c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """d, c*d, d*|d|, c^2*d, each over the regions: shape [n, 4k]."""
    return np.concatenate([d, c * d, d * np.abs(d), c * c * d], axis=1)


def odd_harmonic_set() -> List[Tuple[int, int, str]]:
    """One representative per class (m,n)~(n,m)~(-m,-n): 16 cos then 20 sin."""
    reps = set()
    for m in range(-MAX_ORDER, MAX_ORDER + 1):
        for n in range(-MAX_ORDER, MAX_ORDER + 1):
            if m != n:
                reps.add(min((m, n), (n, m), (-m, -n), (-n, -m)))
    reps = sorted(reps)
    cos = [(m, n, 'cos') for m, n in reps if n != -m]
    sin = [(m, n, 'sin') for m, n in reps]
    return cos + sin


def odd_fourier_full(aL: np.ndarray, aR: np.ndarray) -> np.ndarray:
    """All 36 odd harmonics, ordered harmonic then region: shape [n, 36k]."""
    pL = (np.pi / 2.0) * np.tanh(np.asarray(aL, dtype=np.float64))
    pR = (np.pi / 2.0) * np.tanh(np.asarray(aR, dtype=np.float64))
    feats = []
    for m, n, kind in odd_harmonic_set():
        fn = np.cos if kind == 'cos' else np.sin
        feats.append(fn(m * pL + n * pR) - fn(n * pL + m * pR))
    return np.concatenate(feats, axis=1)


def odd_fourier(aL: np.ndarray, aR: np.ndarray, draw: int) -> np.ndarray:
    """4 harmonics drawn without replacement, shared by all regions: [n, 4k]."""
    full = odd_fourier_full(aL, aR)
    n = full.shape[0]
    picks = np.random.default_rng(HARMONIC_SEED + draw).choice(N_HARMONICS, size=HARMONICS_DRAWN, replace=False)
    return full.reshape(n, N_HARMONICS, -1)[:, picks].reshape(n, -1)


class OddReadout:
    """Fitted no-intercept readout; decision is exactly antisymmetric in X."""

    def __init__(self, C_, coef_, scale_):
        self.C_ = float(C_)
        self.coef_ = coef_
        self.scale_ = scale_

    def decision(self, X: np.ndarray) -> np.ndarray:
        """Log-odds that the left breast is affected."""
        return (np.asarray(X, dtype=np.float64) / self.scale_) @ self.coef_


def _rms_scale(X: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.mean(X ** 2, axis=0))
    return np.where(s <= _SCALE_FLOOR, 1.0, s)


def _logreg(C: float) -> LogisticRegression:
    return LogisticRegression(penalty='l2', C=C, fit_intercept=False,
                              solver='lbfgs', max_iter=MAX_ITER)


def _pooled_log_loss(z: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z))))


def fit_odd_readout(X: np.ndarray, y: np.ndarray, strata: np.ndarray,
                    seed: int = 0) -> OddReadout:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if not len(X) == len(y) == len(strata):
        raise ValueError(f'X, y and strata differ in length ({len(X)}, {len(y)}, {len(strata)})')
    if not np.isfinite(X).all():
        raise ValueError('X must be finite')
    if not np.isin(y, (0, 1)).all():
        raise ValueError('y must hold only 0 and 1')
    y = y.astype(int)
    folds = inner_folds(strata, PENALTY_INNER_FOLDS, seed)
    best_C, best_loss = None, np.inf
    for C in C_GRID:
        oof = np.zeros(len(y))
        for tr, va in folds:
            s = _rms_scale(X[tr])
            clf = _logreg(C).fit(X[tr] / s, y[tr])
            oof[va] = (X[va] / s) @ clf.coef_[0]
        loss = _pooled_log_loss(oof, y)
        if loss < best_loss:  # strict: ties keep the smaller C
            best_C, best_loss = C, loss
    s = _rms_scale(X)
    clf = _logreg(best_C).fit(X / s, y)
    return OddReadout(best_C, clf.coef_[0].copy(), s)
