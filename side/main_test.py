"""The single pre-stated test: is the breast with cancer the warmer one?

`score` is each woman's left-minus-right temperature; `y = 1` means the left
breast is affected. Everything here is label-agnostic arithmetic on arrays.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import rankdata

from bilateral.evaluate import auc_runs

_TOL = 1e-12
ALPHA = 0.05
CI_PERCENTILES = (2.5, 97.5)
WARMER = 'The breast with cancer tends to be the warmer one.'
WARMER_WITH_LIMIT = 'The breast with cancer tends to be the warmer one, which may reflect breast size or position.'
_BATCH = 10_000


def _check_labels(y: np.ndarray, where: str, need_both: bool = True) -> None:
    """`y` is the raw float array; nothing has been cast yet."""
    if not np.isin(y, (0, 1)).all():
        raise ValueError('%s: labels must be exactly 0 or 1 (no NaN, fractions or other values)' % where)
    if need_both and len(np.unique(y)) < 2:
        raise ValueError('%s: labels hold one class only' % where)


def _check(score: np.ndarray, y: np.ndarray):
    score = np.asarray(score, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if score.shape != y.shape:
        raise ValueError('score and y differ in length')
    if not np.isfinite(score).all():
        raise ValueError('scores contain NaN or infinite values')
    _check_labels(y, 'permutation_p')
    return score, y.astype(int)


def permutation_p(score: np.ndarray, y: np.ndarray, n_perm: int = 100_000, seed: int = 0) -> float:
    """Two-sided permutation p-value for |AUC - 0.5|, with the +1 correction."""
    score, y = _check(score, y)
    n = len(y)
    n1 = int(y.sum())
    n0 = n - n1
    ranks = rankdata(score)

    def auc_of(rank_sum):
        return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)

    observed = abs(float(auc_of(ranks[y == 1].sum())) - 0.5)
    rng = np.random.default_rng(seed)
    hits = 0
    done = 0
    while done < n_perm:
        b = min(_BATCH, n_perm - done)
        pick = np.argpartition(rng.random((b, n)), n1 - 1, axis=1)[:, :n1]
        sums = ranks[pick].sum(axis=1)
        hits += int((np.abs(auc_of(sums) - 0.5) >= observed - _TOL).sum())
        done += b
    return float((1 + hits) / (n_perm + 1))


def stratified_bootstrap(strata: np.ndarray, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Indices [n_boot, n]; each row keeps the original count of every stratum."""
    strata = np.asarray(strata).ravel()
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(strata)), dtype=int)
    for value in np.unique(strata):
        members = np.where(strata == value)[0]
        draw = rng.integers(0, len(members), size=(n_boot, len(members)))
        out[:, np.arange(len(strata))[strata == value]] = members[draw]
    return out


def adjust(score: np.ndarray, nuisance: np.ndarray) -> np.ndarray:
    """Residual of `score` after least squares on `nuisance`, no intercept."""
    score = np.asarray(score, dtype=float).ravel()
    X = np.asarray(nuisance, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    scale = np.sqrt((X ** 2).mean(axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    X = X / scale
    coef = np.linalg.lstsq(X, score, rcond=None)[0]
    return score - X @ coef


def claim(auc: float, p: float, p_adjusted: float, auc_adjusted: float) -> str:
    """The fixed sentence. The unqualified one needs the adjusted test to pass in the same direction."""
    if p >= ALPHA or auc == 0.5:
        return 'No detectable difference at this sample size.'
    if auc < 0.5:
        return ('Temperature differs by side, but either cancer is on the cooler side '
                'or the label sides are reversed; unresolved.')
    if p_adjusted < ALPHA and auc_adjusted > 0.5:
        return WARMER
    return WARMER_WITH_LIMIT


def _group(score: np.ndarray, y: np.ndarray, n_boot: int = 2000) -> Dict:
    auc = float(auc_runs(score, y))
    idx = stratified_bootstrap(y, n_boot=n_boot)
    boot = auc_runs(score[idx], y[idx])
    lo, hi = np.percentile(boot, CI_PERCENTILES)
    return {'n': int(len(y)), 'auc': auc, 'ci95': [float(lo), float(hi)]}


def run_main_test(hot, nuisance, y, carcinoma, n_perm: int = 100_000) -> Dict:
    hot = np.asarray(hot, dtype=float).ravel()
    X = np.asarray(nuisance, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    ca = np.asarray(carcinoma).ravel()
    n = len(hot)
    if not (len(y) == n == len(ca) == len(X)):
        raise ValueError('run_main_test: hot, nuisance, y and carcinoma differ in length')
    if ca.dtype != bool and not np.isin(ca, (0, 1)).all():
        raise ValueError('run_main_test: carcinoma must be boolean')
    ca = ca.astype(bool)
    if not np.isfinite(hot).all():
        raise ValueError('run_main_test: hot holds NaN or infinite values')
    if not np.isfinite(X).all():
        raise ValueError('run_main_test: nuisance holds NaN or infinite values')
    _check_labels(y, 'run_main_test (all women)', need_both=False)
    _check_labels(y[ca], 'run_main_test (carcinoma group)')
    _check_labels(y[~ca], 'run_main_test (benign group)')
    y = y.astype(int)
    adjusted = adjust(hot, X)

    cancer = _group(hot[ca], y[ca])
    cancer['p'] = permutation_p(hot[ca], y[ca], n_perm=n_perm)
    cancer['auc_adjusted'] = float(auc_runs(adjusted[ca], y[ca]))
    cancer['p_adjusted'] = permutation_p(adjusted[ca], y[ca], n_perm=n_perm)

    benign = _group(hot[~ca], y[~ca])
    passed = cancer['p'] < ALPHA and cancer['auc'] > 0.5
    benign['p'] = permutation_p(hot[~ca], y[~ca], n_perm=n_perm) if passed else None

    return {
        'carcinoma': cancer,
        'benign': benign,
        'all': _group(hot, y),
        'claim': claim(cancer['auc'], cancer['p'], cancer['p_adjusted'], cancer['auc_adjusted']),
    }
