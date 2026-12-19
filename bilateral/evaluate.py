"""Evaluation statistics: run-averaged AUC, shared-patient bootstrap, secondary metrics.

`scores` has shape [R, S, N]: R repeats, S seeds or draws, N patients, holding
out-of-fold probabilities of malignant. Scores are never averaged across runs
before a metric is computed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import rankdata, spearmanr

_EPS = 1e-12


def _auc(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUC over the last axis (Mann-Whitney, average ranks; equals roc_auc_score).

    `y` broadcasts against `scores`; every slice must hold both classes.
    """
    pos = (y == 1)
    n_pos = pos.sum(axis=-1)
    n_neg = y.shape[-1] - n_pos
    ranks = rankdata(scores, axis=-1)
    rank_sum = (ranks * pos).sum(axis=-1)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def auc_runs(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _auc(np.asarray(scores, dtype=float), np.asarray(y))


def mean_auc(scores: np.ndarray, y: np.ndarray) -> float:
    return float(auc_runs(scores, y).mean())


def bootstrap_indices(y: np.ndarray, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Patient resamples with replacement; each row holds both classes."""
    y = np.asarray(y)
    n = len(y)
    if len(np.unique(y)) < 2:
        raise ValueError('y holds one class only')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bad = np.where(np.array([len(np.unique(y[row])) < 2 for row in idx]))[0]
    while len(bad):
        idx[bad] = rng.integers(0, n, size=(len(bad), n))
        bad = bad[np.array([len(np.unique(y[idx[b]])) < 2 for b in bad])]
    return idx


def _boot_mean_auc(scores: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Mean AUC over all runs, for each bootstrap row -> [n_boot]."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y)
    resampled = scores[:, :, idx]              # [R, S, B, N]
    return _auc(resampled, y[idx]).mean(axis=(0, 1))


def mean_auc_ci(scores: np.ndarray, y: np.ndarray, idx: np.ndarray) -> Tuple[float, float]:
    lo, hi = np.percentile(_boot_mean_auc(scores, y, idx), [2.5, 97.5])
    return float(lo), float(hi)


def paired_diff(scores_a: np.ndarray, scores_b: np.ndarray, y: np.ndarray,
                idx: np.ndarray) -> Dict:
    delta = mean_auc(scores_a, y) - mean_auc(scores_b, y)
    d = _boot_mean_auc(scores_a, y, idx) - _boot_mean_auc(scores_b, y, idx)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean())))
    return {'delta': float(delta), 'ci95': [float(lo), float(hi)], 'p': float(p)}


def delong_repeat1(scores_a: np.ndarray, scores_b: np.ndarray, y: np.ndarray) -> Dict:
    """DeLong paired test on repeat 0, first seed or draw of each arm."""
    from run_round3_updates import compute_delong_paired_test  # slow import
    return compute_delong_paired_test(np.asarray(y), np.asarray(scores_a)[0, 0],
                                      np.asarray(scores_b)[0, 0])


def secondary(scores: np.ndarray, y: np.ndarray, folds: List[list]) -> Dict:
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y)
    n_rep, n_seed, _ = scores.shape
    p = np.clip(scores, _EPS, 1 - _EPS)
    log_loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(axis=-1)
    brier = ((scores - y) ** 2).mean(axis=-1)
    pred = scores >= 0.5
    sens = pred[..., y == 1].mean(axis=-1)
    spec = (~pred[..., y == 0]).mean(axis=-1)

    fold_acc = [float((pred[r, s, te] == (y[te] == 1)).mean())
                for r in range(n_rep) for s in range(n_seed) for _, te in folds[r]]

    seed_auc_sd: Optional[float] = None
    seed_score_corr: Optional[float] = None
    if n_seed > 1:
        seed_auc_sd = float(auc_runs(scores, y).std(axis=1, ddof=1).mean())
        corrs = []
        for r in range(n_rep):
            for i in range(n_seed):
                for j in range(i + 1, n_seed):
                    a, b = scores[r, i], scores[r, j]
                    if np.ptp(a) == 0 or np.ptp(b) == 0:
                        continue
                    c = spearmanr(a, b)[0]
                    if np.isfinite(c):
                        corrs.append(float(c))
        seed_score_corr = float(np.mean(corrs)) if corrs else None

    return {
        'log_loss': float(log_loss.mean()),
        'brier': float(brier.mean()),
        'sensitivity': float(sens.mean()),
        'specificity': float(spec.mean()),
        'fold_acc_sd': float(np.std(fold_acc, ddof=1)),
        'seed_auc_sd': seed_auc_sd,
        'seed_score_corr': seed_score_corr,
    }
