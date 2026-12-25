"""Shared convex readout: class-weighted L2 logistic regression."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from bilateral.folds import inner_folds

C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
_EPS = 1e-12


def _standardise_stats(X):
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    constant = scale <= 1e-12 * np.maximum(1.0, np.abs(mean))
    scale = np.where(constant, 1.0, scale)
    return mean, scale


def _logreg(C):
    return LogisticRegression(penalty='l2', C=C, class_weight='balanced',
                              solver='lbfgs', max_iter=5000)


class Readout:
    """Fitted readout; coef_ and intercept_ live in standardised space."""

    def __init__(self, C_, coef_, intercept_, mean_, scale_):
        self.C_ = float(C_)
        self.coef_ = coef_
        self.intercept_ = float(intercept_)
        self.mean_ = mean_
        self.scale_ = scale_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Probability of malignant (label 1)."""
        z = ((np.asarray(X, dtype=float) - self.mean_) / self.scale_) @ self.coef_ + self.intercept_
        return 1.0 / (1.0 + np.exp(-z))


def fit_readout(X: np.ndarray, y: np.ndarray, seed: int = 0) -> Readout:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    folds = inner_folds(y, 5, seed)
    best_C, best_loss = None, np.inf
    for C in C_GRID:
        oof = np.zeros(len(y))
        for tr, va in folds:
            mean, scale = _standardise_stats(X[tr])
            clf = _logreg(C).fit((X[tr] - mean) / scale, y[tr])
            oof[va] = clf.predict_proba((X[va] - mean) / scale)[:, 1]
        loss = log_loss(y, np.clip(oof, _EPS, 1 - _EPS), labels=[0, 1])
        if loss < best_loss:  # strict: ties keep the smaller C
            best_C, best_loss = C, loss
    mean, scale = _standardise_stats(X)
    clf = _logreg(best_C).fit((X - mean) / scale, y)
    return Readout(best_C, clf.coef_[0].copy(), clf.intercept_[0], mean, scale)
