"""Stratified patient-level cross-validation splits."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

Split = Tuple[np.ndarray, np.ndarray]


def repeated_folds(y: np.ndarray, n_repeats: int = 10, n_splits: int = 5,
                   seed: int = 2026) -> List[List[Split]]:
    """Stratified k-fold repeated n_repeats times; one exam is one patient.

    Returns, per repeat, a list of (train_idx, test_idx) patient indices.
    """
    y = np.asarray(y)
    x = np.zeros(len(y))
    repeats = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        repeats.append([(tr, te) for tr, te in skf.split(x, y)])
    return repeats


def inner_folds(y_train: np.ndarray, n_splits: int = 5, seed: int = 0) -> List[Split]:
    """Stratified folds inside a training subset (indices relative to it).

    Refuses to split when a class has fewer than n_splits members, so no
    inner fold can hold a single class.
    """
    y_train = np.asarray(y_train)
    _, counts = np.unique(y_train, return_counts=True)
    if len(counts) < 2 or counts.min() < n_splits:
        raise ValueError('a class has fewer than n_splits members')
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(y_train)), y_train)]
