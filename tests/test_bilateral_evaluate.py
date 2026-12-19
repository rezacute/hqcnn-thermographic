import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from bilateral.evaluate import (auc_runs, bootstrap_indices, delong_repeat1,
                                mean_auc, mean_auc_ci, paired_diff, secondary)
from bilateral.folds import repeated_folds


def test_auc_is_averaged_not_ensembled():
    y = np.array([1, 1, 0, 0])
    scores = np.array([[[0.9, 0.45, 0.5, 0.1], [0.45, 0.9, 0.1, 0.5]]])   # R=1, S=2
    assert roc_auc_score(y, scores[0].mean(0)) == 1.0
    assert mean_auc(scores, y) == pytest.approx(0.75)


def test_every_resample_has_both_classes():
    y = np.array([1] * 18 + [0] * 2); idx = bootstrap_indices(y, 500, seed=1)
    assert idx.shape == (500, 20) and all(len(set(y[row])) == 2 for row in idx)
    assert np.array_equal(idx, bootstrap_indices(y, 500, seed=1))


def test_identical_arms_have_zero_difference():
    rng = np.random.default_rng(0); y = np.array([1] * 37 + [0] * 19)
    s = rng.random((3, 2, 56)); d = paired_diff(s, s, y, bootstrap_indices(y, 200))
    assert d['delta'] == 0 and d['ci95'] == [0.0, 0.0] and d['p'] == 1.0


def test_arms_with_different_seed_counts_compare():
    rng = np.random.default_rng(0); y = np.array([1] * 37 + [0] * 19)
    good = np.clip(y + rng.normal(0, 0.3, (3, 1, 56)), 0, 1); noise = rng.random((3, 5, 56))
    d = paired_diff(good, noise, y, bootstrap_indices(y, 200))
    assert d['delta'] > 0.3 and d['ci95'][0] > 0 and d['p'] < 0.05
    lo, hi = mean_auc_ci(good, y, bootstrap_indices(y, 200)); assert lo <= mean_auc(good, y) <= hi


def test_secondary_reports_none_for_single_seed():
    rng = np.random.default_rng(0); y = np.array([1] * 37 + [0] * 19)
    out = secondary(rng.random((2, 1, 56)), y, repeated_folds(y, n_repeats=2))
    assert out['seed_auc_sd'] is None and 0 <= out['brier'] <= 1


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_vectorised_auc_matches_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed); y = np.array([1] * 37 + [0] * 19)
    s = np.round(rng.random((3, 2, 56)), 1)
    got = auc_runs(s, y)
    assert got.shape == (3, 2)
    for r in range(3):
        for k in range(2):
            assert got[r, k] == pytest.approx(roc_auc_score(y, s[r, k]), abs=1e-12)


@pytest.mark.filterwarnings("ignore:PennyLane is not yet compatible with JAX:RuntimeWarning")
def test_delong_repeat1_keys_and_identical_arms():
    rng = np.random.default_rng(0); y = np.array([1] * 37 + [0] * 19)
    s = rng.random((2, 1, 56))
    out = delong_repeat1(s, s, y)
    assert {'delong_delta_auc_pct', 'delong_se_pct', 'delong_ci95_pct',
            'delong_z', 'delong_p'} <= set(out)
    assert out['delong_p'] == 1.0


@pytest.mark.parametrize('n_seeds', [1, 3])
def test_outputs_are_json_serialisable(n_seeds):
    rng = np.random.default_rng(0); y = np.array([1] * 37 + [0] * 19)
    a = rng.random((2, n_seeds, 56)); b = rng.random((2, 2, 56))
    idx = bootstrap_indices(y, 100)
    json.dumps(paired_diff(a, b, y, idx))
    json.dumps(secondary(a, y, repeated_folds(y, n_repeats=2)))
    json.dumps(mean_auc_ci(a, y, idx))


def test_secondary_with_three_seeds():
    rng = np.random.default_rng(0); y = np.array([1] * 37 + [0] * 19)
    out = secondary(rng.random((2, 3, 56)), y, repeated_folds(y, n_repeats=2))
    assert isinstance(out['seed_auc_sd'], float)
    assert -1 <= out['seed_score_corr'] <= 1
