import json

import numpy as np
import pytest
from side_helpers import planted_pairs, planted_side_data

from side.learned import MODELS, _score_folds, fit_predict, run_learned, summarise, verdict


@pytest.mark.parametrize('model', list(MODELS))
def test_swapping_breasts_negates_the_score(model):
    tr, te, y = planted_pairs(60, 8); a = fit_predict(model, tr, y, y, te, 0, epoch_grid=(2, 4))
    assert a.shape == (8,) and np.allclose(fit_predict(model, tr, y, y, te.swapped(), 0, epoch_grid=(2, 4)), -a, atol=1e-4)


@pytest.mark.parametrize('model', list(MODELS))
def test_a_prediction_does_not_depend_on_the_other_test_women(model):
    tr, te, y = planted_pairs(60, 8); a = fit_predict(model, tr, y, y, te, 0, epoch_grid=(2, 4))
    assert np.allclose(fit_predict(model, tr, y, y, te.take([3]), 0, epoch_grid=(2, 4)), a[3], atol=1e-5)


def test_verdicts():
    assert verdict([-.03, .04], True) == 'equivalent' and verdict([.01, .04], True) == 'equivalent'
    assert verdict([.02, .12], True) == 'different' and verdict([-.02, .12], True) == 'no difference detected'
    assert verdict([-.03, .04], False) == 'not interpretable: the task was not learnable'


def test_end_to_end_shapes_and_gate():
    d, y = planted_side_data(effect=1.5); s = run_learned(d, y, n_repeats=2, epoch_grid=(2, 4))
    assert s['odd_fourier'].shape == (2, 5, 117) and s['hot_side'].shape == (1, 1, 117) and 'shared_only' in s
    out = summarise(s, y, d.carcinoma)
    assert out['gate_open'] is True and len(out['comparisons']) == 7 and set(out['models']['region_linear']) == {'all', 'carcinoma'}
    d0, y0 = planted_side_data(effect=0.0); s0 = run_learned(d0, y0, n_repeats=1, epoch_grid=(2, 4))
    out0 = summarise(s0, y0, d0.carcinoma); assert out0['gate_open'] is False
    closed = 'not interpretable: the task was not learnable'
    assert [c['verdict'] == closed for c in out0['comparisons']] == [False] * 2 + [True] * 5


def test_summary_is_plain_json_and_reports_intervals_only():
    d, y = planted_side_data(effect=1.5); s = run_learned(d, y, n_repeats=1, epoch_grid=(2, 4))
    out = summarise(s, y, d.carcinoma)
    assert json.loads(json.dumps(out)) == out
    assert set(out['models']) == set(s)
    assert [c['gated'] for c in out['comparisons']] == [False, False, True, True, True, True, True]
    for c in out['comparisons']:
        assert set(c) == {'a', 'b', 'gated', 'all', 'carcinoma', 'verdict'}
        assert set(c['all']) == {'delta', 'ci95'} and set(c['carcinoma']) == {'delta', 'ci95'}


def test_test_labels_never_reach_the_fit():
    d, y = planted_side_data(effect=1.0)
    carc = d.carcinoma
    strata = 2 * carc.astype(int) + y
    from bilateral.folds import repeated_folds
    folds = repeated_folds(strata, 1, 5)
    base = _score_folds(d, y, strata, folds, (2, 4))
    te = folds[0][0][1]
    y2 = y.copy(); y2[te] = 1 - y2[te]
    changed = _score_folds(d, y2, 2 * carc.astype(int) + y2, folds, (2, 4))
    for name in MODELS:
        assert np.array_equal(base[name][:, :, te], changed[name][:, :, te]), name
    assert np.array_equal(base['shared_only'][:, :, te], changed['shared_only'][:, :, te])


def test_run_learned_is_repeatable():
    d, y = planted_side_data(effect=1.0)
    a = run_learned(d, y, n_repeats=1, epoch_grid=(2, 4)); b = run_learned(d, y, n_repeats=1, epoch_grid=(2, 4))
    assert set(a) == set(b)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
