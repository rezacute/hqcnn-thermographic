import json
from itertools import combinations

import numpy as np
import pytest
import torch
from side_helpers import planted_pairs, planted_side_data

import side.learned as learned
from side.learned import COMPARISONS, MODELS, _score_folds, fit_predict, run_learned, summarise, verdict
from side.odd_circuit import OddMirrorCircuit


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
    assert [c['verdict'] for c in out0['comparisons']] == ['interval only'] * 2 + [closed] * 5
    assert [c['verdict'] for c in out['comparisons']][:2] == ['interval only'] * 2
    assert all(c['verdict'] in ('equivalent', 'different', 'no difference detected') for c in out['comparisons'][2:])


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


# ---- each named model is what its name says ----

def test_every_seed_and_draw_of_a_model_gives_different_scores():
    d, y = planted_side_data(effect=1.0)
    strata = 2 * d.carcinoma.astype(int) + y
    from bilateral.folds import repeated_folds
    s = _score_folds(d, y, strata, [repeated_folds(strata, 1, 5)[0][:1]], (2, 4))
    for name, n_seeds in MODELS.items():
        assert s[name].shape[1] == n_seeds
        for i, j in combinations(range(n_seeds), 2):
            assert not np.allclose(s[name][0, i], s[name][0, j]), (name, i, j)


def _circuit_used(monkeypatch, model, seed):
    used = []
    real = learned._circuit_features
    monkeypatch.setattr(learned, '_circuit_features', lambda c, aL, aR: used.append(c) or real(c, aL, aR))
    tr, te, y = planted_pairs(60, 8)
    fit_predict(model, tr, y, y, te, seed, epoch_grid=(2, 4))
    assert len(used) == 2 and used[0] is used[1]   # training and test women pass through the same circuit
    return used[0]


@pytest.mark.parametrize('model, entangled, trained', [
    ('odd_circuit_trained', True, True), ('odd_circuit_noent', False, True), ('odd_circuit_frozen', True, False)])
def test_each_circuit_variant_is_what_its_name_says(monkeypatch, model, entangled, trained):
    for seed in (0, 1):
        circuit = _circuit_used(monkeypatch, model, seed)
        assert (circuit.gamma is not None) is entangled
        start = OddMirrorCircuit(seed, entangled)
        assert torch.equal(circuit.omega, start.omega) is not trained
        assert torch.equal(circuit.scales, start.scales) is not trained
        if entangled:
            assert torch.equal(circuit.gamma, start.gamma) is not trained


def test_outer_folds_keep_the_share_of_every_lesion_type_and_side(monkeypatch):
    seen = {}
    monkeypatch.setattr(learned, '_score_folds', lambda d, y, strata, folds, grid: seen.update(folds=folds) or {})
    d, y = planted_side_data(effect=1.0)
    run_learned(d, y, n_repeats=3)
    group = 2 * d.carcinoma.astype(int) + y
    total = np.bincount(group, minlength=4)
    assert [len(splits) for splits in seen['folds']] == [5] * 3
    for splits in seen['folds']:
        for tr, te in splits:
            assert (np.abs(np.bincount(group[te], minlength=4) - total / 5) < 1).all()
            assert sorted(np.r_[tr, te]) == list(range(117))


def test_a_comparison_is_the_first_model_minus_the_second():
    rng = np.random.default_rng(0); d, y = planted_side_data(effect=1.0)
    names = sorted({m for pair in COMPARISONS for m in pair} | {'odd_classical'})
    scores = {m: rng.normal(size=(2, 1, 117)) + 0.3 * k * y for k, m in enumerate(names)}   # a different AUC each
    out = summarise(scores, y, d.carcinoma)
    assert [(c['a'], c['b']) for c in out['comparisons']] == COMPARISONS
    for c in out['comparisons']:
        for key in ('all', 'carcinoma'):
            want = out['models'][c['a']][key]['auc'] - out['models'][c['b']][key]['auc']
            assert abs(want) > 0.005 and c[key]['delta'] == pytest.approx(want, abs=1e-9), (c['a'], c['b'], key)
            assert c[key]['ci95'][0] < want < c[key]['ci95'][1]
