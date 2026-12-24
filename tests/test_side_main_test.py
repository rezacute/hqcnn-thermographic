import itertools
import json
import time

import numpy as np
import pytest

from side.main_test import adjust, claim, permutation_p, run_main_test, stratified_bootstrap


def test_p_is_small_for_a_real_effect_and_calibrated_for_none():
    y = np.r_[np.ones(17), np.zeros(18)].astype(int); rng = np.random.default_rng(0)
    assert permutation_p(y + rng.normal(0, .1, 35), y) < 1e-3
    ps = [permutation_p(rng.normal(size=35), y, n_perm=999, seed=i) for i in range(400)]
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.09


def test_reversed_effect_is_also_detected():
    y = np.r_[np.ones(17), np.zeros(18)].astype(int); s = y + np.random.default_rng(1).normal(0, .1, 35)
    assert permutation_p(-s, y) == pytest.approx(permutation_p(s, y), abs=1e-3)


def test_constant_scores_give_chance_not_nan():
    y = np.r_[np.ones(17), np.zeros(18)].astype(int)
    assert permutation_p(np.zeros(35), y) == 1.0


def test_adjustment_is_label_free_and_flips_sign():
    rng = np.random.default_rng(0); X = rng.normal(size=(117, 8)); s = X @ rng.normal(size=8) + rng.normal(size=117)
    r = adjust(s, X); assert np.abs(X.T @ r).max() < 1e-6 and np.allclose(adjust(-s, -X), -r)


def test_claims():
    plain = 'The breast with cancer tends to be the warmer one.'
    caveat = 'The breast with cancer tends to be the warmer one, which may reflect breast size or position.'
    assert claim(.75, .01, .02, .70) == plain
    assert claim(.75, .01, .20, .70) == caveat   # adjusted p too large
    assert claim(.75, .01, .02, .30) == caveat   # significant after adjustment, but in the other direction
    assert claim(.75, .01, .20, .30) == caveat
    assert claim(.75, .01, .05, .70) == caveat and claim(.75, .01, .02, .50) == caveat   # the limits themselves fail
    assert claim(.25, .01, .02, .30) == 'Temperature differs by side, but either cancer is on the cooler side or the label sides are reversed; unresolved.'
    assert claim(.60, .20, .20, .60) == 'No detectable difference at this sample size.'
    assert claim(.75, .05, .01, .75) == 'No detectable difference at this sample size.'


def test_benign_is_tested_only_after_cancer_passes():
    rng = np.random.default_rng(2); ca = np.r_[np.ones(35), np.zeros(82)].astype(bool)
    y = np.r_[np.ones(17), np.zeros(18), np.ones(48), np.zeros(34)].astype(int); X = rng.normal(size=(117, 8))
    out = run_main_test(rng.normal(size=117), X, y, ca, n_perm=999)
    assert out['carcinoma']['p'] >= .05 and out['benign']['p'] is None and 'p' not in out['all']
    out = run_main_test(np.where(y == 1, 1., -1.) + rng.normal(0, .3, 117), X, y, ca, n_perm=999)
    assert out['benign']['p'] < .05


# ---- additional tests ----

Y35 = np.r_[np.ones(17), np.zeros(18)].astype(int)


def test_permutation_p_rejects_bad_input():
    s = np.arange(35.)
    with pytest.raises(ValueError):
        permutation_p(s, np.ones(35, dtype=int))
    with pytest.raises(ValueError):
        permutation_p(s, np.zeros(35, dtype=int))
    with pytest.raises(ValueError):
        permutation_p(s, np.r_[np.full(17, 2), np.zeros(18)].astype(int))
    for bad in (np.nan, np.inf, -np.inf):
        s2 = s.copy(); s2[3] = bad
        with pytest.raises(ValueError):
            permutation_p(s2, Y35)


def test_p_is_never_below_one_over_n_perm_plus_one():
    p = permutation_p(Y35 * 10. + np.arange(35) * 1e-3, Y35, n_perm=999)
    assert p == pytest.approx(1 / 1000)


def test_permutation_p_matches_exact_enumeration():
    s = np.array([0.3, 1.2, -0.5, 2.0, 0.9, 1.7, -1.1, 0.1]); y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    from bilateral.evaluate import auc_runs
    obs = abs(float(auc_runs(s, y)) - .5)
    hits = []
    for pos in itertools.combinations(range(8), 4):
        yy = np.zeros(8, dtype=int); yy[list(pos)] = 1
        hits.append(abs(float(auc_runs(s, yy)) - .5) >= obs - 1e-12)
    exact = np.mean(hits)
    assert permutation_p(s, y, n_perm=200_000) == pytest.approx(exact, abs=0.005)


def test_permutation_p_handles_ties():
    s = np.r_[np.zeros(20), np.ones(15)]
    p = permutation_p(s, Y35, n_perm=999)
    assert np.isfinite(p) and 0 < p <= 1


def test_permutation_p_speed():
    rng = np.random.default_rng(0)
    t = time.time(); permutation_p(rng.normal(size=35), Y35); assert time.time() - t < 30


def test_bootstrap_rows_keep_stratum_counts():
    strata = np.r_[np.ones(17), np.zeros(18)].astype(int)
    idx = stratified_bootstrap(strata, n_boot=50)
    assert idx.shape == (50, 35) and np.issubdtype(idx.dtype, np.integer)
    assert idx.min() >= 0 and idx.max() < 35
    assert (strata[idx].sum(axis=1) == 17).all()
    assert not (idx == np.arange(35)).all()


def test_adjust_copes_with_constant_zero_and_collinear_columns():
    rng = np.random.default_rng(0); a = rng.normal(size=(40, 2))
    X = np.c_[a, a[:, 0] * 2, np.zeros(40), np.full(40, 3.)]
    r = adjust(rng.normal(size=40), X)
    assert r.shape == (40,) and np.isfinite(r).all()
    assert np.abs(a.T @ r).max() < 1e-6
    assert np.isfinite(adjust(rng.normal(size=40), np.zeros((40, 2)))).all()


def test_run_main_test_is_json_serialisable_and_complete():
    rng = np.random.default_rng(5); ca = np.r_[np.ones(35), np.zeros(82)].astype(bool)
    y = np.r_[np.ones(17), np.zeros(18), np.ones(48), np.zeros(34)].astype(int); X = rng.normal(size=(117, 4))
    out = run_main_test(np.where(y == 1, 1., -1.) + rng.normal(0, .5, 117), X, y, ca, n_perm=999)
    json.dumps(out)
    assert set(out) == {'carcinoma', 'benign', 'all', 'claim'}
    assert set(out['carcinoma']) == {'n', 'auc', 'ci95', 'p', 'p_adjusted', 'auc_adjusted'}
    assert set(out['benign']) == {'n', 'auc', 'ci95', 'p'}
    assert set(out['all']) == {'n', 'auc', 'ci95'}
    assert out['carcinoma']['n'] == 35 and out['benign']['n'] == 82 and out['all']['n'] == 117
    lo, hi = out['carcinoma']['ci95']; assert lo <= out['carcinoma']['auc'] <= hi
    assert isinstance(out['claim'], str)


# ---- fix round 1 ----

def _cohort(seed=3):
    rng = np.random.default_rng(seed); ca = np.r_[np.ones(35), np.zeros(82)].astype(bool)
    y = np.r_[np.ones(17), np.zeros(18), np.ones(48), np.zeros(34)].astype(int)
    return rng, ca, y, rng.normal(size=117), rng.normal(size=(117, 4))


def test_run_main_test_rejects_invalid_input():
    rng, ca, y, hot, X = _cohort()
    yf = y.astype(float)
    for i, bad in ((3, np.nan), (3, 0.7), (60, 2.0), (60, 1.5)):
        yb = yf.copy(); yb[i] = bad
        with pytest.raises(ValueError):
            run_main_test(hot, X, yb, ca, n_perm=99)
    yb = y.copy(); yb[~ca] = 0
    with pytest.raises(ValueError, match='benign'):
        run_main_test(hot, X, yb, ca, n_perm=99)
    yb = y.copy(); yb[ca] = 1
    with pytest.raises(ValueError, match='carcinoma'):
        run_main_test(hot, X, yb, ca, n_perm=99)
    Xb = X.copy(); Xb[5, 1] = np.nan
    with pytest.raises(ValueError):
        run_main_test(hot, Xb, y, ca, n_perm=99)
    hb = hot.copy(); hb[5] = np.inf
    with pytest.raises(ValueError):
        run_main_test(hb, X, y, ca, n_perm=99)
    with pytest.raises(ValueError):
        run_main_test(hot[:-1], X, y, ca, n_perm=99)
    with pytest.raises(ValueError):
        run_main_test(hot, X[:-1], y, ca, n_perm=99)
    with pytest.raises(ValueError):
        run_main_test(hot, X, y, ca[:-1], n_perm=99)


def test_permutation_p_rejects_labels_that_a_cast_would_hide():
    s = np.arange(35.)
    for bad in (np.nan, 0.7, 1.5):
        yb = Y35.astype(float); yb[2] = bad
        with pytest.raises(ValueError):
            permutation_p(s, yb, n_perm=99)


def test_reversed_effect_in_all_women_gives_the_unresolved_claim():
    rng, ca, y, _, X = _cohort(4)
    out = run_main_test(np.where(y == 1, -1., 1.) + rng.normal(0, .3, 117), X, y, ca, n_perm=999)
    assert out['carcinoma']['auc'] < .5 and out['carcinoma']['p'] < .05
    assert out['benign']['p'] is None
    assert out['claim'] == 'Temperature differs by side, but either cancer is on the cooler side or the label sides are reversed; unresolved.'


def test_effect_only_through_a_nuisance_column_is_flagged():
    rng, ca, y, _, X = _cohort(5)
    X[:, 0] = np.where(y == 1, 1., -1.) + rng.normal(0, .3, 117)
    out = run_main_test(X[:, 0] + rng.normal(0, .05, 117), X, y, ca, n_perm=999)
    assert out['carcinoma']['p'] < .05 and out['carcinoma']['p_adjusted'] >= .05
    assert out['claim'].endswith('which may reflect breast size or position.')


def test_claim_at_exactly_chance_is_no_difference():
    assert claim(0.5, .01, .01, 0.7) == 'No detectable difference at this sample size.'


def test_an_effect_that_reverses_after_the_adjustment_is_flagged():
    """Warmer only through a nuisance column; what is left after the adjustment points the other way."""
    rng, ca, y, _, X = _cohort(3)
    side = np.where(y == 1, 1., -1.)
    X[:, 0] = 1.5 * side + rng.normal(0, 1., 117)
    out = run_main_test(X[:, 0] - .5 * side + rng.normal(0, .2, 117), X, y, ca, n_perm=999)
    c = out['carcinoma']
    assert c['auc'] > .5 and c['p'] < .05 and c['p_adjusted'] < .05 and c['auc_adjusted'] < .5
    assert out['claim'].endswith('which may reflect breast size or position.')
