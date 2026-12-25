import json
import os

import numpy as np
import pytest

from bilateral.audit import (NUISANCE_MODEL_INPUTS, nuisance_plus_arm_scores, nuisance_scores,
                             nuisance_table, separability_label, single_variable_auc,
                             within_class_correlation)
from bilateral.data import CACHE_PATH, load_cache
from bilateral.evaluate import mean_auc
from bilateral.folds import repeated_folds
from bilateral_helpers import fake_exams


def test_table_columns_and_folder_number_rule():
    exams = fake_exams(6, 6); exams[0].case_id = '400'; exams[1].case_id = '138'
    t = nuisance_table(exams)
    assert list(t.columns) == ['folder_number', 'mean_tissue_temp', 'tissue_spread', 'rewarming_rise',
                               'background_min', 'frame_max', 'midline_position', 'had_static_frame']
    assert np.isnan(t['folder_number'].iloc[0]) and t['folder_number'].iloc[1] == 138
    e = exams[2]; assert t['rewarming_rise'].iloc[2] == pytest.approx(e.mu_celsius[-1] - e.mu_celsius[0])


def test_nuisance_model_finds_a_planted_confound():
    exams = fake_exams(20, 20); y = np.array([e.malignant for e in exams])
    for e in exams: e.t_min = e.t_min + 3.0 * e.malignant
    t = nuisance_table(exams); folds = repeated_folds(y, n_repeats=2)
    s = nuisance_scores(t, y, folds)
    assert s.shape == (2, 1, 40) and mean_auc(s, y) > 0.95
    assert single_variable_auc(t, y)['background_min'] > 0.95
    noise = np.random.default_rng(0).random((2, 3, 40))
    assert nuisance_plus_arm_scores(t, noise, y, folds).shape == (2, 3, 40)


def test_label_follows_interval_overlap():
    assert separability_label((0.90, 0.99), (0.85, 0.95)) == 'not separable from acquisition effects on this cohort'
    assert separability_label((0.90, 0.99), (0.60, 0.80)) == 'separable from the nuisance-only model'


@pytest.mark.skipif(not os.path.exists(CACHE_PATH), reason='cache not built')
def test_real_cohort_shows_the_known_temperature_gap():
    exams = load_cache(); y = np.array([e.malignant for e in exams])
    assert single_variable_auc(nuisance_table(exams), y)['mean_tissue_temp'] >= 0.85


def test_label_when_arm_interval_is_below_nuisance():
    assert separability_label((0.55, 0.70), (0.85, 0.95)) == 'not separable from acquisition effects on this cohort'


def test_within_class_correlation_shape_and_json():
    exams = fake_exams(8, 8); y = np.array([e.malignant for e in exams])
    t = nuisance_table(exams)
    arm = np.random.default_rng(1).random((2, 3, 16))
    corr = within_class_correlation(arm, t, y)
    assert set(corr) == set(t.columns)
    for col, d in corr.items():
        assert set(d) == {'malignant', 'healthy'}
        for v in d.values():
            assert v is None or (isinstance(v, float) and -1.0 <= v <= 1.0)
    assert corr['had_static_frame'] == {'malignant': None, 'healthy': None}
    assert corr['mean_tissue_temp']['malignant'] is not None
    json.dumps(corr)
    auc = single_variable_auc(t, y)
    assert set(auc) == set(t.columns) and auc['had_static_frame'] == 0.5
    json.dumps(auc)


def test_rewarming_rise_uses_dn_order():
    exams = fake_exams(3, 3)
    before = nuisance_table(exams)['rewarming_rise'].iloc[0]
    exams[0].dn = list(reversed(exams[0].dn))
    after = nuisance_table(exams)['rewarming_rise'].iloc[0]
    assert before != 0 and after == pytest.approx(-before)


def test_nuisance_scores_do_not_use_test_labels():
    exams = fake_exams(12, 12); y = np.array([e.malignant for e in exams])
    for e in exams: e.t_min = e.t_min + 1.0 * e.malignant
    t = nuisance_table(exams); folds = repeated_folds(y, n_repeats=2)
    base = nuisance_scores(t, y, folds)
    tr, te = folds[0][0]
    y2 = y.copy(); y2[te] = 1 - y2[te]
    flipped = nuisance_scores(t, y2, folds)
    assert np.array_equal(base[0, 0, te], flipped[0, 0, te])
    assert NUISANCE_MODEL_INPUTS == [c for c in t.columns if c != 'folder_number'] + [
        'folder_number', 'folder_number_missing']


def test_nuisance_model_uses_the_folder_number():
    exams = fake_exams(20, 20); y = np.array([e.malignant for e in exams])
    for i, e in enumerate(exams):
        e.case_id = str(200 + i) if e.malignant else str(100 + i - 20)
    t = nuisance_table(exams); folds = repeated_folds(y, n_repeats=2)
    assert sorted(t['folder_number']) == list(range(100, 120)) + list(range(200, 220))
    assert mean_auc(nuisance_scores(t, y, folds), y) > 0.9


def test_nuisance_scores_are_finite_when_folder_numbers_are_missing():
    exams = fake_exams(20, 20); y = np.array([e.malignant for e in exams])
    for i, e in enumerate(exams):
        e.case_id = str(300 + i) if i % 3 == 0 else str(100 + i)
    t = nuisance_table(exams); folds = repeated_folds(y, n_repeats=2)
    assert t['folder_number'].isna().any() and t['folder_number'].notna().any()
    assert np.isfinite(nuisance_scores(t, y, folds)).all()
    arm = np.random.default_rng(0).random((2, 3, 40))
    assert np.isfinite(nuisance_plus_arm_scores(t, arm, y, folds)).all()
