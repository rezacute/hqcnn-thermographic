import json
import os

import numpy as np
import pytest
import torch

import run_bilateral
from bilateral.audit import NUISANCE_MODEL_INPUTS
from bilateral.train_circuit import EPOCH_GRID
from bilateral.trunk import CellFeatures, extract_all
from bilateral_helpers import fake_exams, wide_range
from run_bilateral import (ARMS, COMPARISONS, FoldData, config_hash, parse_shard, run_all,
                           run_fold)

DELONG_WARNING = pytest.mark.filterwarnings(
    'ignore:PennyLane is not yet compatible with JAX:RuntimeWarning')
CHEAP = ['asym_full', 'pair_classical', 'pair_fourier']


def _setup(n=20):
    exams = fake_exams(n // 2, n // 2)
    feats = extract_all(exams, out_path=None, pretrained=False)
    y = np.array([e.malignant for e in exams]); ids = [e.patient_id for e in exams]
    return exams, feats, y, ids


def _fold(feats, y, ids, tr, te, with_test_labels=False):
    return (FoldData([feats[i] for i in tr], [ids[i] for i in tr], y[tr]),
            FoldData([feats[i] for i in te], [ids[i] for i in te], y[te] if with_test_labels else None))


def _no_constants(token):
    raise AssertionError('non-strict JSON constant: %s' % token)


def _strict_load(path):
    return json.loads(open(path).read(), parse_constant=_no_constants)


@pytest.mark.parametrize('arm', list(ARMS))
def test_fit_never_depends_on_test_patients(arm):
    exams, feats, y, ids = _setup(); tr, te = np.arange(1, 19), np.array([0, 19])
    train, test = _fold(feats, y, ids, tr, te)
    other = FoldData([feats[5], feats[6]], ['a', 'b'], None)
    r1 = run_fold(arm, train, test, seed=0, epoch_grid=(2, 4))
    r2 = run_fold(arm, train, other, seed=0, epoch_grid=(2, 4))
    assert r1.scores.shape == (2,) and np.array_equal(r1.readout.coef_, r2.readout.coef_)


@pytest.mark.parametrize('arm', ['asym_full', 'pair_classical', 'pair_fourier', 'pair_circuit_frozen'])
def test_exchanging_the_sides_leaves_scores_unchanged(arm):
    exams, feats, y, ids = _setup(); tr, te = np.arange(1, 19), np.array([0, 19])
    swapped = [CellFeatures(f.fR, f.fL, f.valid) for f in feats]
    a = run_fold(arm, *_fold(feats, y, ids, tr, te), seed=0)
    b = run_fold(arm, *_fold(swapped, y, ids, tr, te), seed=0)
    assert np.allclose(a.scores, b.scores, atol=1e-4)


@DELONG_WARNING
def test_end_to_end_writes_every_arm_and_comparison(tmp_path):
    exams, feats, _, _ = _setup()
    res = run_all(exams, feats, str(tmp_path), n_repeats=2, epoch_grid=(2, 4), pretrained=False)
    saved = json.load(open(tmp_path / 'results.json'))
    assert set(saved['arms']) == set(ARMS) and len(saved['comparisons']) == len(COMPARISONS) == 7
    assert np.array(saved['arms']['pair_fourier']['scores']).shape == (2, 5, 20)
    audit = json.load(open(tmp_path / 'audit.json'))
    assert {'single_variable_auc', 'nuisance_only', 'arms', 'mask_only'} <= set(audit)
    assert audit['arms']['asym_full']['label'] in ('not separable from acquisition effects on this cohort',
                                                   'separable from the nuisance-only model')
    assert res['config_hash'] == saved['config_hash']


def test_changed_settings_do_not_reuse_partial_results(tmp_path):
    assert config_hash({'top_k': 3, 'n_repeats': 10}) != config_hash({'top_k': 2, 'n_repeats': 10})
    exams, feats, _, _ = _setup()
    run_all(exams, feats, str(tmp_path), n_repeats=2, arms=['asym_full'], pretrained=False)
    run_all(exams, feats, str(tmp_path), n_repeats=3, arms=['asym_full'], pretrained=False)
    assert len(list((tmp_path / 'runs').iterdir())) == 2


@DELONG_WARNING
def test_shards_then_unsharded_call_computes_nothing_new(tmp_path, monkeypatch):
    exams, feats, _, _ = _setup()
    a, b = str(tmp_path / 'a'), str(tmp_path / 'b')
    s0 = run_all(exams, feats, a, n_repeats=2, arms=CHEAP, pretrained=False, shard=(0, 2))
    s1 = run_all(exams, feats, a, n_repeats=2, arms=CHEAP, pretrained=False, shard=(1, 2))
    assert not os.path.exists(os.path.join(a, 'results.json'))
    assert not os.path.exists(os.path.join(a, 'audit.json'))
    assert s0['n_computed'] + s1['n_computed'] > 0

    def boom(*args, **kwargs):
        raise AssertionError('run_fold called although every job is saved')
    monkeypatch.setattr(run_bilateral, 'run_fold', boom)
    sharded = run_all(exams, feats, a, n_repeats=2, arms=CHEAP, pretrained=False)
    monkeypatch.undo()
    plain = run_all(exams, feats, b, n_repeats=2, arms=CHEAP, pretrained=False)
    for arm in CHEAP:
        assert np.array_equal(sharded['arms'][arm]['scores'], plain['arms'][arm]['scores'])


@DELONG_WARNING
def test_resume_does_not_recompute(tmp_path, monkeypatch):
    exams, feats, _, _ = _setup()
    first = run_all(exams, feats, str(tmp_path), n_repeats=1, arms=CHEAP, pretrained=False)

    def boom(*args, **kwargs):
        raise AssertionError('run_fold called on resume')
    monkeypatch.setattr(run_bilateral, 'run_fold', boom)
    second = run_all(exams, feats, str(tmp_path), n_repeats=1, arms=CHEAP, pretrained=False)
    for arm in CHEAP:
        assert np.array_equal(first['arms'][arm]['scores'], second['arms'][arm]['scores'])


def test_exam_without_valid_cell_stops_before_any_job(tmp_path, monkeypatch):
    exams, feats, _, _ = _setup()
    bad = list(feats)
    bad[3] = CellFeatures(feats[3].fL, feats[3].fR, feats[3].valid & False)

    def boom(*args, **kwargs):
        raise AssertionError('a job ran')
    monkeypatch.setattr(run_bilateral, 'run_fold', boom)
    with pytest.raises(ValueError, match=exams[3].patient_id):
        run_all(exams, bad, str(tmp_path), n_repeats=1, arms=['asym_full'], pretrained=False)


def test_unknown_arm_raises(tmp_path):
    exams, feats, y, ids = _setup()
    with pytest.raises(ValueError, match='nonsense'):
        run_all(exams, feats, str(tmp_path), n_repeats=1, arms=['nonsense'], pretrained=False)
    train, test = _fold(feats, y, ids, np.arange(1, 19), np.array([0, 19]))
    with pytest.raises(ValueError, match='nonsense'):
        run_fold('nonsense', train, test, seed=0)


@DELONG_WARNING
def test_json_files_are_strict(tmp_path):
    exams, feats, _, _ = _setup()
    run_all(exams, feats, str(tmp_path), n_repeats=1, arms=CHEAP, pretrained=False)
    for name in ('results.json', 'audit.json'):
        assert _strict_load(tmp_path / name)


def test_config_hash_does_not_depend_on_thread_count(tmp_path):
    exams = fake_exams(10, 10)
    shape = (2, 14, 7, 256)
    feats = [CellFeatures(wide_range(shape, seed=2 * i), wide_range(shape, seed=2 * i + 1),
                          torch.ones(2, 14, 7, dtype=torch.bool)) for i in range(len(exams))]

    def current_hash():
        return run_bilateral._prepare(exams, feats, str(tmp_path), 2, None, EPOCH_GRID, False).hash
    n_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        single = current_hash()
    finally:
        torch.set_num_threads(n_threads)
    assert current_hash() == single


def test_aggregation_rejects_a_job_file_with_other_test_patients(tmp_path):
    exams, feats, _, _ = _setup()
    first = run_all(exams, feats, str(tmp_path), n_repeats=1, arms=['asym_full'], pretrained=False)
    path = tmp_path / 'runs' / first['config_hash'] / 'asym_full' / 'r0_f1_s0.npz'
    with np.load(path) as z:
        arrays = {k: z[k].copy() for k in z.files}
    arrays['test_idx'][0] = next(i for i in range(len(exams)) if i not in arrays['test_idx'])
    np.savez(path, **arrays)
    with pytest.raises(RuntimeError, match='r0_f1_s0.npz') as info:
        run_all(exams, feats, str(tmp_path), n_repeats=1, arms=['asym_full'], pretrained=False)
    assert 'asym_full' in str(info.value) and 'inconsistent' in str(info.value)


def test_aggregation_rejects_a_patient_scored_twice(tmp_path):
    exams = fake_exams(5, 5)
    feats = [CellFeatures(torch.zeros(2, 14, 7, 256), torch.zeros(2, 14, 7, 256),
                          torch.ones(2, 14, 7, dtype=torch.bool)) for _ in exams]
    ctx = run_bilateral._prepare(exams, feats, str(tmp_path), 1, ['asym_full'], EPOCH_GRID, False)
    every = np.arange(len(exams))
    ctx.folds = [[(every[5:], every[:6]), (every[:5], every[5:])]]  # patient 5 is in both test sets
    for f, (_, te) in enumerate(ctx.folds[0]):
        path = run_bilateral._job_path(ctx, ('asym_full', 0, f, 0))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, scores=np.full(len(te), 0.5), test_idx=te, C=np.array(1.0))
    with pytest.raises(RuntimeError, match='inconsistent') as info:
        run_bilateral._arm_scores(ctx, 'asym_full')
    assert 'asym_full' in str(info.value) and 'repeat 0' in str(info.value)


def test_results_record_the_code_version_outside_the_settings(tmp_path):
    exams, feats, _, _ = _setup()
    run_all(exams, feats, str(tmp_path), n_repeats=1, arms=['asym_full'], pretrained=False)
    saved = json.load(open(tmp_path / 'results.json'))
    assert 'commit' in saved['code_version'] and saved['code_version']['dirty'] in (True, False, None)
    assert 'code_version' not in saved['settings']


def test_code_version_is_none_without_git(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError('git')
    monkeypatch.setattr(run_bilateral.subprocess, 'run', no_git)
    assert run_bilateral._code_version() == {'commit': None, 'dirty': None}


NUISANCE_PLUS_ARM_NOTE = (
    "nuisance_plus_arm_auc uses each arm's out-of-fold score as a feature for training rows as "
    "well; those scores come from arm models fitted on other folds, so this AUC can be slightly "
    "optimistic.")


def test_audit_json_names_its_run_model_inputs_and_caveat(tmp_path):
    exams, feats, _, _ = _setup()
    run_all(exams, feats, str(tmp_path), n_repeats=1, arms=['asym_full'], pretrained=False)
    saved = json.load(open(tmp_path / 'results.json'))
    os.remove(tmp_path / 'audit.json')
    run_bilateral.run_audit(exams, feats, str(tmp_path), pretrained=False)
    audit = json.load(open(tmp_path / 'audit.json'))
    assert audit['config_hash'] == saved['config_hash']
    assert audit['covered_arms'] == list(saved['arms']) == ['asym_full']
    assert audit['nuisance_only']['inputs'] == NUISANCE_MODEL_INPUTS
    assert audit['notes'] == [NUISANCE_PLUS_ARM_NOTE]


def test_shard_argument_parsing():
    assert parse_shard('2/8') == (2, 8)
    for bad in ('8/8', 'x', '-1/4'):
        with pytest.raises(ValueError):
            parse_shard(bad)
