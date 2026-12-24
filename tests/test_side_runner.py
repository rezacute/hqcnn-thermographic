import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torchvision

import run_side
from run_side import list_pictures, main, next_run_dir, run_pipeline, shuffled_sides
from side import lock as lock_module
from side.cohort import read_cohort
from side.lock import LockError, VerifiedLock
from side_helpers import fake_torso, make_xlsx, planted_side_data, write_flir_jpeg

REPO = Path(__file__).resolve().parent.parent


FEW_RESULTS = {   # the numbers `run` prints
    'main_test': {'claim': 'invented claim', 'carcinoma': {'n': 35, 'auc': 0.712, 'ci95': [0.534, 0.871], 'p': 0.01234,
                                                           'auc_adjusted': 0.653, 'p_adjusted': 0.06789}},
    'models': {'shared_only': {'all': {'auc': 0.481, 'ci95': [0.372, 0.593]},
                               'carcinoma': {'auc': 0.442, 'ci95': [0.261, 0.624]}}},
    'shared_conditions': {'auc': 0.481, 'ci95': [0.372, 0.593], 'sentence': 'invented sentence'},
    'natural_offset': {'mean': -0.0312, 'sd': 0.5234}}


def boom(*args, **kwargs):
    raise RuntimeError('secret detail that must stay out of the log')


def raise_lock_error(*args, **kwargs):
    raise LockError('lock does not hold')


def fake_lock():
    return VerifiedLock(lock_module._TOKEN, 'c' * 40, 'a' * 64, 'b' * 64)


def patch_run_inputs(monkeypatch, calls=None):
    """Stand-ins for the lock, the measuring and the label reading; the rest of `run` is real."""
    data, y = planted_side_data(effect=1.0)
    rec = calls if calls is not None else []
    monkeypatch.setattr('run_side.verify_lock', lambda *a, **k: rec.append('verify') or fake_lock())
    monkeypatch.setattr('run_side.measure_pictures', lambda *a, **k: rec.append('measure') or data)
    monkeypatch.setattr('run_side.read_sides', lambda *a, **k: rec.append('read_sides') or y)
    return data, y


def reduce_pipeline(monkeypatch):
    """The real pipeline with one repeat, a short training and few permutations."""
    real = run_pipeline
    monkeypatch.setattr('run_side.run_pipeline', lambda d, y, out, info, **k: real(
        d, y, out, info, **{'n_repeats': 1, 'epoch_grid': (2,), 'n_perm': 99, **k}))


def run_folder():
    """The one folder `run` writes to, under the temporary ROOT."""
    return Path(run_side.ROOT) / 'outputs' / 'side_v1'


def log_lines(out):
    return [json.loads(line) for line in (Path(out) / 'run_log.jsonl').read_text().splitlines()]


def no_nan(token):
    raise AssertionError('non-finite number in results.json: ' + token)


@pytest.fixture(autouse=True)
def synthetic_tree(monkeypatch, tmp_path):
    """Point every input at an invented tree, so no test can reach the real label file."""
    xlsx = make_xlsx(tmp_path)
    root = tmp_path / 'pictures'
    cohort = read_cohort(xlsx)
    for woman, cancer in cohort['carcinoma'].items():
        d = root / ('Malignant' if cancer else 'Benign') / woman
        d.mkdir(parents=True)
        (d / f'{woman}_anterior.jpg').write_bytes(b'x')
    monkeypatch.setattr('run_side.XLSX', xlsx)
    monkeypatch.setattr('run_side.DATA_DIR', str(root))
    monkeypatch.setattr('run_side.WEIGHTS', str(tmp_path / 'w.pth'))
    monkeypatch.setattr('run_side.ROOT', str(tmp_path / 'root'))   # `run` and the default --out write under ROOT
    return root


def test_pipeline_writes_aggregates_only(tmp_path):
    d, y = planted_side_data(effect=1.5); res = run_pipeline(d, y, str(tmp_path), None, n_repeats=1, epoch_grid=(2, 4), n_perm=999)
    text = (tmp_path / 'results.json').read_text(); assert not any(w in text for w in d.women)
    assert {'main_test', 'models', 'gate_open', 'comparisons', 'lock', 'settings'} <= set(res)
    assert all((tmp_path / f).stat().st_size for f in ('main_test.csv', 'models.csv', 'comparisons.csv', 'side_difference.png'))


def test_a_second_run_never_overwrites_the_first(tmp_path):
    a = next_run_dir(str(tmp_path)); b = next_run_dir(str(tmp_path)); assert a.endswith('run_1') and b.endswith('run_2')


def test_rehearsal_keeps_the_counts_without_opening_labels(monkeypatch):
    monkeypatch.setattr('side.cohort.read_sides', boom); ca = np.r_[np.ones(35), np.zeros(82)].astype(bool)
    y = shuffled_sides(ca, 0); assert y[ca].sum() == 17 and y[~ca].sum() == 48 and not np.array_equal(y, shuffled_sides(ca, 1))


def test_run_stops_before_reading_labels_when_the_lock_fails(monkeypatch, tmp_path):
    monkeypatch.setattr('run_side.verify_lock', raise_lock_error); monkeypatch.setattr('run_side.read_sides', boom)
    with pytest.raises(LockError): main(['run'])
    assert not run_folder().exists()


def test_a_crash_is_logged(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); monkeypatch.setattr('run_side.run_pipeline', boom)
    with pytest.raises(RuntimeError): main(['run'])
    assert [l['event'] for l in log_lines(run_folder())] == ['start', 'crash']


def test_labels_are_read_only_after_measuring_and_the_start_line(monkeypatch, tmp_path):
    calls = []
    data, y = patch_run_inputs(monkeypatch, calls)

    def read_sides(*a, **k):
        calls.append('log has: ' + ','.join(l['event'] for l in log_lines(run_folder())))
        return y
    monkeypatch.setattr('run_side.read_sides', read_sides)
    monkeypatch.setattr('run_side.run_pipeline', lambda *a, **k: calls.append('pipeline') or FEW_RESULTS)
    main(['run'])
    assert calls == ['verify', 'measure', 'log has: start', 'pipeline']
    assert [l['event'] for l in log_lines(run_folder())] == ['start', 'scored']


def test_crash_line_holds_the_type_but_not_the_message(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); monkeypatch.setattr('run_side.run_pipeline', boom)
    with pytest.raises(RuntimeError): main(['run'])
    raw = (run_folder() / 'run_log.jsonl').read_text()
    crash = json.loads(raw.splitlines()[-1])
    assert 'RuntimeError' in crash.values() and 'secret' not in raw


def test_a_real_run_writes_scores_privately_and_lock_details(monkeypatch, tmp_path):
    data, y = patch_run_inputs(monkeypatch)
    real = run_pipeline
    monkeypatch.setattr('run_side.run_pipeline', lambda d, yy, out, info, **k: real(
        d, yy, out, info, n_repeats=1, epoch_grid=(2,), n_perm=99, **k))
    main(['run'])
    out = run_folder()
    res = json.loads((out / 'run_1' / 'results.json').read_text())
    assert res['rehearsal'] is False and res['lock']['commit'] == 'c' * 40
    assert (out / 'private' / 'run_1_scores.npz').is_file()
    assert not list((out / 'run_1').glob('*.npz'))


def test_results_hold_no_nan_or_infinity(tmp_path):
    d, y = planted_side_data(effect=0.0)
    d.hot = np.zeros(117)   # constant scores: AUC 0.5, still finite everywhere
    run_pipeline(d, y, str(tmp_path), None, n_repeats=1, epoch_grid=(2,), n_perm=99)

    def refuse(token):
        raise AssertionError('non-finite number in results.json: ' + token)
    res = json.loads((tmp_path / 'results.json').read_text(), parse_constant=refuse)
    assert res['rehearsal'] is True and set(res['natural_offset']) == {'mean', 'sd'}
    assert res['settings']['shared_only'] == 'class-weighted logistic regression with intercept'


def test_git_ignores_private_files_and_keeps_aggregates():
    def ignored(path):
        return subprocess.run(['git', 'check-ignore', '-q', path], cwd=REPO).returncode == 0
    for p in ('outputs/side_v1/private/x.npz', 'outputs/side_v1/qc/sheet_01.png', 'outputs/side_v1/run_1/other.png'):
        assert ignored(p), p
    for p in ('outputs/side_v1/run_log.jsonl', 'outputs/side_v1/run_1/results.json',
              'outputs/side_v1/run_1/models.csv', 'outputs/side_v1/run_1/side_difference.png'):
        assert not ignored(p), p


def test_picture_list_names_the_woman_without_the_folder(tmp_path):
    root = tmp_path / 'pics'
    (root / 'Benign' / 'W1').mkdir(parents=True); (root / 'Malignant' / 'W1').mkdir(parents=True)
    (root / 'Benign' / 'W1' / 'W1_anterior.jpg').write_bytes(b'x')
    (root / 'Benign' / 'W2').mkdir(parents=True); (root / 'Malignant' / 'W2').mkdir(parents=True)
    (root / 'Benign' / 'W2' / 'W2_anterior.jpg').write_bytes(b'x'); (root / 'Malignant' / 'W2' / 'W2_anterior.jpg').write_bytes(b'x')
    assert list_pictures(['W1'], str(root)) == [str(root / 'Benign' / 'W1' / 'W1_anterior.jpg')]
    for woman in ('W2', 'W3'):
        with pytest.raises(ValueError) as e:
            list_pictures([woman], str(root))
        assert woman in str(e.value) and 'Benign' not in str(e.value) and 'Malignant' not in str(e.value)


def write_pictures(torso=lambda k: fake_torso(seed=k)):
    """One camera file per woman of the invented cohort; returns the women in order."""
    women = list(read_cohort(run_side.XLSX).index)
    for k, pic in enumerate(list_pictures(women, run_side.DATA_DIR)):
        write_flir_jpeg(pic, torso(k))
    return women


def with_hole(k):
    t = fake_torso(seed=k)
    t[100:140, 200:206] = 22.0   # wall closed off inside the outline
    return t


def test_prepare_lists_the_pictures_to_look_at(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr('run_side.read_sides', boom)
    odd = {3: lambda: fake_torso(seed=3, shift=100), 8: lambda: with_hole(8), 20: lambda: fake_torso(seed=20, shift=12),
           31: lambda: fake_torso(seed=31, width=230, shift=-15)}   # edge, wall inside, off centre, wide
    # shifts and widths vary a little, so 3 median absolute deviations are 6 columns for both
    women = write_pictures(lambda k: odd[k]() if k in odd else fake_torso(seed=k, shift=k % 9 - 4, width=200 + k % 9))
    out = tmp_path / 'out'
    main(['prepare', '--out', str(out)])
    text = capsys.readouterr().out
    saved = json.loads((out / 'private' / 'picture_check.json').read_text())
    assert list(saved['women']) == women and saved['failures'] == {}
    w = saved['women']
    assert set(w[women[0]]) == {'wall_pixels', 'mid_x', 'torso_columns', 'touches_edge', 'look_at'}
    assert w[women[8]]['wall_pixels'] == 240 and w[women[3]]['touches_edge'] is True
    assert w[women[20]]['mid_x'] == 172.0 and w[women[31]]['torso_columns'] == 230
    reasons = {woman: v['look_at'] for woman, v in w.items() if v['look_at']}
    assert set(reasons) == {women[k] for k in odd}
    assert reasons[women[8]] == ['possible wall inside the outline'] and reasons[women[20]] == ['midline'] and reasons[women[31]] == ['torso width']
    assert reasons[women[3]] == ['torso touches the picture edge', 'midline', 'torso width']
    assert 'prepared 117 pictures' in text and 'failed: none' in text
    table, _, to_look_at = text.partition('look at these pictures')
    assert all(woman in table for woman in women)          # every woman is listed ...
    assert {woman for woman in women if woman in to_look_at} == set(reasons)   # ... and the unusual ones again
    assert not list(out.rglob('*.npz')) and not list(out.rglob('*.pt'))   # no measurement cache


def test_prepare_shows_every_failing_picture(monkeypatch, tmp_path, capsys):
    women = write_pictures(lambda k: fake_torso(seed=k, shift=-110) if k in (4, 50) else fake_torso(seed=k))
    pictures = list_pictures(women, run_side.DATA_DIR)
    Path(pictures[10]).write_bytes(b'not a picture')
    Path(pictures[11]).unlink()
    real = run_side.regional_temperatures

    def measure(p):
        if p.woman == women[60]:
            raise ValueError(f'{p.woman}: region upper-outer has only 3 tissue pixels')
        return real(p)
    monkeypatch.setattr('run_side.regional_temperatures', measure)
    monkeypatch.setattr('run_side.side_nuisance', lambda p: np.full(8, np.nan if p.woman == women[70] else 0.0))
    out = tmp_path / 'out'
    with pytest.raises(SystemExit) as e: main(['prepare', '--out', str(out)])
    assert e.value.code not in (0, None)
    failing = {women[k] for k in (4, 10, 11, 50, 60, 70)}
    saved = json.loads((out / 'private' / 'picture_check.json').read_text())
    assert set(saved['failures']) == failing and 'only 3 tissue pixels' in saved['failures'][women[60]]
    text = capsys.readouterr().out
    assert 'prepared 111 pictures' in text
    listed = text.partition('failed:')[2]
    assert {w for w in women if w in listed} == failing
    assert 'Benign' not in text and 'Malignant' not in text
    assert text.rstrip().splitlines()[-1] == 'stop here and ask the owner'


@pytest.mark.parametrize('passed', [True, False])
def test_acceptance_stops_the_work_when_it_does_not_pass(monkeypatch, tmp_path, capsys, passed):
    res = {'detected_at_0_3': 0.9 if passed else 0.5, 'false_alarms': 0.04, 'passed': passed}
    monkeypatch.setattr('run_side.prepare_pictures', lambda *a, **k: [])
    monkeypatch.setattr('run_side.acceptance', lambda items: res)
    message = 'acceptance failed: do not lock; stop and report to the owner'
    if passed:
        main(['acceptance', '--out', str(tmp_path / 'out')])
    else:
        with pytest.raises(SystemExit) as e: main(['acceptance', '--out', str(tmp_path / 'out')])
        assert e.value.code == 1
    text = capsys.readouterr().out
    assert (text.rstrip().splitlines()[-1] == message) is (not passed) and '"detected_at_0_3"' in text
    assert json.loads((tmp_path / 'out' / 'private' / 'acceptance.json').read_text()) == res   # saved either way


def test_lock_command_writes_the_lock_and_prints_git_commands(monkeypatch, tmp_path, capsys):
    cohort = read_cohort(run_side.XLSX)
    for pic in list_pictures(list(cohort.index), run_side.DATA_DIR):
        Path(pic).write_bytes(Path(pic).parent.name.encode())   # distinct names, distinct content
    Path(run_side.WEIGHTS).write_bytes(b'w')
    repo = tmp_path / 'repo'; repo.mkdir()
    monkeypatch.setattr('run_side.ROOT', str(repo))
    main(['lock'])
    assert (repo / 'side' / 'lock.json').is_file()
    out = capsys.readouterr().out
    assert 'git tag' in out and 'git push' in out and not (repo / '.git').exists()
    steps = [line.strip() for line in out.splitlines() if line.startswith('  ')]
    tag = lock_module.LOCK_TAG
    assert [s for s in steps if 'push' in s] == [f'git push origin {tag}']   # the tag alone, never the branch
    assert [s.split(' -m "')[0] for s in steps] == [
        'git add side/ run_side.py', 'git commit',
        'OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest tests -q',
        "git log --oneline HEAD -- '*asymmetry_maps.png'", '(expected: no output)', f'git tag -a {tag}',
        f'git push origin {tag}', 'python run_side.py verify']


def test_the_figure_is_a_png():
    d, y = planted_side_data(effect=1.0)
    png = run_side._figure_bytes(d.hot, y, d.carcinoma)
    assert png[:8] == b'\x89PNG\r\n\x1a\n'


def test_every_output_says_whose_left_is_meant(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt
    figures = []
    monkeypatch.setattr(plt, 'close', lambda fig=None: figures.append(fig))
    d, y = planted_side_data(effect=1.0)
    res = run_pipeline(d, y, str(tmp_path), None, n_repeats=1, epoch_grid=(2,), n_perm=99)
    monkeypatch.undo()
    axes = figures[0].axes
    plt.close(figures[0])
    assert axes[0].get_ylabel().startswith("Patient's left minus right")
    for ax in axes:
        assert [t.get_text().split(' affected')[0] for t in ax.get_xticklabels()] == ["Patient's left", "Patient's right"]
    with open(tmp_path / 'main_test.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    assert [r['group'] for r in rows] == ['carcinoma', 'benign', 'all']
    assert {r['score'] for r in rows} == {"patient's left minus right, degC"}
    assert "patient's left" in res['settings']['orientation'] and 'right half of the picture' in res['settings']['orientation']


# ---- a failure late in the run -----------------------------------------------------------------

@pytest.mark.parametrize('broken', ['_figure_bytes', '_csv_text'])
def test_a_drawing_or_table_error_keeps_the_results_and_the_scores(monkeypatch, tmp_path, broken):
    data, y = patch_run_inputs(monkeypatch); reduce_pipeline(monkeypatch)
    monkeypatch.setattr(run_side, broken, boom)
    with pytest.raises(RuntimeError): main(['run'])
    out = run_folder()
    res = json.loads((out / 'run_1' / 'results.json').read_text(), parse_constant=no_nan)
    assert {'main_test', 'models', 'gate_open', 'comparisons', 'natural_offset', 'shared_conditions', 'lock', 'settings',
            'rehearsal'} == set(res)
    saved = np.load(out / 'private' / 'run_1_scores.npz')
    assert list(saved['women']) == data.women and np.array_equal(saved['y'], y) and 'odd_circuit_trained' in saved
    crash = log_lines(out)[-1]
    assert (crash['event'], crash['run'], crash['results_written']) == ('crash', 'run_1', True)


def test_the_scored_line_names_the_run_folder(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); reduce_pipeline(monkeypatch); out = run_folder(); (out / 'run_1').mkdir(parents=True)
    main(['run'])
    last = log_lines(out)[-1]
    assert last['event'] == 'scored' and last['run'] == 'run_2' and (out / 'run_2' / 'results.json').is_file()


@pytest.mark.parametrize('content', [None, '{"main_test": {'])
def test_the_crash_line_says_when_no_complete_results_exist(monkeypatch, tmp_path, content):
    patch_run_inputs(monkeypatch)

    def fail(data, y, out_dir, info, **k):
        if content is not None:
            (Path(out_dir) / 'results.json').write_text(content)   # cut off while writing
        boom()
    monkeypatch.setattr('run_side.run_pipeline', fail)
    with pytest.raises(RuntimeError): main(['run'])
    crash = log_lines(run_folder())[-1]
    assert (crash['event'], crash['run'], crash['results_written']) == ('crash', 'run_1', False)


def test_a_crash_before_the_run_folder_exists_is_logged_without_a_name(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); monkeypatch.setattr('run_side.read_sides', boom)
    with pytest.raises(RuntimeError): main(['run'])
    crash = log_lines(run_folder())[-1]
    assert crash['event'] == 'crash' and crash['run'] is None and crash['results_written'] is False


def test_private_scores_are_never_overwritten(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); reduce_pipeline(monkeypatch)
    out = run_folder()
    old = out / 'private' / 'run_1_scores.npz'; old.parent.mkdir(parents=True); old.write_bytes(b'earlier scores')
    with pytest.raises(FileExistsError): main(['run'])
    assert old.read_bytes() == b'earlier scores' and log_lines(out)[-1]['event'] == 'crash'
    assert not (out / 'run_1' / 'results.json').exists()   # stopped before computing anything


def test_run_prints_the_checks_beside_the_claim(monkeypatch, tmp_path, capsys):
    patch_run_inputs(monkeypatch)
    monkeypatch.setattr('run_side.run_pipeline', lambda *a, **k: FEW_RESULTS)
    main(['run'])
    lines = capsys.readouterr().out.splitlines()
    k = lines.index('invented claim')
    assert '0.712' in lines[k + 1] and '0.534 to 0.871' in lines[k + 1] and '0.01234' in lines[k + 1]
    assert '0.653' in lines[k + 2] and '0.06789' in lines[k + 2]
    assert 'shared_only' in lines[k + 3] and '0.481' in lines[k + 3] and '0.372 to 0.593' in lines[k + 3]
    assert lines[k + 4] == 'invented sentence'
    assert 'natural' in lines[k + 5] and '-0.031' in lines[k + 5] and '0.523' in lines[k + 5]


def test_run_prints_the_natural_offset_but_no_sentence_when_there_is_none(monkeypatch, capsys):
    patch_run_inputs(monkeypatch)
    res = {**FEW_RESULTS, 'shared_conditions': {'auc': 0.481, 'ci95': [0.372, 0.593], 'sentence': None}}
    monkeypatch.setattr('run_side.run_pipeline', lambda *a, **k: res)
    main(['run'])
    out = capsys.readouterr().out
    lines = out.splitlines(); k = lines.index('invented claim')
    assert 'None' not in out and 'natural' in lines[k + 4]


WARMER = 'The breast with cancer tends to be the warmer one.'
ALSO = 'shared conditions also predict the side in this cohort'
NOT_EXPLAINED = 'not explained by the shared conditions we could measure'


@pytest.mark.parametrize('claim, interval, sentence', [
    (WARMER, [0.501, 0.7], ALSO),
    (WARMER, [0.5, 0.7], NOT_EXPLAINED),          # not wholly above 0.5
    (WARMER, [0.4, 0.6], NOT_EXPLAINED),
    (WARMER, [0.2, 0.4], NOT_EXPLAINED),          # wholly below 0.5 is no evidence either
    (WARMER[:-1] + ', which may reflect breast size or position.', [0.501, 0.7], ALSO),
    (WARMER[:-1] + ', which may reflect breast size or position.', [0.4, 0.6], NOT_EXPLAINED),
    ('No detectable difference at this sample size.', [0.501, 0.7], None),
    ('Temperature differs by side, but either cancer is on the cooler side or the label sides are reversed; '
     'unresolved.', [0.4, 0.6], None),
])
def test_the_shared_conditions_sentence_follows_the_design(claim, interval, sentence):
    models = {'shared_only': {'all': {'auc': 0.55, 'ci95': interval}, 'carcinoma': {'auc': 0.9, 'ci95': [0.8, 1.0]}}}
    got = run_side.shared_conditions(claim, models)
    assert got == {'auc': 0.55, 'ci95': interval, 'sentence': sentence}


def test_the_claims_with_a_sentence_are_the_ones_the_main_test_makes():
    from side.main_test import claim
    models = {'shared_only': {'all': {'auc': 0.5, 'ci95': [0.4, 0.6]}}}
    said = [run_side.shared_conditions(claim(*numbers), models)['sentence'] is not None
            for numbers in ((0.7, 0.01, 0.01, 0.7), (0.7, 0.01, 0.2, 0.6), (0.7, 0.2, 0.2, 0.7), (0.3, 0.01, 0.01, 0.3))]
    assert said == [True, True, False, False]


@pytest.mark.parametrize('effect', [1.5, 0.0])
def test_results_store_the_shared_conditions_beside_the_claim(tmp_path, effect):
    d, y = planted_side_data(effect=effect)
    run_pipeline(d, y, str(tmp_path), None, n_repeats=1, epoch_grid=(2,), n_perm=999)
    res = json.loads((tmp_path / 'results.json').read_text(), parse_constant=no_nan)
    judged, stored = res['models']['shared_only']['all'], res['shared_conditions']
    assert stored['auc'] == judged['auc'] and stored['ci95'] == judged['ci95']
    assert (stored['sentence'] is None) is (effect == 0.0)
    assert ('warmer one' in res['main_test']['claim']) is (effect != 0.0)


# ---- output folder -----------------------------------------------------------------------------

@pytest.mark.parametrize('command', ['run', 'verify'])
@pytest.mark.parametrize('option', ['--out', '--o'])
def test_run_and_verify_take_no_output_folder(monkeypatch, tmp_path, command, option):
    for name in ('read_cohort', 'list_pictures', 'verify_lock', 'measure_pictures', 'read_sides', 'log_event'):
        monkeypatch.setattr(run_side, name, boom)
    with pytest.raises(SystemExit): main([command, option, str(tmp_path / 'x')])
    assert not Path(run_side.ROOT).exists() and not (tmp_path / 'x').exists()


def test_run_refuses_a_results_folder_that_is_a_link_to_another_place(monkeypatch, tmp_path):
    for name in ('read_cohort', 'verify_lock', 'measure_pictures', 'read_sides'):
        monkeypatch.setattr(run_side, name, boom)
    elsewhere = tmp_path / 'elsewhere'; elsewhere.mkdir()
    run_folder().parent.mkdir(parents=True); run_folder().symlink_to(elsewhere)
    with pytest.raises(SystemExit): main(['run'])
    assert not list(elsewhere.iterdir())


def test_verify_checks_the_lock_without_labels_or_a_log_line(monkeypatch, capsys):
    calls = []
    patch_run_inputs(monkeypatch, calls); monkeypatch.setattr('run_side.read_sides', boom)
    main(['verify'])
    out = capsys.readouterr().out
    assert calls == ['verify'] and 'c' * 40 in out and 'a' * 64 in out
    assert not Path(run_side.ROOT).exists()
    monkeypatch.setattr('run_side.verify_lock', raise_lock_error)
    with pytest.raises(LockError): main(['verify'])

@pytest.fixture
def fake_root(monkeypatch, tmp_path):
    root = tmp_path / 'project'; (root / 'paper').mkdir(parents=True)
    monkeypatch.setattr('run_side.ROOT', str(root))
    seen = []
    monkeypatch.setitem(run_side.COMMANDS, 'qc', lambda args: seen.append(args.out))
    return root, seen


def test_out_inside_the_repository_is_refused(fake_root, tmp_path, capsys):
    root, seen = fake_root
    link = tmp_path / 'link'; link.symlink_to(root / 'paper')
    dangling = tmp_path / 'dangling'; dangling.symlink_to(root / 'not_there_yet')
    bad = [root, root / 'paper', root / 'new' / 'folder', root / 'outputs', root / 'outputs' / 'side_v1' / 'private',
           root / 'outputs' / 'side_v1x', link, link / 'deeper', dangling, tmp_path / 'other' / '..' / 'project' / 'paper',
           'paper', '.', os.path.join('outputs', 'side_v1', '..', 'x')]
    for out in bad:
        with pytest.raises(SystemExit): main(['qc', '--out', str(out)])
        assert 'outputs/side_v1' in capsys.readouterr().err
    (root / 'outputs').mkdir(); (root / 'outputs' / 'side_v1').symlink_to(root / 'paper')
    with pytest.raises(SystemExit): main(['qc'])   # the allowed folder itself points elsewhere
    assert seen == []


def test_out_in_another_spelling_of_the_repository_is_refused(fake_root, tmp_path):
    root, seen = fake_root
    other = tmp_path / 'PROJECT'
    if not other.exists():
        pytest.skip('file system tells upper and lower case apart')
    with pytest.raises(SystemExit): main(['qc', '--out', str(other / 'paper')])
    assert seen == []


def test_the_default_folder_and_folders_outside_are_allowed(fake_root, tmp_path):
    root, seen = fake_root
    default = os.path.realpath(root / 'outputs' / 'side_v1')
    main(['qc']); main(['qc', '--out', str(root / 'outputs' / 'side_v1')]); main(['qc', '--out', 'outputs/side_v1/'])
    assert seen == [default] * 3
    main(['qc', '--out', str(tmp_path / 'elsewhere')]); main(['qc', '--out', str(tmp_path / 'project_2')])
    assert seen[3:] == [os.path.realpath(tmp_path / 'elsewhere'), os.path.realpath(tmp_path / 'project_2')]


# ---- settings ----------------------------------------------------------------------------------

@pytest.mark.parametrize('target, value, path', [
    ('side.odd_models.PENALTY_INNER_FOLDS', 7, ('penalty_inner_folds',)),
    ('side.odd_circuit.EPOCH_INNER_FOLDS', 4, ('epoch_inner_folds',)),
    ('side.main_test.ALPHA', 0.01, ('alpha',)),
    ('side.learned.GATE_THRESHOLD', 0.6, ('gate_threshold',)),
    ('side.learned.EQUIVALENCE', 0.07, ('equivalence_margin',)),
    ('side.learned.N_BOOT', 11, ('learned_bootstrap_draws',)),
    ('side.learned.BOOT_SEED', 12, ('learned_bootstrap_seed',)),
    ('side.learned.CV_FOLDS', 6, ('cv_folds',)),
    ('side.learned.CV_SEED', 13, ('cv_seed',)),
    ('side.odd_models.HARMONIC_SEED', 14, ('harmonics', 'base_seed')),
    ('side.odd_models.HARMONICS_DRAWN', 5, ('harmonics', 'drawn')),
    ('side.odd_models.N_HARMONICS', 30, ('harmonics', 'available')),
    ('side.prepare.TORSO_ROWS', (1, 2), ('preparation', 'torso_rows')),
    ('side.prepare.TORSO_FRACTION', 0.4, ('preparation', 'torso_fraction')),
    ('side.prepare.TOP_CROP', 3, ('preparation', 'top_crop')),
    ('side.prepare.WALL_MARGIN', 0.4, ('preparation', 'wall_margin')),
    ('side.prepare.WARM_MARGIN', 3.0, ('preparation', 'warm_margin')),
    ('side.outline.WALL_RISE', 0.36, ('outline', 'wall_rise')),
    ('side.outline.SOFT_RIM_GRADIENT', 0.2, ('outline', 'soft_rim_gradient')),
    ('side.outline.PLANE_RIDGE', (0.03, 0.06), ('outline', 'plane_ridge')),
    ('side.measure.REGION_TOP', 71, ('measurement', 'region_top')),
    ('side.measure.REGION_BOTTOM', 181, ('measurement', 'region_bottom')),
    ('side.measure.AREA_ROWS', (3, 4), ('measurement', 'nuisance_area_rows')),
    ('side.measure.WIDTH_ROWS', (5, 6), ('measurement', 'nuisance_width_rows')),
    ('side.measure.MIN_REGION_PIXELS', 51, ('measurement', 'min_region_pixels')),
    ('run_side.WEIGHTS', '/somewhere/net-123.pth', ('network', 'weights_file')),
])
def test_settings_follow_the_constants_the_code_uses(monkeypatch, target, value, path):
    def recorded():
        v = run_side._settings(1, (2,), 99)
        json.dumps(v, allow_nan=False)
        for key in path:
            v = v[key]
        return v
    before = recorded()
    monkeypatch.setattr(target, value)
    want = {'run_side.WEIGHTS': 'net-123.pth'}.get(target, list(value) if isinstance(value, tuple) else value)
    assert recorded() == want and before != want


def test_settings_record_every_outline_constant():
    from side import outline
    names = {n.lower() for n, v in vars(outline).items() if n.isupper()}
    assert set(run_side._settings(1, (2,), 99)['outline']) == names and len(names) > 40


def test_the_recorded_network_is_the_one_that_is_loaded(monkeypatch):
    asked = []
    real = torchvision.models.resnet18
    monkeypatch.setattr(torchvision.models, 'resnet18', lambda weights=None: asked.append(weights) or real())
    run_side.build_trunk(pretrained=True)
    assert [str(w) for w in asked] == [run_side._settings(1, (2,), 99)['network']['weights']]


# ---- labels reach the test unchanged, and the whole chain -----------------------------------------

@pytest.mark.parametrize('bad', [0.5, np.nan, 2])
def test_the_pipeline_does_not_repair_bad_labels(tmp_path, bad):
    d, y = planted_side_data(effect=1.0); y = y.astype(float); y[0] = bad
    with pytest.raises(ValueError, match='exactly 0 or 1'):
        run_pipeline(d, y, str(tmp_path / 'r'), None, n_repeats=1, epoch_grid=(2,), n_perm=99)


def test_rehearse_never_touches_the_label_readers(monkeypatch, tmp_path):
    data, _ = patch_run_inputs(monkeypatch); reduce_pipeline(monkeypatch)
    for name in ('run_side.read_sides', 'run_side.check_counts', 'side.cohort.read_sides', 'side.cohort.check_counts'):
        monkeypatch.setattr(name, boom)
    main(['rehearse', '--seed', '3', '--out', str(tmp_path)])
    out = tmp_path / 'private' / 'rehearsal_3'
    res = json.loads((out / 'results.json').read_text(), parse_constant=no_nan)
    assert res['rehearsal'] is True and res['lock'] is None and (out / 'side_difference.png').is_file()
    saved = np.load(tmp_path / 'private' / 'rehearsal_3_scores.npz')
    assert np.array_equal(saved['y'], shuffled_sides(data.carcinoma, 3))
    assert not (tmp_path / 'run_log.jsonl').exists() and not (tmp_path / 'run_1').exists()


@pytest.mark.parametrize('left_over', ['rehearsal_3', 'rehearsal_3_scores.npz'])
def test_rehearse_finds_earlier_output_before_measuring(monkeypatch, tmp_path, left_over):
    for name in ('read_cohort', 'list_pictures', 'measure_pictures', 'run_pipeline'):
        monkeypatch.setattr(run_side, name, boom)
    old = tmp_path / 'private' / left_over; old.mkdir(parents=True)
    with pytest.raises(SystemExit) as e: main(['rehearse', '--seed', '3', '--out', str(tmp_path)])
    message = str(e.value.code)
    assert os.path.realpath(old) in message and 'delete' in message and 'another seed' in message
    assert [p.name for p in (tmp_path / 'private').iterdir()] == [left_over]


def small_trunk(pretrained=True):
    """Stand-in for the network: 256 channels on the same 14 x 7 grid, fixed random weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return torch.nn.Conv2d(3, 256, kernel_size=16, stride=16).requires_grad_(False)


def copy_of_the_code(tmp_path):
    """(repo, origin, git): the real code in a temporary repository with a bare origin; nothing committed."""
    repo, origin = tmp_path / 'work', tmp_path / 'origin.git'
    repo.mkdir()
    for name in ('side', 'bilateral'):
        shutil.copytree(REPO / name, repo / name, ignore=shutil.ignore_patterns('__pycache__', 'lock.json'))
    for name in ('run_side.py', '.gitignore'):
        shutil.copy(REPO / name, repo / name)

    def git(*args):
        return subprocess.run(['git', *args], cwd=repo, check=True, capture_output=True, text=True).stdout
    git('init', '-q', '--bare', str(origin)); git('init', '-q')
    for key, value in (('user.name', 'Test'), ('user.email', 'test@example.com'),
                       ('commit.gpgsign', 'false'), ('tag.gpgsign', 'false')):
        git('config', key, value)
    git('remote', 'add', 'origin', str(origin))
    return repo, origin, git


def test_locked_run_from_camera_files_to_results(monkeypatch, tmp_path, capsys):
    """Lock, tag, push and run in a temporary repository, with invented pictures and labels."""
    table = pd.read_excel(run_side.XLSX, dtype=object).set_index('Image')
    women = list(read_cohort(run_side.XLSX).index)
    left_affected = np.array([table.loc[w, 'Left'] != 'N' for w in women])
    for k, (pic, left) in enumerate(zip(list_pictures(women, run_side.DATA_DIR), left_affected)):
        write_flir_jpeg(pic, fake_torso(warm_left=1.0 if left else -1.0, seed=k, shift=k % 9 - 4))
    Path(run_side.WEIGHTS).write_bytes(b'invented weights')

    repo, origin, git = copy_of_the_code(tmp_path)
    monkeypatch.setattr('run_side.ROOT', str(repo)); monkeypatch.setattr('run_side.build_trunk', small_trunk)
    reduce_pipeline(monkeypatch)

    main(['lock'])
    git('add', '-A'); git('commit', '-q', '-m', 'lock'); git('tag', '-a', lock_module.LOCK_TAG, '-m', 'lock')
    for command in ('verify', 'run'):
        with pytest.raises(LockError, match='origin'): main([command])   # not published yet
    git('push', '-q', 'origin', lock_module.LOCK_TAG)
    main(['verify'])
    assert git('rev-parse', 'HEAD').strip() in capsys.readouterr().out
    assert not (repo / 'outputs').exists()
    main(['run'])

    out = repo / 'outputs' / 'side_v1'
    saved = np.load(out / 'private' / 'run_1_scores.npz')
    assert list(saved['women']) == women and len(women) == 117
    assert np.array_equal(saved['y'] == 1, left_affected) and np.array_equal(saved['hot'] > 0, left_affected)
    res = json.loads((out / 'run_1' / 'results.json').read_text(), parse_constant=no_nan)
    assert res['main_test']['carcinoma']['auc'] == 1.0 and res['main_test']['claim'].startswith('The breast with cancer')
    assert res['lock']['commit'] == git('rev-parse', 'HEAD').strip() and res['rehearsal'] is False
    assert [(l['event'], l.get('run')) for l in log_lines(out)] == [('start', None), ('scored', 'run_1')]

    public = [p for p in out.rglob('*') if p.is_file() and 'private' not in p.relative_to(out).parts]
    names = {str(p.relative_to(out)) for p in public}
    assert names == {'run_log.jsonl', 'run_1/results.json', 'run_1/main_test.csv', 'run_1/models.csv',
                     'run_1/comparisons.csv', 'run_1/side_difference.png'}
    for p in public:
        content = p.read_bytes()
        assert not any(w.encode() in content for w in women), p
    offered = {line[3:] for line in git('status', '--porcelain', '-uall').splitlines()}
    assert offered == {'outputs/side_v1/' + n for n in names}   # what git would accept: aggregates only


def test_a_second_lock_under_a_new_tag_name_works(tmp_path):
    """The re-lock order of the run_side.py docstring, as separate processes on a copy of the code.
    The steps `lock` prints are run as printed (the test-suite step is left out)."""
    repo, origin, git = copy_of_the_code(tmp_path)
    data = repo / 'dataset' / 'breast-thermography'; data.mkdir(parents=True)   # invented; ignored by git
    shutil.copy(run_side.XLSX, data / 'Diagnostics.xlsx')
    for group in ('Benign', 'Malignant'):
        shutil.copytree(Path(run_side.DATA_DIR) / group, data / group)
    for pic in data.rglob('*_anterior.jpg'):
        pic.write_bytes(pic.name.encode())
    weights = tmp_path / 'torch' / 'hub' / 'checkpoints' / os.path.basename(run_side.NETWORK.url)
    weights.parent.mkdir(parents=True); weights.write_bytes(b'invented weights')
    env = {**os.environ, 'TORCH_HOME': str(tmp_path / 'torch')}

    def command(name):
        r = subprocess.run([sys.executable, 'run_side.py', name], cwd=repo, env=env, capture_output=True, text=True)
        return r.returncode, r.stdout, r.stderr

    def lock_and_publish():
        code, out, err = command('lock')
        assert code == 0, err
        for step in (line for line in out.splitlines() if line.startswith('  git ')):
            subprocess.run(step, shell=True, cwd=repo, check=True, capture_output=True)
        return git('rev-parse', 'HEAD').strip()

    git('add', 'bilateral', '.gitignore'); git('commit', '-q', '-m', 'the rest of the code')
    first = lock_and_publish()
    assert first in command('verify')[1]

    with open(repo / 'side' / 'measure.py', 'a') as f:   # the fix
        f.write('# fixed\n')
    code, _, err = command('verify')
    old, new = lock_module.LOCK_TAG, lock_module.LOCK_TAG + '-next'   # also holds after a real re-lock
    assert code != 0 and f'code differs from tag {old}' in err
    lock_py = repo / 'side' / 'lock.py'; text = lock_py.read_text()
    assert text.count(f"LOCK_TAG = '{old}'\n") == 1
    lock_py.write_text(text.replace(f"LOCK_TAG = '{old}'\n", f"LOCK_TAG = '{new}'\n"))
    second = lock_and_publish()
    code, out, err = command('verify')
    assert code == 0 and second in out and second != first, err

    refs = dict(reversed(line.split('\t')) for line in git('ls-remote', 'origin').splitlines())
    assert refs[f'refs/tags/{old}^{{}}'] == first and refs[f'refs/tags/{new}^{{}}'] == second
    assert not [name for name in refs if name.startswith('refs/heads/')]   # the branch was never published
    assert not (repo / 'outputs').exists()
