import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import run_side
from run_side import list_pictures, main, next_run_dir, run_pipeline, shuffled_sides
from side import lock as lock_module
from side.cohort import read_cohort
from side.lock import LockError, VerifiedLock
from side_helpers import fake_torso, make_xlsx, planted_side_data, write_flir_jpeg

REPO = Path(__file__).resolve().parent.parent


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
    with pytest.raises(LockError): main(['run', '--out', str(tmp_path)])


def test_a_crash_is_logged(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); monkeypatch.setattr('run_side.run_pipeline', boom)
    with pytest.raises(RuntimeError): main(['run', '--out', str(tmp_path)])
    assert [json.loads(l)['event'] for l in open(tmp_path / 'run_log.jsonl')] == ['start', 'crash']


def test_labels_are_read_only_after_measuring_and_the_start_line(monkeypatch, tmp_path):
    calls = []
    data, y = patch_run_inputs(monkeypatch, calls)

    def read_sides(*a, **k):
        calls.append('log has: ' + ','.join(json.loads(l)['event'] for l in open(tmp_path / 'run_log.jsonl')))
        return y
    monkeypatch.setattr('run_side.read_sides', read_sides)
    monkeypatch.setattr('run_side.run_pipeline', lambda *a, **k: calls.append('pipeline') or {'main_test': {'claim': 'c'}})
    main(['run', '--out', str(tmp_path)])
    assert calls == ['verify', 'measure', 'log has: start', 'pipeline']
    assert [json.loads(l)['event'] for l in open(tmp_path / 'run_log.jsonl')] == ['start', 'scored']


def test_crash_line_holds_the_type_but_not_the_message(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); monkeypatch.setattr('run_side.run_pipeline', boom)
    with pytest.raises(RuntimeError): main(['run', '--out', str(tmp_path)])
    raw = (tmp_path / 'run_log.jsonl').read_text()
    crash = json.loads(raw.splitlines()[-1])
    assert 'RuntimeError' in crash.values() and 'secret' not in raw


def test_a_real_run_writes_scores_privately_and_lock_details(monkeypatch, tmp_path):
    data, y = patch_run_inputs(monkeypatch)
    real = run_pipeline
    monkeypatch.setattr('run_side.run_pipeline', lambda d, yy, out, info, **k: real(
        d, yy, out, info, n_repeats=1, epoch_grid=(2,), n_perm=99, **k))
    main(['run', '--out', str(tmp_path)])
    res = json.loads((tmp_path / 'run_1' / 'results.json').read_text())
    assert res['rehearsal'] is False and res['lock']['commit'] == 'c' * 40
    assert (tmp_path / 'private' / 'run_1_scores.npz').is_file()
    assert not list((tmp_path / 'run_1').glob('*.npz'))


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


def test_prepare_counts_pictures_and_lists_edge_torsos(synthetic_tree, tmp_path, capsys):
    cohort = read_cohort(run_side.XLSX)
    for k, (woman, pic) in enumerate(zip(cohort.index, list_pictures(list(cohort.index), run_side.DATA_DIR))):
        write_flir_jpeg(pic, fake_torso(seed=k, shift=100 if k == 3 else 0))
    out = tmp_path / 'out'
    main(['prepare', '--out', str(out)])
    assert json.loads((out / 'private' / 'edge_check.json').read_text()) == [cohort.index[3]]
    assert 'prepared 117 pictures' in capsys.readouterr().out
    assert not list(out.rglob('*.npz')) and not list(out.rglob('*.pt'))   # no measurement cache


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


def test_the_figure_is_a_png():
    d, y = planted_side_data(effect=1.0)
    png = run_side._figure_bytes(d.hot, y, d.carcinoma)
    assert png[:8] == b'\x89PNG\r\n\x1a\n'
