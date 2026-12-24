import json
import os
import shutil
import subprocess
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
    monkeypatch.setattr('run_side.ROOT', str(tmp_path / 'unused_root'))   # the default --out is under ROOT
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


# ---- a failure late in the run -----------------------------------------------------------------

@pytest.mark.parametrize('broken', ['_figure_bytes', '_csv_text'])
def test_a_drawing_or_table_error_keeps_the_results_and_the_scores(monkeypatch, tmp_path, broken):
    data, y = patch_run_inputs(monkeypatch); reduce_pipeline(monkeypatch)
    monkeypatch.setattr(run_side, broken, boom)
    with pytest.raises(RuntimeError): main(['run', '--out', str(tmp_path)])
    res = json.loads((tmp_path / 'run_1' / 'results.json').read_text(), parse_constant=no_nan)
    assert {'main_test', 'models', 'gate_open', 'comparisons', 'natural_offset', 'lock', 'settings', 'rehearsal'} == set(res)
    saved = np.load(tmp_path / 'private' / 'run_1_scores.npz')
    assert list(saved['women']) == data.women and np.array_equal(saved['y'], y) and 'odd_circuit_trained' in saved
    crash = log_lines(tmp_path)[-1]
    assert (crash['event'], crash['run'], crash['results_written']) == ('crash', 'run_1', True)


def test_the_scored_line_names_the_run_folder(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); reduce_pipeline(monkeypatch); (tmp_path / 'run_1').mkdir()
    main(['run', '--out', str(tmp_path)])
    last = log_lines(tmp_path)[-1]
    assert last['event'] == 'scored' and last['run'] == 'run_2' and (tmp_path / 'run_2' / 'results.json').is_file()


@pytest.mark.parametrize('content', [None, '{"main_test": {'])
def test_the_crash_line_says_when_no_complete_results_exist(monkeypatch, tmp_path, content):
    patch_run_inputs(monkeypatch)

    def fail(data, y, out_dir, info, **k):
        if content is not None:
            (Path(out_dir) / 'results.json').write_text(content)   # cut off while writing
        boom()
    monkeypatch.setattr('run_side.run_pipeline', fail)
    with pytest.raises(RuntimeError): main(['run', '--out', str(tmp_path)])
    crash = log_lines(tmp_path)[-1]
    assert (crash['event'], crash['run'], crash['results_written']) == ('crash', 'run_1', False)


def test_a_crash_before_the_run_folder_exists_is_logged_without_a_name(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); monkeypatch.setattr('run_side.read_sides', boom)
    with pytest.raises(RuntimeError): main(['run', '--out', str(tmp_path)])
    crash = log_lines(tmp_path)[-1]
    assert crash['event'] == 'crash' and crash['run'] is None and crash['results_written'] is False


def test_private_scores_are_never_overwritten(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); reduce_pipeline(monkeypatch)
    old = tmp_path / 'private' / 'run_1_scores.npz'; old.parent.mkdir(); old.write_bytes(b'earlier scores')
    with pytest.raises(FileExistsError): main(['run', '--out', str(tmp_path)])
    assert old.read_bytes() == b'earlier scores' and log_lines(tmp_path)[-1]['event'] == 'crash'
    assert not (tmp_path / 'run_1' / 'results.json').exists()   # stopped before computing anything


# ---- output folder -----------------------------------------------------------------------------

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


def small_trunk(pretrained=True):
    """Stand-in for the network: 256 channels on the same 14 x 7 grid, fixed random weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return torch.nn.Conv2d(3, 256, kernel_size=16, stride=16).requires_grad_(False)


def test_locked_run_from_camera_files_to_results(monkeypatch, tmp_path):
    """Lock, tag, push and run in a temporary repository, with invented pictures and labels."""
    table = pd.read_excel(run_side.XLSX, dtype=object).set_index('Image')
    women = list(read_cohort(run_side.XLSX).index)
    left_affected = np.array([table.loc[w, 'Left'] != 'N' for w in women])
    for k, (pic, left) in enumerate(zip(list_pictures(women, run_side.DATA_DIR), left_affected)):
        write_flir_jpeg(pic, fake_torso(warm_left=1.0 if left else -1.0, seed=k, shift=k % 9 - 4))
    Path(run_side.WEIGHTS).write_bytes(b'invented weights')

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
    monkeypatch.setattr('run_side.ROOT', str(repo)); monkeypatch.setattr('run_side.build_trunk', small_trunk)
    reduce_pipeline(monkeypatch)

    main(['lock'])
    git('add', '-A'); git('commit', '-q', '-m', 'lock'); git('tag', '-a', lock_module.LOCK_TAG, '-m', 'lock')
    with pytest.raises(LockError, match='origin'): main(['run'])   # not published yet
    assert not (repo / 'outputs').exists()
    git('push', '-q', 'origin', 'HEAD', lock_module.LOCK_TAG)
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
