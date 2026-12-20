import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

import generate_bilateral_report
from bilateral.trunk import CellFeatures, extract_all
from bilateral_helpers import fake_exams
from generate_bilateral_report import cell_score_map, write_asymmetry_maps, write_tables
from run_bilateral import ARMS, run_all

def _load(path):
    with open(path) as fp:
        return json.load(fp)


ARM_COLUMNS = ['arm', 'mean_auc', 'ci_low', 'ci_high', 'log_loss', 'brier', 'sensitivity',
               'specificity', 'fold_acc_sd', 'seed_auc_sd', 'nuisance_plus_arm_auc', 'label']
COMPARISON_COLUMNS = ['a', 'b', 'delta', 'ci_low', 'ci_high', 'p', 'delong_delta_auc_pct',
                      'delong_p']


@pytest.fixture(scope='module')
def run_dir(tmp_path_factory):
    import warnings
    d = tmp_path_factory.mktemp('report')
    exams = fake_exams(10, 10)
    feats = extract_all(exams, out_path=None, pretrained=False)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'PennyLane is not yet compatible with JAX',
                                RuntimeWarning)
        run_all(exams, feats, str(d), n_repeats=2, epoch_grid=(2, 4), pretrained=False)
    return exams, feats, d


def test_cell_score_map_is_the_weighted_difference_with_gaps():
    fL = torch.zeros(2, 14, 7, 256); fR = torch.zeros(2, 14, 7, 256); fL[:, 4, 2, 5] = 2.0
    valid = torch.ones(2, 14, 7, dtype=torch.bool); valid[:, 0, 0] = False
    coef = np.zeros(256); coef[5] = 1.0
    m = cell_score_map(CellFeatures(fL, fR, valid), coef, np.zeros(256), np.ones(256))
    assert m.shape == (14, 7) and m[4, 2] == pytest.approx(2.0) and np.isnan(m[0, 0]) and m[1, 1] == 0


def test_cell_score_map_averages_only_valid_frames():
    fL = torch.zeros(2, 14, 7, 256); fR = torch.zeros(2, 14, 7, 256)
    fL[0, 3, 3, 0] = 5.0; fL[1, 3, 3, 0] = 100.0
    valid = torch.ones(2, 14, 7, dtype=torch.bool); valid[1, 3, 3] = False
    coef = np.zeros(256); coef[0] = 1.0
    m = cell_score_map(CellFeatures(fL, fR, valid), coef, np.zeros(256), np.ones(256))
    assert m[3, 3] == pytest.approx(5.0)


@pytest.mark.filterwarnings("ignore:PennyLane is not yet compatible with JAX:RuntimeWarning")
def test_tables_list_every_arm(tmp_path):
    exams = fake_exams(10, 10); feats = extract_all(exams, out_path=None, pretrained=False)
    run_all(exams, feats, str(tmp_path), n_repeats=2, epoch_grid=(2, 4), pretrained=False)
    write_tables(str(tmp_path)); write_asymmetry_maps(exams, feats, str(tmp_path))
    assert set(pd.read_csv(tmp_path / 'arm_table.csv')['arm']) == set(ARMS)
    assert (tmp_path / 'asymmetry_maps.png').stat().st_size > 0


def test_arm_table_columns_and_values(run_dir):
    _, _, d = run_dir
    write_tables(str(d))
    t = pd.read_csv(d / 'arm_table.csv')
    assert list(t.columns) == ARM_COLUMNS
    res = _load(d / 'results.json')
    for _, row in t.iterrows():
        a = res['arms'][row['arm']]
        assert row['mean_auc'] == pytest.approx(a['mean_auc'])
        assert row['ci_low'] == pytest.approx(a['ci95'][0])
        assert row['ci_high'] == pytest.approx(a['ci95'][1])


def test_audit_table_rows(run_dir):
    _, _, d = run_dir
    write_tables(str(d))
    t = pd.read_csv(d / 'audit_table.csv')
    assert list(t.columns) == ['variable', 'auc', 'ci_low', 'ci_high']
    audit = _load(d / 'audit.json')
    assert len(audit['single_variable_auc']) == 8
    assert list(t['variable']) == list(audit['single_variable_auc']) + [
        'nuisance_only_model', 'mask_only_control']


def test_maps_written_when_nothing_is_misclassified(run_dir, tmp_path):
    exams, feats, d = run_dir
    out = tmp_path / 'perfect'
    out.mkdir()
    res = _load(d / 'results.json')
    res['arms']['asym_full']['scores'][0][0] = [float(v) for v in res['y']]
    with open(out / 'results.json', 'w') as fp:
        json.dump(res, fp)
    (out / 'audit.json').write_text((d / 'audit.json').read_text())
    os.symlink(d / 'runs', out / 'runs')
    write_asymmetry_maps(exams, feats, str(out))
    assert (out / 'asymmetry_maps.png').stat().st_size > 0


def test_write_tables_needs_audit_json(run_dir, tmp_path):
    _, _, d = run_dir
    (tmp_path / 'results.json').write_text((d / 'results.json').read_text())
    with pytest.raises(FileNotFoundError, match='audit.json'):
        write_tables(str(tmp_path))


def test_report_refuses_an_audit_from_another_run(run_dir, tmp_path):
    exams, feats, d = run_dir
    (tmp_path / 'results.json').write_text((d / 'results.json').read_text())
    audit = _load(d / 'audit.json')
    audit['config_hash'] = '0123456789abcdef'
    (tmp_path / 'audit.json').write_text(json.dumps(audit))
    os.symlink(d / 'runs', tmp_path / 'runs')
    with pytest.raises(ValueError, match='python run_bilateral.py audit'):
        write_tables(str(tmp_path))
    with pytest.raises(ValueError, match='python run_bilateral.py audit'):
        write_asymmetry_maps(exams, feats, str(tmp_path))


def test_comparison_table_has_one_row_per_comparison(run_dir):
    _, _, d = run_dir
    write_tables(str(d))
    t = pd.read_csv(d / 'comparison_table.csv')
    comparisons = _load(d / 'results.json')['comparisons']
    assert list(t.columns) == COMPARISON_COLUMNS and len(t) == len(comparisons) == 7
    for (_, row), c in zip(t.iterrows(), comparisons):
        diff, delong = c['paired_diff'], c['delong_repeat1']
        assert (row['a'], row['b']) == (c['a'], c['b'])
        assert row['delta'] == pytest.approx(diff['delta'])
        assert row['ci_low'] == pytest.approx(diff['ci95'][0])
        assert row['ci_high'] == pytest.approx(diff['ci95'][1])
        assert row['p'] == pytest.approx(diff['p'])
        assert row['delong_delta_auc_pct'] == pytest.approx(delong['delong_delta_auc_pct'])
        assert row['delong_p'] == pytest.approx(delong['delong_p'])


def test_comparison_table_writes_null_as_an_empty_cell(run_dir, tmp_path):
    _, _, d = run_dir
    res = _load(d / 'results.json')
    res['comparisons'][0]['delong_repeat1']['delong_p'] = None
    (tmp_path / 'results.json').write_text(json.dumps(res))
    (tmp_path / 'audit.json').write_text((d / 'audit.json').read_text())
    write_tables(str(tmp_path))
    first_row = (tmp_path / 'comparison_table.csv').read_text().splitlines()[1]
    assert first_row.endswith(',') and first_row.split(',')[:2] == [res['comparisons'][0]['a'],
                                                                    res['comparisons'][0]['b']]


def test_cli_prints_every_output_and_the_audit_notes(run_dir, monkeypatch, capsys):
    exams, feats, d = run_dir
    monkeypatch.setattr(generate_bilateral_report, 'load_cache', lambda: exams)
    monkeypatch.setattr(generate_bilateral_report, 'extract_all', lambda *args, **kwargs: feats)
    assert generate_bilateral_report.main(['--out', str(d)]) == 0
    out = capsys.readouterr().out
    for name in ('arm_table.csv', 'audit_table.csv', 'comparison_table.csv', 'asymmetry_maps.png'):
        assert os.path.join(str(d), name) in out
    notes = _load(d / 'audit.json')['notes']
    assert notes and all(note in out for note in notes)
