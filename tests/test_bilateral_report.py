import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from bilateral.trunk import CellFeatures, extract_all
from bilateral_helpers import fake_exams
from generate_bilateral_report import cell_score_map, write_asymmetry_maps, write_tables
from run_bilateral import ARMS, run_all

def _load(path):
    with open(path) as fp:
        return json.load(fp)


ARM_COLUMNS = ['arm', 'mean_auc', 'ci_low', 'ci_high', 'log_loss', 'brier', 'sensitivity',
               'specificity', 'fold_acc_sd', 'seed_auc_sd', 'nuisance_plus_arm_auc', 'label']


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
