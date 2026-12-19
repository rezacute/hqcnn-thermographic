import os
import shutil

import pytest
import torch

import prepare_radiometric_dataset
from bilateral.data import ARCHIVE_ROOT, build_cache, load_cache, process_matrix_with_mask
from bilateral_helpers import fake_exams, write_fake_archive


def test_reads_renamed_matrix_folder(tmp_path):
    write_fake_archive(tmp_path)
    exams = build_cache(str(tmp_path), str(tmp_path / 'c.pt'))
    assert sorted(e.case_id for e in exams) == ['240', '241', '42']
    assert sum(e.malignant for e in exams) == 2


def test_numeric_order_and_static_excluded(tmp_path):
    write_fake_archive(tmp_path)
    e = {x.case_id: x for x in build_cache(str(tmp_path), str(tmp_path / 'c.pt'))}['240']
    assert e.dn == list(range(12)) and e.frames.shape == (12, 1, 224, 224)
    assert e.had_static_frame and e.masks.dtype == torch.bool


def test_folder_without_matrices_fails_loudly(tmp_path):
    write_fake_archive(tmp_path)
    (tmp_path / 'Desenvolvimento da Metodologia/DOENTES/999/Segmentadas').mkdir(parents=True)
    with pytest.raises(ValueError, match='999'):
        build_cache(str(tmp_path), str(tmp_path / 'c.pt'))


def test_duplicate_exam_rejected(tmp_path):
    write_fake_archive(tmp_path)
    src = tmp_path / 'Desenvolvimento da Metodologia/DOENTES/240'
    shutil.copytree(src, src.parent / '300')
    with pytest.raises(ValueError, match='duplicate'):
        build_cache(str(tmp_path), str(tmp_path / 'c.pt'))


def test_matches_paper_preprocessing(tmp_path):
    write_fake_archive(tmp_path)
    d = tmp_path / 'Desenvolvimento da Metodologia/DOENTES/240/Matrizes'
    for name in ['PAC_24_DN0.txt', 'PAC_24_DN3.txt']:
        new, mask, meta = process_matrix_with_mask(str(d / name))
        old = prepare_radiometric_dataset.process_matrix(str(d / name))
        assert torch.equal(new, old[0]) and meta['mid_x'] == old[1]


def test_cache_round_trip_and_ids(tmp_path):
    write_fake_archive(tmp_path)
    out = str(tmp_path / 'c.pt')
    built = build_cache(str(tmp_path), out)
    loaded = load_cache(out)
    assert [e.patient_id for e in loaded] == [e.patient_id for e in built]
    ids = {e.case_id: e.patient_id for e in loaded}
    assert ids['240'] == 'MAL_240_PAC_24' and ids['42'] == 'NORM_42_PAC_60'
    assert {e.case_id: e.subset for e in loaded}['42'] == 'test'


def test_fake_exams_shape():
    ex = fake_exams(2, 3, T=2)
    assert [e.malignant for e in ex] == [1, 1, 0, 0, 0]
    assert len({e.case_id for e in ex}) == 5 and ex[0].mu_celsius.shape == (2,)


@pytest.mark.skipif(not os.path.isdir(ARCHIVE_ROOT), reason='archive not present')
def test_real_archive_inventory(tmp_path):
    exams = build_cache(ARCHIVE_ROOT, str(tmp_path / 'c.pt'))
    assert len(exams) == 56 and sum(e.malignant for e in exams) == 37
    assert all(e.dn == list(range(20)) for e in exams)
    assert sum(e.had_static_frame for e in exams) == 8
    assert '241' in {e.case_id for e in exams}
    assert len({e.patient_id for e in exams}) == 56
