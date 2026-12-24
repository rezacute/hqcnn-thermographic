import json

import numpy as np
import pytest

from side_helpers import LockedRepo, make_xlsx
from side.cohort import check_counts, read_cohort, read_sides
from side.lock import LOCK_FILE, LOCK_TAG, LockError, VerifiedLock, log_event, verify_lock, write_lock


def _read(path):
    with open(path) as f:
        return f.read()


@pytest.fixture
def xlsx(tmp_path):
    return make_xlsx(tmp_path)


@pytest.fixture
def locked_repo(tmp_path):
    return LockedRepo(tmp_path)


def test_cohort_excludes_two_sided_women_and_hides_sides(xlsx):
    c = read_cohort(xlsx); assert len(c) == 117 and c['carcinoma'].sum() == 35
    assert not {'left', 'right', 'side', 'y'} & {str(k).lower() for k in c.columns}


def test_cohort_columns_index_and_dtypes(xlsx):
    c = read_cohort(xlsx)
    assert list(c.columns) == ['carcinoma', 'age', 'weight', 'height', 'listed_temp']
    assert c['carcinoma'].dtype == bool and c['age'].dtype == float
    assert c.index[6] == 'IIR0007' and 'IIR0001' in c.index


def test_stray_spaces_are_fine_but_unknown_codes_name_the_woman(tmp_path):
    assert len(read_cohort(make_xlsx(tmp_path, edit={('IIR0007', 'Left'): ' PB '}))) == 117
    with pytest.raises(ValueError, match='IIR0007'): read_cohort(make_xlsx(tmp_path, edit={('IIR0007', 'Left'): 'P8'}))


def test_unknown_code_message_does_not_name_the_column(tmp_path):
    with pytest.raises(ValueError) as e: read_cohort(make_xlsx(tmp_path, edit={('IIR0007', 'Left'): 'P8'}))
    assert 'Left' not in str(e.value) and 'Right' not in str(e.value) and 'P8' in str(e.value)


def test_duplicate_id_names_the_woman(tmp_path):
    with pytest.raises(ValueError, match='IIR0003'): read_cohort(make_xlsx(tmp_path, edit={('IIR0004', 'Image'): 'IIR0003'}))


def test_missing_weight_names_the_woman(tmp_path):
    with pytest.raises(ValueError, match='IIR0005'): read_cohort(make_xlsx(tmp_path, edit={('IIR0005', 'Weight (Kg)'): None}))


def test_non_numeric_age_names_the_woman(tmp_path):
    with pytest.raises(ValueError, match='IIR0005'): read_cohort(make_xlsx(tmp_path, edit={('IIR0005', 'Age(years)'): 'old'}))


def test_woman_with_no_affected_breast_and_mixed_severity_are_refused(tmp_path):
    with pytest.raises(ValueError, match='IIR0007'):   # IIR0007 is PB left; N right -> N/N
        read_cohort(make_xlsx(tmp_path, edit={('IIR0007', 'Left'): 'N'}))
    with pytest.raises(ValueError, match='IIR0007'):
        read_cohort(make_xlsx(tmp_path, edit={('IIR0007', 'Right'): 'PM'}))


def test_missing_column_is_named(tmp_path):
    import openpyxl
    p = make_xlsx(tmp_path); wb = openpyxl.load_workbook(p); wb.active['D1'] = 'Mass'; wb.save(p)
    with pytest.raises(ValueError, match='Weight'): read_cohort(p)


def test_counts_are_returned(xlsx):
    assert check_counts(xlsx) == {'carcinoma_left': 17, 'carcinoma_right': 18, 'benign_left': 48, 'benign_right': 34}


def test_wrong_counts_stop(tmp_path):
    with pytest.raises(ValueError, match='17'): check_counts(make_xlsx(tmp_path, swap_one_cancer=True))


def test_sides_need_a_verified_lock(xlsx):
    with pytest.raises(TypeError): read_sides(xlsx, ['IIR0007'], None)


def test_sides_reject_a_hand_made_lock(xlsx):
    fake = type('L', (), {'commit': 'a', 'lock_sha256': 'b'})()
    with pytest.raises(TypeError): read_sides(xlsx, ['IIR0007'], fake)
    with pytest.raises(TypeError): VerifiedLock('token', 'a', 'b')
    with pytest.raises(TypeError): VerifiedLock(None, 'a', 'b')


def test_sides_are_returned_in_requested_order_for_a_genuine_lock(locked_repo):
    lock = verify_lock(**locked_repo.args)
    out = read_sides(locked_repo.xlsx, ['IIR0007', 'IIR0001'], lock)
    assert out.dtype.kind == 'i' and out[0] == 1 and out[1] in (0, 1)
    assert list(read_sides(locked_repo.xlsx, ['IIR0001', 'IIR0007'], lock)) == [out[1], out[0]]
    all_women = list(read_cohort(locked_repo.xlsx).index)
    assert read_sides(locked_repo.xlsx, all_women, lock).sum() == 17 + 48
    with pytest.raises(ValueError, match='IIR9999'): read_sides(locked_repo.xlsx, ['IIR0007', 'IIR9999'], lock)


def test_lock_accepts_a_clean_pushed_tag(locked_repo): assert verify_lock(**locked_repo.args).commit == locked_repo.head


def test_lock_file_has_no_ids_and_is_sorted_json(locked_repo):
    text = (locked_repo.repo / LOCK_FILE).read_text()
    assert text.endswith('\n') and 'IIR' not in text and 'P0_anterior' not in text
    d = json.loads(text); assert text == json.dumps(d, indent=2, sort_keys=True) + '\n' and d['pictures']['count'] == 3


@pytest.mark.parametrize('damage, word', [('edit_code', 'code'), ('untracked_py', 'untracked'), ('edit_picture', 'pictures'),
                                          ('edit_xlsx', 'label file'), ('edit_weights', 'weights'), ('unpushed_tag', 'origin'), ('version', 'numpy')])
def test_lock_refuses(locked_repo, damage, word):
    locked_repo.apply(damage)
    with pytest.raises(LockError, match=word): verify_lock(**locked_repo.args)


def test_all_problems_are_listed_together(locked_repo):
    locked_repo.apply('edit_code'); locked_repo.apply('edit_weights')
    with pytest.raises(LockError) as e: verify_lock(**locked_repo.args)
    assert 'code' in str(e.value) and 'weights' in str(e.value)


def test_unreachable_origin_is_refused(locked_repo):
    locked_repo.apply('unreachable_origin')
    with pytest.raises(LockError, match='origin'): verify_lock(**locked_repo.args)


def test_missing_tag_and_missing_lock_file_are_lock_errors(locked_repo):
    locked_repo.git('tag', '-d', LOCK_TAG)
    with pytest.raises(LockError, match=LOCK_TAG): verify_lock(**locked_repo.args)
    (locked_repo.repo / LOCK_FILE).unlink()
    with pytest.raises(LockError, match='lock file'): verify_lock(**locked_repo.args)


def test_write_lock_returns_what_it_wrote(tmp_path, xlsx):
    w = tmp_path / 'w.bin'; w.write_bytes(b'1'); p = tmp_path / 'a.jpg'; p.write_bytes(b'2')
    out = tmp_path / 'sub' / 'lock.json'
    d = write_lock([str(p)], xlsx, str(w), out=str(out))
    assert d == json.loads(out.read_text()) and d['pictures']['count'] == 1 and 'numpy' in d['versions']


def test_log_event_appends_and_keeps_earlier_lines(tmp_path, locked_repo):
    lock = verify_lock(**locked_repo.args); log = str(tmp_path / 'run.jsonl')
    log_event(log, 'start', lock); first = _read(log)
    log_event(log, 'done', lock, n=3)
    text = _read(log); lines = [json.loads(x) for x in text.splitlines()]
    assert text.startswith(first) and len(lines) == 2
    assert lines[1]['event'] == 'done' and lines[1]['n'] == 3
    assert lines[1]['commit'] == lock.commit and lines[1]['lock_sha256'] == lock.lock_sha256 and lines[1]['time'].endswith('+00:00')
