import json
import traceback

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
    with pytest.raises(TypeError): VerifiedLock('token', 'a', 'b', 'c')
    with pytest.raises(TypeError): VerifiedLock(None, 'a', 'b', 'c')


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


def _tb(fn, *a):
    try:
        fn(*a)
    except Exception as e:
        return ''.join(traceback.format_exception(type(e), e, e.__traceback__))
    raise AssertionError('did not raise')


def test_traceback_does_not_show_which_side_has_the_bad_code(tmp_path):
    left = _tb(read_cohort, make_xlsx(tmp_path, edit={('IIR0007', 'Left'): 'P8'}))
    right = _tb(read_cohort, make_xlsx(tmp_path, edit={('IIR0007', 'Right'): 'P8'}))
    assert left == right and 'IIR0007' in left
    left = _tb(check_counts, make_xlsx(tmp_path, edit={('IIR0007', 'Left'): 'P8'}))
    right = _tb(check_counts, make_xlsx(tmp_path, edit={('IIR0007', 'Right'): 'P8'}))
    assert left == right


def test_a_lock_refuses_a_different_label_file(locked_repo, tmp_path):
    lock = verify_lock(**locked_repo.args)
    other = tmp_path / 'other'; other.mkdir()
    second = make_xlsx(other, edit={('IIR0001', 'Age(years)'): 99})
    with pytest.raises(LockError, match='label file'): read_sides(second, ['IIR0007'], lock)
    assert lock.xlsx_sha256 and read_sides(locked_repo.xlsx, ['IIR0007'], lock)[0] == 1


def test_lock_refuses_ignored_python_files(locked_repo):
    locked_repo.apply('ignored_py')
    with pytest.raises(LockError, match='untracked'): verify_lock(**locked_repo.args)


def test_pycache_python_files_are_skipped(locked_repo):
    locked_repo.apply('pycache_py')
    verify_lock(**locked_repo.args)


@pytest.mark.parametrize('damage', ['assume_unchanged', 'skip_worktree'])
def test_lock_refuses_hidden_tracked_changes(locked_repo, damage):
    locked_repo.apply(damage)
    with pytest.raises(LockError, match='code'): verify_lock(**locked_repo.args)


def test_log_event_refuses_reserved_names_and_repairs_a_cut_line(tmp_path, locked_repo):
    lock = verify_lock(**locked_repo.args); log = str(tmp_path / 'run.jsonl')
    for name in ('time', 'commit', 'lock_sha256'):  # 'event' cannot be passed twice: Python refuses it
        with pytest.raises(ValueError, match=name): log_event(log, 'x', lock, **{name: 1})
    with open(log, 'w') as f: f.write('{"cut')
    log_event(log, 'next', lock)
    lines = _read(log).splitlines()
    assert lines[0] == '{"cut' and json.loads(lines[1])['event'] == 'next'


@pytest.mark.parametrize('content', ['not json', '[1, 2]', '{"pictures": 1}', '{"pictures": {"count": 1, "sha256": "a"}, "label_file_sha256": "a", "weights_sha256": "a", "versions": "x"}', '\xff'])
def test_a_broken_lock_file_is_a_lock_error(locked_repo, content):
    (locked_repo.repo / LOCK_FILE).write_bytes(content.encode('latin-1'))
    with pytest.raises(LockError, match='unreadable'): verify_lock(**locked_repo.args)


def test_origin_tag_on_a_different_commit_is_refused(locked_repo):
    locked_repo.apply('origin_other_commit')
    with pytest.raises(LockError, match='origin'): verify_lock(**locked_repo.args)


def test_a_lightweight_tag_is_accepted(locked_repo):
    locked_repo.apply('lightweight_tag')
    assert verify_lock(**locked_repo.args).commit == locked_repo.head


def test_swapped_pictures_are_refused(locked_repo):
    locked_repo.apply('swap_pictures')
    with pytest.raises(LockError, match='pictures'): verify_lock(**locked_repo.args)


@pytest.mark.parametrize('damage, word', [('unicode_untracked', 'untracked'), ('unicode_ignored', 'untracked'),
                                          ('unicode_assume_unchanged', 'code')])
def test_non_ascii_file_names_are_not_missed(locked_repo, damage, word):
    locked_repo.apply(damage)
    with pytest.raises(LockError, match=word): verify_lock(**locked_repo.args)


@pytest.mark.parametrize('a, b', [(('pb', 'n'), ('n', 'pb')), ((None, 'PB'), ('PB', None)), (('', 'PB'), ('PB', '')),
                                  (('PM', 'PB'), ('PB', 'PM')), (('x', 'N'), ('N', 'x'))])
def test_tracebacks_are_the_same_when_the_cells_are_swapped(tmp_path, a, b):
    ta = _tb(read_cohort, make_xlsx(tmp_path, edit={('IIR0007', 'Left'): a[0], ('IIR0007', 'Right'): a[1]}))
    tb = _tb(read_cohort, make_xlsx(tmp_path, edit={('IIR0007', 'Left'): b[0], ('IIR0007', 'Right'): b[1]}))
    assert ta == tb


def test_every_lock_error_ends_with_the_way_out(locked_repo):
    way_out = 'See the re-lock order at the top of run_side.py; never move a published tag'
    with open(locked_repo.args['weights'], 'ab') as f:
        f.write(b'x')
    with pytest.raises(LockError, match='weights file differs') as e: verify_lock(**locked_repo.args)
    assert str(e.value).splitlines()[-1] == way_out
    assert str(LockError('any other reason')) == 'any other reason\n' + way_out
