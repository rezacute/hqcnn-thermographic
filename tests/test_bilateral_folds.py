import numpy as np
import pytest

from bilateral.folds import inner_folds, repeated_folds

Y = np.array([1] * 37 + [0] * 19)


def test_each_repeat_partitions_patients():
    for folds in repeated_folds(Y):
        tests = np.concatenate([te for _, te in folds])
        assert sorted(tests) == list(range(56))
        assert all(len(np.intersect1d(tr, te)) == 0 for tr, te in folds)
        assert all((Y[te] == 0).sum() >= 3 and (Y[te] == 1).sum() >= 7 for _, te in folds)


def test_repeats_differ_and_are_deterministic():
    a, b = repeated_folds(Y), repeated_folds(Y)
    assert len(a) == 10 and all(len(f) == 5 for f in a)
    assert all(np.array_equal(a[r][f][1], b[r][f][1]) for r in range(10) for f in range(5))
    assert not np.array_equal(a[0][0][1], a[1][0][1])


def test_inner_folds_refuse_single_class_splits():
    with pytest.raises(ValueError, match='fewer than'):
        inner_folds(np.array([1] * 20 + [0] * 3), n_splits=5)
