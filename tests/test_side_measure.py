import numpy as np
import pandas as pd
import pytest

from side_helpers import fake_torso
from bilateral.trunk import build_trunk
from side.prepare import mirror, prepare
from side.measure import (SideData, breast_difference, measure_all, network_difference,
                          regional_temperatures, side_nuisance)


def test_left_is_the_right_of_the_picture():
    p = prepare('W', fake_torso(warm_left=0.5))
    assert breast_difference(p) == pytest.approx(0.5, abs=0.05)
    L, R = regional_temperatures(p); assert np.allclose(L - R, 0.5, atol=0.08)


def test_everything_flips_sign_when_breasts_are_exchanged():
    p = prepare('W', fake_torso(warm_left=0.7, seed=3)); q = mirror(p); trunk = build_trunk(False)
    assert breast_difference(q) == pytest.approx(-breast_difference(p), abs=1e-5)
    assert np.allclose(side_nuisance(q), -side_nuisance(p), atol=1e-5)
    L, R = regional_temperatures(p); Lq, Rq = regional_temperatures(q)
    assert np.allclose(L, Rq, atol=1e-5) and np.allclose(R, Lq, atol=1e-5)
    assert np.allclose(network_difference([q], trunk), -network_difference([p], trunk), atol=1e-3)


def test_warming_the_whole_picture_changes_nothing():
    t = fake_torso(warm_left=0.7, seed=3); p, q = prepare('W', t), prepare('W', t + 2.0); trunk = build_trunk(False)
    assert breast_difference(q) == pytest.approx(breast_difference(p), abs=1e-3)
    assert np.allclose(regional_temperatures(q)[0], regional_temperatures(p)[0], atol=1e-3)
    assert np.allclose(side_nuisance(q), side_nuisance(p), atol=1e-3)
    assert np.allclose(network_difference([q], trunk), network_difference([p], trunk), atol=1e-2)


def _three_women():
    items = [prepare(f'IIR{n:04d}', fake_torso(warm_left=w, seed=n, shift=s))
             for n, w, s in ((5, 0.4, 0), (42, -0.3, 6), (7, 0.0, -4))]
    cohort = pd.DataFrame({'carcinoma': [True, False, True], 'age': [50, 61, 45],
                           'weight': [70.0, 82.0, 64.0], 'height': [165.0, 158.0, 170.0],
                           'listed_temp': [36.5, 36.8, 36.6]},
                          index=[p.woman for p in items])
    return items, cohort


def test_measure_all_shapes_and_order():
    items, cohort = _three_women()
    d = measure_all(items, cohort, build_trunk(False))
    assert isinstance(d, SideData) and d.women == [p.woman for p in items]
    assert d.carcinoma.tolist() == [True, False, True]
    assert d.hot.shape == (3,) and d.L.shape == d.R.shape == (3, 4)
    assert d.net.shape == (3, 256) and d.nuisance.shape == (3, 8) and d.shared.shape == (3, 7)
    assert np.allclose(d.hot, [breast_difference(p) for p in items])
    assert d.shared[:, 0].tolist() == [50, 61, 45] and d.shared[:, 6].tolist() == [5, 42, 7]


def test_measure_all_refuses_a_cohort_in_a_different_order():
    items, cohort = _three_women()
    with pytest.raises(ValueError, match='order'):
        measure_all(items, cohort.iloc[[1, 0, 2]], build_trunk(False))


def test_an_id_without_digits_is_refused():
    items, cohort = _three_women()
    items[0].woman = 'ABC'; cohort.index = [p.woman for p in items]
    with pytest.raises(ValueError, match='ABC'):
        measure_all(items, cohort, build_trunk(False))
