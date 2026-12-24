import numpy as np
import pytest

from side_helpers import fake_torso
from side.measure import breast_difference
from side.planted import acceptance, plant
from side.prepare import mirror, prepare


def test_planting_warms_the_named_breast_only():
    p = prepare('W', fake_torso(seed=5)); base = breast_difference(p)
    assert 0.2 < breast_difference(plant(p, True, .3)) - base < 0.31
    assert -0.31 < breast_difference(plant(p, False, .3)) - base < -0.2


def test_acceptance_fails_when_natural_differences_drown_the_signal():
    rng = np.random.default_rng(0); make = lambda sd: [prepare(f'W{i}', fake_torso(warm_left=rng.normal(0, sd), seed=i)) for i in range(60)]
    assert acceptance(make(.1), n_runs=1000)['passed'] is True and acceptance(make(3.0), n_runs=200)['passed'] is False


def test_planting_left_then_mirroring_equals_mirroring_then_planting_right():
    p = prepare('W', fake_torso(warm_left=0.4, seed=2))
    a = mirror(plant(p, True, .3)).temp
    b = plant(mirror(p), False, .3).temp
    assert np.abs(a.astype(np.float64) - b).max() < 1e-5


def test_plant_leaves_the_input_and_other_fields_alone():
    p = prepare('W', fake_torso(seed=1)); before = p.temp.copy()
    q = plant(p, True, .3)
    assert np.array_equal(p.temp, before) and q.mask is p.mask and q.mid_x == p.mid_x
    assert q.background == p.background and q.temp.shape == p.temp.shape


def test_acceptance_is_repeatable_for_the_same_seed():
    items = [prepare(f'W{i}', fake_torso(warm_left=np.random.default_rng(i).normal(0, .2), seed=i)) for i in range(40)]
    assert acceptance(items, n_runs=20, seed=3) == acceptance(items, n_runs=20, seed=3)


def test_acceptance_needs_enough_pictures():
    items = [prepare(f'W{i}', fake_torso(seed=i)) for i in range(34)]
    with pytest.raises(ValueError):
        acceptance(items, n_runs=2)
