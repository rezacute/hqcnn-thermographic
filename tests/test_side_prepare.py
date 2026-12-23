import numpy as np
import pytest

from side_helpers import fake_torso
from side.prepare import breast_region, contact_sheet, mirror, prepare


def test_centres_the_torso():
    p = prepare('W1', fake_torso(shift=20))
    assert p.temp.shape == (224, 224) and abs(p.mid_x - 180) <= 1.5
    assert breast_region(p).sum() > 5000


def test_mirror_twice_is_identity():
    p = prepare('W1', fake_torso(warm_left=1.0)); q = mirror(mirror(p))
    assert np.array_equal(p.temp, q.temp) and p.mid_x == q.mid_x and p.background == q.background


def test_torso_cut_off_by_the_edge_names_the_woman():
    with pytest.raises(ValueError, match='IIR0042'): prepare('IIR0042', fake_torso(shift=-110))


def test_contact_sheet_never_shows_a_diagnosis(tmp_path):
    paths = contact_sheet([prepare(f'W{i}', fake_torso(seed=i)) for i in range(13)], str(tmp_path))
    assert len(paths) == 2 and all('enign' not in q and 'alignant' not in q for q in paths)


def test_breast_region_is_the_same_for_a_picture_and_its_mirror():
    p = prepare('W1', fake_torso(warm_left=1.0, shift=10))
    assert np.array_equal(breast_region(p), breast_region(mirror(p)))


@pytest.mark.parametrize('shift,width', [(0, 200), (1, 200), (7, 200), (20, 200), (0, 201)])
def test_preparing_a_flipped_picture_is_the_mirror_of_preparing_it(shift, width):
    t = fake_torso(warm_left=0.6, seed=2, shift=shift, width=width)
    p, q = mirror(prepare('W', t)), prepare('W', t[:, ::-1])
    assert np.allclose(p.temp, q.temp, atol=1e-4) and np.array_equal(p.mask, q.mask)
    assert p.mid_x == pytest.approx(q.mid_x, abs=1e-6)
    assert np.allclose(p.background, q.background, atol=1e-6)
