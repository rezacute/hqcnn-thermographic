import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from side_helpers import fake_torso
from side.measure import breast_difference
from side.prepare import breast_region, contact_sheet, mirror, prepare, prepare_and_check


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


@pytest.mark.parametrize('shift,width', [(0, 200), (1, 200), (7, 200), (20, 200), (0, 201), (1, 201), (-10, 201), (15, 201),
                                         (30, 201), (-41, 201), (19, 201)])
def test_preparing_a_flipped_picture_is_the_mirror_of_preparing_it(shift, width):
    t = fake_torso(warm_left=0.6, seed=2, shift=shift, width=width)
    p, q = mirror(prepare('W', t)), prepare('W', t[:, ::-1])
    assert np.allclose(p.temp, q.temp, atol=1e-4) and np.array_equal(p.mask, q.mask)
    assert p.mid_x == pytest.approx(q.mid_x, abs=1e-6)
    assert np.allclose(p.background, q.background, atol=1e-6)


def smooth_torso(first: int, last: int) -> np.ndarray:
    """Noise-free body of one temperature in columns first..last, with a soft outline."""
    t = np.full((240, 320), 22.0)
    t[10:, first:last + 1] = 33.0
    return gaussian_filter(t, 1.5)


@pytest.mark.parametrize('first,last,mid', [(60, 260, 160.5), (61, 261, 161.5), (50, 250, 150.5), (51, 251, 151.5),
                                            (40, 240, 140.5), (79, 279, 179.5), (60, 259, 160.0), (61, 260, 161.0),
                                            (39, 239, 139.5), (80, 280, 180.5)])
def test_a_symmetric_torso_has_no_difference_wherever_its_midline_falls(first, last, mid):
    p = prepare('W', smooth_torso(first, last))
    assert p.mid_x == mid and abs(breast_difference(p)) < 0.002


# ---- numbers for the label-blind check ----

def test_a_clean_picture_has_nothing_to_report():
    p, c = prepare_and_check('W', fake_torso(shift=6))
    assert (c.woman, c.mid_x, c.torso_columns, c.touches_edge, c.filled_pixels) == ('W', 166.0, 200, False, 0)
    q = prepare('W', fake_torso(shift=6))
    assert np.array_equal(p.temp, q.temp) and np.array_equal(p.mask, q.mask) and p.background == q.background


@pytest.mark.parametrize('columns', [slice(200, 206), slice(114, 120)])   # either breast
def test_background_filled_in_as_tissue_is_counted_in_picture_pixels(columns):
    t = fake_torso(); t[100:140, columns] = 22.0
    p, c = prepare_and_check('W', t)
    assert c.filled_pixels == 240 and breast_region(p).sum() == breast_region(prepare('W', fake_torso())).sum()


def test_one_filled_pixel_is_enough_and_pixels_outside_the_breast_region_do_not_count():
    t = fake_torso(); t[120, 200] = 22.0
    assert prepare_and_check('W', t)[1].filled_pixels == 1
    t = fake_torso(); t[30:40, 200:206] = 22.0; t[210:220, 200:206] = 22.0   # above and below the region
    assert prepare_and_check('W', t)[1].filled_pixels == 0


def test_an_open_gap_beside_the_torso_is_not_a_filled_hole():
    t = fake_torso(); t[100:140, 250:262] = 22.0
    assert prepare_and_check('W', t)[1].filled_pixels == 0


def test_edge_contact_and_width_are_reported_for_both_edges():
    for shift, touches in ((60, True), (-60, True), (59, False), (-59, False)):
        c = prepare_and_check('W', fake_torso(shift=shift))[1]
        assert c.touches_edge is touches and c.torso_columns == 200 and c.mid_x == 160 + shift
