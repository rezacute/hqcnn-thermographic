import numpy as np
import pytest
from scipy.ndimage import binary_fill_holes, gaussian_filter
from skimage.filters import threshold_otsu

from side import outline
from side.outline import body_mask, find_outline
from side_helpers import fake_body, fake_smooth_cool_side, fake_torso

FEW = 20   # pixels at the soft outline that may go either way


def otsu_mask(t):
    """The earlier rule, to show that a test picture is one it gets wrong."""
    return binary_fill_holes(t > threshold_otsu(t))


PICTURES = {
    'plain': lambda s: fake_torso(warm_left=0.6, seed=s, shift=7, width=201),
    'cool breast': lambda s: fake_body(cool=(0.0, 5.0), seed=s)[0],
    'chair and drift': lambda s: fake_body(cool=(4.0, 5.0), drift=2.0, chair=True, seed=s)[0],
    'smooth cool side': lambda s: fake_smooth_cool_side(seed=s)[0],
}


@pytest.mark.parametrize('name', PICTURES)
def test_the_outline_of_a_flipped_picture_is_the_flipped_outline(name):
    for seed in range(5):
        t = PICTURES[name](seed)
        a, b = find_outline(t), find_outline(t[:, ::-1])
        assert np.array_equal(a.mask, b.mask[:, ::-1]) and np.array_equal(a.wall, b.wall[:, ::-1])


@pytest.mark.parametrize('name', PICTURES)
def test_warming_the_whole_picture_leaves_the_outline_alone(name):
    for seed in range(5):
        t = PICTURES[name](seed)
        a, b = find_outline(t), find_outline(t + 2.0)
        assert np.array_equal(a.mask, b.mask) and np.allclose(a.wall + 2.0, b.wall, atol=1e-6)


@pytest.mark.parametrize('cool', [(5.0, 0.0), (0.0, 5.0), (5.0, 5.0), (0.0, 6.0)])
def test_a_breast_nearly_as_cool_as_the_wall_is_kept(cool):
    t, body = fake_body(cool=cool)
    m = body_mask(t)
    assert (body & ~m).sum() < FEW and (m & ~body).sum() < FEW
    assert (body & ~otsu_mask(t)).sum() > 1000


@pytest.mark.parametrize('kwargs', [dict(chair=True), dict(drift=2.0), dict(drift=-2.0), dict(drift=3.0, chair=True)])
def test_a_cooler_chair_and_an_uneven_wall_stay_out(kwargs):
    t, body = fake_body(**kwargs)
    m = body_mask(t)
    assert (body & ~m).sum() < FEW and (m & ~body).sum() < FEW


def test_the_wall_temperature_follows_an_uneven_wall():
    t, body = fake_body(cool=(5.0, 5.0), drift=2.0)
    beside = ~body; beside[:20] = False   # the strip above the body is only a few pixels high and blurred
    assert np.abs(find_outline(t).wall - (26.0 + 2.0 * (np.arange(320) - 159.5) / 320))[beside].max() < 0.2


@pytest.mark.parametrize('side', ['left', 'right'])
def test_warming_one_breast_a_little_hardly_moves_the_outline(side):
    t, body = fake_body(cool=(5.0, 5.0))
    half = np.zeros(t.shape); half[:, 160:] = 0.3
    warm = gaussian_filter(half if side == 'right' else half[:, ::-1], 5) * gaussian_filter(body.astype(float), 1)
    assert (body_mask(t + warm) != body_mask(t)).sum() <= 5
    assert (otsu_mask(t + warm) != otsu_mask(t)).sum() > 100   # the earlier rule let the warmed side grow


def test_smooth_cool_skin_at_the_picture_edge_is_not_taken_for_the_wall(monkeypatch):
    t, body = fake_smooth_cool_side()
    found = find_outline(t)
    assert (body ^ found.mask).sum() < FEW and np.abs(found.wall[~body] - 26.0).max() < 0.2
    monkeypatch.setattr(outline, 'SOFT_RIM_GRADIENT', 0.0)   # without the guard a large part of the skin is lost
    assert (body & ~body_mask(t)).sum() > 10_000


def test_small_gaps_are_filled_and_large_pockets_of_wall_stay_open():
    t = fake_torso(); t[100:110, 200:210] = 22.0
    assert body_mask(t)[100:110, 200:210].all()
    t = fake_torso(); t[60:90, 100:130] = 22.0
    assert not body_mask(t)[62:88, 102:128].any()


@pytest.mark.parametrize('t, message', [
    (np.full((240, 320), 22.0), 'no body found'),
    (np.where(np.mgrid[:240, :320][1] < 160, 22.0, 33.0), 'no wall found'),   # nothing between two exact values
])
def test_a_picture_without_a_wall_or_a_body_says_what_is_missing(t, message):
    with pytest.raises(ValueError, match=message): body_mask(t)


def test_the_input_picture_is_not_changed():
    t = fake_torso(); before = t.copy(); body_mask(t)
    assert np.array_equal(t, before)
