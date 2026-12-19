import torch

from bilateral.comparators import (
    apply_reduction, asym_full, fit_reduction, harmonic_set, pair_classical,
    pair_fourier, pair_fourier_full, uni_full,
)


def _cells(M=500, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(M, 256, generator=g), torch.rand(M, 256, generator=g)

def test_every_arm_ignores_which_side_is_left():
    fL, fR = _cells(); red = fit_reduction(fL, fR); aL, aR = apply_reduction(red, fL, fR)
    assert torch.allclose(asym_full(fL, fR), asym_full(fR, fL))
    assert torch.allclose(uni_full(fL, fR), uni_full(fR, fL))
    for arm in (pair_classical, pair_fourier_full, lambda a, b: pair_fourier(a, b, draw=0)):
        assert torch.allclose(arm(aL, aR), arm(aR, aL), atol=1e-5)

def test_reduction_is_side_symmetric():
    fL, fR = _cells(); r1, r2 = fit_reduction(fL, fR), fit_reduction(fR, fL)
    assert torch.allclose(r1.basis, r2.basis, atol=1e-5) and torch.allclose(r1.d_rms, r2.d_rms, atol=1e-5)
    aL, aR = apply_reduction(r1, fL, fR); bL, bR = apply_reduction(r1, fR, fL)
    assert torch.allclose(aL, bR, atol=1e-5) and torch.allclose(aR, bL, atol=1e-5)

def test_inputs_are_balanced_between_common_and_difference():
    fL, fR = _cells(); aL, aR = apply_reduction(fit_reduction(fL, fR), fL, fR)
    assert aL.shape == (500, 8)
    assert torch.allclose(((aL - aR) / 2 ** 0.5).pow(2).mean(0).sqrt(), torch.ones(8), atol=1e-4)
    assert torch.allclose(((aL + aR) / 2 ** 0.5).std(0, unbiased=False), torch.ones(8), atol=1e-4)

def test_identical_sides_do_not_produce_nan():
    fL, _ = _cells(); aL, aR = apply_reduction(fit_reduction(fL, fL), fL, fL)
    assert torch.isfinite(aL).all() and torch.allclose(aL, aR)

def test_fourier_sets():
    fL, fR = _cells(); aL, aR = apply_reduction(fit_reduction(fL, fR), fL, fR)
    assert len(harmonic_set()) == 44
    assert pair_fourier_full(aL, aR).shape == (500, 352) and pair_classical(aL, aR).shape == (500, 32)
    assert torch.equal(pair_fourier(aL, aR, 0), pair_fourier(aL, aR, 0))
    assert not torch.equal(pair_fourier(aL, aR, 0), pair_fourier(aL, aR, 1))

def test_harmonics_are_nonzero_and_pairwise_distinct():
    g = torch.Generator().manual_seed(1)
    a = torch.randn(2000, 1, generator=g) * 2, torch.randn(2000, 1, generator=g) * 2
    cols = pair_fourier_full(a[0].expand(-1, 8), a[1].expand(-1, 8))[:, ::8]  # component 0 of each harmonic
    assert cols.shape == (2000, 44)
    assert (cols.abs().amax(0) > 1e-3).all()
    corr = torch.corrcoef(cols.T).abs() - torch.eye(44)
    assert corr.max() < 0.999
