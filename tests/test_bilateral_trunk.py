import os

import torch

from bilateral.trunk import build_trunk, cell_features, extract_all
from bilateral_helpers import fake_exams


def test_shapes_and_frozen():
    trunk = build_trunk(pretrained=False)
    assert sum(p.numel() for p in trunk.parameters() if p.requires_grad) == 0
    cf = cell_features(torch.randn(2, 1, 224, 224), torch.ones(2, 1, 224, 224, dtype=torch.bool), trunk)
    assert cf.fL.shape == cf.fR.shape == (2, 14, 7, 256) and cf.valid.shape == (2, 14, 7)


def test_mirroring_the_frame_exchanges_the_sides():
    trunk = build_trunk(pretrained=False)
    x = torch.randn(2, 1, 224, 224)
    m = torch.rand(2, 1, 224, 224) > 0.3
    a = cell_features(x, m, trunk)
    b = cell_features(x.flip(-1), m.flip(-1), trunk)
    assert torch.allclose(a.fL, b.fR, atol=1e-5) and torch.allclose(a.fR, b.fL, atol=1e-5)
    assert torch.equal(a.valid, b.valid)


def test_cell_invalid_when_mirror_side_is_background():
    m = torch.ones(1, 1, 224, 224, dtype=torch.bool); m[..., 112:] = False
    assert not cell_features(torch.randn(1, 1, 224, 224), m, build_trunk(False)).valid.any()


def test_extract_all_without_path_returns_features_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exams = fake_exams(1, 1, T=2)
    out = extract_all(exams, None, pretrained=False)
    assert len(out) == 2
    for cf in out:
        assert cf.fL.shape == cf.fR.shape == (2, 14, 7, 256) and cf.valid.shape == (2, 14, 7)
    assert list(tmp_path.iterdir()) == []


def test_extract_all_saves_and_reloads(tmp_path):
    path = str(tmp_path / 'sub' / 'dir' / 'f.pt')
    exams = fake_exams(1, 1, T=2)
    first = extract_all(exams, path, pretrained=False)
    assert os.path.exists(path)
    second = extract_all(exams, path, pretrained=False)
    assert len(first) == len(second) == 2
    for a, b in zip(first, second):
        assert torch.equal(a.fL, b.fL) and torch.equal(a.fR, b.fR) and torch.equal(a.valid, b.valid)


def test_extract_all_mask_only_differs():
    exams = fake_exams(1, 0, T=2)
    exams[0].masks[..., :60, :] = False
    a = extract_all(exams, None, pretrained=False)[0]
    b = extract_all(exams, None, pretrained=False, mask_only=True)[0]
    assert not torch.allclose(a.fL, b.fL)


def _seeded_extract(*args, **kw):
    """Untrained trunks are randomly initialised, so seed before each call to compare runs."""
    torch.manual_seed(0)
    return extract_all(*args, **kw)


def test_extract_all_does_not_reuse_file_for_other_mask_only(tmp_path):
    path = str(tmp_path / 'f.pt')
    exams = fake_exams(1, 1, T=2)
    _seeded_extract(exams, path, pretrained=False)
    got = _seeded_extract(exams, path, pretrained=False, mask_only=True)
    fresh = _seeded_extract(exams, None, pretrained=False, mask_only=True)
    for a, b in zip(got, fresh):
        assert torch.equal(a.fL, b.fL)
    # the file was overwritten, so a second mask_only call loads it unchanged
    again = _seeded_extract(exams, path, pretrained=False, mask_only=True)
    for a, b in zip(again, fresh):
        assert torch.equal(a.fL, b.fL)
    saved = torch.load(path)
    assert saved['meta']['mask_only'] is True


def test_extract_all_does_not_reuse_file_for_other_exams(tmp_path):
    path = str(tmp_path / 'f.pt')
    _seeded_extract(fake_exams(2, 2, seed=0), path, pretrained=False)
    second = fake_exams(2, 2, seed=1)
    got = _seeded_extract(second, path, pretrained=False)
    fresh = _seeded_extract(second, None, pretrained=False)
    for a, b in zip(got, fresh):
        assert torch.equal(a.fL, b.fL) and torch.equal(a.fR, b.fR)


def test_extract_all_loads_when_meta_matches(tmp_path):
    path = str(tmp_path / 'f.pt')
    exams = fake_exams(1, 1, T=2)
    _seeded_extract(exams, path, pretrained=False)
    saved = torch.load(path)
    saved['features'] = [(torch.full_like(f[0], 7.0), f[1], f[2]) for f in saved['features']]
    torch.save(saved, path)
    got = _seeded_extract(exams, path, pretrained=False)
    assert all(bool((cf.fL == 7.0).all()) for cf in got)
