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
