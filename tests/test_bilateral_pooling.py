import inspect

import pytest
import torch

from bilateral.pooling import TOP_K, pool_exam, pool_exams


def test_top_k_constant_is_the_pooling_default():
    assert TOP_K == 3 and inspect.signature(pool_exam).parameters['top_k'].default == TOP_K


def _grid(values, valid_flags):
    cells = torch.zeros(1, 14, 7, 1); valid = torch.zeros(1, 14, 7, dtype=torch.bool)
    for i, (v, ok) in enumerate(zip(values, valid_flags)):
        cells[0, 0, i, 0] = v; valid[0, 0, i] = ok
    return cells, valid


def test_mean_of_top_three_valid_cells():
    cells, valid = _grid([1, 2, 3, 4, 5, 100], [1, 1, 1, 1, 1, 0])
    assert pool_exam(cells, valid).item() == pytest.approx(4.0)


def test_uses_fewer_cells_when_fewer_are_valid():
    cells, valid = _grid([2, 6], [1, 1])
    assert pool_exam(cells, valid).item() == pytest.approx(4.0)


def test_frames_without_valid_cells_are_skipped():
    cells, valid = _grid([3, 3, 3], [1, 1, 1])
    cells = torch.cat([cells, torch.full_like(cells, 99.0)]); valid = torch.cat([valid, torch.zeros_like(valid)])
    assert pool_exam(cells, valid).item() == pytest.approx(3.0)


def test_exam_without_valid_cells_names_the_patient():
    cells, valid = _grid([1], [0])
    with pytest.raises(ValueError, match='NORM_42_PAC_60'):
        pool_exams([cells], [valid], ['NORM_42_PAC_60'])


def test_gradient_is_finite_when_one_frame_has_no_valid_cell():
    cells, valid = _grid([3, 3, 3], [1, 1, 1])
    cells = torch.cat([cells, torch.full_like(cells, 99.0)]); valid = torch.cat([valid, torch.zeros_like(valid)])
    cells.requires_grad_(True)
    out = pool_exam(cells, valid)
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert torch.isfinite(cells.grad).all()
    assert cells.grad[0, 0, :3].sum().item() == pytest.approx(1.0)
    assert cells.grad[1].abs().sum().item() == 0.0


def test_channels_pool_independently():
    cells = torch.zeros(1, 14, 7, 2); valid = torch.zeros(1, 14, 7, dtype=torch.bool)
    valid[0, 0, :4] = True
    cells[0, 0, :4, 0] = torch.tensor([1., 2., 3., 4.])
    cells[0, 0, :4, 1] = torch.tensor([4., 3., 2., 1.])
    assert pool_exam(cells, valid).tolist() == pytest.approx([3.0, 3.0])
    cells[0, 0, :4, 1] = torch.tensor([10., 0., 0., 5.])
    assert pool_exam(cells, valid).tolist() == pytest.approx([3.0, 5.0])
