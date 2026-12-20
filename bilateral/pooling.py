"""Differentiable pooling of one exam's per-cell values into one vector."""
from __future__ import annotations

from typing import List

import torch

TOP_K = 3  # cells averaged per channel and frame; the runner hashes this value


def pool_exam(cells: torch.Tensor, valid: torch.Tensor, top_k: int = TOP_K) -> torch.Tensor:
    """Mean over frames of the per-channel mean of the top_k largest valid cells.

    Frames without a valid cell are skipped. Raises ValueError if no frame has one.
    """
    per_frame = []
    for frame_cells, frame_valid in zip(cells, valid):
        chosen = frame_cells[frame_valid]  # [n_valid, C]; boolean indexing keeps gradients clean
        if chosen.shape[0] == 0:
            continue
        k = min(top_k, chosen.shape[0])
        per_frame.append(chosen.topk(k, dim=0).values.mean(dim=0))
    if not per_frame:
        raise ValueError('exam has no valid cell in any frame')
    return torch.stack(per_frame).mean(dim=0)


def pool_exams(cells: List[torch.Tensor], valid: List[torch.Tensor], patient_ids: List[str]) -> torch.Tensor:
    """Stack pool_exam over exams; an exam without valid cells is named by patient id."""
    pooled = []
    for c, v, pid in zip(cells, valid, patient_ids):
        try:
            pooled.append(pool_exam(c, v))
        except ValueError as exc:
            raise ValueError('patient %s: %s' % (pid, exc)) from exc
    return torch.stack(pooled)
