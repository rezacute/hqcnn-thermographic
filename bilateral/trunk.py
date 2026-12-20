"""Frozen ResNet-18 trunk giving side-pure features on a 14x7 grid per half."""
from __future__ import annotations

import hashlib
import os
from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

MID = 112
BATCH = 32
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class CellFeatures(NamedTuple):
    fL: torch.Tensor  # [T,14,7,256]
    fR: torch.Tensor  # [T,14,7,256], right half mirrored so columns align with fL
    valid: torch.Tensor  # [T,14,7] bool


def split_halves(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return x[..., :MID], x[..., MID:].flip(-1)


def to_trunk_input(z: torch.Tensor) -> torch.Tensor:
    u = ((z + 2.5) / 5.0).clamp(0.0, 1.0).repeat(1, 3, 1, 1)
    mean = torch.tensor(_MEAN, dtype=u.dtype, device=u.device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, dtype=u.dtype, device=u.device).view(1, 3, 1, 1)
    return (u - mean) / std


def build_trunk(pretrained: bool = True) -> nn.Module:
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    r = torchvision.models.resnet18(weights=weights)
    trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
    trunk.eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    return trunk


def _half_features(half: torch.Tensor, trunk: nn.Module) -> torch.Tensor:
    f = trunk(to_trunk_input(half))
    f = F.avg_pool2d(f, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    return f.permute(0, 2, 3, 1).contiguous()


@torch.no_grad()
def cell_features(frames: torch.Tensor, masks: torch.Tensor, trunk: nn.Module,
                  device: str = 'cpu') -> CellFeatures:
    trunk = trunk.to(device).eval()
    frames = frames.to(device)
    masks = masks.to(device)
    left, right = split_halves(frames)
    mleft, mright = split_halves(masks.float())
    fL = _half_features(left, trunk)
    fR = _half_features(right, trunk)
    vL = F.avg_pool2d(mleft, 16) >= 0.5
    vR = F.avg_pool2d(mright, 16) >= 0.5
    valid = (vL & vR).squeeze(1)
    return CellFeatures(fL.cpu(), fR.cpu(), valid.cpu())


def _digest(t: torch.Tensor) -> str:
    """Exact sha256 of a tensor's dtype, shape and contents; unlike a float sum it does not
    depend on the torch thread count."""
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(('%s %s ' % (t.dtype, tuple(t.shape))).encode('utf-8'))
    h.update(t.numpy().tobytes())
    return h.hexdigest()


def _meta(exams, pretrained: bool, mask_only: bool) -> dict:
    """Settings and per-exam fingerprint that a saved feature file must match to be reused."""
    prints = [(e.patient_id, int(e.frames.shape[0]), _digest(e.frames), _digest(e.masks))
              for e in exams]
    return {'pretrained': bool(pretrained), 'mask_only': bool(mask_only), 'exams': prints}


def extract_all(exams, out_path: Optional[str], pretrained: bool = True,
                mask_only: bool = False) -> List[CellFeatures]:
    meta = _meta(exams, pretrained, mask_only)
    if out_path is not None and os.path.exists(out_path):
        try:
            saved = torch.load(out_path)
        except Exception:
            print('%s could not be read; recomputing it' % out_path, flush=True)
            saved = None
        if isinstance(saved, dict) and saved.get('meta') == meta and 'features' in saved:
            return [CellFeatures(*t) for t in saved['features']]
    trunk = build_trunk(pretrained)
    out: List[CellFeatures] = []
    for e in exams:
        src = e.masks.float() if mask_only else e.frames
        parts = [cell_features(src[i:i + BATCH], e.masks[i:i + BATCH], trunk)
                 for i in range(0, src.shape[0], BATCH)]
        out.append(CellFeatures(*(torch.cat(p, 0) for p in zip(*parts))))
    if out_path is not None:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = '%s.tmp%d' % (out_path, os.getpid())  # same directory, so os.replace is atomic
        torch.save({'meta': meta, 'features': [tuple(cf) for cf in out]}, tmp)
        os.replace(tmp, out_path)
    return out
