"""Synthetic pictures and camera files for the side tests."""
from __future__ import annotations

import io
import struct
from typing import Optional

import numpy as np
from PIL import Image

R1, R2, B, F, O = 16556.0, 0.0460, 1428.0, 1.0, -7340
EMISSIVITY, REFLECTED_K = 0.95, 293.15
SEG_DATA = 65000 - 8  # thermal bytes per APP1 segment (payload is at most 65,000 bytes)


def fake_torso(warm_left: float = 0.0, seed: int = 0, shift: int = 0, width: int = 200) -> np.ndarray:
    t = np.full((240, 320), 22.0)
    lo, hi = max(60 + shift, 0), min(60 + shift + width, 320)
    t[10:240, lo:hi] = 33.0
    t = t + np.random.default_rng(seed).normal(0.0, 0.05, t.shape)
    c = 160 + shift
    torso = np.zeros((240, 320), bool)
    torso[10:240, lo:hi] = True
    right = np.zeros((240, 320), bool)
    right[:, c + 1:] = True
    t[torso & right] += warm_left
    return t


def _planck(kelvin):
    return R1 / (R2 * (np.exp(B / kelvin) - F)) - O


def _thermal_block(temp_c: np.ndarray, emissivity: float = EMISSIVITY,
                   camera_info: Optional[bytes] = None) -> bytes:
    obj = _planck(temp_c + 273.15)
    raw = obj * emissivity + (1 - emissivity) * _planck(REFLECTED_K)
    raw = np.rint(raw).astype('<u2')
    raw_blob = struct.pack('<HHH', 0x0002, 320, 240) + bytes(26) + raw.tobytes()
    cam = bytearray(0x320)
    struct.pack_into('<f', cam, 0x20, emissivity)
    struct.pack_into('<f', cam, 0x28, REFLECTED_K)
    struct.pack_into('<fff', cam, 0x58, R1, B, F)
    struct.pack_into('<i', cam, 0x308, O)
    struct.pack_into('<f', cam, 0x30C, R2)
    if camera_info is not None:
        cam = bytearray(camera_info)
    dir_off, n = 0x40, 2
    raw_off = dir_off + 32 * n
    cam_off = raw_off + len(raw_blob)
    head = bytearray(dir_off)
    head[0:4] = b'FFF\x00'
    struct.pack_into('>I', head, 0x14, 130)
    struct.pack_into('>II', head, 0x18, dir_off, n)
    ents = b''
    for typ, off, ln in ((1, raw_off, len(raw_blob)), (0x20, cam_off, len(cam))):
        e = bytearray(32)
        struct.pack_into('>H', e, 0, typ)
        struct.pack_into('>II', e, 12, off, ln)
        ents += bytes(e)
    return bytes(head) + ents + raw_blob + bytes(cam)


def _segments(block: bytes):
    chunks = [block[i:i + SEG_DATA] for i in range(0, len(block), SEG_DATA)]
    segs = []
    for i, ch in enumerate(chunks):
        payload = b'FLIR\x00\x01' + bytes([i, len(chunks) - 1]) + ch
        segs.append(b'\xff\xe1' + struct.pack('>H', len(payload) + 2) + payload)
    return segs


def write_flir_jpeg(path: str, temp_c: np.ndarray, emissivity: float = EMISSIVITY,
                    camera_info: Optional[bytes] = None) -> None:
    buf = io.BytesIO()
    Image.new('L', (32, 24), 128).save(buf, 'JPEG')
    jpg = buf.getvalue()
    with open(path, 'wb') as fh:
        fh.write(jpg[:2] + b''.join(_segments(_thermal_block(temp_c, emissivity, camera_info))) + jpg[2:])


def drop_last_flir_segment(path: str) -> None:
    with open(path, 'rb') as fh:
        data = fh.read()
    pos, last = 2, None
    while data[pos + 1] == 0xE1:
        n = struct.unpack('>H', data[pos + 2:pos + 4])[0]
        if data[pos + 4:pos + 9] == b'FLIR\x00':
            last = (pos, pos + 2 + n)
        pos += 2 + n
    with open(path, 'wb') as fh:
        fh.write(data[:last[0]] + data[last[1]:])


def _planted_arrays(y: np.ndarray, effect: float, rng: np.random.Generator):
    """L, R [n,4] and net [n,256]; `effect` is added to the affected side (y=1: left)."""
    n = len(y)
    base = rng.normal(size=(n, 4))
    L = base + rng.normal(size=(n, 4)) + effect * y[:, None]
    R = base + rng.normal(size=(n, 4)) + effect * (1 - y)[:, None]
    net = rng.normal(size=(n, 256)) + 0.3 * effect * (2 * y[:, None] - 1)
    return L, R, net


def planted_pairs(n_train: int, n_test: int, seed: int = 0):
    """(train Pairs, test Pairs, y_train) with `effect` 1.0 on the affected side."""
    from side.learned import Pairs
    rng = np.random.default_rng(seed)
    y_train = rng.permutation(np.arange(n_train) % 2)
    y_test = rng.permutation(np.arange(n_test) % 2)
    L, R, net = _planted_arrays(y_train, 1.0, rng)
    Lt, Rt, nett = _planted_arrays(y_test, 1.0, rng)
    return Pairs(L, R, net), Pairs(Lt, Rt, nett), y_train


def planted_side_data(effect: float, seed: int = 0):
    """(SideData, y) with the real cohort's counts and `effect` in every feature set."""
    from side.measure import SideData
    rng = np.random.default_rng(seed)
    carcinoma = np.array([True] * 35 + [False] * 82)
    y = np.array([1] * 17 + [0] * 18 + [1] * 48 + [0] * 34)
    order = rng.permutation(117)
    carcinoma, y = carcinoma[order], y[order]
    L, R, net = _planted_arrays(y, effect, rng)
    data = SideData(women=['W%d' % (i + 1) for i in range(117)], carcinoma=carcinoma,
                    hot=(L - R).mean(axis=1), L=L, R=R, net=net,
                    nuisance=rng.normal(size=(117, 8)), shared=rng.normal(size=(117, 7)))
    return data, y
