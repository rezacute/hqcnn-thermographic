"""Decode one FLIR camera JPEG into a grid of temperatures in degrees Celsius."""
from __future__ import annotations

import os
import struct
from typing import Dict, List, Tuple

import numpy as np

WIDTH, HEIGHT = 320, 240


def _flir_segments(data: bytes) -> List[bytes]:
    """Payloads of every FF E1 segment that starts with FLIR\\0, in file order."""
    out: List[bytes] = []
    if data[:2] != b'\xff\xd8':
        raise ValueError('not a JPEG')
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            raise ValueError('bad JPEG marker')
        marker = data[pos + 1]
        if marker == 0xFF:
            pos += 1
            continue
        if marker == 0xDA or marker == 0xD9:
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            pos += 2
            continue
        length = struct.unpack('>H', data[pos + 2:pos + 4])[0]
        payload = data[pos + 4:pos + 2 + length]
        if marker == 0xE1 and payload[:5] == b'FLIR\x00':
            out.append(payload)
        pos += 2 + length
    return out


def _join_block(data: bytes) -> bytes:
    parts: Dict[int, bytes] = {}
    last = -1
    for p in _flir_segments(data):
        if len(p) < 8:
            raise ValueError('short FLIR segment')
        parts[p[6]] = p[8:]
        last = max(last, p[7])
    if not parts:
        raise ValueError('no FLIR thermal data')
    missing = [i for i in range(last + 1) if i not in parts]
    if missing:
        raise ValueError('FLIR segment(s) %s missing' % missing)
    return b''.join(parts[i] for i in range(last + 1))


def _entries(block: bytes) -> Dict[int, Tuple[int, int]]:
    if block[:3] != b'FFF':
        raise ValueError('thermal block does not start with FFF')
    version = struct.unpack('>I', block[0x14:0x18])[0]
    e = '>' if 100 <= version <= 199 else '<'
    dir_off, count = struct.unpack(e + 'II', block[0x18:0x20])
    found: Dict[int, Tuple[int, int]] = {}
    for i in range(count):
        ent = block[dir_off + 32 * i:dir_off + 32 * (i + 1)]
        if len(ent) < 32:
            raise ValueError('thermal directory cut off')
        typ = struct.unpack(e + 'H', ent[0:2])[0]
        off, ln = struct.unpack(e + 'II', ent[12:16] + ent[16:20])
        found.setdefault(typ, (off, ln))
    return found


def _decode(data: bytes) -> np.ndarray:
    block = _join_block(data)
    ent = _entries(block)
    if 1 not in ent or 0x20 not in ent:
        raise ValueError('raw data or camera info entry missing')
    off, ln = ent[1]
    raw_blob = block[off:off + ln]
    if len(raw_blob) < 32 or ln < 32:
        raise ValueError('raw data cut off')
    w, h = struct.unpack('<HH', raw_blob[2:6])
    if (w, h) != (WIDTH, HEIGHT):
        raise ValueError('raw size %dx%d, expected 320x240' % (w, h))
    if len(raw_blob) - 32 != WIDTH * HEIGHT * 2:
        raise ValueError('raw data is cut off or compressed')
    raw = np.frombuffer(raw_blob, dtype='<u2', offset=32).astype(np.float64).reshape(HEIGHT, WIDTH)
    off, ln = ent[0x20]
    cam = block[off:off + ln]
    if len(cam) < 0x310:
        raise ValueError('camera info cut off')
    emis, refl = struct.unpack('<ff', cam[0x20:0x20 + 4] + cam[0x28:0x28 + 4])
    r1, b, f = struct.unpack('<fff', cam[0x58:0x64])
    o = struct.unpack('<i', cam[0x308:0x30C])[0]
    r2 = struct.unpack('<f', cam[0x30C:0x310])[0]
    r1, r2, b, f, emis, refl = (float(x) for x in (r1, r2, b, f, emis, refl))
    for name, val in (('emissivity', emis), ('reflected temperature', refl),
                      ('R1', r1), ('R2', r2), ('B', b), ('F', f)):
        if not (np.isfinite(val) and val > 0):
            raise ValueError('bad %s in camera info: %r' % (name, val))
    if emis > 1:
        raise ValueError('bad emissivity in camera info: %r' % emis)

    def planck(kelvin):
        return r1 / (r2 * (np.exp(b / kelvin) - f)) - o

    with np.errstate(all='ignore'):
        obj = (raw - (1 - emis) * planck(refl)) / emis
        celsius = b / np.log(r1 / (r2 * (obj + o)) + f) - 273.15
    if not np.all(np.isfinite(celsius)):
        raise ValueError('non-finite temperatures')
    return celsius


def decode_flir_jpeg(path: str) -> np.ndarray:
    """Temperatures in degrees C, shape (240, 320); ValueError naming the file if unreadable."""
    try:
        with open(path, 'rb') as fh:
            data = fh.read()
        return _decode(data)
    except (ValueError, struct.error, IndexError, OSError) as exc:
        raise ValueError('%s: cannot decode thermal data (%s)' % (os.path.basename(path), exc))
