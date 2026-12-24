"""Synthetic pictures and camera files for the side tests."""
from __future__ import annotations

import io
import struct
from typing import Optional

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

R1, R2, B, F, O = 16556.0, 0.0460, 1428.0, 1.0, -7340
EMISSIVITY, REFLECTED_K = 0.95, 293.15
SEG_DATA = 65000 - 8  # thermal bytes per APP1 segment (payload is at most 65,000 bytes)


def fake_torso(warm_left: float = 0.0, seed: int = 0, shift: int = 0, width: int = 200) -> np.ndarray:
    """Warm body in front of a cooler wall, with the slightly soft outline a real lens gives."""
    t = np.full((240, 320), 22.0)
    lo, hi = max(60 + shift, 0), min(60 + shift + width, 320)
    t[10:240, lo:hi] = 33.0
    t[10:240, max(lo, 161 + shift):hi] += warm_left
    t = gaussian_filter(t, 1.0, mode='nearest')
    return t + np.random.default_rng(seed).normal(0.0, 0.05, t.shape)


def fake_body(cool=(0.0, 0.0), drift: float = 0.0, chair: bool = False, seed: int = 0):
    """(picture, true body) with breasts that reach past the torso, in front of a wall at 26 C.

    `cool`: degrees by which the outer side of the (picture-left, picture-right) breast is cooler than
    the skin at 33 C, with soft shading. `drift`: wall temperature change from the left to the right
    picture edge. `chair`: an object cooler than the wall beside the body, lower right."""
    y, x = np.mgrid[:240, :320]
    body = ((x - 159.5) / 115) ** 2 + ((y - 140) / 55) ** 2 <= 1
    body[10:, 70:250] = True
    skin = np.full((240, 320), 33.0)
    for amount, centre in zip(cool, (60, 259)):
        skin -= amount * np.exp(-(((x - centre) / 32) ** 2 + ((y - 140) / 30) ** 2) ** 2)
    wall = 26.0 + drift * (x - 159.5) / 320
    if chair:
        wall[151:, 250:] = 23.0
    t = gaussian_filter(np.where(body, skin, wall), 1.0, mode='nearest')
    return t + np.random.default_rng(seed).normal(0.0, 0.05, t.shape), body


def fake_smooth_cool_side(seed: int = 0):
    """(picture, true body): smooth cool skin that reaches the right picture edge and covers a large
    area, 2 C warmer than the wall. Only soft shading parts it from the warm skin."""
    y, x = np.mgrid[:240, :320]
    body = (y >= 60) & (x >= 50)
    skin = np.maximum(31.0 - 0.13 * np.clip(x - 215, 0, None), 28.08)
    t = gaussian_filter(np.where(body, skin, 26.0), 1.0, mode='nearest')
    return t + np.random.default_rng(seed).normal(0.0, 0.05, t.shape), body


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


# ---- label spreadsheet and lock fixtures -------------------------------------------------------

def make_xlsx(tmp_path, edit=None, swap_one_cancer: bool = False) -> str:
    """Invented spreadsheet with the real columns and counts (17/18 carcinoma, 48/34 benign, 2 two-sided)."""
    import openpyxl
    roles = (['cl'] * 17 + ['cr'] * 18 + ['bl'] * 48 + ['br'] * 34 + ['bb'] * 2)
    rng = np.random.default_rng(1234)
    rng.shuffle(roles)
    k = roles.index('bl') if roles[6] != 'bl' else 6
    roles[6], roles[k] = roles[k], roles[6]      # IIR0007 is a benign woman with the left breast affected
    if swap_one_cancer:
        roles[roles.index('cl')] = 'cr'
    code = {'cl': ('PM', 'N'), 'cr': ('N', 'PM'), 'bl': ('PB', 'N'), 'br': ('N', 'PB'), 'bb': ('PB', 'PB')}
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(['Image', 'Left', 'Right', 'Weight (Kg)', 'Height(cm)', 'Temp(°C)', 'Age(years)', None, None, None])
    for i, role in enumerate(roles):
        left, right = code[role]
        ws.append([f'IIR{i + 1:04d}', left, right, float(rng.integers(45, 95)), float(rng.integers(150, 180)),
                   round(float(rng.uniform(35.5, 37.5)), 1), float(rng.integers(25, 75)), None, None, None])
    for r, text in enumerate(['legend one', 'legend two', 'legend three'], start=2):
        ws.cell(row=r, column=10, value=text)
    header = [c.value for c in ws[1]]
    ids = {ws.cell(row=r, column=1).value: r for r in range(2, ws.max_row + 1)}
    for (woman, col), value in (edit or {}).items():
        ws.cell(row=ids[woman], column=header.index(col) + 1).value = value
    path = str(tmp_path / 'Diagnostics_fake.xlsx')
    wb.save(path)
    return path


class LockedRepo:
    """A small git repository whose lock is written, committed, tagged and pushed to a bare local origin."""

    def __init__(self, root):
        import subprocess
        from pathlib import Path
        from side.lock import LOCK_FILE, LOCK_TAG, write_lock
        self._sp, self.tag = subprocess, LOCK_TAG
        root = Path(root)
        self.repo, self.origin, data = root / 'work', root / 'origin.git', root / 'data'
        for d in (self.repo / 'side', self.repo / 'bilateral', data):
            d.mkdir(parents=True)
        self.git('init', '-q', '--bare', str(self.origin), cwd=root)
        self.git('init', '-q', cwd=self.repo)
        for k, v in (('user.name', 'Test'), ('user.email', 'test@example.com'),
                     ('commit.gpgsign', 'false'), ('tag.gpgsign', 'false')):
            self.git('config', k, v)
        self.git('remote', 'add', 'origin', str(self.origin))
        (self.repo / 'side' / '__init__.py').write_text('')
        (self.repo / 'side' / 'dummy.py').write_text('X = 1\n')
        (self.repo / 'bilateral' / 'dummy.py').write_text('Y = 2\n')
        (self.repo / 'run_side.py').write_text('print("run")\n')
        self.pictures = []
        for i in range(3):
            p = data / f'P{i}_anterior.jpg'
            p.write_bytes(bytes([i]) * 50)
            self.pictures.append(str(p))
        self.xlsx = make_xlsx(data)
        self.weights = str(data / 'w.pth')
        Path(self.weights).write_bytes(b'weights')
        write_lock(self.pictures, self.xlsx, self.weights, out=str(self.repo / LOCK_FILE))
        self.git('add', '-A')
        self.git('commit', '-q', '-m', 'lock')
        self.git('tag', '-a', LOCK_TAG, '-m', 'lock')
        self.git('push', '-q', 'origin', 'HEAD', LOCK_TAG)
        self.head = self.git('rev-parse', 'HEAD').strip()
        self.args = dict(repo=str(self.repo), pictures=self.pictures, xlsx=self.xlsx, weights=self.weights)

    def git(self, *args, cwd=None) -> str:
        r = self._sp.run(['git', *args], cwd=str(cwd or self.repo), capture_output=True, text=True, check=True)
        return r.stdout

    def apply(self, damage: str) -> None:
        import json
        from pathlib import Path
        from side.lock import LOCK_FILE
        if damage == 'edit_code':
            with open(self.repo / 'side' / 'dummy.py', 'a') as f:
                f.write('X = 2\n')
        elif damage == 'untracked_py':
            (self.repo / 'sneaky.py').write_text('Z = 3\n')
        elif damage == 'edit_picture':
            with open(self.pictures[0], 'ab') as f:
                f.write(b'x')
        elif damage == 'edit_xlsx':
            with open(self.xlsx, 'ab') as f:
                f.write(b'x')
        elif damage == 'edit_weights':
            with open(self.weights, 'ab') as f:
                f.write(b'x')
        elif damage == 'unpushed_tag':
            self.git('tag', '-d', self.tag, cwd=self.origin)
        elif damage == 'unreachable_origin':
            self.git('remote', 'set-url', 'origin', str(self.origin) + '-gone')
        elif damage == 'ignored_py':
            (self.repo / '.gitignore').write_text('ignored_*.py\n__pycache__/\n')
            (self.repo / 'side' / 'ignored_x.py').write_text('Z = 3\n')
        elif damage == 'unicode_untracked':
            (self.repo / 'modé.py').write_text('Z = 3\n')
        elif damage == 'unicode_ignored':
            (self.repo / '.gitignore').write_text('*.py[cod]\nignored_*.py\nmod*.py\n!run_side.py\n__pycache__/\n')
            (self.repo / 'side' / 'modé.py').write_text('Z = 3\n')
        elif damage == 'unicode_assume_unchanged':
            (self.repo / 'side' / 'modé.py').write_text('Z = 3\n')
            self.git('add', 'side/modé.py'); self.git('commit', '-q', '-m', 'unicode')
            self.git('tag', '-f', self.tag, '-m', 'lock'); self.git('push', '-q', '-f', 'origin', self.tag)
            self.git('update-index', '--assume-unchanged', 'side/modé.py')
        elif damage == 'pycache_py':
            (self.repo / '.gitignore').write_text('__pycache__/\n')
            (self.repo / 'side' / '__pycache__').mkdir()
            (self.repo / 'side' / '__pycache__' / 'junk.py').write_text('Z = 3\n')
        elif damage == 'assume_unchanged':
            self.git('update-index', '--assume-unchanged', 'side/dummy.py')
            (self.repo / 'side' / 'dummy.py').write_text('X = 99\n')
        elif damage == 'skip_worktree':
            self.git('update-index', '--skip-worktree', 'bilateral/dummy.py')
        elif damage == 'origin_other_commit':
            self.git('commit', '-q', '--allow-empty', '-m', 'other')
            self.git('push', '-q', '-f', 'origin', f'HEAD:refs/tags/{self.tag}')
        elif damage == 'lightweight_tag':
            self.git('tag', '-d', self.tag)
            self.git('tag', self.tag)
            self.git('tag', '-d', self.tag, cwd=self.origin)
            self.git('push', '-q', 'origin', self.tag)
        elif damage == 'swap_pictures':
            a, b = self.pictures[:2]
            with open(a, 'rb') as f: da = f.read()
            with open(b, 'rb') as f: db = f.read()
            with open(a, 'wb') as f: f.write(db)
            with open(b, 'wb') as f: f.write(da)
        elif damage == 'version':
            p = Path(self.repo / LOCK_FILE)
            lock = json.loads(p.read_text())
            lock['versions']['numpy'] = '0.0.0'
            p.write_text(json.dumps(lock, indent=2, sort_keys=True) + '\n')
        else:
            raise ValueError(damage)
