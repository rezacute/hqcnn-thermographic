"""Reads the label spreadsheet. The only place side labels are read.

``read_cohort`` and ``check_counts`` never expose which side is affected for any
one woman. ``read_sides`` does, and only for a genuine ``VerifiedLock``.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from side.lock import LockError, VerifiedLock, sha256_file

CODES = ('N', 'PB', 'PM')
EXPECTED_COUNTS = {'carcinoma_left': 17, 'carcinoma_right': 18, 'benign_left': 48, 'benign_right': 34}
_NUMERIC = {'Age(years)': 'age', 'Weight (Kg)': 'weight', 'Height(cm)': 'height', 'Temp(°C)': 'listed_temp'}


def _parse(xlsx: str) -> pd.DataFrame:
    """Validated cohort with a private `left_affected` column (internal use only)."""
    raw = pd.read_excel(xlsx, sheet_name=0, dtype=object)
    raw.columns = [str(c).strip() for c in raw.columns]
    for col in ['Image', 'Left', 'Right'] + list(_NUMERIC):
        if col not in raw.columns:
            raise ValueError(f'label file has no column {col!r}')
    ids = []
    for v in raw['Image']:
        if v is None or (isinstance(v, float) and np.isnan(v)) or not str(v).strip():
            raise ValueError('label file has a row without an ID')
        ids.append(str(v).strip())
    seen = set()
    for i in ids:
        if i in seen:
            raise ValueError(f'duplicate ID {i}')
        seen.add(i)

    numbers = {}
    for col, name in _NUMERIC.items():
        vals = pd.to_numeric(raw[col], errors='coerce').to_numpy(dtype=float)
        bad = ~np.isfinite(vals)
        if bad.any():
            raise ValueError(f'missing or non-numeric value for {name} for woman {ids[int(np.argmax(bad))]}')
        numbers[name] = vals

    def code(v, woman):
        s = '' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
        if s not in CODES:
            raise ValueError(f'unknown code {s!r} for woman {woman}')
        return s

    rows = []
    for k, woman in enumerate(ids):
        cells = (raw['Left'].iloc[k], raw['Right'].iloc[k])
        parsed = []
        for cell in cells:  # one source line for both columns: a traceback must not reveal which one failed
            parsed.append(code(cell, woman))
        left, right = parsed
        if left == 'N' and right == 'N':
            raise ValueError(f'woman {woman} has no affected breast')
        if left != 'N' and right != 'N':
            if left != right:
                raise ValueError(f'woman {woman} has two affected breasts of different severity')
            continue  # two affected breasts of the same kind: left out
        affected = right if left == 'N' else left
        rows.append((k, woman, affected == 'PM', left != 'N'))
    index = [r[1] for r in rows]
    pos = [r[0] for r in rows]
    out = pd.DataFrame({'carcinoma': np.array([r[2] for r in rows], dtype=bool),
                        **{n: numbers[n][pos] for n in ('age', 'weight', 'height', 'listed_temp')},
                        '_left': np.array([r[3] for r in rows], dtype=bool)}, index=pd.Index(index, name='Image'))
    return out


def read_cohort(xlsx: str) -> pd.DataFrame:
    """Women with exactly one affected breast, indexed by ID. No side column."""
    return _parse(xlsx).drop(columns=['_left'])


def check_counts(xlsx: str) -> Dict[str, int]:
    """The four counts by lesion type and side; stops unless they are the expected ones."""
    c = _parse(xlsx)
    found = {'carcinoma_left': int((c.carcinoma & c._left).sum()),
             'carcinoma_right': int((c.carcinoma & ~c._left).sum()),
             'benign_left': int((~c.carcinoma & c._left).sum()),
             'benign_right': int((~c.carcinoma & ~c._left).sum())}
    if found != EXPECTED_COUNTS:
        raise ValueError(f'label counts differ: expected {EXPECTED_COUNTS}, found {found}')
    return found


def read_sides(xlsx: str, women: List[str], lock: VerifiedLock) -> np.ndarray:
    """Affected side per woman, in the order of `women` (1 = left). Needs a verified lock."""
    if not isinstance(lock, VerifiedLock):
        raise TypeError('read_sides needs a VerifiedLock returned by verify_lock')
    if sha256_file(xlsx) != lock.xlsx_sha256:
        raise LockError('label file is not the one this lock was verified against')
    c = _parse(xlsx)
    missing = [w for w in women if w not in c.index]
    if missing:
        raise ValueError(f'not in the cohort: {", ".join(map(str, missing))}')
    return c.loc[list(women), '_left'].to_numpy().astype(int)
