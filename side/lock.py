"""Creates and verifies the lock that must hold before any side label is read."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from platform import python_version
from typing import Dict, List, Optional, Sequence

LOCK_TAG = 'affected-side-lock'
LOCK_FILE = 'side/lock.json'
PACKAGES = ('numpy', 'scipy', 'scikit-learn', 'scikit-image', 'torch', 'torchvision', 'pandas')
CODE_PATHS = ('side', 'bilateral', 'run_side.py')
GIT_TIMEOUT = 60

_TOKEN = object()


class LockError(Exception):
    """The lock does not hold; the message lists every problem."""


class VerifiedLock:
    """Proof that `verify_lock` passed. Only `verify_lock` can make one."""

    def __init__(self, token: object, commit: str, lock_sha256: str):
        if token is not _TOKEN:
            raise TypeError('VerifiedLock can only be created by verify_lock')
        self.commit = commit
        self.lock_sha256 = lock_sha256

    def __repr__(self) -> str:
        return f'VerifiedLock(commit={self.commit[:10]})'


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _pictures_digest(pictures: Sequence[str]) -> Dict[str, object]:
    names = [os.path.basename(p) for p in pictures]
    if len(set(names)) != len(names):
        raise ValueError('picture file names are not unique')
    h = hashlib.sha256()
    for name, path in sorted(zip(names, pictures)):
        h.update(f'{name}\0{_sha256_file(path)}\n'.encode())
    return {'count': len(names), 'sha256': h.hexdigest()}


def _versions() -> Dict[str, str]:
    v = {'python': python_version()}
    for p in PACKAGES:
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            v[p] = 'not installed'
    return v


def write_lock(pictures: List[str], xlsx: str, weights: str, out: str = LOCK_FILE) -> dict:
    """Write the lock file (no IDs, no side information) and return its content."""
    lock = {'pictures': _pictures_digest(pictures), 'label_file_sha256': _sha256_file(xlsx),
            'weights_sha256': _sha256_file(weights), 'versions': _versions()}
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write(json.dumps(lock, indent=2, sort_keys=True) + '\n')
    return lock


def _git(repo: str, *args: str):
    return subprocess.run(['git', *args], cwd=repo, capture_output=True, text=True, timeout=GIT_TIMEOUT,
                          env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})


def _try_git(repo: str, *args: str):
    """(result, None) or (None, reason) when git cannot run or times out."""
    try:
        return _git(repo, *args), None
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f'{type(e).__name__}: {e}'


def verify_lock(repo: str, pictures: Sequence[str], xlsx: str, weights: str) -> VerifiedLock:
    """Check code, inputs, versions and the published tag; raise LockError listing every problem."""
    lock_path = os.path.join(repo, LOCK_FILE)
    if not os.path.isfile(lock_path):
        raise LockError(f'lock file {LOCK_FILE} is missing')
    try:
        with open(lock_path) as f:
            lock = json.load(f)
        lock['pictures']['count'], lock['pictures']['sha256'], lock['label_file_sha256']
        lock['weights_sha256'], lock['versions']
    except (ValueError, KeyError, TypeError) as e:
        raise LockError(f'lock file {LOCK_FILE} is unreadable: {e!r}')
    problems: List[str] = []

    commit: Optional[str] = None
    r, why = _try_git(repo, 'rev-parse', '--verify', '--quiet', f'refs/tags/{LOCK_TAG}^{{commit}}')
    if r is None or r.returncode != 0:
        problems.append(f'tag {LOCK_TAG} not found in the repository' + (f' ({why})' if why else ''))
    else:
        commit = r.stdout.strip()
        d, why = _try_git(repo, 'diff', '--quiet', f'refs/tags/{LOCK_TAG}', '--', *CODE_PATHS)
        if d is None or d.returncode not in (0, 1):
            problems.append(f'code check could not run: {why or d.stderr.strip()}')
        elif d.returncode == 1:
            problems.append(f'code differs from tag {LOCK_TAG} (side, bilateral, run_side.py)')

        o, why = _try_git(repo, 'ls-remote', 'origin', f'refs/tags/{LOCK_TAG}', f'refs/tags/{LOCK_TAG}^{{}}')
        if o is None or o.returncode != 0:
            problems.append('cannot reach origin to check the tag: ' + (why or o.stderr.strip()))
        else:
            refs = {}
            for line in o.stdout.splitlines():
                sha, _, ref = line.partition('\t')
                refs[ref] = sha
            remote = refs.get(f'refs/tags/{LOCK_TAG}^{{}}') or refs.get(f'refs/tags/{LOCK_TAG}')
            if remote is None:
                problems.append(f'tag {LOCK_TAG} is not on origin')
            elif remote != commit:
                problems.append(f'tag {LOCK_TAG} on origin points to a different commit than the local tag')

    u, why = _try_git(repo, 'ls-files', '--others', '--exclude-standard', '--', '*.py')
    if u is None or u.returncode != 0:
        problems.append(f'untracked-file check could not run: {why or u.stderr.strip()}')
    elif u.stdout.strip():
        problems.append('untracked python files: ' + ', '.join(u.stdout.split('\n')[:-1]))

    def hash_problem(label: str, path: str, expected: str) -> None:
        try:
            if _sha256_file(path) != expected:
                problems.append(f'{label} differs from the lock')
        except OSError as e:
            problems.append(f'{label} cannot be read: {e}')

    try:
        if _pictures_digest(pictures) != lock['pictures']:
            problems.append('pictures differ from the lock')
    except (OSError, ValueError) as e:
        problems.append(f'pictures cannot be checked: {e}')
    hash_problem('label file', xlsx, lock['label_file_sha256'])
    hash_problem('weights file', weights, lock['weights_sha256'])

    now = _versions()
    for name in sorted(set(now) | set(lock['versions'])):
        if now.get(name) != lock['versions'].get(name):
            problems.append(f'package {name}: lock has {lock["versions"].get(name)}, installed {now.get(name)}')

    if problems:
        raise LockError('lock does not hold:\n- ' + '\n- '.join(problems))
    return VerifiedLock(_TOKEN, commit, _sha256_file(lock_path))


def log_event(path: str, event: str, lock: VerifiedLock, **info) -> None:
    """Append one JSON line to the run log; earlier lines are never rewritten."""
    if not isinstance(lock, VerifiedLock):
        raise TypeError('log_event needs a VerifiedLock')
    rec = {'time': datetime.now(timezone.utc).isoformat(), 'event': event,
           'commit': lock.commit, 'lock_sha256': lock.lock_sha256, **info}
    with open(path, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True, default=str) + '\n')
