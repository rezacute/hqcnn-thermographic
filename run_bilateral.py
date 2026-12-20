"""Runner for the two-stream bilateral comparator experiment.

Runs every arm over every repeat, fold and seed, saving each job so an
interrupted run resumes, then aggregates results.json and audit.json.

How to run the real experiment
------------------------------
Results are keyed by a hash of the settings and the inputs (patient ids, labels
and the exact contents of the trunk features). Every job is saved under
<out>/runs/<hash>/, computed once and then reused by every later call with the
same hash. Changing a setting (for example --repeats) starts a new runs/<hash>/
that reuses nothing, so use the same --repeats and --out in every step. The
thread count is not part of the hash; trained-arm scores reproduce to float
rounding (not bit for bit) across different thread counts.

1. python run_bilateral.py cache
   python run_bilateral.py features
   Builds the exam cache and cell_features.pt once, so every later step and
   every parallel shard loads them instead of building them.
2. python run_bilateral.py arms --arms asym_full,uni_full,pair_classical,pair_fourier,pair_fourier_full,pair_circuit_frozen
   python run_bilateral.py audit
   Runs the quick arms unsharded. This also computes the mask-only control and
   writes mask_only_features.pt once, before any shard starts, so shards never
   write it concurrently. The audit then reports the confound check early.
3. python run_bilateral.py arms --arms pair_circuit_trained --shard 0/10 --threads K
   Times the trained arm under the real hash: 15 of its 150 jobs, which are
   kept and reused (a timing run with other settings, such as --repeats 1, has
   another hash, so its fits would be thrown away). Multiply the mean seconds
   per job by 300 (the trained and no-entanglement jobs) and divide by the
   number of parallel shards planned.
4. For i = 0..N-1, in parallel:
   python run_bilateral.py arms --arms pair_circuit_trained,pair_circuit_noent --shard i/N --threads K
   with N x K not above the machine's core count. Each shard takes every N-th
   job and skips jobs already on disk (such as those from step 3).
5. python run_bilateral.py all
   python generate_bilateral_report.py
   `all` finds every job on disk and aggregates results.json and audit.json;
   it computes nothing new. The report then writes the tables and maps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from bilateral import audit as audit_mod
from bilateral import evaluate
from bilateral.circuit import MirrorPairCircuit
from bilateral.comparators import (Reduction, apply_reduction, asym_full, fit_reduction,
                                   pair_classical, pair_fourier, pair_fourier_full, uni_full)
from bilateral.data import build_cache, load_cache
from bilateral.folds import repeated_folds
from bilateral.pooling import TOP_K, pool_exams
from bilateral.readout import C_GRID, Readout, fit_readout
from bilateral.train_circuit import EPOCH_GRID, LR, circuit_features, train_circuit
from bilateral.trunk import CellFeatures, extract_all

ARMS: Dict[str, int] = {
    'asym_full': 1, 'uni_full': 1, 'pair_classical': 1, 'pair_fourier_full': 1,
    'pair_fourier': 5, 'pair_circuit_frozen': 5, 'pair_circuit_trained': 3,
    'pair_circuit_noent': 3,
}
COMPARISONS: List[Tuple[str, str]] = [
    ('asym_full', 'uni_full'),
    ('pair_circuit_trained', 'pair_classical'),
    ('pair_circuit_trained', 'pair_circuit_frozen'),
    ('pair_circuit_trained', 'pair_circuit_noent'),
    ('pair_circuit_frozen', 'pair_fourier'),
    ('pair_circuit_trained', 'pair_fourier_full'),
    ('asym_full', 'pair_classical'),
]
MASK_ARM = 'mask_only'
FOLD_SEED = 2026
N_COMPONENTS = 8
N_BOOT = 2000
_FULL_ARMS = ('asym_full', 'uni_full')
_REDUCED_CIRCUIT_ARMS = ('pair_circuit_frozen', 'pair_circuit_trained', 'pair_circuit_noent')


@dataclass
class FoldData:
    feats: List[CellFeatures]
    patient_ids: List[str]
    y: Optional[np.ndarray]


@dataclass
class FoldResult:
    scores: np.ndarray
    readout: Readout
    reduction: Optional[Reduction]
    circuit: Optional[MirrorPairCircuit]


def _pooled(cells, feats, patient_ids) -> np.ndarray:
    return pool_exams(cells, [f.valid for f in feats], patient_ids).double().numpy()


def run_fold(arm: str, train: FoldData, test: FoldData, seed: int,
             epoch_grid: tuple = EPOCH_GRID) -> FoldResult:
    """Fit one arm on the training patients only and score the test patients."""
    if arm not in ARMS and arm != MASK_ARM:
        raise ValueError('unknown arm: %s' % arm)
    reduction: Optional[Reduction] = None
    circuit: Optional[MirrorPairCircuit] = None
    if arm in _FULL_ARMS or arm == MASK_ARM:
        fn = uni_full if arm == 'uni_full' else asym_full
        with torch.no_grad():
            X_train = _pooled([fn(f.fL, f.fR) for f in train.feats], train.feats, train.patient_ids)
            X_test = _pooled([fn(f.fL, f.fR) for f in test.feats], test.feats, test.patient_ids)
    else:
        with torch.no_grad():
            reduction = fit_reduction(torch.cat([f.fL[f.valid] for f in train.feats]),
                                      torch.cat([f.fR[f.valid] for f in train.feats]), N_COMPONENTS)
            red_train = [apply_reduction(reduction, f.fL, f.fR) for f in train.feats]
            red_test = [apply_reduction(reduction, f.fL, f.fR) for f in test.feats]
        if arm in _REDUCED_CIRCUIT_ARMS:
            if arm == 'pair_circuit_frozen':
                circuit = MirrorPairCircuit(seed)
            else:
                circuit = train_circuit([a for a, _ in red_train], [b for _, b in red_train],
                                        [f.valid for f in train.feats], train.y, seed,
                                        entangle=(arm == 'pair_circuit_trained'),
                                        epoch_grid=epoch_grid)
            X_train = circuit_features(circuit, [a for a, _ in red_train], [b for _, b in red_train],
                                       [f.valid for f in train.feats], train.patient_ids)
            X_test = circuit_features(circuit, [a for a, _ in red_test], [b for _, b in red_test],
                                      [f.valid for f in test.feats], test.patient_ids)
        else:
            if arm == 'pair_classical':
                fn = pair_classical
            elif arm == 'pair_fourier_full':
                fn = pair_fourier_full
            else:
                fn = lambda a, b: pair_fourier(a, b, seed)
            with torch.no_grad():
                X_train = _pooled([fn(a, b) for a, b in red_train], train.feats, train.patient_ids)
                X_test = _pooled([fn(a, b) for a, b in red_test], test.feats, test.patient_ids)
    readout = fit_readout(X_train, train.y, seed)
    return FoldResult(scores=readout.predict(X_test), readout=readout, reduction=reduction,
                      circuit=circuit)


def config_hash(settings: dict) -> str:
    text = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def _clean(obj):
    """Recursively convert to strict-JSON types; non-finite numbers become null."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return obj


def _tmp_name(path: str) -> str:
    return '%s.tmp%d' % (path, os.getpid())


def _write_json(path: str, obj) -> None:
    tmp = _tmp_name(path)
    with open(tmp, 'w') as fp:
        json.dump(_clean(obj), fp, allow_nan=False)
    os.replace(tmp, path)


def _write_npz(path: str, **arrays) -> None:
    tmp = _tmp_name(path)
    with open(tmp, 'wb') as fp:
        np.savez(fp, **arrays)
    os.replace(tmp, path)


@dataclass
class _Context:
    exams: list
    feats: List[CellFeatures]
    out_dir: str
    settings: dict
    hash: str
    run_dir: str
    arms: List[str]
    epoch_grid: tuple
    pretrained: bool
    y: np.ndarray
    ids: List[str]
    folds: list
    jobs: List[tuple]
    mask_feats: Optional[List[CellFeatures]] = None


def _digest(t: torch.Tensor) -> str:
    """Exact sha256 of a tensor's dtype, shape and contents; unlike a float sum it does not
    depend on the torch thread count."""
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(('%s %s ' % (t.dtype, tuple(t.shape))).encode('utf-8'))
    h.update(t.numpy().tobytes())
    return h.hexdigest()


def _fingerprint(exams, feats) -> dict:
    return {
        'patient_ids': [e.patient_id for e in exams],
        'labels': [int(e.malignant) for e in exams],
        'exams': [[int(e.frames.shape[0]), _digest(f.fL), _digest(f.fR), _digest(f.valid)]
                  for e, f in zip(exams, feats)],
    }


def _prepare(exams, feats, out_dir, n_repeats, arms, epoch_grid, pretrained) -> _Context:
    arms = list(ARMS) if arms is None else list(arms)
    for a in arms:
        if a not in ARMS:
            raise ValueError('unknown arm: %s' % a)
    arms = [a for a in ARMS if a in arms]
    if len(feats) != len(exams):
        raise ValueError('feats and exams differ in length')
    for e, f in zip(exams, feats):
        if int(f.valid.sum()) == 0:
            raise ValueError('patient %s has no valid cell' % e.patient_id)
    y = np.array([int(e.malignant) for e in exams])
    ids = [e.patient_id for e in exams]
    settings = {
        'C_GRID': list(C_GRID), 'epoch_grid': list(epoch_grid), 'LR': LR, 'n_repeats': n_repeats,
        'fold_seed': FOLD_SEED, 'top_k': TOP_K, 'n_components': N_COMPONENTS,
        'arm_seeds': dict(ARMS), 'pretrained': bool(pretrained),
        'inputs': _fingerprint(exams, feats),
    }
    h = config_hash(settings)
    run_dir = os.path.join(out_dir, 'runs', h)
    folds = repeated_folds(y, n_repeats, 5, FOLD_SEED)
    jobs = []
    for arm in arms + [MASK_ARM]:
        for r in range(n_repeats):
            for f in range(len(folds[r])):
                for s in range(1 if arm == MASK_ARM else ARMS[arm]):
                    jobs.append((arm, r, f, s))
    return _Context(exams, feats, out_dir, settings, h, run_dir, arms, tuple(epoch_grid),
                    pretrained, y, ids, folds, jobs)


def _job_path(ctx: _Context, job: tuple) -> str:
    arm, r, f, s = job
    return os.path.join(ctx.run_dir, arm, 'r%d_f%d_s%d.npz' % (r, f, s))


def _compute_job(ctx: _Context, job: tuple) -> None:
    arm, r, f, s = job
    feats = ctx.feats
    if arm == MASK_ARM:
        if ctx.mask_feats is None:
            ctx.mask_feats = extract_all(ctx.exams,
                                         out_path=os.path.join(ctx.out_dir, 'mask_only_features.pt'),
                                         pretrained=ctx.pretrained, mask_only=True)
        feats = ctx.mask_feats
    tr, te = ctx.folds[r][f]
    train = FoldData([feats[i] for i in tr], [ctx.ids[i] for i in tr], ctx.y[tr])
    test = FoldData([feats[i] for i in te], [ctx.ids[i] for i in te], None)
    res = run_fold(arm, train, test, s, ctx.epoch_grid)
    os.makedirs(os.path.dirname(_job_path(ctx, job)), exist_ok=True)
    if arm == 'asym_full' and r == 0:
        ro = res.readout
        _write_npz(os.path.join(ctx.run_dir, arm, 'readout_r0_f%d.npz' % f), coef=ro.coef_,
                   intercept=np.array(ro.intercept_), mean=ro.mean_, scale=ro.scale_, test_idx=te)
    extra = {}
    if res.circuit is not None:
        extra['scales'] = res.circuit.scales.detach().numpy()
        extra['omega'] = res.circuit.omega.detach().numpy()
        if res.circuit.gamma is not None:
            extra['gamma'] = res.circuit.gamma.detach().numpy()
    _write_npz(_job_path(ctx, job), scores=res.scores, test_idx=te, C=np.array(res.readout.C_), **extra)


def _compute(ctx: _Context, jobs: List[tuple]) -> Tuple[int, int]:
    computed = skipped = 0
    for job in jobs:
        if os.path.exists(_job_path(ctx, job)):
            skipped += 1
            continue
        t0 = time.time()
        _compute_job(ctx, job)
        computed += 1
        print('%s repeat=%d fold=%d seed=%d %.1fs' % (job[0], job[1], job[2], job[3],
                                                      time.time() - t0), flush=True)
    return computed, skipped


def _arm_scores(ctx: _Context, arm: str) -> np.ndarray:
    """Out-of-fold scores [R,S,N] from the job files, checked against this run's folds."""
    n_seed = 1 if arm == MASK_ARM else ARMS[arm]
    out = np.zeros((len(ctx.folds), n_seed, len(ctx.y)))
    filled = np.zeros(out.shape, dtype=int)
    for r in range(len(ctx.folds)):
        for f in range(len(ctx.folds[r])):
            expected = ctx.folds[r][f][1]
            for s in range(n_seed):
                path = _job_path(ctx, (arm, r, f, s))
                with np.load(path) as z:
                    test_idx, scores = z['test_idx'], z['scores']
                if not (np.array_equal(test_idx, expected) and scores.shape == test_idx.shape):
                    raise RuntimeError(
                        '%s repeat %d fold %d seed %d: %s does not hold scores for this fold\'s '
                        'test patients; the run directory %s may be inconsistent'
                        % (arm, r, f, s, path, ctx.run_dir))
                out[r, s, test_idx] = scores
                filled[r, s, test_idx] += 1
    for r in range(out.shape[0]):
        for s in range(n_seed):
            wrong = np.flatnonzero(filled[r, s] != 1)
            if len(wrong):
                raise RuntimeError(
                    '%s repeat %d seed %d: patients %s were not scored exactly once by the job '
                    'files in %s; the run directory may be inconsistent'
                    % (arm, r, s, [ctx.ids[i] for i in wrong], os.path.join(ctx.run_dir, arm)))
    return out


def _fold_lists(ctx: _Context) -> List[list]:
    return [[te.tolist() for _, te in repeat] for repeat in ctx.folds]


def _code_version() -> dict:
    """Git commit of this code and whether tracked files differ from it; None if git fails."""
    here = os.path.dirname(os.path.abspath(__file__))

    def git(*args) -> str:
        return subprocess.run(('git',) + args, cwd=here, capture_output=True, text=True,
                              timeout=30, check=True).stdout
    try:
        commit = git('rev-parse', 'HEAD').strip()
        changes = git('status', '--porcelain', '--untracked-files=no').strip()
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'dirty': None}
    return {'commit': commit or None, 'dirty': bool(changes)}


def _write_results(ctx: _Context, boot: np.ndarray) -> Tuple[dict, Dict[str, np.ndarray]]:
    scores = {a: _arm_scores(ctx, a) for a in ctx.arms}
    arms = {}
    for a in ctx.arms:
        lo, hi = evaluate.mean_auc_ci(scores[a], ctx.y, boot)
        arms[a] = {'scores': scores[a].tolist(), 'mean_auc': evaluate.mean_auc(scores[a], ctx.y),
                   'ci95': [lo, hi], 'secondary': evaluate.secondary(scores[a], ctx.y, ctx.folds)}
    comparisons = []
    for a, b in COMPARISONS:
        if a in scores and b in scores:
            comparisons.append({
                'a': a, 'b': b,
                'paired_diff': evaluate.paired_diff(scores[a], scores[b], ctx.y, boot),
                'delong_repeat1': evaluate.delong_repeat1(scores[a], scores[b], ctx.y)})
    results = {'config_hash': ctx.hash, 'settings': ctx.settings, 'code_version': _code_version(),
               'patient_ids': ctx.ids, 'y': ctx.y.tolist(), 'folds': _fold_lists(ctx),
               'arms': arms, 'comparisons': comparisons}
    results = _clean(results)
    _write_json(os.path.join(ctx.out_dir, 'results.json'), results)
    return results, scores


def _write_audit(ctx: _Context, boot: np.ndarray, scores: Dict[str, np.ndarray]) -> None:
    table = audit_mod.nuisance_table(ctx.exams)
    nuis = audit_mod.nuisance_scores(table, ctx.y, ctx.folds)
    nuis_ci = evaluate.mean_auc_ci(nuis, ctx.y, boot)
    arms = {}
    for a in ctx.arms:
        plus = audit_mod.nuisance_plus_arm_scores(table, scores[a], ctx.y, ctx.folds)
        arm_ci = evaluate.mean_auc_ci(scores[a], ctx.y, boot)
        arms[a] = {'nuisance_plus_arm_auc': evaluate.mean_auc(plus, ctx.y),
                   'nuisance_plus_arm_ci95': list(evaluate.mean_auc_ci(plus, ctx.y, boot)),
                   'within_class_correlation': audit_mod.within_class_correlation(scores[a], table, ctx.y),
                   'label': audit_mod.separability_label(arm_ci, nuis_ci)}
    mask = _arm_scores(ctx, MASK_ARM)
    out = {'config_hash': ctx.hash, 'covered_arms': list(ctx.arms),
           'single_variable_auc': audit_mod.single_variable_auc(table, ctx.y),
           'nuisance_only': {'mean_auc': evaluate.mean_auc(nuis, ctx.y), 'ci95': list(nuis_ci),
                             'inputs': list(audit_mod.NUISANCE_MODEL_INPUTS)},
           'arms': arms,
           'mask_only': {'mean_auc': evaluate.mean_auc(mask, ctx.y),
                         'ci95': list(evaluate.mean_auc_ci(mask, ctx.y, boot))},
           'notes': [audit_mod.NUISANCE_PLUS_ARM_NOTE]}
    _write_json(os.path.join(ctx.out_dir, 'audit.json'), out)


def _run(exams, feats, out_dir, n_repeats, arms, epoch_grid, pretrained, shard, with_audit) -> dict:
    ctx = _prepare(exams, feats, out_dir, n_repeats, arms, epoch_grid, pretrained)
    os.makedirs(ctx.run_dir, exist_ok=True)
    if shard is not None:
        i, n = shard
        if not (0 <= i < n):
            raise ValueError('shard must satisfy 0 <= i < n, got %r' % (shard,))
        computed, skipped = _compute(ctx, ctx.jobs[i::n])
        return {'config_hash': ctx.hash, 'shard': [i, n], 'n_jobs': len(ctx.jobs[i::n]),
                'n_computed': computed, 'n_skipped': skipped}
    _compute(ctx, ctx.jobs)
    boot = evaluate.bootstrap_indices(ctx.y, N_BOOT, seed=0)
    results, scores = _write_results(ctx, boot)
    if with_audit:
        _write_audit(ctx, boot, scores)
    return results


def run_all(exams, feats, out_dir: str, n_repeats: int = 10, arms: Optional[list] = None,
            epoch_grid: tuple = EPOCH_GRID, pretrained: bool = True,
            shard: Optional[tuple] = None) -> dict:
    return _run(exams, feats, out_dir, n_repeats, arms, epoch_grid, pretrained, shard, True)


def run_audit(exams, feats, out_dir: str, epoch_grid: tuple = EPOCH_GRID,
              pretrained: bool = True) -> None:
    """Write audit.json for the arms and repeat count recorded in results.json."""
    path = os.path.join(out_dir, 'results.json')
    if not os.path.exists(path):
        raise ValueError('%s not found; run the arms first' % path)
    with open(path) as fp:
        saved = json.load(fp)
    ctx = _prepare(exams, feats, out_dir, int(saved['settings']['n_repeats']),
                   list(saved['arms']), epoch_grid, pretrained)
    if saved['config_hash'] != ctx.hash:
        raise ValueError('results.json was made with different settings or inputs '
                         '(config_hash %s, now %s); rerun the arms' % (saved['config_hash'], ctx.hash))
    _compute(ctx, ctx.jobs)
    boot = evaluate.bootstrap_indices(ctx.y, N_BOOT, seed=0)
    _write_audit(ctx, boot, {a: _arm_scores(ctx, a) for a in ctx.arms})


def parse_shard(text: str) -> Tuple[int, int]:
    try:
        i, n = (int(p) for p in text.split('/'))
    except ValueError:
        raise ValueError("shard must look like I/N, got %r" % text)
    if not (0 <= i < n):
        raise ValueError('shard %r needs 0 <= I < N' % text)
    return i, n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['cache', 'features', 'arms', 'audit', 'all'])
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--arms', default=None, help='comma-separated arm names (default: all)')
    p.add_argument('--out', default='outputs/bilateral_v2')
    p.add_argument('--shard', type=parse_shard, default=None, help='I/N')
    p.add_argument('--threads', type=int, default=None)
    args = p.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    arms = args.arms.split(',') if args.arms else None
    feat_path = os.path.join(args.out, 'cell_features.pt')

    if args.command == 'cache':
        exams = build_cache()
        n_mal = sum(e.malignant for e in exams)
        print('exams: %d  malignant: %d  healthy: %d  dynamic frames: %d  static frame dropped: %d'
              % (len(exams), n_mal, len(exams) - n_mal, sum(e.frames.shape[0] for e in exams),
                 sum(e.had_static_frame for e in exams)))
        return 0
    exams = load_cache()
    feats = extract_all(exams, out_path=feat_path)
    if args.command == 'features':
        return 0
    if args.command == 'arms':
        _run(exams, feats, args.out, args.repeats, arms, EPOCH_GRID, True, args.shard, False)
    elif args.command == 'audit':
        run_audit(exams, feats, args.out)
    else:
        run_all(exams, feats, args.out, args.repeats, arms, shard=args.shard)
    return 0


if __name__ == '__main__':
    sys.exit(main())
