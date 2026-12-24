"""Cross-validated learned models for the affected-side task, the learnability gate and the
comparisons. Everything fitted for a fold uses that fold's training women only."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from bilateral.evaluate import mean_auc, mean_auc_ci, paired_diff
from bilateral.folds import repeated_folds
from bilateral.readout import fit_readout
from bilateral.train_circuit import EPOCH_GRID
from side.main_test import stratified_bootstrap
from side.measure import SideData
from side.odd_circuit import OddMirrorCircuit, train_odd_circuit
from side.odd_models import (fit_odd_readout, fit_scaler, odd_classical, odd_fourier,
                             odd_fourier_full)

MODELS: Dict[str, int] = {
    'region_linear': 1, 'odd_classical': 1, 'odd_circuit_trained': 3, 'odd_circuit_noent': 3,
    'odd_circuit_frozen': 5, 'odd_fourier': 5, 'odd_fourier_full': 1, 'diff_full': 1,
}
COMPARISONS: List[Tuple[str, str]] = [
    ('region_linear', 'hot_side'), ('region_linear', 'diff_full'),
    ('odd_circuit_trained', 'odd_classical'), ('odd_circuit_trained', 'odd_fourier_full'),
    ('odd_circuit_trained', 'odd_circuit_noent'), ('odd_circuit_trained', 'odd_circuit_frozen'),
    ('odd_circuit_frozen', 'odd_fourier'),
]
N_UNGATED = 2   # the first two comparisons: reported as intervals only, whatever the gate says
EQUIVALENCE = 0.05
N_BOOT = 2000
BOOT_SEED = 0
GATE_THRESHOLD = 0.5
CV_FOLDS = 5
CV_SEED = 2026
SHARED_SEED = 0


@dataclass
class Pairs:
    L: np.ndarray    # [n,4]
    R: np.ndarray    # [n,4]
    net: np.ndarray  # [n,256]

    def take(self, idx) -> 'Pairs':
        idx = np.asarray(idx)
        return Pairs(self.L[idx], self.R[idx], self.net[idx])

    def swapped(self) -> 'Pairs':
        return Pairs(self.R, self.L, -self.net)


def _circuit_features(circuit: OddMirrorCircuit, aL: np.ndarray, aR: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        out = circuit(torch.as_tensor(aL, dtype=torch.float32), torch.as_tensor(aR, dtype=torch.float32))
    return out.numpy().astype(np.float64)


def fit_predict(model: str, train: Pairs, y, strata, test: Pairs, seed: int,
                epoch_grid: tuple = EPOCH_GRID) -> np.ndarray:
    """Log-odds that the left breast is affected, for each woman of `test`."""
    y = np.asarray(y)
    strata = np.asarray(strata)
    if model == 'diff_full':
        read = fit_odd_readout(train.net, y, strata, seed)
        return read.decision(test.net)
    scaler = fit_scaler(train.L, train.R)
    if model == 'region_linear':
        feats = lambda p: scaler.cd(p.L, p.R)[1]
    elif model == 'odd_classical':
        feats = lambda p: odd_classical(*scaler.cd(p.L, p.R))
    elif model == 'odd_fourier_full':
        feats = lambda p: odd_fourier_full(*scaler.inputs(p.L, p.R))
    elif model == 'odd_fourier':
        feats = lambda p: odd_fourier(*scaler.inputs(p.L, p.R), seed)
    elif model in ('odd_circuit_trained', 'odd_circuit_noent', 'odd_circuit_frozen'):
        aL, aR = scaler.inputs(train.L, train.R)
        if model == 'odd_circuit_frozen':
            circuit = OddMirrorCircuit(seed, True)
        else:
            circuit = train_odd_circuit(torch.as_tensor(aL, dtype=torch.float32),
                                        torch.as_tensor(aR, dtype=torch.float32), y, strata, seed,
                                        model == 'odd_circuit_trained', epoch_grid)
        feats = lambda p: _circuit_features(circuit, *scaler.inputs(p.L, p.R))
    else:
        raise ValueError(f'unknown model {model!r}')
    read = fit_odd_readout(feats(train), y, strata, seed)
    return read.decision(feats(test))


def _score_folds(data: SideData, y, strata, folds: List[list],
                 epoch_grid: tuple = EPOCH_GRID) -> Dict[str, np.ndarray]:
    """Out-of-fold scores for every model over the given folds (per repeat, a list of splits)."""
    y = np.asarray(y)
    strata = np.asarray(strata)
    pairs = Pairs(data.L, data.R, data.net)
    n, n_rep = len(y), len(folds)
    out = {m: np.zeros((n_rep, s, n)) for m, s in MODELS.items()}
    out['shared_only'] = np.zeros((n_rep, 1, n))
    for r, splits in enumerate(folds):
        for tr, te in splits:
            train, test = pairs.take(tr), pairs.take(te)
            for m, n_seeds in MODELS.items():
                for s in range(n_seeds):
                    out[m][r, s, te] = fit_predict(m, train, y[tr], strata[tr], test, s, epoch_grid)
            out['shared_only'][r, 0, te] = fit_readout(data.shared[tr], y[tr], SHARED_SEED).predict(data.shared[te])
    return out


def run_learned(data: SideData, y, n_repeats: int = 10,
                epoch_grid: tuple = EPOCH_GRID) -> Dict[str, np.ndarray]:
    y = np.asarray(y)
    strata = 2 * np.asarray(data.carcinoma).astype(int) + y
    out = _score_folds(data, y, strata, repeated_folds(strata, n_repeats, CV_FOLDS, CV_SEED), epoch_grid)
    out['hot_side'] = np.asarray(data.hot, dtype=float)[None, None, :]
    return out


def verdict(ci: list, gate_open: bool) -> str:
    """Wording for a gated comparison."""
    lo, hi = ci
    if not gate_open:
        return 'not interpretable: the task was not learnable'
    if lo >= -EQUIVALENCE and hi <= EQUIVALENCE:
        return 'equivalent'
    if lo > 0 or hi < 0:
        return 'different'
    return 'no difference detected'


def summarise(scores: Dict[str, np.ndarray], y, carcinoma) -> dict:
    y = np.asarray(y)
    carcinoma = np.asarray(carcinoma).astype(bool)
    strata = 2 * carcinoma.astype(int) + y
    idx_all = stratified_bootstrap(strata, N_BOOT, seed=BOOT_SEED)
    y_c = y[carcinoma]
    idx_c = stratified_bootstrap(y_c, N_BOOT, seed=BOOT_SEED)
    groups = {'all': (slice(None), y, idx_all), 'carcinoma': (carcinoma, y_c, idx_c)}

    def sub(a, key):
        return np.asarray(a)[:, :, groups[key][0]]

    models = {}
    for name, sc in scores.items():
        models[name] = {}
        for key, (_, yy, idx) in groups.items():
            s = sub(sc, key)
            lo, hi = mean_auc_ci(s, yy, idx)
            models[name][key] = {'auc': float(mean_auc(s, yy)), 'ci95': [float(lo), float(hi)]}
    gate_open = bool(models['odd_classical']['all']['ci95'][0] > GATE_THRESHOLD)
    comparisons = []
    for i, (a, b) in enumerate(COMPARISONS):
        gated = i >= N_UNGATED
        entry = {'a': a, 'b': b, 'gated': gated}
        for key, (_, yy, idx) in groups.items():
            r = paired_diff(sub(scores[a], key), sub(scores[b], key), yy, idx)
            entry[key] = {'delta': float(r['delta']), 'ci95': [float(v) for v in r['ci95']]}
        entry['verdict'] = verdict(entry['all']['ci95'], gate_open) if gated else 'interval only'
        comparisons.append(entry)
    return {'models': models, 'gate_open': gate_open, 'comparisons': comparisons}
