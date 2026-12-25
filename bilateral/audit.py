"""Confound audit: acquisition ("nuisance") variables per patient and what they alone can predict."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from bilateral.data import Exam
from bilateral.readout import fit_readout

COLUMNS = ['folder_number', 'mean_tissue_temp', 'tissue_spread', 'rewarming_rise',
           'background_min', 'frame_max', 'midline_position', 'had_static_frame']
_MEASURED_COLUMNS = [c for c in COLUMNS if c != 'folder_number']
# Inputs of the nuisance models, in design-matrix order: folder number enters as its value
# (0 where unknown) plus a 0/1 flag for unknown.
NUISANCE_MODEL_INPUTS = _MEASURED_COLUMNS + ['folder_number', 'folder_number_missing']
NOT_SEPARABLE = 'not separable from acquisition effects on this cohort'
SEPARABLE = 'separable from the nuisance-only model'
NUISANCE_PLUS_ARM_NOTE = (
    "nuisance_plus_arm_auc uses each arm's out-of-fold score as a feature for training rows as "
    "well; those scores come from arm models fitted on other folds, so this AUC can be slightly "
    "optimistic.")


def _folder_number(case_id: str) -> float:
    try:
        n = int(case_id)
    except (TypeError, ValueError):
        return float('nan')
    return float(n) if n < 300 else float('nan')


def _rewarming_rise(e: Exam) -> float:
    dn = np.asarray(e.dn)
    mu = np.asarray(e.mu_celsius, dtype=float)
    return float(mu[int(np.argmax(dn))] - mu[int(np.argmin(dn))])


def nuisance_table(exams: Sequence[Exam]) -> pd.DataFrame:
    rows = [{
        'folder_number': _folder_number(e.case_id),
        'mean_tissue_temp': float(np.mean(e.mu_celsius)),
        'tissue_spread': float(np.mean(e.sigma_celsius)),
        'rewarming_rise': _rewarming_rise(e),
        'background_min': float(np.mean(e.t_min)),
        'frame_max': float(np.mean(e.t_max)),
        'midline_position': float(np.mean(e.mid_x)),
        'had_static_frame': 1.0 if e.had_static_frame else 0.0,
    } for e in exams]
    return pd.DataFrame(rows, columns=COLUMNS, index=pd.Index([e.patient_id for e in exams], name='patient_id'))


def single_variable_auc(table: pd.DataFrame, y: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y)
    out = {}
    for col in table.columns:
        x = table[col].to_numpy(dtype=float)
        keep = ~np.isnan(x)
        x, yy = x[keep], y[keep]
        if len(np.unique(yy)) < 2 or np.ptp(x) == 0:
            out[col] = 0.5
            continue
        a = float(roc_auc_score(yy, x))
        out[col] = max(a, 1.0 - a)
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _nuisance_design(table: pd.DataFrame) -> np.ndarray:
    """Design matrix of the nuisance models, columns as in NUISANCE_MODEL_INPUTS."""
    folder = table['folder_number'].to_numpy(dtype=float)
    missing = np.isnan(folder)
    return np.column_stack([table[_MEASURED_COLUMNS].to_numpy(dtype=float),
                            np.where(missing, 0.0, folder), missing.astype(float)])


def nuisance_scores(table: pd.DataFrame, y: np.ndarray, folds: List[list]) -> np.ndarray:
    """Out-of-fold score of a readout on the nuisance-model inputs only; shape [R,1,N]."""
    y = np.asarray(y)
    X = _nuisance_design(table)
    out = np.zeros((len(folds), 1, len(y)))
    for r, repeat in enumerate(folds):
        for tr, te in repeat:
            out[r, 0, te] = fit_readout(X[tr], y[tr]).predict(X[te])
    return out


def nuisance_plus_arm_scores(table: pd.DataFrame, arm_scores: np.ndarray, y: np.ndarray,
                             folds: List[list]) -> np.ndarray:
    """Nuisance-model inputs plus the logit of the arm's out-of-fold score; shape [R,S,N]."""
    y = np.asarray(y)
    X = _nuisance_design(table)
    R, S, N = arm_scores.shape
    out = np.zeros((R, S, N))
    for r in range(R):
        for s in range(S):
            Xr = np.column_stack([X, _logit(arm_scores[r, s])])
            for tr, te in folds[r]:
                out[r, s, te] = fit_readout(Xr[tr], y[tr]).predict(Xr[te])
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    rho = float(spearmanr(a, b)[0])
    return None if np.isnan(rho) else rho


def within_class_correlation(arm_scores: np.ndarray, table: pd.DataFrame,
                             y: np.ndarray) -> Dict[str, Dict[str, Optional[float]]]:
    y = np.asarray(y)
    R, S, _ = arm_scores.shape
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for col in table.columns:
        x = table[col].to_numpy(dtype=float)
        out[col] = {}
        for name, cls in (('malignant', 1), ('healthy', 0)):
            keep = (y == cls) & ~np.isnan(x)
            vals = [v for r in range(R) for s in range(S)
                    for v in [_spearman(arm_scores[r, s][keep], x[keep])] if v is not None]
            out[col][name] = float(np.mean(vals)) if vals else None
    return out


def separability_label(arm_ci: Tuple[float, float], nuisance_ci: Tuple[float, float]) -> str:
    return SEPARABLE if arm_ci[0] > nuisance_ci[1] else NOT_SEPARABLE
