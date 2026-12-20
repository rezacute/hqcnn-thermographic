"""Result tables and asymmetry maps for the bilateral comparator experiment."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from bilateral.comparators import asym_full  # noqa: E402
from bilateral.data import load_cache  # noqa: E402
from bilateral.trunk import CellFeatures, extract_all  # noqa: E402

ARM_COLUMNS = ['arm', 'mean_auc', 'ci_low', 'ci_high', 'log_loss', 'brier', 'sensitivity',
               'specificity', 'fold_acc_sd', 'seed_auc_sd', 'nuisance_plus_arm_auc', 'label']
COMPARISON_COLUMNS = ['a', 'b', 'delta', 'ci_low', 'ci_high', 'p', 'delong_delta_auc_pct',
                      'delong_p']
OUTPUTS = ('arm_table.csv', 'audit_table.csv', 'comparison_table.csv', 'asymmetry_maps.png')
COLORBAR_LABEL = 'contribution to malignant score (per cell)'


def cell_score_map(cf: CellFeatures, coef: np.ndarray, mean: np.ndarray,
                   scale: np.ndarray) -> np.ndarray:
    """Per-cell contribution to the asym_full readout score, averaged over valid frames."""
    with torch.no_grad():
        a = asym_full(cf.fL, cf.fR).double().numpy()
    contrib = (((a - mean) / scale) * coef).sum(-1)  # [T,14,7]
    valid = cf.valid.numpy().astype(bool)
    n = valid.sum(0)
    total = np.where(valid, contrib, 0.0).sum(0)
    out = np.full(n.shape, np.nan)
    np.divide(total, n, out=out, where=n > 0)
    return out


def _load_json(out_dir: str, name: str) -> dict:
    path = os.path.join(out_dir, name)
    if not os.path.exists(path):
        raise FileNotFoundError('%s not found; run run_bilateral.py first' % path)
    with open(path) as fp:
        return json.load(fp)


def _load_results_and_audit(out_dir: str) -> Tuple[dict, dict]:
    """results.json and audit.json, refusing an audit made for another run."""
    results = _load_json(out_dir, 'results.json')
    audit = _load_json(out_dir, 'audit.json')
    if audit.get('config_hash') != results['config_hash']:
        raise ValueError('audit.json (config_hash %s) does not match results.json '
                         '(config_hash %s); re-run python run_bilateral.py audit'
                         % (audit.get('config_hash'), results['config_hash']))
    return results, audit


def _interval(ci) -> list:
    return [ci[0], ci[1]] if ci else [None, None]


def write_tables(out_dir: str) -> None:
    results, audit = _load_results_and_audit(out_dir)
    rows = []
    for arm, a in results['arms'].items():
        sec = a['secondary']
        rows.append({
            'arm': arm, 'mean_auc': a['mean_auc'],
            'ci_low': a['ci95'][0], 'ci_high': a['ci95'][1],
            'log_loss': sec['log_loss'], 'brier': sec['brier'],
            'sensitivity': sec['sensitivity'], 'specificity': sec['specificity'],
            'fold_acc_sd': sec['fold_acc_sd'], 'seed_auc_sd': sec['seed_auc_sd'],
            'nuisance_plus_arm_auc': audit['arms'][arm]['nuisance_plus_arm_auc'],
            'label': audit['arms'][arm]['label']})
    pd.DataFrame(rows, columns=ARM_COLUMNS).to_csv(os.path.join(out_dir, 'arm_table.csv'),
                                                    index=False)
    rows = [{'variable': v, 'auc': auc, 'ci_low': None, 'ci_high': None}
            for v, auc in audit['single_variable_auc'].items()]
    for name, key in (('nuisance_only_model', 'nuisance_only'), ('mask_only_control', 'mask_only')):
        lo, hi = _interval(audit[key]['ci95'])
        rows.append({'variable': name, 'auc': audit[key]['mean_auc'], 'ci_low': lo, 'ci_high': hi})
    pd.DataFrame(rows, columns=['variable', 'auc', 'ci_low', 'ci_high']).to_csv(
        os.path.join(out_dir, 'audit_table.csv'), index=False)
    rows = []
    for c in results['comparisons']:
        diff, delong = c['paired_diff'], c['delong_repeat1']
        lo, hi = _interval(diff['ci95'])
        rows.append({'a': c['a'], 'b': c['b'], 'delta': diff['delta'], 'ci_low': lo, 'ci_high': hi,
                     'p': diff['p'], 'delong_delta_auc_pct': delong['delong_delta_auc_pct'],
                     'delong_p': delong['delong_p']})
    pd.DataFrame(rows, columns=COMPARISON_COLUMNS).to_csv(
        os.path.join(out_dir, 'comparison_table.csv'), index=False)


def _pick(idx: List[int], score: np.ndarray, n_each: int) -> List[int]:
    return sorted(idx, key=lambda i: -abs(score[i] - 0.5))[:n_each]


def write_asymmetry_maps(exams, feats, out_dir: str, n_each: int = 3) -> None:
    results, _ = _load_results_and_audit(out_dir)
    score = np.array(results['arms']['asym_full']['scores'][0][0], dtype=float)
    y = np.array(results['y'])
    correct = (score >= 0.5).astype(int) == y
    groups = [('correct', _pick([i for i in range(len(y)) if correct[i]], score, n_each)),
              ('wrong', _pick([i for i in range(len(y)) if not correct[i]], score, n_each))]

    run_dir = os.path.join(out_dir, 'runs', results['config_hash'], 'asym_full')
    readouts = []
    for f in range(len(results['folds'][0])):
        path = os.path.join(run_dir, 'readout_r0_f%d.npz' % f)
        if not os.path.exists(path):
            raise FileNotFoundError('%s not found' % path)
        with np.load(path) as z:
            readouts.append({k: z[k] for k in ('coef', 'mean', 'scale', 'test_idx')})

    maps = {}
    for _, members in groups:
        for i in members:
            ro = next(r for r in readouts if i in r['test_idx'])
            maps[i] = cell_score_map(feats[i], ro['coef'], ro['mean'], ro['scale'])
    lim = max([float(np.nanmax(np.abs(m))) for m in maps.values() if np.isfinite(m).any()] + [1e-9])

    ncol = max(n_each, 1)
    fig, axes = plt.subplots(2, ncol, figsize=(3.0 * ncol + 1.2, 6.8), squeeze=False,
                             constrained_layout=True, facecolor='white')
    for r, (name, members) in enumerate(groups):
        for c in range(ncol):
            ax = axes[r][c]
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel('%s classification' % name, fontsize=11)
            if c >= len(members):
                for side in ax.spines.values():
                    side.set_visible(False)
                if c == 0:
                    ax.text(0.5, 0.5, 'none', ha='center', va='center',
                            transform=ax.transAxes, color='0.4')
                continue
            i = members[c]
            ax.imshow(exams[i].frames[0, 0].numpy(), cmap='gray', vmin=-2.5, vmax=2.5)
            up = np.kron(maps[i], np.ones((16, 16)))  # 14x7 -> 224x112, nearest neighbour
            full = np.full((224, 224), np.nan)
            full[:, :112] = up
            full[:, 112:] = up[:, ::-1]
            ax.imshow(np.ma.masked_invalid(full), cmap='RdBu_r', vmin=-lim, vmax=lim,
                           alpha=0.6)
            ax.set_title('%s | %s | score %.2f' % (
                exams[i].patient_id, 'malignant' if y[i] else 'healthy', score[i]), fontsize=8.5)
    # a separate mappable keeps the colour bar opaque (the panel overlays are semi-transparent)
    sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(-lim, lim))
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.8, pad=0.02)
    cb.set_label(COLORBAR_LABEL)
    fig.savefig(os.path.join(out_dir, 'asymmetry_maps.png'), dpi=150, facecolor='white')
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='outputs/bilateral_v2')
    args = p.parse_args(argv)
    exams = load_cache()
    feats = extract_all(exams, out_path=os.path.join(args.out, 'cell_features.pt'))
    write_tables(args.out)
    write_asymmetry_maps(exams, feats, args.out)
    for name in OUTPUTS:
        print(os.path.join(args.out, name))
    for note in _load_json(args.out, 'audit.json')['notes']:
        print('note: %s' % note)
    return 0


if __name__ == '__main__':
    sys.exit(main())
