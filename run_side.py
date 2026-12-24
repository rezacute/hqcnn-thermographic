"""Command line for the affected-side experiment: is the breast with cancer the warmer one?

Run the commands in this order, from any folder (paths are resolved from the folder holding
this file):

1. python run_side.py prepare       decode and prepare every picture; list women whose torso
                                    touches the picture edge (outputs/side_v1/private/edge_check.json)
2. python run_side.py qc            contact sheets in outputs/side_v1/qc/ for a visual check
3. python run_side.py acceptance    planted-warmth check of the main test (no labels)
4. python run_side.py check-labels  the four label counts only
5. python run_side.py rehearse --seed N
                                    full pipeline with shuffled sides, into
                                    outputs/side_v1/private/rehearsal_N/
6. python run_side.py lock          write side/lock.json and print the git commands to
                                    commit, tag and push it (this command does none of them)
7. python run_side.py run           the single real run; verifies the lock first, then writes
                                    aggregate results to outputs/side_v1/run_<n>/

Every command decodes and prepares from the pictures; nothing is cached between commands.
Reading the label spreadsheet needs ``openpyxl``, which ``requirements.txt`` does not list.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import io
import json
import os
import sys
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_fill_holes
from skimage.filters import threshold_otsu

import side.main_test as main_test_module
import side.measure as measure_module
import side.prepare as prepare_module
from bilateral.folds import repeated_folds
from bilateral.readout import C_GRID
from bilateral.train_circuit import EPOCH_GRID, LR
from bilateral.trunk import build_trunk
from side import learned
from side.cohort import check_counts, read_cohort, read_sides
from side.learned import run_learned, summarise
from side.lock import LOCK_FILE, LOCK_TAG, log_event, verify_lock, write_lock
from side.main_test import permutation_p, run_main_test, stratified_bootstrap
from side.measure import SideData, measure_all
from side.planted import acceptance
from side.prepare import PICTURE_W, Prepared, contact_sheet, prepare
from side.radiometric import decode_flir_jpeg

ROOT = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(ROOT, 'dataset', 'breast-thermography', 'Diagnostics.xlsx')
DATA_DIR = os.path.join(ROOT, 'dataset', 'breast-thermography')
WEIGHTS = os.path.join(torch.hub.get_dir(), 'checkpoints', 'resnet18-f37072fd.pth')
DEFAULT_OUT = os.path.join(ROOT, 'outputs', 'side_v1')

# Known counts of the cohort, used only to make shuffled sides for the rehearsal.
N_CARCINOMA, N_CARCINOMA_LEFT = 35, 17
N_BENIGN, N_BENIGN_LEFT = 82, 48
N_REPEATS = 10
N_PERM = 100_000


# ---- inputs --------------------------------------------------------------------------------

def list_pictures(women: Sequence[str], root: str) -> List[str]:
    """The one picture of each woman, in the order of `women`; the same list for every command."""
    pictures = []
    for w in women:
        found = [p for p in (os.path.join(root, group, w, f'{w}_anterior.jpg')
                             for group in ('Benign', 'Malignant')) if os.path.isfile(p)]
        if len(found) != 1:
            raise ValueError(f'woman {w}: need exactly one anterior picture, found {len(found)}')
        pictures.append(found[0])
    return pictures


def prepare_pictures(women: Sequence[str], pictures: Sequence[str]) -> List[Prepared]:
    return [prepare(w, decode_flir_jpeg(p)) for w, p in zip(women, pictures)]


def measure_pictures(pictures: Sequence[str], cohort: pd.DataFrame) -> SideData:
    """Decode, prepare and measure every picture. No labels are involved."""
    items = prepare_pictures(list(cohort.index), pictures)
    return measure_all(items, cohort, build_trunk(pretrained=True))


def edge_women(women: Sequence[str], pictures: Sequence[str]) -> List[str]:
    """Women whose torso columns (the rule of side.prepare.prepare) include column 0 or 319."""
    out = []
    for w, p in zip(women, pictures):
        temp = np.asarray(decode_flir_jpeg(p), dtype=np.float64)
        mask = binary_fill_holes(temp > threshold_otsu(temp))
        cols = np.flatnonzero(mask[60:220].mean(axis=0) > 0.5)
        if len(cols) and (cols[0] == 0 or cols[-1] == PICTURE_W - 1):
            out.append(w)
    return sorted(out)


# ---- helpers -------------------------------------------------------------------------------

def shuffled_sides(carcinoma: np.ndarray, seed: int) -> np.ndarray:
    """Random sides with the cohort's known counts per group; never touches the label file."""
    ca = np.asarray(carcinoma).astype(bool)
    if int(ca.sum()) != N_CARCINOMA or int((~ca).sum()) != N_BENIGN:
        raise ValueError('shuffled_sides needs the known cohort: 35 carcinoma and 82 benign women')
    rng = np.random.default_rng(seed)
    y = np.zeros(len(ca), dtype=int)
    for members, n_left in ((np.flatnonzero(ca), N_CARCINOMA_LEFT), (np.flatnonzero(~ca), N_BENIGN_LEFT)):
        y[rng.choice(members, size=n_left, replace=False)] = 1
    return y


def next_run_dir(base: str) -> str:
    """Create and return base/run_<n> with the first n that does not exist; never reuses one."""
    os.makedirs(base, exist_ok=True)
    n = 1
    while True:
        path = os.path.join(base, f'run_{n}')
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            n += 1


def _default(fn, name):
    return inspect.signature(fn).parameters[name].default


def _settings(n_repeats: int, epoch_grid: tuple, n_perm: int) -> dict:
    return {
        'n_perm': int(n_perm),
        'perm_seed': _default(permutation_p, 'seed'),
        'main_test_bootstrap_draws': _default(main_test_module._group, 'n_boot'),
        'main_test_bootstrap_seed': _default(stratified_bootstrap, 'seed'),
        'learned_bootstrap_draws': learned.N_BOOT,
        'learned_bootstrap_seed': 0,
        'cv_folds': 5,
        'cv_repeats': int(n_repeats),
        'cv_seed': _default(repeated_folds, 'seed'),
        'epoch_grid': [int(e) for e in epoch_grid],
        'learning_rate': LR,
        'C_GRID': list(C_GRID),
        'model_seed_counts': dict(learned.MODELS),
        'comparisons': [list(c) for c in learned.COMPARISONS],
        'ungated_comparisons': learned.N_UNGATED,
        'equivalence_margin': learned.EQUIVALENCE,
        'preparation': {
            'picture_width': prepare_module.PICTURE_W, 'size': prepare_module.SIZE,
            'min_torso_columns': prepare_module.MIN_TORSO_COLUMNS,
            'min_half_width': prepare_module.MIN_HALF_WIDTH,
            'max_half_width': prepare_module.MAX_HALF_WIDTH,
            'min_background_pixels': prepare_module.MIN_BACKGROUND_PIXELS,
            'region_rows': list(prepare_module.REGION_ROWS),
            'min_region_pixels': measure_module.MIN_REGION_PIXELS,
            'row_split': measure_module.ROW_SPLIT,
            'outer_cols': list(measure_module.OUTER_COLS),
            'inner_cols': list(measure_module.INNER_COLS),
            'width_rows': list(measure_module.WIDTH_ROWS),
        },
        'shared_only': 'class-weighted logistic regression with intercept',
    }


def _cell(v):
    return '' if v is None else v


def _csv_text(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(header)
    for r in rows:
        w.writerow([_cell(v) for v in r])
    return buf.getvalue()


def _figure_bytes(hot: np.ndarray, y: np.ndarray, carcinoma: np.ndarray) -> bytes:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharey=True, facecolor='white')
    for ax, (title, grp) in zip(axes, (('Carcinoma', carcinoma), ('Benign', ~carcinoma))):
        data = [hot[grp & (y == 1)], hot[grp & (y == 0)]]
        labels = [f'{side} affected\n(n = {len(d)})' for side, d in zip(('left', 'right'), data)]
        ax.set_facecolor('white')
        ax.axhline(0.0, color='0.35', linewidth=0.6, zorder=1)
        bp = ax.boxplot(data, showfliers=False, widths=0.5, patch_artist=True, zorder=2)
        for patch, colour in zip(bp['boxes'], ('#4C78A8', '#E08A3C')):
            patch.set(facecolor=colour, alpha=0.75, edgecolor='0.2')
        for m in bp['medians']:
            m.set(color='black', linewidth=1.6)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Left minus right breast temperature (°C)')
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, facecolor='white')
    plt.close(fig)
    return buf.getvalue()


def run_pipeline(data: SideData, y, out_dir: str, lock_info: Optional[dict], n_repeats: int = N_REPEATS,
                 epoch_grid: tuple = EPOCH_GRID, n_perm: int = N_PERM,
                 scores_dir: Optional[str] = None) -> dict:
    """Compute everything, then write results.json first and the tables and figure after it.

    Only aggregates go into `out_dir`. Per-woman scores go to `scores_dir` (ignored by git) when given.
    """
    y = np.asarray(y).astype(int)
    carcinoma = np.asarray(data.carcinoma).astype(bool)
    hot = np.asarray(data.hot, dtype=float)

    main = run_main_test(hot, data.nuisance, y, carcinoma, n_perm=n_perm)
    scores = run_learned(data, y, n_repeats, epoch_grid)
    summary = summarise(scores, y, carcinoma)
    results = {
        'main_test': main,
        'models': summary['models'],
        'gate_open': summary['gate_open'],
        'comparisons': summary['comparisons'],
        'natural_offset': {'mean': float(hot.mean()), 'sd': float(hot.std(ddof=1))},
        'lock': lock_info,
        'settings': _settings(n_repeats, epoch_grid, n_perm),
        'rehearsal': lock_info is None,
    }
    text = json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + '\n'  # strict JSON

    main_rows = [(g, main[g]['n'], main[g]['auc'], main[g]['ci95'][0], main[g]['ci95'][1],
                  main[g].get('p'), main[g].get('p_adjusted'), main[g].get('auc_adjusted'))
                 for g in ('carcinoma', 'benign', 'all')]
    model_rows = [(m, g, v[g]['auc'], v[g]['ci95'][0], v[g]['ci95'][1])
                  for m, v in summary['models'].items() for g in ('all', 'carcinoma')]
    comp_rows = []
    for c in summary['comparisons']:
        for g in ('all', 'carcinoma'):  # the verdict belongs to the all-women interval
            comp_rows.append((c['a'], c['b'], g, c[g]['delta'], c[g]['ci95'][0], c[g]['ci95'][1],
                              c['gated'], c['verdict'] if g == 'all' else None))
    tables = {
        'main_test.csv': _csv_text(('group', 'n', 'auc', 'ci_low', 'ci_high', 'p', 'p_adjusted',
                                    'auc_adjusted'), main_rows),
        'models.csv': _csv_text(('model', 'group', 'auc', 'ci_low', 'ci_high'), model_rows),
        'comparisons.csv': _csv_text(('a', 'b', 'group', 'delta', 'ci_low', 'ci_high', 'gated',
                                      'verdict'), comp_rows),
    }
    figure = _figure_bytes(hot, y, carcinoma)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'results.json'), 'x') as f:  # never overwrites an earlier result
        f.write(text)
    for name, content in tables.items():
        with open(os.path.join(out_dir, name), 'x', newline='') as f:
            f.write(content)
    with open(os.path.join(out_dir, 'side_difference.png'), 'xb') as f:
        f.write(figure)
    if scores_dir is not None:
        os.makedirs(scores_dir, exist_ok=True)
        np.savez(os.path.join(scores_dir, os.path.basename(os.path.normpath(out_dir)) + '_scores.npz'),
                 women=np.array(data.women), y=y, carcinoma=carcinoma, hot=hot,
                 **{k: np.asarray(v) for k, v in scores.items()})
    return results


# ---- commands ------------------------------------------------------------------------------

def _inputs():
    cohort = read_cohort(XLSX)
    return cohort, list_pictures(list(cohort.index), DATA_DIR)


def cmd_prepare(args) -> None:
    cohort, pictures = _inputs()
    items = prepare_pictures(list(cohort.index), pictures)
    edge = edge_women(list(cohort.index), pictures)
    private = os.path.join(args.out, 'private')
    os.makedirs(private, exist_ok=True)
    with open(os.path.join(private, 'edge_check.json'), 'w') as f:
        json.dump(edge, f, indent=2)
    print(f'prepared {len(items)} pictures')
    print('torso touches the picture edge: ' + (', '.join(edge) if edge else 'none'))


def cmd_qc(args) -> None:
    cohort, pictures = _inputs()
    paths = contact_sheet(prepare_pictures(list(cohort.index), pictures), os.path.join(args.out, 'qc'))
    print(f'wrote {len(paths)} contact sheets to {os.path.join(args.out, "qc")}')


def cmd_acceptance(args) -> None:
    cohort, pictures = _inputs()
    res = acceptance(prepare_pictures(list(cohort.index), pictures))
    private = os.path.join(args.out, 'private')
    os.makedirs(private, exist_ok=True)
    with open(os.path.join(private, 'acceptance.json'), 'w') as f:
        json.dump(res, f, indent=2, sort_keys=True)
    print(json.dumps(res, indent=2, sort_keys=True))


def cmd_check_labels(args) -> None:
    print(json.dumps(check_counts(XLSX), indent=2))


def cmd_rehearse(args) -> None:
    cohort, pictures = _inputs()
    data = measure_pictures(pictures, cohort)
    y = shuffled_sides(data.carcinoma, args.seed)
    private = os.path.join(args.out, 'private')
    out_dir = os.path.join(private, f'rehearsal_{args.seed}')
    os.makedirs(out_dir, exist_ok=False)
    run_pipeline(data, y, out_dir, None, scores_dir=private)
    print(f'rehearsal {args.seed} written to {out_dir}')


def cmd_lock(args) -> None:
    cohort, pictures = _inputs()
    write_lock(pictures, XLSX, WEIGHTS, out=os.path.join(ROOT, LOCK_FILE))
    print(f'wrote {LOCK_FILE}. Next, by hand:\n'
          f'  git add {LOCK_FILE} && git commit -m "lock: affected-side experiment"\n'
          f'  git tag -a {LOCK_TAG} -m "affected-side lock"\n'
          f'  git push origin HEAD {LOCK_TAG}')


def cmd_run(args) -> None:
    cohort, pictures = _inputs()
    lock = verify_lock(ROOT, pictures, XLSX, WEIGHTS)
    data = measure_pictures(pictures, cohort)
    os.makedirs(args.out, exist_ok=True)
    log = os.path.join(args.out, 'run_log.jsonl')
    log_event(log, 'start', lock)
    try:
        y = read_sides(XLSX, data.women, lock)
        run_dir = next_run_dir(args.out)
        info = {'commit': lock.commit, 'lock_sha256': lock.lock_sha256, 'label_file_sha256': lock.xlsx_sha256}
        res = run_pipeline(data, y, run_dir, info, scores_dir=os.path.join(args.out, 'private'))
        log_event(log, 'scored', lock, run=os.path.basename(run_dir))
    except BaseException as e:
        log_event(log, 'crash', lock, error_type=type(e).__name__)
        raise
    print(f'results written to {run_dir}')
    print(res['main_test']['claim'])


COMMANDS = {'prepare': cmd_prepare, 'qc': cmd_qc, 'acceptance': cmd_acceptance,
            'check-labels': cmd_check_labels, 'rehearse': cmd_rehearse, 'lock': cmd_lock, 'run': cmd_run}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        p.add_argument('--out', default=DEFAULT_OUT, help='output folder (relative paths start at the repository root)')
        if name == 'rehearse':
            p.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    if not os.path.isabs(args.out):
        args.out = os.path.join(ROOT, args.out)
    COMMANDS[args.command](args)


if __name__ == '__main__':
    main(sys.argv[1:])
