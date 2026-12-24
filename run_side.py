"""Command line for the affected-side experiment: is the breast with cancer the warmer one?

Run these from the repository root, in this order. Stop at the first step that fails.

Before the lock (no command here shows which side any woman is affected on):

 1. python run_side.py prepare       prepare and measure every picture; list the pictures to look at
                                     and every picture that fails (outputs/side_v1/private/picture_check.json);
                                     if any picture fails, stop there and ask the owner
 2. python run_side.py qc            contact sheets in outputs/side_v1/qc/ for a visual check
 3. python run_side.py acceptance    planted-warmth check of the main test (no labels);
                                     if it fails, do not lock: stop and report to the owner
 4. python run_side.py check-labels  the four label counts only
 5. python run_side.py rehearse --seed 1
    python run_side.py rehearse --seed 2
                                     full pipeline with shuffled sides, into
                                     outputs/side_v1/private/rehearsal_<seed>/, which must not exist yet
                                     Preparation rules do not change once a rehearsal has been looked at.

The lock:

 6. python run_side.py lock          write side/lock.json and print steps 7 to 12
 7. git add side/ run_side.py && git commit
 8. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest tests -q
 9. git log --oneline HEAD -- '*asymmetry_maps.png'     must print nothing: the tag publishes this history
10. git tag -a affected-side-lock
11. git push origin affected-side-lock                  the tag only; the branch is not pushed
12. python run_side.py verify        check the lock and the published tag; reads no side, logs nothing

The one real run:

13. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_side.py run
                                     verifies the lock, then writes aggregate results to
                                     outputs/side_v1/run_<n>/ and a line per event to
                                     outputs/side_v1/run_log.jsonl, always in that folder
14. git status --short -uall outputs/side_v1            must list only the run log and the run folder's
                                                        JSON, CSV and one figure
15. git add outputs/side_v1 && git commit

If the run crashes, read the last line of the run log:

- "results_written": true counts as a run. Keep its folder; if a fix and another run follow, report both.
- "results_written": false: no score was written, so it does not count as a run; report the crash.
- only a "start" line (the process was killed): apply the same rule to results.json in the newest run
  folder; if that folder already belongs to an earlier log line, the killed run wrote nothing.

A fix after the lock always needs a new lock under a new tag name, in this order: fix; change LOCK_TAG
in side/lock.py (affected-side-lock-2); python run_side.py lock; commit, with any changed tests; run the
tests and the history check (steps 8 and 9); tag the new name; tell the owner and get approval before
pushing the new tag and running again; push that tag; python run_side.py verify; run (step 13). LOCK_TAG
is part of the locked code, so changing it after tagging does not work. A published tag is never moved.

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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torchvision

import side.main_test as main_test_module
import side.measure as measure_module
import side.outline as outline_module
import side.prepare as prepare_module
from bilateral import circuit as circuit_module
from bilateral.pooling import pool_exam
from bilateral.train_circuit import EPOCH_GRID
from bilateral.trunk import build_trunk
from side import learned, odd_circuit, odd_models
from side.cohort import check_counts, read_cohort, read_sides
from side.learned import run_learned, summarise
from side.lock import LOCK_FILE, LOCK_TAG, log_event, verify_lock, write_lock
from side.main_test import WARMER, WARMER_WITH_LIMIT, permutation_p, run_main_test, stratified_bootstrap
from side.measure import SideData, breast_difference, measure_all, regional_temperatures, side_nuisance
from side.planted import acceptance
from side.prepare import PictureCheck, Prepared, contact_sheet, prepare, prepare_and_check
from side.radiometric import decode_flir_jpeg

ROOT = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(ROOT, 'dataset', 'breast-thermography', 'Diagnostics.xlsx')
DATA_DIR = os.path.join(ROOT, 'dataset', 'breast-thermography')
NETWORK = torchvision.models.ResNet18_Weights.IMAGENET1K_V1   # what build_trunk(pretrained=True) loads
WEIGHTS = os.path.join(torch.hub.get_dir(), 'checkpoints', os.path.basename(NETWORK.url))
DEFAULT_OUT = os.path.join('outputs', 'side_v1')   # under ROOT; .gitignore covers its private files

# Known counts of the cohort, used only to make shuffled sides for the rehearsal.
N_CARCINOMA, N_CARCINOMA_LEFT = 35, 17
N_BENIGN, N_BENIGN_LEFT = 82, 48
N_REPEATS = 10
N_PERM = 100_000
RESULTS_FILE = 'results.json'
SCORE_TEXT = "patient's left minus right, degC"
ORIENTATION = ("left means the patient's left breast, which is in the right half of the picture; "
               "y = 1 means the left breast is affected; hot_side score = " + SCORE_TEXT)
SHARED_ALSO = 'shared conditions also predict the side in this cohort'
SHARED_NOT = 'not explained by the shared conditions we could measure'
UNUSUAL_MADS = 3   # `prepare` lists midlines and widths further than this many median absolute deviations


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


def check_pictures(women: Sequence[str]) -> Tuple[List[PictureCheck], Dict[str, str]]:
    """Prepare and measure every picture, one at a time, without labels.

    Returns the check numbers of every picture that could be prepared, and the reason for every
    picture that could not be found, prepared or measured.
    """
    checks, failures = [], {}
    for w in women:
        try:
            item, check = prepare_and_check(w, decode_flir_jpeg(list_pictures([w], DATA_DIR)[0]))
            checks.append(check)
            numbers = [*regional_temperatures(item), side_nuisance(item), [breast_difference(item)]]
            if not np.isfinite(np.concatenate(numbers)).all():
                raise ValueError(f'{w}: a measurement is not a finite number')
        except ValueError as e:
            failures[w] = str(e)
    return checks, failures


def _unusual(values: Sequence[float]) -> np.ndarray:
    """True where a value is more than UNUSUAL_MADS median absolute deviations from the median."""
    v = np.asarray(values, dtype=float)
    distance = np.abs(v - np.median(v))
    return distance > UNUSUAL_MADS * np.median(distance)


def reasons_to_look(checks: Sequence[PictureCheck]) -> List[List[str]]:
    """Per picture, why a person should look at it before the lock. It changes no picture."""
    if not checks:
        return []
    midline, width = _unusual([c.mid_x for c in checks]), _unusual([c.torso_columns for c in checks])
    return [[text for text, applies in (('possible wall inside the outline', c.wall_pixels > 0),
                                        ('torso touches the picture edge', c.touches_edge),
                                        ('midline', m), ('torso width', w)) if applies]
            for c, m, w in zip(checks, midline, width)]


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
    """The constants listed here, read from where the code uses them. The list is not complete:
    the locked commit fixes everything else."""
    prep, meas = prepare_module, measure_module
    return {
        'orientation': ORIENTATION,
        'n_perm': int(n_perm),
        'perm_seed': _default(permutation_p, 'seed'),
        'perm_tie_tolerance': main_test_module._TOL,
        'alpha': main_test_module.ALPHA,
        'main_test_ci_percentiles': list(main_test_module.CI_PERCENTILES),
        'main_test_bootstrap_draws': _default(main_test_module._group, 'n_boot'),
        'main_test_bootstrap_seed': _default(stratified_bootstrap, 'seed'),
        'learned_bootstrap_draws': learned.N_BOOT,
        'learned_bootstrap_seed': learned.BOOT_SEED,
        'cv_folds': learned.CV_FOLDS,
        'cv_repeats': int(n_repeats),
        'cv_seed': learned.CV_SEED,
        'penalty_inner_folds': odd_models.PENALTY_INNER_FOLDS,
        'epoch_inner_folds': odd_circuit.EPOCH_INNER_FOLDS,
        'epoch_grid': [int(e) for e in epoch_grid],
        'learning_rate': _default(odd_circuit.train_odd_circuit, 'lr'),
        'C_GRID': list(odd_models.C_GRID),
        'logistic_max_iter': odd_models.MAX_ITER,
        'scale_guard': odd_models._TINY,
        'readout_scale_floor': odd_models._SCALE_FLOOR,
        'model_seed_counts': dict(learned.MODELS),
        'shared_only_seed': learned.SHARED_SEED,
        'comparisons': [list(c) for c in learned.COMPARISONS],
        'ungated_comparisons': learned.N_UNGATED,
        'gate_threshold': learned.GATE_THRESHOLD,
        'equivalence_margin': learned.EQUIVALENCE,
        'harmonics': {
            'base_seed': odd_models.HARMONIC_SEED,
            'drawn': odd_models.HARMONICS_DRAWN,
            'available': odd_models.N_HARMONICS,
            'max_order': odd_models.MAX_ORDER,
        },
        'circuit': {'layers': circuit_module.N_LAYERS, 'readouts': odd_circuit.N_READOUTS},
        'network': {
            'weights': str(NETWORK),
            'weights_file': os.path.basename(WEIGHTS),
            'pooled_cells': _default(pool_exam, 'top_k'),
        },
        'preparation': {
            'picture_width': prep.PICTURE_W, 'size': prep.SIZE,
            'torso_rows': list(prep.TORSO_ROWS), 'torso_fraction': prep.TORSO_FRACTION,
            'top_crop': prep.TOP_CROP, 'mask_level': prep.MASK_LEVEL,
            'min_torso_columns': prep.MIN_TORSO_COLUMNS,
            'min_half_width': prep.MIN_HALF_WIDTH,
            'max_half_width': prep.MAX_HALF_WIDTH,
            'min_background_pixels': prep.MIN_BACKGROUND_PIXELS,
            'wall_margin': prep.WALL_MARGIN, 'warm_margin': prep.WARM_MARGIN,
            'region_rows': list(prep.REGION_ROWS),
        },
        'outline': {name.lower(): list(value) if isinstance(value, tuple) else value
                    for name, value in vars(outline_module).items() if name.isupper()},
        'measurement': {
            'min_region_pixels': meas.MIN_REGION_PIXELS,
            'region_top': meas.REGION_TOP, 'row_split': meas.ROW_SPLIT, 'region_bottom': meas.REGION_BOTTOM,
            'outer_cols': list(meas.OUTER_COLS), 'inner_cols': list(meas.INNER_COLS),
            'nuisance_area_rows': list(meas.AREA_ROWS), 'nuisance_width_rows': list(meas.WIDTH_ROWS),
            'nominal_mid': meas.NOMINAL_MID,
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
        labels = [f"Patient's {side} affected\n(n = {len(d)})" for side, d in zip(('left', 'right'), data)]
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
    axes[0].set_ylabel("Patient's left minus right breast temperature (°C)")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, facecolor='white')
    plt.close(fig)
    return buf.getvalue()


def _tables(main: dict, summary: dict) -> Dict[str, str]:
    """File name -> CSV text of the three aggregate tables."""
    main_rows = [(g, main[g]['n'], main[g]['auc'], main[g]['ci95'][0], main[g]['ci95'][1],
                  main[g].get('p'), main[g].get('p_adjusted'), main[g].get('auc_adjusted'), SCORE_TEXT)
                 for g in ('carcinoma', 'benign', 'all')]
    model_rows = [(m, g, v[g]['auc'], v[g]['ci95'][0], v[g]['ci95'][1])
                  for m, v in summary['models'].items() for g in ('all', 'carcinoma')]
    comp_rows = []
    for c in summary['comparisons']:
        for g in ('all', 'carcinoma'):  # the verdict belongs to the all-women interval
            comp_rows.append((c['a'], c['b'], g, c[g]['delta'], c[g]['ci95'][0], c[g]['ci95'][1],
                              c['gated'], c['verdict'] if g == 'all' else None))
    return {
        'main_test.csv': _csv_text(('group', 'n', 'auc', 'ci_low', 'ci_high', 'p', 'p_adjusted',
                                    'auc_adjusted', 'score'), main_rows),
        'models.csv': _csv_text(('model', 'group', 'auc', 'ci_low', 'ci_high'), model_rows),
        'comparisons.csv': _csv_text(('a', 'b', 'group', 'delta', 'ci_low', 'ci_high', 'gated',
                                      'verdict'), comp_rows),
    }


def _write_scores(path: str, data: SideData, y: np.ndarray, scores: Dict[str, np.ndarray]) -> None:
    buf = io.BytesIO()
    np.savez(buf, women=np.array(data.women), y=y, carcinoma=np.asarray(data.carcinoma).astype(bool),
             hot=np.asarray(data.hot, dtype=float), **{k: np.asarray(v) for k, v in scores.items()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'xb') as f:  # never overwrites earlier scores
        f.write(buf.getvalue())


def shared_conditions(claim: str, models: dict) -> dict:
    """The AUC and interval on which shared conditions are judged (all women), and the fixed sentence.
    The sentence is None unless the claim says that the breast with cancer tends to be the warmer one."""
    judged = models['shared_only']['all']
    sentence = None
    if claim in (WARMER, WARMER_WITH_LIMIT):
        sentence = SHARED_ALSO if judged['ci95'][0] > 0.5 else SHARED_NOT
    return {'auc': judged['auc'], 'ci95': list(judged['ci95']), 'sentence': sentence}


def run_pipeline(data: SideData, y, out_dir: str, lock_info: Optional[dict], n_repeats: int = N_REPEATS,
                 epoch_grid: tuple = EPOCH_GRID, n_perm: int = N_PERM,
                 scores_dir: Optional[str] = None) -> dict:
    """Compute everything, write results.json, then the private scores, and only then build the
    tables and the figure, so an error in those cannot lose the results.

    Only aggregates go into `out_dir`. Per-woman scores go to `scores_dir` (ignored by git) when given.
    """
    scores_path = None
    if scores_dir is not None:
        scores_path = os.path.join(scores_dir, os.path.basename(os.path.normpath(out_dir)) + '_scores.npz')
        if os.path.lexists(scores_path):
            raise FileExistsError(f'{scores_path} already exists; scores are never overwritten')
    carcinoma = np.asarray(data.carcinoma).astype(bool)
    hot = np.asarray(data.hot, dtype=float)

    main = run_main_test(hot, data.nuisance, y, carcinoma, n_perm=n_perm)  # refuses bad labels
    y = np.asarray(y).ravel().astype(int)
    scores = run_learned(data, y, n_repeats, epoch_grid)
    summary = summarise(scores, y, carcinoma)
    results = {
        'main_test': main,
        'models': summary['models'],
        'gate_open': summary['gate_open'],
        'comparisons': summary['comparisons'],
        'shared_conditions': shared_conditions(main['claim'], summary['models']),
        'natural_offset': {'mean': float(hot.mean()), 'sd': float(hot.std(ddof=1))},
        'lock': lock_info,
        'settings': _settings(n_repeats, epoch_grid, n_perm),
        'rehearsal': lock_info is None,
    }
    text = json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + '\n'  # strict JSON

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, RESULTS_FILE), 'x') as f:  # never overwrites an earlier result
        f.write(text)
    if scores_path is not None:
        _write_scores(scores_path, data, y, scores)

    for name, content in _tables(main, summary).items():
        with open(os.path.join(out_dir, name), 'x', newline='') as f:
            f.write(content)
    figure = _figure_bytes(hot, y, carcinoma)
    with open(os.path.join(out_dir, 'side_difference.png'), 'xb') as f:
        f.write(figure)
    return results


def _results_written(run_dir: Optional[str]) -> bool:
    """True when `run_dir` holds a complete results.json."""
    if run_dir is None:
        return False
    try:
        with open(os.path.join(run_dir, RESULTS_FILE)) as f:
            json.load(f)
        return True
    except (OSError, ValueError):
        return False


# ---- commands ------------------------------------------------------------------------------

def _inputs():
    cohort = read_cohort(XLSX)
    return cohort, list_pictures(list(cohort.index), DATA_DIR)


def cmd_prepare(args) -> None:
    checks, failures = check_pictures(list(read_cohort(XLSX).index))
    reasons = reasons_to_look(checks)
    listing = {c.woman: {'wall_pixels': c.wall_pixels, 'mid_x': c.mid_x, 'torso_columns': c.torso_columns,
                         'touches_edge': c.touches_edge, 'look_at': why} for c, why in zip(checks, reasons)}
    private = os.path.join(args.out, 'private')
    os.makedirs(private, exist_ok=True)
    with open(os.path.join(private, 'picture_check.json'), 'w') as f:
        json.dump({'women': listing, 'failures': failures}, f, indent=2)

    print(f'{"woman":<10}{"wall":>8}{"midline":>9}{"width":>7}  edge')
    for c in checks:
        print(f'{c.woman:<10}{c.wall_pixels:>8}{c.mid_x:>9.1f}{c.torso_columns:>7}  {"yes" if c.touches_edge else "-"}')
    flagged = [f'  {c.woman}: {", ".join(why)}' for c, why in zip(checks, reasons) if why]
    print('\n'.join(['look at these pictures:', *flagged]) if flagged else 'look at these pictures: none')
    good = sum(c.woman not in failures for c in checks)
    print(f'prepared {good} pictures')
    print('\n'.join(['failed:', *(f'  {why}' for why in failures.values())]) if failures else 'failed: none')
    if failures:
        print('stop here and ask the owner')
        raise SystemExit(1)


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
    if not res['passed']:
        print('acceptance failed: do not lock; stop and report to the owner')
        raise SystemExit(1)


def cmd_check_labels(args) -> None:
    print(json.dumps(check_counts(XLSX), indent=2))


def cmd_rehearse(args) -> None:
    private = os.path.join(args.out, 'private')
    out_dir = os.path.join(private, f'rehearsal_{args.seed}')
    earlier = [p for p in (out_dir, out_dir + '_scores.npz') if os.path.lexists(p)]
    if earlier:
        raise SystemExit(f'already there: {" and ".join(earlier)}; delete it or use another seed')
    cohort, pictures = _inputs()
    data = measure_pictures(pictures, cohort)
    y = shuffled_sides(data.carcinoma, args.seed)
    os.makedirs(out_dir, exist_ok=False)
    run_pipeline(data, y, out_dir, None, scores_dir=private)
    print(f'rehearsal {args.seed} written to {out_dir}')


def cmd_lock(args) -> None:
    cohort, pictures = _inputs()
    write_lock(pictures, XLSX, WEIGHTS, out=os.path.join(ROOT, LOCK_FILE))
    print(f'wrote {LOCK_FILE}. Next, by hand, stopping at the first step that fails:\n'
          '  git add side/ run_side.py\n'
          '  git commit -m "lock: affected-side experiment"\n'
          '  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest tests -q\n'
          "  git log --oneline HEAD -- '*asymmetry_maps.png'\n"
          '    (expected: no output)\n'
          f'  git tag -a {LOCK_TAG} -m "Affected-side test fixed before side labels are joined to pictures"\n'
          f'  git push origin {LOCK_TAG}\n'
          '  python run_side.py verify')


def cmd_verify(args) -> None:
    """The lock check of `run` alone: no side is read and nothing is written."""
    _, pictures = _inputs()
    lock = verify_lock(ROOT, pictures, XLSX, WEIGHTS)
    print(f'the lock holds\ntag {LOCK_TAG} at commit {lock.commit}\n{LOCK_FILE} sha256 {lock.lock_sha256}')


def _headline(res: dict) -> str:
    """The claim with its numbers, the two checks that always go beside it, and the natural offset."""
    c = res['main_test']['carcinoma']
    shared, offset = res['shared_conditions'], res['natural_offset']
    return '\n'.join([
        res['main_test']['claim'],
        f'cancer group: AUC {c["auc"]:.3f}, 95% interval {c["ci95"][0]:.3f} to {c["ci95"][1]:.3f}, p = {c["p"]:.5f}',
        f'adjusted for breast size and position: AUC {c["auc_adjusted"]:.3f}, p = {c["p_adjusted"]:.5f}',
        f'shared conditions alone (shared_only, all women): AUC {shared["auc"]:.3f}, '
        f'95% interval {shared["ci95"][0]:.3f} to {shared["ci95"][1]:.3f}',
        *([shared['sentence']] if shared['sentence'] else []),
        f'natural offset, {SCORE_TEXT}, all women: mean {offset["mean"]:.3f}, SD {offset["sd"]:.3f}'])


def cmd_run(args) -> None:
    cohort, pictures = _inputs()
    lock = verify_lock(ROOT, pictures, XLSX, WEIGHTS)
    data = measure_pictures(pictures, cohort)
    os.makedirs(args.out, exist_ok=True)
    log = os.path.join(args.out, 'run_log.jsonl')
    log_event(log, 'start', lock)
    run_dir = None
    try:
        y = read_sides(XLSX, data.women, lock)
        run_dir = next_run_dir(args.out)
        info = {'commit': lock.commit, 'lock_sha256': lock.lock_sha256, 'label_file_sha256': lock.xlsx_sha256}
        res = run_pipeline(data, y, run_dir, info, scores_dir=os.path.join(args.out, 'private'))
        log_event(log, 'scored', lock, run=os.path.basename(run_dir))
    except BaseException as e:
        log_event(log, 'crash', lock, error_type=type(e).__name__,
                  run=None if run_dir is None else os.path.basename(run_dir),
                  results_written=_results_written(run_dir))
        raise
    print(f'results written to {run_dir}')
    print(_headline(res))


COMMANDS = {'prepare': cmd_prepare, 'qc': cmd_qc, 'acceptance': cmd_acceptance,
            'check-labels': cmd_check_labels, 'rehearse': cmd_rehearse, 'lock': cmd_lock,
            'verify': cmd_verify, 'run': cmd_run}
NO_OUT = ('verify', 'run')   # `verify` writes nothing; `run` writes to DEFAULT_OUT only


def _resolve_out(out: str) -> str:
    """Real path of `out`. Inside the repository only outputs/side_v1 is allowed, because only
    there does git ignore the pictures and the files with IDs."""
    root = os.path.realpath(ROOT)
    real = os.path.realpath(os.path.join(root, out))  # an absolute `out` replaces root
    if real == os.path.join(root, DEFAULT_OUT):
        return real
    folder = real
    while True:  # samefile also catches another spelling of the same folder
        if folder == root or (os.path.exists(folder) and os.path.exists(root) and os.path.samefile(folder, root)):
            raise ValueError(f'--out must be {DEFAULT_OUT} or a folder outside the repository')
        parent = os.path.dirname(folder)
        if parent == folder:
            return real
        folder = parent


def _run_out() -> str:
    """ROOT/outputs/side_v1, the one place for the run log and the results; never a link to elsewhere."""
    fixed = os.path.join(os.path.realpath(ROOT), DEFAULT_OUT)
    if os.path.realpath(fixed) != fixed:
        raise ValueError(f'{DEFAULT_OUT} must be a real folder in the repository, not a link')
    return fixed


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        if name not in NO_OUT:
            p.add_argument('--out', default=DEFAULT_OUT, help='output folder: outputs/side_v1 (default) or a folder outside the '
                                'repository; relative paths start at the repository root')
        if name == 'rehearse':
            p.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    try:
        if args.command == 'run':
            args.out = _run_out()
        elif args.command not in NO_OUT:
            args.out = _resolve_out(args.out)
    except ValueError as e:
        ap.error(str(e))
    COMMANDS[args.command](args)


if __name__ == '__main__':
    main(sys.argv[1:])
