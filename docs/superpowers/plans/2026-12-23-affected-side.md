# Affected-Side Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, lock and run one pre-stated test of whether the breast with cancer is the warmer one, plus a fair comparison of the circuit with matched classical models on the same task.

**Architecture:** A new package `side/` decodes real temperatures from the camera files, measures left/right differences, and holds the main test, the learned models and the lock. `run_side.py` drives it. Side labels can only be read through a verified lock. Existing `bilateral/` modules are imported, never edited.

**Tech Stack:** Python 3.9-compatible syntax, NumPy, SciPy, scikit-image, scikit-learn, PyTorch, pandas with openpyxl (installed), PennyLane in tests only, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-affected-side-design.md`

**Out of scope:** the manuscript. It gets its own plan after the results exist.

## Global Constraints

- Before Task 12, no code, test or person joins a side label to a picture or temperature. Only label *counts* may be read (Task 9).
- *L* is the patient's left breast, which is on the **right** of the picture. `y = 1` means the left breast is affected.
- Data: `dataset/breast-thermography/Benign/<id>/<id>_anterior.jpg`, `Malignant/<id>/<id>_anterior.jpg` and `Diagnostics.xlsx`. Never read its `train/`, `val/` or `test/` folders.
- Cohort: 117 women. Carcinoma 17 left, 18 right; benign 48 left, 34 right.
- No averaging of scores across seeds, draws or repeats before computing an AUC.
- No existing file under `bilateral/`, `paper/`, `outputs/path_b_qml/` or `outputs/bilateral_v2/` changes, nor any existing top-level script.
- No patient picture, and no file linking a dataset ID to a score, is committed. Such files go under `outputs/side_v1/private/` or `outputs/side_v1/qc/`, both ignored by git.
- No new dependencies. `exiftool` is not available.
- Run tests from the repository root with `python -m pytest`.

## Review Focus

1. A picture with missing or cut-off thermal data: stop and name the file, never fall back to the grey picture. (Task 1)
2. A torso so far off-centre that one breast is partly outside the picture: stop and name the woman, never guess a midline. (Task 2)
3. A label cell with stray spaces is read normally; an unknown code stops with the woman's ID. (Task 9)
4. A crash, or a second launch: the earlier results and log lines survive. (Task 10)
5. Tied or constant scores: AUC 0.5 and a finite p-value, never NaN. (Tasks 4, 5)

## File Structure

| File | Responsibility |
|---|---|
| `side/radiometric.py` | One camera JPEG to °C |
| `side/outline.py` | Body outline and local wall temperature (added in Task 11) |
| `side/prepare.py` | Mask, midline, crop, breast region, contact sheets |
| `side/measure.py` | All per-woman numbers; no labels |
| `side/main_test.py` | The main test, its two checks and the claim wording |
| `side/odd_models.py` | Sign-flipping features, no-intercept readout |
| `side/odd_circuit.py` | Circuit with sign-flipping readouts, and its training |
| `side/learned.py` | Cross-validated learned models, gate, comparisons |
| `side/planted.py` | Planted-warmth acceptance check |
| `side/cohort.py` | Reads the spreadsheet; the only place side labels are read |
| `side/lock.py` | Creates and verifies the lock; run log |
| `run_side.py` | Command line, results files, tables, figure |
| `tests/side_helpers.py` | Synthetic pictures and files |

---

> **Note.** Tasks 1 to 10 are kept as first written. Where the design or the code differs from them, the design and the code apply.

### Task 1: Decode camera temperatures

**Files:**
- Create: `side/__init__.py` (empty), `side/radiometric.py`, `tests/side_helpers.py`
- Test: `tests/test_side_radiometric.py`

**Interfaces:**
- Produces:
  - `decode_flir_jpeg(path: str) -> np.ndarray[240,320]` (float64, °C); raises `ValueError` containing the file name
  - in helpers: `fake_torso(warm_left: float = 0.0, seed: int = 0, shift: int = 0) -> np.ndarray[240,320]`; `write_flir_jpeg(path: str, temp_c: np.ndarray) -> None`

- [ ] **Step 1: Write the helpers**

`fake_torso`: background 22 °C; torso 33 °C in rows 10–239, columns `60+shift` to `260+shift`; Gaussian noise of SD 0.05 from `default_rng(seed)`; `warm_left` added to torso pixels right of column `160+shift` (the patient's left). `write_flir_jpeg` writes a small grey JPEG and inserts the thermal block described in Step 4 as APP1 segments of at most 65,000 bytes, using R1=16556, R2=0.0460, B=1428, F=1, O=−7340, emissivity 0.95 and reflected temperature 293.15 K, inverting the Step 4 formula.

- [ ] **Step 2: Write the failing tests**

```python
def test_round_trip(tmp_path):
    t = fake_torso(seed=1); p = str(tmp_path / 'IIR0001_anterior.jpg'); write_flir_jpeg(p, t)
    assert np.abs(decode_flir_jpeg(p) - t).max() < 0.05

def test_plain_or_truncated_jpeg_names_the_file(tmp_path):
    plain = str(tmp_path / 'IIR0002_anterior.jpg'); Image.new('L', (320, 240)).save(plain)
    with pytest.raises(ValueError, match='IIR0002_anterior.jpg'): decode_flir_jpeg(plain)
    cut = str(tmp_path / 'IIR0003_anterior.jpg'); write_flir_jpeg(cut, fake_torso()); drop_last_flir_segment(cut)
    with pytest.raises(ValueError, match='IIR0003_anterior.jpg'): decode_flir_jpeg(cut)

@pytest.mark.skipif(not REAL, reason='dataset absent')
def test_every_real_picture_decodes():
    files = glob.glob('dataset/breast-thermography/*/IIR*/*_anterior.jpg'); assert len(files) == 119
    med = [np.median(decode_flir_jpeg(f)) for f in files]
    assert 27 < min(med) and max(med) < 36
```

`drop_last_flir_segment` is a third helper in `tests/side_helpers.py`.

- [ ] **Step 3: Run to verify they fail**

Run: `python -m pytest tests/test_side_radiometric.py -q` — Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 4: Implement `side/radiometric.py`**

- Collect JPEG segments `FF E1` whose payload starts `FLIR\0`. Payload byte 6 is the segment index, byte 7 the last index; data starts at byte 8. Join in index order; a missing index is an error.
- The joined block starts `FFF`. Read the version at 0x14 as big-endian; if it is not between 100 and 199, all header integers are little-endian. Directory offset (uint32) at 0x18, entry count at 0x1C. Each 32-byte entry: type uint16 at 0, offset uint32 at 12, length uint32 at 16. Type 1 is raw data, type 0x20 is camera info.
- Raw data: 32-byte header (width uint16 at 2, height at 4), then little-endian uint16 pixels. Anything other than 320×240 uncompressed is an error.
- Camera info, little-endian: emissivity 0x20, reflected temperature in K 0x28, R1 0x58, B 0x5C, F 0x60 (float32); O 0x308 (int32); R2 0x30C (float32).

```python
planck = lambda kelvin: R1 / (R2 * (np.exp(B / kelvin) - F)) - O
obj = (raw - (1 - emissivity) * planck(reflected)) / emissivity
celsius = B / np.log(R1 / (R2 * (obj + O)) + F) - 273.15
```

A non-finite result is an error.

- [ ] **Step 5: Run to verify they pass**

Run: `python -m pytest tests/test_side_radiometric.py -q` — Expected: 3 passed

- [ ] **Step 6: Commit**

```bash
git add side tests/side_helpers.py tests/test_side_radiometric.py
git commit -m "feat(side): decode camera temperatures from radiometric JPEGs"
```

---

### Task 2: Prepare pictures and contact sheets

**Files:**
- Create: `side/prepare.py`
- Test: `tests/test_side_prepare.py`

**Interfaces:**
- Produces:
  - `@dataclass Prepared`: `woman: str`, `temp: ndarray[224,224] float32 °C`, `mask: ndarray[224,224] bool`, `mid_x: float`, `background: tuple[float, float]` (picture-left, picture-right mean °C)
  - `prepare(woman: str, temp: ndarray[240,320]) -> Prepared`
  - `mirror(p: Prepared) -> Prepared` (exchanges the two breasts)
  - `breast_region(p: Prepared) -> ndarray[224,112] bool` in half-picture coordinates, column 111 at the midline
  - `contact_sheet(items: list[Prepared], out_dir: str) -> list[str]`

- [ ] **Step 1: Write the failing tests**

```python
def test_centres_the_torso():
    p = prepare('W1', fake_torso(shift=20))
    assert p.temp.shape == (224, 224) and abs(p.mid_x - 180) <= 1.5
    assert breast_region(p).sum() > 5000

def test_mirror_twice_is_identity():
    p = prepare('W1', fake_torso(warm_left=1.0)); q = mirror(mirror(p))
    assert np.array_equal(p.temp, q.temp) and p.mid_x == q.mid_x and p.background == q.background

def test_torso_cut_off_by_the_edge_names_the_woman():
    with pytest.raises(ValueError, match='IIR0042'): prepare('IIR0042', fake_torso(shift=-110))

def test_contact_sheet_never_shows_a_diagnosis(tmp_path):
    paths = contact_sheet([prepare(f'W{i}', fake_torso(seed=i)) for i in range(13)], str(tmp_path))
    assert len(paths) == 2 and all('enign' not in q and 'alignant' not in q for q in paths)
```

- [ ] **Step 2: Run to verify they fail** — `python -m pytest tests/test_side_prepare.py -q`, `ModuleNotFoundError`

- [ ] **Step 3: Implement `side/prepare.py`**

- Mask: `temp > threshold_otsu(temp)`, then `binary_fill_holes`. (Replaced in Task 11 on 2026-12-25 by the outline in `side/outline.py`; see the design, pipeline step 2.)
- Midline: columns whose mask mean over rows 60–219 exceeds 0.5; `mid_x = (first + last + 1) / 2`. Fewer than 100 such columns, or a half-width `h = min(mid_x, 320 − mid_x, 140)` below 80, raises `ValueError` with the woman's ID.
- Crop rows 10–239 and `mid_x ± h`; resize temperature bilinearly to 224×224, and the mask the same way, keeping values above 0.5.
- `background`: mean of the pixels outside the mask, on each side of `mid_x` in the original picture, that are at most 2 °C warmer than the estimated local wall. If either side has fewer than 50, both values are the mean over all such pixels.
- `mirror`: flip `temp` and `mask`, swap `background`, `mid_x → 320 − mid_x`.
- `breast_region`: rows 70–179, where a pixel and its mirror are both tissue.
- `contact_sheet`: 12 women per PNG, each with mask outline, midline and region outline, titled with the ID only.

These numbers are the starting values; Task 11 may change them before the lock.

- [ ] **Step 4: Run to verify they pass** — Expected: 4 passed

- [ ] **Step 5: Commit** — `git add side/prepare.py tests/test_side_prepare.py && git commit -m "feat(side): torso mask, midline, breast region and contact sheets"`

---

### Task 3: Per-woman measurements

**Files:**
- Create: `side/measure.py`
- Test: `tests/test_side_measure.py`

**Interfaces:**
- Consumes: `Prepared`, `mirror`, `breast_region` (Task 2); `cell_features`, `build_trunk` (`bilateral.trunk`); `pool_exam` (`bilateral.pooling`)
- Produces:
  - `breast_difference(p) -> float` (left minus right, °C)
  - `regional_temperatures(p) -> tuple[ndarray[4], ndarray[4]]` (L, R); order upper-outer, upper-inner, lower-outer, lower-inner
  - `side_nuisance(p) -> ndarray[8]`
  - `network_difference(items: list[Prepared], trunk) -> ndarray[N,256]`
  - `@dataclass SideData`: `women: list[str]`, `carcinoma: ndarray[N] bool`, `hot: ndarray[N]`, `L, R: ndarray[N,4]`, `net: ndarray[N,256]`, `nuisance: ndarray[N,8]`, `shared: ndarray[N,7]`
  - `measure_all(items, cohort: pd.DataFrame, trunk) -> SideData`. `cohort` is Task 9's table; columns used: `carcinoma`, `age`, `weight`, `height`, `listed_temp`

- [ ] **Step 1: Write the failing tests**

```python
def test_left_is_the_right_of_the_picture():
    p = prepare('W', fake_torso(warm_left=0.5))
    assert breast_difference(p) == pytest.approx(0.5, abs=0.05)
    L, R = regional_temperatures(p); assert np.allclose(L - R, 0.5, atol=0.08)

def test_everything_flips_sign_when_breasts_are_exchanged():
    p = prepare('W', fake_torso(warm_left=0.7, seed=3)); q = mirror(p); trunk = build_trunk(False)
    assert breast_difference(q) == pytest.approx(-breast_difference(p), abs=1e-5)
    assert np.allclose(side_nuisance(q), -side_nuisance(p), atol=1e-5)
    L, R = regional_temperatures(p); Lq, Rq = regional_temperatures(q)
    assert np.allclose(L, Rq, atol=1e-5) and np.allclose(R, Lq, atol=1e-5)
    assert np.allclose(network_difference([q], trunk), -network_difference([p], trunk), atol=1e-3)

def test_warming_the_whole_picture_changes_nothing():
    t = fake_torso(warm_left=0.7, seed=3); p, q = prepare('W', t), prepare('W', t + 2.0); trunk = build_trunk(False)
    assert breast_difference(q) == pytest.approx(breast_difference(p), abs=1e-3)
    assert np.allclose(regional_temperatures(q)[0], regional_temperatures(p)[0], atol=1e-3)
    assert np.allclose(side_nuisance(q), side_nuisance(p), atol=1e-3)
    assert np.allclose(network_difference([q], trunk), network_difference([p], trunk), atol=1e-2)
```

- [ ] **Step 2: Run to verify they fail** — `python -m pytest tests/test_side_measure.py -q`, `ModuleNotFoundError`

- [ ] **Step 3: Implement `side/measure.py`**

- `breast_difference`: mean over `breast_region` of (mirrored picture-right half − picture-left half).
- Regions: rows 70–124 and 125–179; half-picture columns 10–60 (outer) and 61–111 (inner). Each value is the region mean over `breast_region` minus the mean of all tissue. Fewer than 50 pixels raises `ValueError` with the woman's ID and region.
- `side_nuisance`, all left minus right: mask area in rows 70–179; mask width at rows 80, 100, 120, 140, 160; `160 − mid_x`; background temperature.
- `network_difference`: standardise each picture with its own tissue mean and SD (0 outside), run `cell_features`, take `d = fR − fL` (picture-right is the patient's left), return `pool_exam(d) − pool_exam(−d)`.
- `shared` columns: age, weight, height, listed temperature, tissue mean, mean of the two background values, ID number.

- [ ] **Step 4: Run to verify they pass** — Expected: 3 passed

- [ ] **Step 5: Commit** — `git add side/measure.py tests/test_side_measure.py && git commit -m "feat(side): label-free left-minus-right measurements"`

---

### Task 4: Main test

**Files:**
- Create: `side/main_test.py`
- Test: `tests/test_side_main_test.py`

**Interfaces:**
- Consumes: `auc_runs` (`bilateral.evaluate`; accepts 1-D scores and labels)
- Produces:
  - `permutation_p(score: ndarray[n], y: ndarray[n], n_perm: int = 100_000, seed: int = 0) -> float`
  - `stratified_bootstrap(strata: ndarray[n], n_boot: int = 2000, seed: int = 0) -> ndarray[n_boot,n]`
  - `adjust(score: ndarray[n], nuisance: ndarray[n,k]) -> ndarray[n]`
  - `claim(auc: float, p: float, p_adjusted: float) -> str`
  - `run_main_test(hot, nuisance, y, carcinoma, n_perm: int = 100_000) -> dict` with keys `carcinoma`, `benign`, `all`, `claim`

- [ ] **Step 1: Write the failing tests**

```python
def test_p_is_small_for_a_real_effect_and_calibrated_for_none():
    y = np.r_[np.ones(17), np.zeros(18)].astype(int); rng = np.random.default_rng(0)
    assert permutation_p(y + rng.normal(0, .1, 35), y) < 1e-3
    ps = [permutation_p(rng.normal(size=35), y, n_perm=999, seed=i) for i in range(400)]
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.09

def test_reversed_effect_is_also_detected():
    y = np.r_[np.ones(17), np.zeros(18)].astype(int); s = y + np.random.default_rng(1).normal(0, .1, 35)
    assert permutation_p(-s, y) == pytest.approx(permutation_p(s, y), abs=1e-3)

def test_constant_scores_give_chance_not_nan():
    y = np.r_[np.ones(17), np.zeros(18)].astype(int)
    assert permutation_p(np.zeros(35), y) == 1.0

def test_adjustment_is_label_free_and_flips_sign():
    rng = np.random.default_rng(0); X = rng.normal(size=(117, 8)); s = X @ rng.normal(size=8) + rng.normal(size=117)
    r = adjust(s, X); assert np.abs(X.T @ r).max() < 1e-6 and np.allclose(adjust(-s, -X), -r)

def test_claims():
    assert claim(.75, .01, .02) == 'The breast with cancer tends to be the warmer one.'
    assert claim(.75, .01, .20) == 'The breast with cancer tends to be the warmer one, which may reflect breast size or position.'
    assert claim(.25, .01, .02) == 'Temperature differs by side, but either cancer is on the cooler side or the label sides are reversed; unresolved.'
    assert claim(.60, .20, .20) == 'No detectable difference at this sample size.'

def test_benign_is_tested_only_after_cancer_passes():
    rng = np.random.default_rng(2); ca = np.r_[np.ones(35), np.zeros(82)].astype(bool)
    y = np.r_[np.ones(17), np.zeros(18), np.ones(48), np.zeros(34)].astype(int); X = rng.normal(size=(117, 8))
    out = run_main_test(rng.normal(size=117), X, y, ca, n_perm=999)
    assert out['carcinoma']['p'] >= .05 and out['benign']['p'] is None and 'p' not in out['all']
    out = run_main_test(np.where(y == 1, 1., -1.) + rng.normal(0, .3, 117), X, y, ca, n_perm=999)
    assert out['benign']['p'] < .05
```

- [ ] **Step 2: Run to verify they fail** — `python -m pytest tests/test_side_main_test.py -q`, `ModuleNotFoundError`

- [ ] **Step 3: Implement `side/main_test.py`**

- `permutation_p = (1 + #{|A* − 0.5| ≥ |A − 0.5| − 1e-12}) / (n_perm + 1)`. Rank once and permute labels in batches.
- `stratified_bootstrap` resamples with replacement inside each stratum.
- `adjust`: least-squares residual with no intercept, all women together; columns divided by their root-mean-square first (constant columns by 1).
- `claim` passes when `p < 0.05`; the adjusted wording applies when `p_adjusted >= 0.05`.
- `run_main_test`: each group has `n`, `auc`, `ci95` (bootstrap within side). `carcinoma` adds `p`, `p_adjusted`. `benign` gets `p` only if the cancer test has `p < 0.05` **and** AUC above 0.5, otherwise `None`. `all` has no p-value.

- [ ] **Step 4: Run to verify they pass** — Expected: 6 passed

- [ ] **Step 5: Commit** — `git add side/main_test.py tests/test_side_main_test.py && git commit -m "feat(side): warmer-breast test with fixed claim wording"`

---

### Task 5: Sign-flipping features and readout

**Files:**
- Create: `side/odd_models.py`
- Test: `tests/test_side_odd_models.py`

**Interfaces:**
- Consumes: `inner_folds` (`bilateral.folds`), `C_GRID` (`bilateral.readout`)
- Produces:
  - `@dataclass PairScaler`: `c_mean, c_std, d_rms: ndarray[4]`; `cd(L, R) -> (c, d)`; `inputs(L, R) -> (aL, aR)`
  - `fit_scaler(L: ndarray[n,4], R: ndarray[n,4]) -> PairScaler`
  - `odd_classical(c, d) -> ndarray[n,16]`; `odd_harmonic_set() -> list[tuple[int,int,str]]`; `odd_fourier_full(aL, aR) -> ndarray[n,144]`; `odd_fourier(aL, aR, draw: int) -> ndarray[n,16]`
  - `fit_odd_readout(X: ndarray[n,p], y, strata, seed: int = 0) -> OddReadout` with `decision(X) -> ndarray` (log-odds that the left is affected) and `C_`

- [ ] **Step 1: Write the failing tests**

```python
def _lr(n=60, seed=0): g = np.random.default_rng(seed); return g.normal(size=(n, 4)), g.normal(size=(n, 4))

def test_every_feature_flips_sign_on_exchange():
    L, R = _lr(); s = fit_scaler(L, R); c, d = s.cd(L, R); cs, ds = s.cd(R, L)
    assert np.allclose(c, cs) and np.allclose(d, -ds) and np.allclose(odd_classical(cs, ds), -odd_classical(c, d))
    a, b = s.inputs(L, R)
    for f in (odd_fourier_full, lambda x, z: odd_fourier(x, z, 2)): assert np.allclose(f(b, a), -f(a, b))

def test_harmonics_are_36_and_independent():
    kinds = [k for _, _, k in odd_harmonic_set()]; assert kinds == ['cos'] * 16 + ['sin'] * 20
    a, b = np.random.default_rng(0).normal(size=(2, 4000, 1)); assert np.linalg.matrix_rank(odd_fourier_full(a, b)) == 36

def test_drawn_harmonics_are_shared_by_all_regions():
    L, R = _lr(); a, b = fit_scaler(L, R).inputs(L, R); full = odd_fourier_full(a, b).reshape(60, 36, 4)
    picks = np.random.default_rng(1003).choice(36, size=4, replace=False)
    assert np.array_equal(odd_fourier(a, b, 3), full[:, picks].reshape(60, 16))

def test_readout_is_exactly_antisymmetric_and_survives_a_constant_column():
    X, _ = _lr(); y = (X[:, 0] + np.random.default_rng(1).normal(0, .5, 60) > 0).astype(int); X[:, 2] = 0.0
    r = fit_odd_readout(X, y, y); assert r.C_ in C_GRID and np.isfinite(r.decision(X)).all()
    assert np.array_equal(r.decision(-X), -r.decision(X)) and roc_auc_score(y, r.decision(X)) > .85
```

- [ ] **Step 2: Run to verify they fail** — `python -m pytest tests/test_side_odd_models.py -q`, `ModuleNotFoundError`

- [ ] **Step 3: Implement `side/odd_models.py`**

- Scaler: `c = ((L+R)/2 − c_mean)/c_std`, `d = (L−R)/d_rms` with `d_rms` uncentred; values below 1e-8 replaced by 1. `aL = (c+d)/√2`, `aR = (c−d)/√2`.
- `odd_classical`, in order: `d`, `c·d`, `d·|d|`, `c²·d`.
- Harmonics: `φ = (π/2)·tanh(a)`; cos harmonic `cos(mφL+nφR) − cos(nφL+mφR)`, sin the same with sin. One per class under `(m,n) ~ (n,m) ~ (−m,−n)` for m, n in −4…4, dropping `m = n`, and for cos also `n = −m`. Output order: harmonic, then region. `odd_fourier` draws with `np.random.default_rng(1000 + draw).choice(36, size=4, replace=False)`.
- Readout: divide by training root-mean-square, no centring; `LogisticRegression(penalty='l2', C=C, fit_intercept=False, solver='lbfgs', max_iter=5000)`; C by lowest pooled log loss over `inner_folds(strata, 5, seed)`, rescaling inside each fold; ties go to the smallest C; refit on all.

- [ ] **Step 4: Run to verify they pass** — Expected: 4 passed

- [ ] **Step 5: Commit** — `git add side/odd_models.py tests/test_side_odd_models.py && git commit -m "feat(side): sign-flipping features and no-intercept readout"`

---

### Task 6: Circuit with sign-flipping readouts

**Files:**
- Create: `side/odd_circuit.py`
- Test: `tests/test_side_odd_circuit.py`

**Interfaces:**
- Consumes: `MirrorPairCircuit` and its `_state` (`bilateral.circuit`), `EPOCH_GRID`, `LR` (`bilateral.train_circuit`), `inner_folds`
- Produces:
  - `class OddMirrorCircuit(MirrorPairCircuit)`: `expectations(aL, aR) -> Tensor[...,4]`; `forward(aL: Tensor[n,4], aR: Tensor[n,4]) -> Tensor[n,16]`, grouped by readout then region
  - `train_odd_circuit(aL: Tensor[n,4], aR: Tensor[n,4], y, strata, seed: int, entangle: bool, epoch_grid: tuple = EPOCH_GRID, lr: float = LR) -> OddMirrorCircuit`

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.filterwarnings('ignore:PennyLane is not yet compatible with JAX:RuntimeWarning')
@pytest.mark.parametrize('entangle', [True, False])
def test_matches_pennylane(entangle):
    a = torch.randn(20, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for seed in range(3):
        c = OddMirrorCircuit(seed, entangle)
        ref = np.stack([odd_reference(float(x), float(z), c.scales, c.omega, c.gamma) for x, z in a])
        assert np.allclose(c.expectations(a[:, 0], a[:, 1]).detach().numpy(), ref, atol=1e-6)

def test_flips_sign_and_keeps_the_same_parameters():
    c = OddMirrorCircuit(1); a, b = torch.randn(2, 10, 4)
    assert torch.allclose(c(b, a), -c(a, b), atol=1e-5) and c(a, b).shape == (10, 16)
    assert torch.equal(c.omega, MirrorPairCircuit(1).omega) and sum(p.numel() for p in c.parameters()) == 12
    assert sum(p.numel() for p in OddMirrorCircuit(1, False).parameters()) == 8

def test_training_is_repeatable_frozen_and_learns():
    g = torch.Generator().manual_seed(0); y = np.array([1, 0] * 20); a, b = torch.randn(2, 40, 4, generator=g) * .3
    a = a + torch.tensor(y)[:, None]; b = b + torch.tensor(1 - y)[:, None]
    c1, c2 = (train_odd_circuit(a, b, y, y, 0, True, epoch_grid=(20, 40)) for _ in range(2))
    assert torch.equal(c1.omega, c2.omega) and not any(p.requires_grad for p in c1.parameters())
    X = c1(a, b).numpy(); assert roc_auc_score(y, fit_odd_readout(X, y, y).decision(X)) > .9
```

`odd_reference` lives in the test file and builds the circuit on PennyLane's `default.qubit`.

- [ ] **Step 2: Run to verify they fail** — `python -m pytest tests/test_side_odd_circuit.py -q`, `ModuleNotFoundError`

- [ ] **Step 3: Implement `side/odd_circuit.py`**

- Readouts, in order: `(Z_L−Z_R)/2`, `(X_L−X_R)/2`, `(Y_L−Y_R)/2`, `(Z_L X_R − X_L Z_R)/2`, computed from `_state`.
- Training: circuit, then `nn.Linear(16, 1, bias=False)` initialised from a local generator seeded with `seed`; plain binary cross-entropy; Adam; full batch. Epoch count by lowest mean held-out loss over `inner_folds(strata, 3, seed)`, ties to the smallest; then retrain on all from the same start. Global random state is untouched.

- [ ] **Step 4: Run to verify they pass** — Expected: 4 passed

- [ ] **Step 5: Commit** — `git add side/odd_circuit.py tests/test_side_odd_circuit.py && git commit -m "feat(side): mirror-pair circuit with sign-flipping readouts"`

---

### Task 7: Learned models, gate and comparisons

**Files:**
- Create: `side/learned.py`
- Test: `tests/test_side_learned.py`

**Interfaces:**
- Consumes: Tasks 4–6; `repeated_folds` (`bilateral.folds`); `mean_auc`, `mean_auc_ci`, `paired_diff` (`bilateral.evaluate`); `fit_readout` (`bilateral.readout`)
- Produces:
  - `MODELS: dict[str, int]` (seeds or draws): `region_linear` 1, `odd_classical` 1, `odd_circuit_trained` 3, `odd_circuit_noent` 3, `odd_circuit_frozen` 5, `odd_fourier` 5, `odd_fourier_full` 1, `diff_full` 1
  - `COMPARISONS`: (`region_linear`, `hot_side`), (`region_linear`, `diff_full`), (`odd_circuit_trained`, `odd_classical`), (`odd_circuit_trained`, `odd_fourier_full`), (`odd_circuit_trained`, `odd_circuit_noent`), (`odd_circuit_trained`, `odd_circuit_frozen`), (`odd_circuit_frozen`, `odd_fourier`)
  - `@dataclass Pairs`: `L, R: ndarray[n,4]`, `net: ndarray[n,256]`; `take(idx)`, `swapped()`
  - `fit_predict(model: str, train: Pairs, y, strata, test: Pairs, seed: int, epoch_grid: tuple = EPOCH_GRID) -> ndarray`
  - `run_learned(data: SideData, y, n_repeats: int = 10, epoch_grid: tuple = EPOCH_GRID) -> dict[str, ndarray[R,S,N]]` (adds `hot_side` and `shared_only`)
  - `verdict(ci: list, gate_open: bool) -> str`
  - `summarise(scores: dict, y, carcinoma) -> dict` with keys `models`, `gate_open`, `comparisons`

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize('model', list(MODELS))
def test_swapping_breasts_negates_the_score(model):
    tr, te, y = planted_pairs(60, 8); a = fit_predict(model, tr, y, y, te, 0, epoch_grid=(2, 4))
    assert a.shape == (8,) and np.allclose(fit_predict(model, tr, y, y, te.swapped(), 0, epoch_grid=(2, 4)), -a, atol=1e-4)

@pytest.mark.parametrize('model', list(MODELS))
def test_a_prediction_does_not_depend_on_the_other_test_women(model):
    tr, te, y = planted_pairs(60, 8); a = fit_predict(model, tr, y, y, te, 0, epoch_grid=(2, 4))
    assert np.allclose(fit_predict(model, tr, y, y, te.take([3]), 0, epoch_grid=(2, 4)), a[3], atol=1e-5)

def test_verdicts():
    assert verdict([-.03, .04], True) == 'equivalent' and verdict([.01, .04], True) == 'equivalent'
    assert verdict([.02, .12], True) == 'different' and verdict([-.02, .12], True) == 'no difference detected'
    assert verdict([-.03, .04], False) == 'not interpretable: the task was not learnable'

def test_end_to_end_shapes_and_gate():
    d, y = planted_side_data(effect=1.5); s = run_learned(d, y, n_repeats=2, epoch_grid=(2, 4))
    assert s['odd_fourier'].shape == (2, 5, 117) and s['hot_side'].shape == (1, 1, 117) and 'shared_only' in s
    out = summarise(s, y, d.carcinoma)
    assert out['gate_open'] is True and len(out['comparisons']) == 7 and set(out['models']['region_linear']) == {'all', 'carcinoma'}
    d0, y0 = planted_side_data(effect=0.0); s0 = run_learned(d0, y0, n_repeats=1, epoch_grid=(2, 4))
    assert summarise(s0, y0, d0.carcinoma)['gate_open'] is False
```

`planted_pairs` and `planted_side_data` go in `tests/side_helpers.py`: random L, R and net features, with `effect` added to the affected side (1.0 in `planted_pairs`), and the cohort's 17/18/48/34 counts.

- [ ] **Step 2: Run to verify they fail** — `python -m pytest tests/test_side_learned.py -q`, `ModuleNotFoundError`

- [ ] **Step 3: Implement `side/learned.py`**

- `strata = 2·carcinoma + y`; folds from `repeated_folds(strata, n_repeats, 5)`, shared by every model.
- `region_linear` uses `d`; `diff_full` uses `net`. The scaler, circuit and readout are fitted on training women only. `seed` is the Fourier draw, the frozen circuit's draw or the training seed.
- `shared_only`: `fit_readout` (it has an intercept) on `data.shared`, same folds.
- Intervals: `stratified_bootstrap(strata, 2000, seed=0)`, one set for every model and comparison on all women, another for the 35.
- `gate_open`: `odd_classical` interval on all women lies above 0.5. The gate applies to the last five comparisons only.
- `verdict` order: closed gate; whole interval within ±0.05; interval excludes 0; otherwise no difference detected.
- Each comparison is reported on both groups; the verdict uses all women.

- [ ] **Step 4: Run to verify they pass** — Expected: 18 passed

- [ ] **Step 5: Commit** — `git add side/learned.py tests/test_side_learned.py tests/side_helpers.py && git commit -m "feat(side): cross-validated learned models with learnability gate"`

---

### Task 8: Planted-warmth acceptance

**Files:**
- Create: `side/planted.py`
- Test: `tests/test_side_planted.py`

**Interfaces:**
- Consumes: `Prepared`, `breast_difference`, `permutation_p`
- Produces:
  - `plant(p: Prepared, left: bool, amount_c: float) -> Prepared`
  - `acceptance(items: list[Prepared], n_runs: int = 1000, seed: int = 0) -> dict` with `detected_at_0_3`, `false_alarms`, `passed`

- [ ] **Step 1: Write the failing tests**

```python
def test_planting_warms_the_named_breast_only():
    p = prepare('W', fake_torso(seed=5)); base = breast_difference(p)
    assert 0.2 < breast_difference(plant(p, True, .3)) - base < 0.31
    assert -0.31 < breast_difference(plant(p, False, .3)) - base < -0.2

def test_acceptance_fails_when_natural_differences_drown_the_signal():
    rng = np.random.default_rng(0); make = lambda sd: [prepare(f'W{i}', fake_torso(warm_left=rng.normal(0, sd), seed=i)) for i in range(60)]
    assert acceptance(make(.1), n_runs=1000)['passed'] is True and acceptance(make(3.0), n_runs=200)['passed'] is False
```

- [ ] **Step 2: Run to verify they fail** — `python -m pytest tests/test_side_planted.py -q`, `ModuleNotFoundError`

- [ ] **Step 3: Implement `side/planted.py`**

- `plant` adds `amount_c` over rows 70–179 and half-picture columns 5–106 of that breast, smoothed with a Gaussian of 6 pixels.
- Each run picks 35 women at random, gives each a random side, plants there, and computes `permutation_p(n_perm=999)`. `detected_at_0_3` is the share with p < 0.05 at 0.3 °C; `false_alarms` the same with nothing planted. `passed` needs at least 0.80 and at most 0.07.

- [ ] **Step 4: Run to verify they pass** — Expected: 2 passed

- [ ] **Step 5: Commit** — `git add side/planted.py tests/test_side_planted.py && git commit -m "feat(side): planted-warmth acceptance check"`

---

### Task 9: Cohort and lock

**Files:**
- Create: `side/cohort.py`, `side/lock.py`
- Test: `tests/test_side_lock.py`

**Interfaces:**
- Produces:
  - `read_cohort(xlsx: str) -> pd.DataFrame` indexed by ID, columns `carcinoma`, `age`, `weight`, `height`, `listed_temp`. **It has no side column.**
  - `check_counts(xlsx: str) -> dict`: the four counts; raises unless they are 17, 18, 48, 34
  - `read_sides(xlsx: str, women: list[str], lock: VerifiedLock) -> ndarray` (1 = left affected)
  - `LOCK_TAG = 'affected-side-lock'`, `LOCK_FILE = 'side/lock.json'`
  - `write_lock(pictures: list[str], xlsx: str, weights: str, out: str = LOCK_FILE) -> dict`
  - `verify_lock(repo: str, pictures, xlsx, weights) -> VerifiedLock` (fields `commit`, `lock_sha256`); raises `LockError` listing every mismatch
  - `log_event(path: str, event: str, lock: VerifiedLock, **info) -> None` (appends one JSON line)

- [ ] **Step 1: Write the failing tests**

```python
def test_cohort_excludes_two_sided_women_and_hides_sides(xlsx):       # fixture: 119 rows with the real counts
    c = read_cohort(xlsx); assert len(c) == 117 and c['carcinoma'].sum() == 35
    assert not {'left', 'right', 'side', 'y'} & {str(k).lower() for k in c.columns}

def test_stray_spaces_are_fine_but_unknown_codes_name_the_woman(tmp_path):
    assert len(read_cohort(make_xlsx(tmp_path, edit={('IIR0007', 'Left'): ' PB '}))) == 117
    with pytest.raises(ValueError, match='IIR0007'): read_cohort(make_xlsx(tmp_path, edit={('IIR0007', 'Left'): 'P8'}))

def test_wrong_counts_stop(tmp_path):
    with pytest.raises(ValueError, match='17'): check_counts(make_xlsx(tmp_path, swap_one_cancer=True))

def test_sides_need_a_verified_lock(xlsx):
    with pytest.raises(TypeError): read_sides(xlsx, ['IIR0007'], None)

def test_lock_accepts_a_clean_pushed_tag(locked_repo): assert verify_lock(**locked_repo.args).commit == locked_repo.head

@pytest.mark.parametrize('damage, word', [('edit_code', 'code'), ('untracked_py', 'untracked'), ('edit_picture', 'pictures'),
                                          ('edit_xlsx', 'label file'), ('edit_weights', 'weights'), ('unpushed_tag', 'origin'), ('version', 'numpy')])
def test_lock_refuses(locked_repo, damage, word):
    locked_repo.apply(damage)
    with pytest.raises(LockError, match=word): verify_lock(**locked_repo.args)
```

`locked_repo` builds a temporary git repository with a bare local `origin`.

- [ ] **Step 2: Run to verify they fail** — `python -m pytest tests/test_side_lock.py -q`, `ModuleNotFoundError`

- [ ] **Step 3: Implement both modules**

- The affected breast is the one that is not `N`; women with two affected breasts are excluded. Lesion type comes from the affected breast's code.
- The lock file holds: number of pictures and one sha256 over sorted (file name, file sha256) pairs; sha256 of the label file and of the ResNet-18 weights file; versions of Python, numpy, scipy, scikit-learn, scikit-image, torch, torchvision and pandas. No IDs.
- `verify_lock` checks: `git diff --quiet <tag> -- side bilateral run_side.py` against the working tree; no untracked `*.py` anywhere in the repository; every hash and version; and that the tag on `origin` (`git ls-remote`) points to the same commit as the local tag.
- `VerifiedLock` can only be created by `verify_lock`; `read_sides` raises `TypeError` for anything else.

- [ ] **Step 4: Run to verify they pass** — Expected: 12 passed

- [ ] **Step 5: Commit** — `git add side/cohort.py side/lock.py tests/test_side_lock.py && git commit -m "feat(side): side labels readable only through a verified lock"`

---

### Task 10: Runner, tables and figure

**Files:**
- Create: `run_side.py`
- Modify: `.gitignore` (after `!outputs/bilateral_v2/*.csv` add `!outputs/side_v1/`, `outputs/side_v1/*`, `!outputs/side_v1/run_log.jsonl`, `!outputs/side_v1/run_*/`, `outputs/side_v1/run_*/*`, `!outputs/side_v1/run_*/*.json`, `!outputs/side_v1/run_*/*.csv`, `!outputs/side_v1/run_*/side_difference.png`)
- Test: `tests/test_side_runner.py`

**Interfaces:**
- Consumes: everything above
- Produces:
  - `run_pipeline(data: SideData, y, out_dir: str, lock_info: Optional[dict], n_repeats: int = 10, epoch_grid: tuple = EPOCH_GRID, n_perm: int = 100_000) -> dict`
  - `shuffled_sides(carcinoma: ndarray, seed: int) -> ndarray` (uses the known counts, never the label file)
  - `next_run_dir(base: str) -> str` (`run_1`, `run_2`, …)
  - CLI: `python run_side.py {prepare,qc,acceptance,check-labels,rehearse,lock,run}`

- [ ] **Step 1: Write the failing tests**

```python
def test_pipeline_writes_aggregates_only(tmp_path):
    d, y = planted_side_data(effect=1.5); res = run_pipeline(d, y, str(tmp_path), None, n_repeats=1, epoch_grid=(2, 4), n_perm=999)
    text = (tmp_path / 'results.json').read_text(); assert not any(w in text for w in d.women)
    assert {'main_test', 'models', 'gate_open', 'comparisons', 'lock', 'settings'} <= set(res)
    assert all((tmp_path / f).stat().st_size for f in ('main_test.csv', 'models.csv', 'comparisons.csv', 'side_difference.png'))

def test_a_second_run_never_overwrites_the_first(tmp_path):
    a = next_run_dir(str(tmp_path)); b = next_run_dir(str(tmp_path)); assert a.endswith('run_1') and b.endswith('run_2')

def test_rehearsal_keeps_the_counts_without_opening_labels(monkeypatch):
    monkeypatch.setattr('side.cohort.read_sides', boom); ca = np.r_[np.ones(35), np.zeros(82)].astype(bool)
    y = shuffled_sides(ca, 0); assert y[ca].sum() == 17 and y[~ca].sum() == 48 and not np.array_equal(y, shuffled_sides(ca, 1))

def test_run_stops_before_reading_labels_when_the_lock_fails(monkeypatch, tmp_path):
    monkeypatch.setattr('run_side.verify_lock', raise_lock_error); monkeypatch.setattr('run_side.read_sides', boom)
    with pytest.raises(LockError): main(['run', '--out', str(tmp_path)])

def test_a_crash_is_logged(monkeypatch, tmp_path):
    patch_run_inputs(monkeypatch); monkeypatch.setattr('run_side.run_pipeline', boom)
    with pytest.raises(RuntimeError): main(['run', '--out', str(tmp_path)])
    assert [json.loads(l)['event'] for l in open(tmp_path / 'run_log.jsonl')] == ['start', 'crash']
```

- [ ] **Step 2: Run to verify they fail** — `python -m pytest tests/test_side_runner.py -q`, `ModuleNotFoundError`

- [ ] **Step 3: Implement `run_side.py` and edit `.gitignore`**

- `prepare` caches measurements in `outputs/side_v1/private/`; `qc` writes contact sheets to `outputs/side_v1/qc/`; `acceptance` prints and saves the Task 8 result; `check-labels` prints the four counts; `rehearse --seed N` runs `run_pipeline` with shuffled sides into `outputs/side_v1/private/rehearsal_<N>/`; `lock` writes the lock file; `run` does: verify lock, log `start`, read sides, run into `next_run_dir`, log `scored`. Any exception after `start` logs `crash` and re-raises.
- Per-woman scores go to `outputs/side_v1/private/`, never into the run folder.
- `results.json` is strict JSON. `settings` holds every constant that affects results. `natural_offset` holds the mean and SD of `data.hot` over all women.
- `side_difference.png`: box plots of left-minus-right temperature by affected side, carcinoma and benign, with group sizes. No individual points.
- The module docstring lists the commands in order and says that reading the spreadsheet needs `openpyxl`, which `requirements.txt` does not list.

- [ ] **Step 4: Run to verify they pass** — Expected: 5 passed; then the full suite `python -m pytest tests -q`, all pass

- [ ] **Step 5: Commit** — `git add run_side.py .gitignore tests/test_side_runner.py && git commit -m "feat(side): runner with run log, aggregate-only outputs"`

---

**Checkpoint:** the whole-branch review and its fixes happen here, before Task 11. After the lock, a code fix has to be reported as such.

### Task 11: Checks on the real pictures, then lock

**Files:**
- Create (generated): `side/lock.json`
- Possibly modify: the preparation rules in `side/outline.py` and `side/prepare.py`, with their tests

- [ ] **Step 1: Prepare and inspect**

Run: `python run_side.py prepare && python run_side.py qc`
Expected: `prepared 117 pictures`, `failed: none`; 10 contact sheets. If any picture failed, `prepare` ends with `stop here and ask the owner`.

`prepare` uses no labels. It prints one line per woman and saves the same to `outputs/side_v1/private/picture_check.json`:

- `wall`: pixels in the breast region, either side, that are no warmer than the estimated local wall plus 0.3 °C. They may be wall inside the outline (enclosed by an arm, for example), or very cool skin;
- `midline`: its column in the 320-wide picture, where 160 is the centre;
- `width`: first to last torso column;
- `edge`: whether the torso touches the picture edge.

Below that it lists the pictures to look at, with the reason: any such wall pixel, edge contact, or a midline or width more than 3 median absolute deviations from the cohort median. Then it lists every picture that failed, not only the first. The listing changes no picture.

The first check, on 2026-12-25, found that the Otsu mask cut cool breast skin in about 20 women. The outline was replaced (`side/outline.py`), so this step is repeated from the start with the new rule. Four flaws are known and stay: IIR0070 (chair strip), IIR0117 (ECG leads and cloth), IIR0035 (edge pixels) and IIR0046 (one arm down: the outer part of one breast with its nipple is not measured, and the upper arm is inside the region).

Look at every sheet, and at the listed women with extra care. Four midlines are visibly off the breastbone, but the listing never names them for that reason: IIR0019 and IIR0037 (about 12 to 15 of 224 columns), IIR0035 and IIR0118 (about 8 or 9). Give the owner an explicit decision on these four by name. Keeping the rule is defensible, because no simple general rule finds the breastbone.

List each woman whose midline is visibly off the breastbone, whose mask misses part of a breast, or whose region includes wall. Included wall and off-centre midlines are decided here, and only here: either keep the rule or change it. Dropping cool pixels automatically could remove a genuinely cooler breast. Fix by changing the general rule, never one woman's numbers, and repeat. If a picture cannot be prepared, stop and ask the owner. Give the owner the sheet paths, the list and each decision with its reason.

- [ ] **Step 2: Acceptance** — `python run_side.py acceptance`. Expected: `detected_at_0_3` at least 0.80, `false_alarms` at most 0.07, `passed: true`. If not, the command prints `acceptance failed: do not lock; stop and report to the owner` and exits with an error.

- [ ] **Step 3: Label counts only** — `python run_side.py check-labels`. Expected: 17, 18, 48, 34.

- [ ] **Step 4: Rehearse** — `python run_side.py rehearse --seed 1` and `--seed 2`. Expected: both finish and write every file. Record the run time. A seed whose output already exists is refused before anything is measured: delete that output or use another seed. The p-values mean nothing here. Preparation rules do not change once the first rehearsal has been looked at.

- [ ] **Step 5: Lock and publish the tag**

First, the owner confirms the section "Changes after approval" at the end of the design. Then run these one at a time and stop at the first that fails:

```bash
python run_side.py lock
git add side/ run_side.py                            # add changed tests by name, if Step 1 changed any
git commit -m "lock: affected-side experiment"
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest tests -q
git log --oneline HEAD -- '*asymmetry_maps.png'      # expected: no output
git tag -a affected-side-lock -m "Affected-side test fixed before side labels are joined to pictures"
git push origin affected-side-lock                   # the tag only
python run_side.py verify
```

Expected: all tests pass, and `verify` prints `the lock holds` with the tag and its commit. `verify` reads no side label and logs nothing; never use `run` to test the lock. The owner approved this push on 2026-12-23. The branch itself is not pushed.

---

### Task 12: The one real run

- [ ] **Step 1: Run** — `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_side.py run`. Expected: lock verified, `outputs/side_v1/run_1/` written, log shows `start` then `scored`, and the claim is printed with its two checks, the shared-conditions sentence (after a "warmer" claim only) and the natural offset.

If it crashes, read the last line of `outputs/side_v1/run_log.jsonl`:

- `"results_written": true` counts as a run. Keep its folder; if a fix and another run follow, report both.
- `"results_written": false` does not count as a run. Report the crash.
- Only a `start` line (the process was killed): apply the same rule to `results.json` in the newest run folder; if that folder already belongs to an earlier log line, the killed run wrote nothing.

If a plain bug is found after `scored`, keep `run_1`, fix, re-lock, and report both runs.

**Re-lock.** Every fix after the lock needs a new lock under a new tag name, in exactly this order. `LOCK_TAG` is part of the locked code, so it must change before the commit that is tagged. A published tag is never moved or reused. The approval of 2026-12-23 covers the first tag only: tell the owner and get approval before pushing the new tag and running again.

```bash
# 1. make the fix, with its test
# 2. in side/lock.py set LOCK_TAG = 'affected-side-lock-2'
python run_side.py lock
git add side/ run_side.py                            # and every changed test, by name
git commit -m "lock: affected-side experiment, second lock"
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest tests -q
git log --oneline HEAD -- '*asymmetry_maps.png'      # expected: no output
git tag -a affected-side-lock-2 -m "Affected-side test fixed before side labels are joined to pictures"
# STOP: tell the owner what happened and what was fixed; go on only with the owner's approval
git push origin affected-side-lock-2                 # the tag only
python run_side.py verify
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_side.py run
```

- [ ] **Step 2: Check** — `results.json` names the lock commit; `git status --short -uall outputs/side_v1` lists only the run log and the run folder's JSON, CSV and one figure.

- [ ] **Step 3: Commit** — `git add outputs/side_v1 && git commit -m "results(side): locked affected-side test on 117 women"`

- [ ] **Step 4: Report to the owner** the claim sentence exactly as written in `results.json`, followed by the shared-conditions sentence stored there, if there is one, the cancer-group AUC with interval, p and adjusted p, the natural offset, the `shared_only` AUC and interval, whether the gate opened, and the comparison verdicts with the limits stated in the design ("different" is descriptive only; the two ungated comparisons are intervals only). A null result is reported as plainly as a positive one.
