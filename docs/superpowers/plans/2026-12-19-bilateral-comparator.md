# Two-Stream Bilateral Comparator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a thermography classifier that compares the left chest with the mirrored right chest cell by cell, with a swappable comparator (classical, Fourier, 2-qubit circuit), plus the confound audit that qualifies its results.

**Architecture:** A new `bilateral/` package of small single-purpose modules (data, folds, trunk, pooling, readout, comparators, circuit, training, evaluation, audit) driven by one runner script. Every arm shares the same frozen trunk features, pooling, readout and folds; only the comparator function differs. Everything fitted is fitted on training patients only, enforced by function signatures that never receive test labels or test features at fit time.

**Tech Stack:** Python (3.9-compatible syntax), PyTorch 2.7, torchvision 0.22 (ImageNet ResNet-18), PennyLane 0.41 (reference circuit only), scikit-learn 1.7, pandas, scipy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-bilateral-comparator-design.md`

## Global Constraints

- Nothing label-trained sits ahead of the comparator. The trunk is frozen.
- Nothing fitted on a training fold (PCA, scaling, readout, tuning, circuit training) may see outer-test patients.
- Every arm uses the same folds, pooling and readout. Tuning budgets are equal: one `C_GRID` for all arms, one `EPOCH_GRID` for both trained circuit arms.
- Model inputs are the per-frame standardised frames only. No absolute-temperature inputs.
- Scores are never averaged across seeds, draws or repeats before a metric is computed.
- These files and folders must not change: `prepare_radiometric_dataset.py`, `run_path_b_qml_ablation.py`, `run_round3_updates.py`, `evaluate_paper_metrics.py`, `generate_paper_assets.py`, `generate_path_b_figures.py`, `train_pennylane_quantum.py`, `paper/`, `outputs/path_b_qml/`, `dataset/dmrir_radiometric_56patients.pt`.
- New code uses `malignant = 1`, healthy `= 0`. (The old cache used label 0 for malignant.)
- Fixed values from the spec: frames 224×224 with the midline at column 112; trunk `conv1` to `layer3`, 256 channels, 14×7 grid per half; 3×3 average pooling, stride 1; a cell is valid when it and its mirror cell are each at least half tissue; pooling takes the top 3 valid cells; 8 PCA components; stratified 5-fold repeated 10 times; frozen circuit and random Fourier arms use 5 draws; trained circuit arms use 3 seeds; circuit input is s·(π/2)·tanh(a) with scales starting at 1 and 3; 12 circuit parameters, 8 without the mirror coupling.
- Circuits are simulated on CPU.
- New cache path: `dataset/dmrir_radiometric_v2.pt`. All new outputs go under `outputs/bilateral_v2/`.
- Run tests with `python -m pytest` from the repository root, so that top-level modules import.

## Review Focus

1. A patient folder whose matrices are missing or stored under an unexpected subfolder name: the build must stop and name the folder, never skip it silently. (Task 1)
2. A frame with fewer than 3 valid cells, or an exam with none: pooling uses what exists; an exam with no valid cell stops with the patient's id. (Task 4)
3. A bootstrap resample or an inner fold that contains one class only: resamples are redrawn and inner folds refuse to split, never producing NaN. (Tasks 2, 9)
4. A feature that is constant on the training fold (a PCA direction with zero difference, a constant column): it becomes zero, with no NaN or infinity. (Tasks 5, 6)
5. Resuming an interrupted run after a setting changed: earlier partial results must not be reused. (Task 11)

---

### Task 1: Rebuild the cache

**Files:**
- Create: `bilateral/__init__.py` (empty), `bilateral/data.py`, `tests/bilateral_helpers.py`
- Test: `tests/test_bilateral_data.py`

**Interfaces:**
- Produces:
  - `ARCHIVE_ROOT = 'dataset/dataset/Imagens e Matrizes da Tese de Thiago Alves Elias da Silva'`, `CACHE_PATH = 'dataset/dmrir_radiometric_v2.pt'`
  - `@dataclass Exam`: `patient_id: str` (`f"{'MAL' if malignant else 'NORM'}_{case_id}_{pac_id}"`), `case_id: str`, `subset: str` (`'dev'` or `'test'`), `malignant: int`, `frames: Tensor[T,1,224,224]` float32, `masks: Tensor[T,1,224,224]` bool, `dn: list[int]`, `had_static_frame: bool`, and per-frame `np.ndarray[T]` fields `mu_celsius`, `sigma_celsius`, `t_min`, `t_max`, `mid_x`.
  - `process_matrix_with_mask(txt_path: str) -> tuple[Tensor, Tensor, dict]`
  - `build_cache(root: str = ARCHIVE_ROOT, out_path: str = CACHE_PATH) -> list[Exam]`
  - `load_cache(path: str = CACHE_PATH) -> list[Exam]`
  - In `tests/bilateral_helpers.py`: `write_fake_archive(root: Path) -> None` and `fake_exams(n_mal: int, n_norm: int, T: int = 2, seed: int = 0) -> list[Exam]`.

`write_fake_archive` writes 480×640 matrices (a 30 °C ellipse on a 22 °C background, plus noise) as space-separated text:

| Case folder | Subfolder | Files |
|---|---|---|
| `Desenvolvimento da Metodologia/DOENTES/240` | `Matrizes` | `PAC_24_DN0.txt` … `PAC_24_DN11.txt`, `PAC_24_ESTATICO.txt`; `DN3` uses comma decimals |
| `Desenvolvimento da Metodologia/DOENTES/241` | `Matrizes de Temperatura` | `PAC_25_DN0.txt` … `PAC_25_DN11.txt` |
| `12 Novos Casos de Testes/SAUDÁVEIS/42` | `Matrizes` | `PAC_60_DN0.txt` … `PAC_60_DN11.txt` |

Each case also gets an empty `Segmentadas` folder. `fake_exams` returns `Exam` objects, malignant first, with unique `case_id` values, random frames, full masks, random per-frame temperature fields, `dn = list(range(T))`, and, for malignant exams, +1.0 added to the left half of every frame.

- [ ] **Step 1: Write the failing tests**

```python
def test_reads_renamed_matrix_folder(tmp_path):
    write_fake_archive(tmp_path)
    exams = build_cache(str(tmp_path), str(tmp_path / 'c.pt'))
    assert sorted(e.case_id for e in exams) == ['240', '241', '42']
    assert sum(e.malignant for e in exams) == 2

def test_numeric_order_and_static_excluded(tmp_path):
    write_fake_archive(tmp_path)
    e = {x.case_id: x for x in build_cache(str(tmp_path), str(tmp_path / 'c.pt'))}['240']
    assert e.dn == list(range(12)) and e.frames.shape == (12, 1, 224, 224)
    assert e.had_static_frame and e.masks.dtype == torch.bool

def test_folder_without_matrices_fails_loudly(tmp_path):
    write_fake_archive(tmp_path)
    (tmp_path / 'Desenvolvimento da Metodologia/DOENTES/999/Segmentadas').mkdir(parents=True)
    with pytest.raises(ValueError, match='999'):
        build_cache(str(tmp_path), str(tmp_path / 'c.pt'))

def test_duplicate_exam_rejected(tmp_path):
    write_fake_archive(tmp_path)
    src = tmp_path / 'Desenvolvimento da Metodologia/DOENTES/240'
    shutil.copytree(src, src.parent / '300')
    with pytest.raises(ValueError, match='duplicate'):
        build_cache(str(tmp_path), str(tmp_path / 'c.pt'))

def test_matches_paper_preprocessing(tmp_path):
    write_fake_archive(tmp_path)
    d = tmp_path / 'Desenvolvimento da Metodologia/DOENTES/240/Matrizes'
    for name in ['PAC_24_DN0.txt', 'PAC_24_DN3.txt']:
        new, mask, meta = process_matrix_with_mask(str(d / name))
        old = prepare_radiometric_dataset.process_matrix(str(d / name))
        assert torch.equal(new, old[0]) and meta['mid_x'] == old[1]

@pytest.mark.skipif(not os.path.isdir(ARCHIVE_ROOT), reason='archive not present')
def test_real_archive_inventory(tmp_path):
    exams = build_cache(ARCHIVE_ROOT, str(tmp_path / 'c.pt'))
    assert len(exams) == 56 and sum(e.malignant for e in exams) == 37
    assert all(e.dn == list(range(20)) for e in exams)
    assert sum(e.had_static_frame for e in exams) == 8
    assert '241' in {e.case_id for e in exams}
    assert len({e.patient_id for e in exams}) == 56
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_data.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'bilateral'`

- [ ] **Step 3: Implement `bilateral/data.py` and the helpers**

- Matrices for a case are every `*.txt` directly inside any subfolder whose name starts with `Matrizes`. A file is dynamic when its name matches `_DN(\d+)\.txt$`; every other `.txt` is static and is dropped. A case with no dynamic file raises `ValueError` naming the case folder.
- Subset is `'dev'` under `Desenvolvimento da Metodologia`, `'test'` under `12 Novos Casos de Testes`. A group folder containing `DOENTE` (upper-cased) is malignant.
- `process_matrix_with_mask` repeats the computation of `prepare_radiometric_dataset.process_matrix` (copy it; that file must not change) and also returns the tissue mask, cropped identically, resized bilinearly as float and thresholded at 0.5.
- Two exams whose first dynamic matrix files are byte-identical raise `ValueError('duplicate exam: …')` naming both folders. Patient ids must be unique.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_data.py -q`
Expected: 6 passed (5 if the archive is absent)

- [ ] **Step 5: Commit**

```bash
git add bilateral/__init__.py bilateral/data.py tests/bilateral_helpers.py tests/test_bilateral_data.py
git commit -m "feat(bilateral): rebuild radiometric cache with all 56 exams, masks and frame order"
```

---

### Task 2: Folds

**Files:**
- Create: `bilateral/folds.py`
- Test: `tests/test_bilateral_folds.py`

**Interfaces:**
- Produces:
  - `repeated_folds(y: np.ndarray, n_repeats: int = 10, n_splits: int = 5, seed: int = 2026) -> list[list[tuple[np.ndarray, np.ndarray]]]` (train and test patient indices; one exam is one patient)
  - `inner_folds(y_train: np.ndarray, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]` (indices relative to the training subset)

- [ ] **Step 1: Write the failing tests**

```python
Y = np.array([1] * 37 + [0] * 19)

def test_each_repeat_partitions_patients():
    for folds in repeated_folds(Y):
        tests = np.concatenate([te for _, te in folds])
        assert sorted(tests) == list(range(56))
        assert all(len(np.intersect1d(tr, te)) == 0 for tr, te in folds)
        assert all((Y[te] == 0).sum() >= 3 and (Y[te] == 1).sum() >= 7 for _, te in folds)

def test_repeats_differ_and_are_deterministic():
    a, b = repeated_folds(Y), repeated_folds(Y)
    assert len(a) == 10 and all(len(f) == 5 for f in a)
    assert all(np.array_equal(a[r][f][1], b[r][f][1]) for r in range(10) for f in range(5))
    assert not np.array_equal(a[0][0][1], a[1][0][1])

def test_inner_folds_refuse_single_class_splits():
    with pytest.raises(ValueError, match='fewer than'):
        inner_folds(np.array([1] * 20 + [0] * 3), n_splits=5)
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_folds.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `bilateral/folds.py`**

`StratifiedKFold(n_splits, shuffle=True, random_state=seed + r)` for repeat `r`. `inner_folds` raises `ValueError('a class has fewer than n_splits members')` before splitting.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_folds.py -q`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add bilateral/folds.py tests/test_bilateral_folds.py
git commit -m "feat(bilateral): repeated stratified patient folds"
```

---

### Task 3: Trunk cell features

**Files:**
- Create: `bilateral/trunk.py`
- Test: `tests/test_bilateral_trunk.py`

**Interfaces:**
- Consumes: `Exam` (Task 1).
- Produces:
  - `split_halves(x: Tensor[...,224,224]) -> tuple[Tensor[...,224,112], Tensor[...,224,112]]`
  - `to_trunk_input(z: Tensor[T,1,H,W]) -> Tensor[T,3,H,W]`
  - `build_trunk(pretrained: bool = True) -> nn.Module`
  - `CellFeatures = NamedTuple('CellFeatures', fL=Tensor[T,14,7,256], fR=Tensor[T,14,7,256], valid=Tensor[T,14,7])`
  - `cell_features(frames, masks, trunk, device: str = 'cpu') -> CellFeatures`
  - `extract_all(exams, out_path: Optional[str], pretrained: bool = True, mask_only: bool = False) -> list[CellFeatures]` (saves and returns; loads if `out_path` exists; `None` means compute without loading or saving)

- [ ] **Step 1: Write the failing tests**

```python
def test_shapes_and_frozen():
    trunk = build_trunk(pretrained=False)
    assert sum(p.numel() for p in trunk.parameters() if p.requires_grad) == 0
    cf = cell_features(torch.randn(2, 1, 224, 224), torch.ones(2, 1, 224, 224, dtype=torch.bool), trunk)
    assert cf.fL.shape == cf.fR.shape == (2, 14, 7, 256) and cf.valid.shape == (2, 14, 7)

def test_mirroring_the_frame_exchanges_the_sides():
    trunk = build_trunk(pretrained=False)
    x = torch.randn(2, 1, 224, 224)
    m = torch.rand(2, 1, 224, 224) > 0.3
    a = cell_features(x, m, trunk)
    b = cell_features(x.flip(-1), m.flip(-1), trunk)
    assert torch.allclose(a.fL, b.fR, atol=1e-5) and torch.allclose(a.fR, b.fL, atol=1e-5)
    assert torch.equal(a.valid, b.valid)

def test_cell_invalid_when_mirror_side_is_background():
    m = torch.ones(1, 1, 224, 224, dtype=torch.bool); m[..., 112:] = False
    assert not cell_features(torch.randn(1, 1, 224, 224), m, build_trunk(False)).valid.any()
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_trunk.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `bilateral/trunk.py`**

- `split_halves`: left is `x[..., :112]`; right is `x[..., 112:]` flipped on the last axis.
- `to_trunk_input`: `clamp((z + 2.5) / 5, 0, 1)`, repeated to 3 channels, normalised with mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
- `build_trunk`: ResNet-18 `conv1, bn1, relu, maxpool, layer1, layer2, layer3`, `eval()`, all `requires_grad=False`, weights `IMAGENET1K_V1` when `pretrained`.
- `cell_features`: run each half separately, then `F.avg_pool2d(kernel_size=3, stride=1, padding=1, count_include_pad=False)`, then move channels last. `valid` is `avg_pool2d(mask_half.float(), 16) >= 0.5` for the left half AND the mirrored right half.
- `extract_all` with `mask_only=True` feeds `masks.float()` in place of `frames`.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_trunk.py -q`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add bilateral/trunk.py tests/test_bilateral_trunk.py
git commit -m "feat(bilateral): side-pure frozen trunk features on a 14x7 grid"
```

---

### Task 4: Pooling

**Files:**
- Create: `bilateral/pooling.py`
- Test: `tests/test_bilateral_pooling.py`

**Interfaces:**
- Produces:
  - `pool_exam(cells: Tensor[T,14,7,C], valid: Tensor[T,14,7], top_k: int = 3) -> Tensor[C]` (differentiable)
  - `pool_exams(cells: list[Tensor], valid: list[Tensor], patient_ids: list[str]) -> Tensor[N,C]`

- [ ] **Step 1: Write the failing tests**

```python
def _grid(values, valid_flags):
    cells = torch.zeros(1, 14, 7, 1); valid = torch.zeros(1, 14, 7, dtype=torch.bool)
    for i, (v, ok) in enumerate(zip(values, valid_flags)):
        cells[0, 0, i, 0] = v; valid[0, 0, i] = ok
    return cells, valid

def test_mean_of_top_three_valid_cells():
    cells, valid = _grid([1, 2, 3, 4, 5, 100], [1, 1, 1, 1, 1, 0])
    assert pool_exam(cells, valid).item() == pytest.approx(4.0)

def test_uses_fewer_cells_when_fewer_are_valid():
    cells, valid = _grid([2, 6], [1, 1])
    assert pool_exam(cells, valid).item() == pytest.approx(4.0)

def test_frames_without_valid_cells_are_skipped():
    cells, valid = _grid([3, 3, 3], [1, 1, 1])
    cells = torch.cat([cells, torch.full_like(cells, 99.0)]); valid = torch.cat([valid, torch.zeros_like(valid)])
    assert pool_exam(cells, valid).item() == pytest.approx(3.0)

def test_exam_without_valid_cells_names_the_patient():
    cells, valid = _grid([1], [0])
    with pytest.raises(ValueError, match='NORM_42_PAC_60'):
        pool_exams([cells], [valid], ['NORM_42_PAC_60'])
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_pooling.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `bilateral/pooling.py`**

Per frame and per feature, average the largest `min(top_k, n_valid)` values among valid cells; average those over frames that have at least one valid cell.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_pooling.py -q`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add bilateral/pooling.py tests/test_bilateral_pooling.py
git commit -m "feat(bilateral): top-3 valid-cell pooling per exam"
```

---

### Task 5: Readout

**Files:**
- Create: `bilateral/readout.py`
- Test: `tests/test_bilateral_readout.py`

**Interfaces:**
- Consumes: `inner_folds` (Task 2).
- Produces:
  - `C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)`
  - `fit_readout(X: np.ndarray[n,p], y: np.ndarray[n], seed: int = 0) -> Readout`
  - `Readout` with `predict(X: np.ndarray[m,p]) -> np.ndarray[m]` (probability of malignant) and attributes `C_: float`, `coef_: np.ndarray[p]`, `intercept_: float`, `mean_: np.ndarray[p]`, `scale_: np.ndarray[p]`.

- [ ] **Step 1: Write the failing tests**

```python
def _data(n_mal=37, n_norm=19, p=6, seed=0):
    rng = np.random.default_rng(seed); y = np.array([1] * n_mal + [0] * n_norm)
    X = rng.normal(size=(len(y), p)); X[:, 0] += 3.0 * y
    return X, y

def test_separates_and_is_deterministic():
    X, y = _data(); Xt, yt = _data(seed=1)
    a, b = fit_readout(X, y), fit_readout(X, y)
    assert roc_auc_score(yt, a.predict(Xt)) > 0.95
    assert a.C_ in C_GRID and np.array_equal(a.coef_, b.coef_)

def test_constant_column_gives_finite_output():
    X, y = _data(); X[:, 2] = 7.0
    r = fit_readout(X, y)
    assert np.isfinite(r.predict(X)).all() and r.coef_[2] == pytest.approx(0.0, abs=1e-8)

def test_more_features_than_patients():
    rng = np.random.default_rng(0); y = np.array([1] * 30 + [0] * 15)
    assert np.isfinite(fit_readout(rng.normal(size=(45, 352)), y).predict(rng.normal(size=(5, 352)))).all()
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_readout.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `bilateral/readout.py`**

Standardise on `X` (zero-variance columns keep scale 1, so they become zero). `LogisticRegression(penalty='l2', class_weight='balanced', solver='lbfgs', max_iter=5000)`. Choose `C` by the lowest pooled out-of-fold log loss over `inner_folds(y, 5, seed)`, standardising inside each inner fold; ties go to the smallest `C`. Refit on all of `X`.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_readout.py -q`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add bilateral/readout.py tests/test_bilateral_readout.py
git commit -m "feat(bilateral): shared convex readout with inner-fold penalty choice"
```

---

### Task 6: Classical and Fourier comparators

**Files:**
- Create: `bilateral/comparators.py`
- Test: `tests/test_bilateral_comparators.py`

**Interfaces:**
- Produces:
  - `asym_full(fL, fR) -> Tensor[...,256]`, `uni_full(fL, fR) -> Tensor[...,256]`
  - `@dataclass Reduction`: `basis: Tensor[256,8]`, `c_mean: Tensor[8]`, `c_std: Tensor[8]`, `d_rms: Tensor[8]`
  - `fit_reduction(fL: Tensor[M,256], fR: Tensor[M,256], n_components: int = 8) -> Reduction`
  - `apply_reduction(red: Reduction, fL: Tensor[...,256], fR: Tensor[...,256]) -> tuple[Tensor[...,8], Tensor[...,8]]`
  - `pair_classical(aL, aR) -> Tensor[...,32]`
  - `harmonic_set() -> list[tuple[int, int, str]]`
  - `pair_fourier_full(aL, aR) -> Tensor[...,352]`
  - `pair_fourier(aL, aR, draw: int) -> Tensor[...,32]`

- [ ] **Step 1: Write the failing tests**

```python
def _cells(M=500, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(M, 256, generator=g), torch.rand(M, 256, generator=g)

def test_every_arm_ignores_which_side_is_left():
    fL, fR = _cells(); red = fit_reduction(fL, fR); aL, aR = apply_reduction(red, fL, fR)
    assert torch.allclose(asym_full(fL, fR), asym_full(fR, fL))
    assert torch.allclose(uni_full(fL, fR), uni_full(fR, fL))
    for arm in (pair_classical, pair_fourier_full, lambda a, b: pair_fourier(a, b, draw=0)):
        assert torch.allclose(arm(aL, aR), arm(aR, aL), atol=1e-5)

def test_reduction_is_side_symmetric():
    fL, fR = _cells(); r1, r2 = fit_reduction(fL, fR), fit_reduction(fR, fL)
    assert torch.allclose(r1.basis, r2.basis, atol=1e-5) and torch.allclose(r1.d_rms, r2.d_rms, atol=1e-5)
    aL, aR = apply_reduction(r1, fL, fR); bL, bR = apply_reduction(r1, fR, fL)
    assert torch.allclose(aL, bR, atol=1e-5) and torch.allclose(aR, bL, atol=1e-5)

def test_inputs_are_balanced_between_common_and_difference():
    fL, fR = _cells(); aL, aR = apply_reduction(fit_reduction(fL, fR), fL, fR)
    assert aL.shape == (500, 8)
    assert torch.allclose(((aL - aR) / 2 ** 0.5).pow(2).mean(0).sqrt(), torch.ones(8), atol=1e-4)
    assert torch.allclose(((aL + aR) / 2 ** 0.5).std(0, unbiased=False), torch.ones(8), atol=1e-4)

def test_identical_sides_do_not_produce_nan():
    fL, _ = _cells(); aL, aR = apply_reduction(fit_reduction(fL, fL), fL, fL)
    assert torch.isfinite(aL).all() and torch.allclose(aL, aR)

def test_fourier_sets():
    fL, fR = _cells(); aL, aR = apply_reduction(fit_reduction(fL, fR), fL, fR)
    assert len(harmonic_set()) == 44
    assert pair_fourier_full(aL, aR).shape == (500, 352) and pair_classical(aL, aR).shape == (500, 32)
    assert torch.equal(pair_fourier(aL, aR, 0), pair_fourier(aL, aR, 0))
    assert not torch.equal(pair_fourier(aL, aR, 0), pair_fourier(aL, aR, 1))
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_comparators.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `bilateral/comparators.py`**

- `asym_full` is `|fL − fR|`; `uni_full` is `(fL + fR) / 2`.
- `fit_reduction`: in float64, take the top 8 eigenvectors (`torch.linalg.eigh`) of the uncentred second moment of `d = fL − fR`; flip each so its largest-magnitude entry is positive. With `u = f @ basis`: `c = (uL + uR) / 2` gives `c_mean` and `c_std`; `d_rms = sqrt(mean((uL − uR)²))`. Replace any `c_std` or `d_rms` below `1e-8` by 1.0.
- `apply_reduction`: `c' = (c − c_mean) / c_std`, `d' = (uL − uR) / d_rms`, `aL = (c' + d') / √2`, `aR = (c' − d') / √2`.
- `pair_classical`, concatenated by feature type: `(aL + aR) / 2`, `|aL − aR|`, `aL · aR`, `(aL − aR)²`.
- Harmonics use `φ = (π/2)·tanh(a)`. For integers `m, n` in −4…4, the cos harmonic is `cos(mφL + nφR) + cos(nφL + mφR)` and the sin harmonic is the same with sin. `harmonic_set` lists one representative per class under `(m,n) ~ (n,m) ~ (−m,−n)`, excluding `(0,0)` and the sin harmonics with `n = −m`, which vanish: 24 cos and 20 sin.
- `pair_fourier` picks 4 harmonics per component without replacement using `np.random.default_rng(1000 + draw)`.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_comparators.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add bilateral/comparators.py tests/test_bilateral_comparators.py
git commit -m "feat(bilateral): classical and Fourier comparators on shared reduced inputs"
```

---

### Task 7: Mirror-pair circuit

**Files:**
- Create: `bilateral/circuit.py`
- Test: `tests/test_bilateral_circuit.py`

**Interfaces:**
- Produces:
  - `class MirrorPairCircuit(nn.Module)`: `__init__(self, seed: int, entangle: bool = True)`; parameters `scales: Tensor[2]`, `omega: Tensor[2,3]`, `gamma: Tensor[2,2]` or `None`
  - `MirrorPairCircuit.expectations(aL: Tensor[...], aR: Tensor[...]) -> Tensor[...,4]` in the order Z_L, Z_R, Z_L Z_R, X_L X_R
  - `MirrorPairCircuit.forward(aL: Tensor[...,K], aR: Tensor[...,K]) -> Tensor[...,4K]`
  - `pennylane_reference(aL: float, aR: float, scales, omega, gamma) -> np.ndarray[4]`

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize('entangle', [True, False])
def test_matches_pennylane(entangle):
    g = torch.Generator().manual_seed(0)
    for seed in range(3):
        c = MirrorPairCircuit(seed, entangle)
        a = torch.randn(50, 2, generator=g) * 2
        ref = np.stack([pennylane_reference(float(x), float(y), c.scales, c.omega, c.gamma) for x, y in a])
        assert np.allclose(c.expectations(a[:, 0], a[:, 1]).detach().numpy(), ref, atol=1e-5)

def test_parameter_counts_and_shared_draw():
    full, noent = MirrorPairCircuit(3, True), MirrorPairCircuit(3, False)
    assert sum(p.numel() for p in full.parameters()) == 12
    assert sum(p.numel() for p in noent.parameters()) == 8
    assert torch.equal(full.omega, noent.omega) and full.scales.tolist() == [1.0, 3.0]

def test_features_ignore_which_side_is_left():
    c = MirrorPairCircuit(0); aL, aR = torch.randn(4, 14, 7, 8), torch.randn(4, 14, 7, 8)
    out = c(aL, aR)
    assert out.shape == (4, 14, 7, 32) and torch.allclose(out, c(aR, aL), atol=1e-5)

def test_gradients_reach_every_parameter():
    c = MirrorPairCircuit(0); c(torch.randn(10, 8), torch.randn(10, 8)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in c.parameters())
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_circuit.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `bilateral/circuit.py`**

- Initialisation from `torch.Generator().manual_seed(seed)`: `scales = (1.0, 3.0)`; `omega` drawn first, uniform on (−π, π); then `gamma`, uniform on (−π, π), only when `entangle`.
- Layer `l` (two layers): `RY(scales[l]·(π/2)·tanh(a))` on each qubit with its own side's input; `Rot(omega[l])` (PennyLane convention RZ·RY·RZ) on both qubits with the same angles; then `IsingZZ(gamma[l,0])` and `IsingXX(gamma[l,1])` between them.
- `MirrorPairCircuit` simulates this with its own batched 4-amplitude complex statevector in torch. `pennylane_reference` builds the same circuit on `default.qubit` and is used only by the test.
- `forward` output, concatenated by feature type: `(Z_L + Z_R)/2`, `Z_L Z_R`, `X_L X_R`, `((Z_L − Z_R)/2)²`.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_circuit.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add bilateral/circuit.py tests/test_bilateral_circuit.py
git commit -m "feat(bilateral): swap-symmetric mirror-pair circuit with PennyLane parity test"
```

---

### Task 8: Circuit training

**Files:**
- Create: `bilateral/train_circuit.py`
- Test: `tests/test_bilateral_train_circuit.py`

**Interfaces:**
- Consumes: `MirrorPairCircuit` (Task 7), `pool_exam`, `pool_exams` (Task 4), `inner_folds` (Task 2).
- Produces:
  - `EPOCH_GRID = (50, 100, 200)`, `LR = 0.05`
  - `train_circuit(aL: list[Tensor[T,14,7,8]], aR: list[Tensor[T,14,7,8]], valid: list[Tensor[T,14,7]], y: np.ndarray, seed: int, entangle: bool, epoch_grid: tuple = EPOCH_GRID, lr: float = LR) -> MirrorPairCircuit` (training patients only)
  - `circuit_features(circuit, aL, aR, valid, patient_ids: list[str]) -> np.ndarray[N,32]`

- [ ] **Step 1: Write the failing tests**

```python
def _patients(n=12, seed=0):
    g = torch.Generator().manual_seed(seed); y = np.array([1] * (n // 2) + [0] * (n // 2))
    aL = [torch.randn(2, 14, 7, 8, generator=g) * 0.3 for _ in range(n)]
    aR = [a.clone() for a in aL]
    for i in range(n):
        if y[i]: aL[i][:, :3, :3, :] += 1.5
    return aL, aR, [torch.ones(2, 14, 7, dtype=torch.bool)] * n, y

def test_training_is_deterministic_and_freezes_the_circuit():
    aL, aR, valid, y = _patients()
    a = train_circuit(aL, aR, valid, y, seed=0, entangle=True, epoch_grid=(5, 10))
    b = train_circuit(aL, aR, valid, y, seed=0, entangle=True, epoch_grid=(5, 10))
    assert torch.equal(a.omega, b.omega) and not any(p.requires_grad for p in a.parameters())
    assert not torch.equal(a.omega, MirrorPairCircuit(0).omega)

def test_trained_features_separate_asymmetric_patients():
    aL, aR, valid, y = _patients()
    c = train_circuit(aL, aR, valid, y, seed=0, entangle=True, epoch_grid=(20, 40))
    X = circuit_features(c, aL, aR, valid, [str(i) for i in range(12)])
    assert X.shape == (12, 32) and roc_auc_score(y, fit_readout(X, y).predict(X)) >= 0.9
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_train_circuit.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `bilateral/train_circuit.py`**

- Model during training: circuit, then `pool_exam` per patient, then `nn.Linear(32, 1)`. Loss: `binary_cross_entropy_with_logits` with `pos_weight = n_healthy / n_malignant`. Optimiser: Adam, `lr`, full batch of the patients given.
- Epoch budget: for each split of `inner_folds(y, 3, seed)`, train for `max(epoch_grid)` epochs from the seed's initial parameters and record held-out log loss at each grid value; choose the value with the lowest mean. Then train on all patients given for that many epochs.
- Return the circuit with every parameter's `requires_grad` set to `False`. The linear layer is discarded; the shared readout is fitted later.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_train_circuit.py -q`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add bilateral/train_circuit.py tests/test_bilateral_train_circuit.py
git commit -m "feat(bilateral): patient-level circuit training with inner-fold epoch choice"
```

---

### Task 9: Evaluation statistics

**Files:**
- Create: `bilateral/evaluate.py`
- Test: `tests/test_bilateral_evaluate.py`

**Interfaces:**
- Consumes: `compute_delong_paired_test(y_true_binary, prob_a, prob_b) -> dict` from `run_round3_updates.py` (import only).
- Produces, with `scores: np.ndarray[R,S,N]` holding out-of-fold probabilities of malignant (R repeats, S seeds or draws, N patients):
  - `auc_runs(scores, y) -> np.ndarray[R,S]`, `mean_auc(scores, y) -> float`
  - `bootstrap_indices(y, n_boot: int = 2000, seed: int = 0) -> np.ndarray[n_boot,N]`
  - `mean_auc_ci(scores, y, idx) -> tuple[float, float]`
  - `paired_diff(scores_a, scores_b, y, idx) -> dict` with keys `delta`, `ci95`, `p`
  - `delong_repeat1(scores_a, scores_b, y) -> dict`
  - `secondary(scores, y, folds) -> dict` with keys `log_loss`, `brier`, `sensitivity`, `specificity`, `fold_acc_sd`, `seed_auc_sd`, `seed_score_corr`

- [ ] **Step 1: Write the failing tests**

```python
def test_auc_is_averaged_not_ensembled():
    y = np.array([1, 1, 0, 0])
    scores = np.array([[[0.9, 0.45, 0.5, 0.1], [0.45, 0.9, 0.1, 0.5]]])   # R=1, S=2
    assert roc_auc_score(y, scores[0].mean(0)) == 1.0
    assert mean_auc(scores, y) == pytest.approx(0.75)

def test_every_resample_has_both_classes():
    y = np.array([1] * 18 + [0] * 2); idx = bootstrap_indices(y, 500, seed=1)
    assert idx.shape == (500, 20) and all(len(set(y[row])) == 2 for row in idx)
    assert np.array_equal(idx, bootstrap_indices(y, 500, seed=1))

def test_identical_arms_have_zero_difference():
    rng = np.random.default_rng(0); y = np.array([1] * 37 + [0] * 19)
    s = rng.random((3, 2, 56)); d = paired_diff(s, s, y, bootstrap_indices(y, 200))
    assert d['delta'] == 0 and d['ci95'] == [0.0, 0.0] and d['p'] == 1.0

def test_arms_with_different_seed_counts_compare():
    rng = np.random.default_rng(0); y = np.array([1] * 37 + [0] * 19)
    good = np.clip(y + rng.normal(0, 0.3, (3, 1, 56)), 0, 1); noise = rng.random((3, 5, 56))
    d = paired_diff(good, noise, y, bootstrap_indices(y, 200))
    assert d['delta'] > 0.3 and d['ci95'][0] > 0 and d['p'] < 0.05
    lo, hi = mean_auc_ci(good, y, bootstrap_indices(y, 200)); assert lo <= mean_auc(good, y) <= hi

def test_secondary_reports_none_for_single_seed():
    rng = np.random.default_rng(0); y = np.array([1] * 37 + [0] * 19)
    out = secondary(rng.random((2, 1, 56)), y, repeated_folds(y, n_repeats=2))
    assert out['seed_auc_sd'] is None and 0 <= out['brier'] <= 1
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_evaluate.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `bilateral/evaluate.py`**

- `mean_auc` is the mean of `auc_runs`. Each bootstrap row is applied to every run; `mean_auc_ci` is the 2.5 and 97.5 percentiles of the recomputed mean.
- `bootstrap_indices` redraws any row whose patients all share one class.
- `paired_diff`: `delta` is `mean_auc(a) − mean_auc(b)`; `ci95` from the same rows applied to both arms; `p = min(1, 2·min(P(Δ* ≤ 0), P(Δ* ≥ 0)))`.
- `delong_repeat1` passes `scores_a[0, 0]` and `scores_b[0, 0]` to `compute_delong_paired_test`.
- `secondary`: log loss, Brier, and sensitivity and specificity at 0.5 are averaged over runs; `fold_acc_sd` is the standard deviation of accuracy over every fold of every run; `seed_auc_sd` is the mean over repeats of the across-seed standard deviation; `seed_score_corr` is the mean pairwise Spearman correlation of patient scores across seeds within a repeat. The last two are `None` when S is 1.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_evaluate.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add bilateral/evaluate.py tests/test_bilateral_evaluate.py
git commit -m "feat(bilateral): averaged-AUC endpoint with shared-patient bootstrap"
```

---

### Task 10: Confound audit

**Files:**
- Create: `bilateral/audit.py`
- Test: `tests/test_bilateral_audit.py`

**Interfaces:**
- Consumes: `Exam` (Task 1), `fit_readout` (Task 5), `mean_auc_ci` (Task 9).
- Produces:
  - `nuisance_table(exams) -> pd.DataFrame` indexed by `patient_id`, columns `folder_number`, `mean_tissue_temp`, `tissue_spread`, `rewarming_rise`, `background_min`, `frame_max`, `midline_position`, `had_static_frame`
  - `NUISANCE_MODEL_COLUMNS` (every column except `folder_number`)
  - `single_variable_auc(table, y) -> dict[str, float]`
  - `nuisance_scores(table, y, folds) -> np.ndarray[R,1,N]`
  - `nuisance_plus_arm_scores(table, arm_scores: np.ndarray[R,S,N], y, folds) -> np.ndarray[R,S,N]`
  - `within_class_correlation(arm_scores, table, y) -> dict[str, dict[str, float]]` (variable, then `'malignant'` or `'healthy'`)
  - `separability_label(arm_ci: tuple, nuisance_ci: tuple) -> str`

- [ ] **Step 1: Write the failing tests**

```python
def test_table_columns_and_folder_number_rule():
    exams = fake_exams(6, 6); exams[0].case_id = '400'; exams[1].case_id = '138'
    t = nuisance_table(exams)
    assert list(t.columns) == ['folder_number', 'mean_tissue_temp', 'tissue_spread', 'rewarming_rise',
                               'background_min', 'frame_max', 'midline_position', 'had_static_frame']
    assert np.isnan(t['folder_number'].iloc[0]) and t['folder_number'].iloc[1] == 138
    e = exams[2]; assert t['rewarming_rise'].iloc[2] == pytest.approx(e.mu_celsius[-1] - e.mu_celsius[0])

def test_nuisance_model_finds_a_planted_confound():
    exams = fake_exams(20, 20); y = np.array([e.malignant for e in exams])
    for e in exams: e.t_min = e.t_min + 3.0 * e.malignant
    t = nuisance_table(exams); folds = repeated_folds(y, n_repeats=2)
    s = nuisance_scores(t, y, folds)
    assert s.shape == (2, 1, 40) and mean_auc(s, y) > 0.95
    assert single_variable_auc(t, y)['background_min'] > 0.95
    noise = np.random.default_rng(0).random((2, 3, 40))
    assert nuisance_plus_arm_scores(t, noise, y, folds).shape == (2, 3, 40)

def test_label_follows_interval_overlap():
    assert separability_label((0.90, 0.99), (0.85, 0.95)) == 'not separable from acquisition effects on this cohort'
    assert separability_label((0.90, 0.99), (0.60, 0.80)) == 'separable from the nuisance-only model'

@pytest.mark.skipif(not os.path.exists(CACHE_PATH), reason='cache not built')
def test_real_cohort_shows_the_known_temperature_gap():
    exams = load_cache(); y = np.array([e.malignant for e in exams])
    assert single_variable_auc(nuisance_table(exams), y)['mean_tissue_temp'] >= 0.85
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_audit.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `bilateral/audit.py`**

- Per-exam values are means over frames of `mu_celsius`, `sigma_celsius`, `t_min`, `t_max`, `mid_x`; `rewarming_rise` is `mu_celsius` at the last `DN` minus the first. `folder_number` is `int(case_id)` when below 300, otherwise NaN.
- `single_variable_auc` reports `max(a, 1 − a)` per column, dropping NaN rows.
- `nuisance_scores` fits `fit_readout` on `NUISANCE_MODEL_COLUMNS` inside each fold.
- `nuisance_plus_arm_scores` adds one column, the logit of the arm's out-of-fold score for that run (clipped to [1e-6, 1 − 1e-6]), and fits the same way.
- `within_class_correlation` is the Spearman correlation between arm score and each variable inside each class, averaged over runs.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_audit.py -q`
Expected: 4 passed (3 if the cache is absent)

- [ ] **Step 5: Commit**

```bash
git add bilateral/audit.py tests/test_bilateral_audit.py
git commit -m "feat(bilateral): nuisance-variable confound audit"
```

---

### Task 11: Runner

**Files:**
- Create: `run_bilateral.py`
- Modify: `.gitignore` (after the `!outputs/path_b_qml/*.json` line add `!outputs/bilateral_v2/`, `outputs/bilateral_v2/*`, `!outputs/bilateral_v2/*.json`, `!outputs/bilateral_v2/*.csv`, `!outputs/bilateral_v2/*.png`)
- Test: `tests/test_bilateral_runner.py`

**Interfaces:**
- Consumes: everything from Tasks 1 to 10.
- Produces:
  - `ARMS: dict[str, int]` mapping arm name to its number of seeds or draws: `asym_full` 1, `uni_full` 1, `pair_classical` 1, `pair_fourier_full` 1, `pair_fourier` 5, `pair_circuit_frozen` 5, `pair_circuit_trained` 3, `pair_circuit_noent` 3
  - `COMPARISONS: list[tuple[str, str]]`: (`asym_full`, `uni_full`), (`pair_circuit_trained`, `pair_classical`), (`pair_circuit_trained`, `pair_circuit_frozen`), (`pair_circuit_trained`, `pair_circuit_noent`), (`pair_circuit_frozen`, `pair_fourier`), (`pair_circuit_trained`, `pair_fourier_full`), (`asym_full`, `pair_classical`)
  - `@dataclass FoldData`: `feats: list[CellFeatures]`, `patient_ids: list[str]`, `y: Optional[np.ndarray]`
  - `@dataclass FoldResult`: `scores: np.ndarray[n_test]`, `readout: Readout`, `reduction: Optional[Reduction]`, `circuit: Optional[MirrorPairCircuit]`
  - `run_fold(arm: str, train: FoldData, test: FoldData, seed: int, epoch_grid: tuple = EPOCH_GRID) -> FoldResult`
  - `config_hash(settings: dict) -> str`
  - `run_all(exams, feats, out_dir: str, n_repeats: int = 10, arms: Optional[list[str]] = None, epoch_grid: tuple = EPOCH_GRID) -> dict`
  - CLI: `python run_bilateral.py {cache,features,arms,audit,all} [--repeats N] [--arms a,b] [--out outputs/bilateral_v2]`
  - Files: `results.json`, `audit.json`, and for report use `runs/<hash>/asym_full/readout_r0_f<f>.npz`.

- [ ] **Step 1: Write the failing tests**

```python
def _setup(n=20):
    exams = fake_exams(n // 2, n // 2)
    feats = extract_all(exams, out_path=None, pretrained=False)
    y = np.array([e.malignant for e in exams]); ids = [e.patient_id for e in exams]
    return exams, feats, y, ids

def _fold(feats, y, ids, tr, te, with_test_labels=False):
    return (FoldData([feats[i] for i in tr], [ids[i] for i in tr], y[tr]),
            FoldData([feats[i] for i in te], [ids[i] for i in te], y[te] if with_test_labels else None))

@pytest.mark.parametrize('arm', list(ARMS))
def test_fit_never_depends_on_test_patients(arm):
    exams, feats, y, ids = _setup(); tr, te = np.arange(1, 19), np.array([0, 19])
    train, test = _fold(feats, y, ids, tr, te)
    other = FoldData([feats[5], feats[6]], ['a', 'b'], None)
    r1 = run_fold(arm, train, test, seed=0, epoch_grid=(2, 4))
    r2 = run_fold(arm, train, other, seed=0, epoch_grid=(2, 4))
    assert r1.scores.shape == (2,) and np.array_equal(r1.readout.coef_, r2.readout.coef_)

@pytest.mark.parametrize('arm', ['asym_full', 'pair_classical', 'pair_fourier', 'pair_circuit_frozen'])
def test_exchanging_the_sides_leaves_scores_unchanged(arm):
    exams, feats, y, ids = _setup(); tr, te = np.arange(1, 19), np.array([0, 19])
    swapped = [CellFeatures(f.fR, f.fL, f.valid) for f in feats]
    a = run_fold(arm, *_fold(feats, y, ids, tr, te), seed=0)
    b = run_fold(arm, *_fold(swapped, y, ids, tr, te), seed=0)
    assert np.allclose(a.scores, b.scores, atol=1e-4)

def test_end_to_end_writes_every_arm_and_comparison(tmp_path):
    exams, feats, _, _ = _setup()
    res = run_all(exams, feats, str(tmp_path), n_repeats=2, epoch_grid=(2, 4))
    saved = json.load(open(tmp_path / 'results.json'))
    assert set(saved['arms']) == set(ARMS) and len(saved['comparisons']) == len(COMPARISONS) == 7
    assert np.array(saved['arms']['pair_fourier']['scores']).shape == (2, 5, 20)
    audit = json.load(open(tmp_path / 'audit.json'))
    assert {'single_variable_auc', 'nuisance_only', 'arms', 'mask_only'} <= set(audit)
    assert audit['arms']['asym_full']['label'] in ('not separable from acquisition effects on this cohort',
                                                   'separable from the nuisance-only model')

def test_changed_settings_do_not_reuse_partial_results(tmp_path):
    assert config_hash({'top_k': 3, 'n_repeats': 10}) != config_hash({'top_k': 2, 'n_repeats': 10})
    exams, feats, _, _ = _setup()
    run_all(exams, feats, str(tmp_path), n_repeats=2, arms=['asym_full'])
    run_all(exams, feats, str(tmp_path), n_repeats=3, arms=['asym_full'])
    assert len(list((tmp_path / 'runs').iterdir())) == 2
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_runner.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'run_bilateral'`

- [ ] **Step 3: Implement `run_bilateral.py` and edit `.gitignore`**

- `run_fold` fits everything from `train` only. For reduced arms: `fit_reduction` on the valid cells of training patients, `apply_reduction` to both sets, the arm's cell features, `pool_exams`, `fit_readout(X_train, train.y, seed)`, then predict the test patients. `seed` selects the Fourier draw, the frozen circuit's draw, or the training seed. `pair_circuit_noent` calls `train_circuit(..., entangle=False)`.
- `run_all` saves each `(arm, repeat, fold, seed)` result under `runs/<config_hash>/<arm>/` and skips ones already present. The hash covers every constant that affects results: `C_GRID`, `EPOCH_GRID`, `LR`, `n_repeats`, fold seed, `top_k`, `n_components`, arm seed counts, and the cache file's size and modification time.
- `results.json` holds, per arm, `scores` (R×S×N), `mean_auc`, `ci95`, and `secondary`; per comparison, `paired_diff` and `delong_repeat1`; plus the settings, `config_hash`, patient ids, labels and the fold membership of every repeat.
- `audit.json` holds `single_variable_auc`; `nuisance_only` (AUC and interval); per arm, the nuisance-plus-arm AUC, within-class correlations and `separability_label`; and `mask_only`, which is `asym_full` run on `extract_all(..., mask_only=True)` features.
- Bootstrap rows come from one call, `bootstrap_indices(y, 2000, seed=0)`, shared by every arm and comparison.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_runner.py -q`
Expected: 14 passed

- [ ] **Step 5: Commit**

```bash
git add run_bilateral.py .gitignore tests/test_bilateral_runner.py
git commit -m "feat(bilateral): resumable runner for all comparator arms and the audit"
```

---

### Task 12: Report

**Files:**
- Create: `generate_bilateral_report.py`
- Test: `tests/test_bilateral_report.py`

**Interfaces:**
- Consumes: `results.json`, `audit.json`, saved `asym_full` readouts (Task 11), `CellFeatures` (Task 3), `asym_full` (Task 6).
- Produces:
  - `cell_score_map(cf: CellFeatures, coef: np.ndarray[256], mean: np.ndarray[256], scale: np.ndarray[256]) -> np.ndarray[14,7]`
  - `write_tables(out_dir: str) -> None` writing `arm_table.csv` and `audit_table.csv`
  - `write_asymmetry_maps(exams, feats, out_dir: str, n_each: int = 3) -> None` writing `asymmetry_maps.png`

- [ ] **Step 1: Write the failing tests**

```python
def test_cell_score_map_is_the_weighted_difference_with_gaps():
    fL = torch.zeros(2, 14, 7, 256); fR = torch.zeros(2, 14, 7, 256); fL[:, 4, 2, 5] = 2.0
    valid = torch.ones(2, 14, 7, dtype=torch.bool); valid[:, 0, 0] = False
    coef = np.zeros(256); coef[5] = 1.0
    m = cell_score_map(CellFeatures(fL, fR, valid), coef, np.zeros(256), np.ones(256))
    assert m.shape == (14, 7) and m[4, 2] == pytest.approx(2.0) and np.isnan(m[0, 0]) and m[1, 1] == 0

def test_tables_list_every_arm(tmp_path):
    exams = fake_exams(10, 10); feats = extract_all(exams, out_path=None, pretrained=False)
    run_all(exams, feats, str(tmp_path), n_repeats=2, epoch_grid=(2, 4))
    write_tables(str(tmp_path)); write_asymmetry_maps(exams, feats, str(tmp_path))
    assert set(pd.read_csv(tmp_path / 'arm_table.csv')['arm']) == set(ARMS)
    assert (tmp_path / 'asymmetry_maps.png').stat().st_size > 0
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_bilateral_report.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `generate_bilateral_report.py`**

- `cell_score_map`: per cell, `sum(((|fL − fR| − mean) / scale) · coef)`, averaged over frames, NaN where the cell is invalid in every frame.
- `arm_table.csv` columns: `arm`, `mean_auc`, `ci_low`, `ci_high`, `log_loss`, `brier`, `sensitivity`, `specificity`, `fold_acc_sd`, `seed_auc_sd`, `nuisance_plus_arm_auc`, `label`. `audit_table.csv`: one row per nuisance variable with its single-variable AUC, plus rows for the nuisance-only model and the mask-only control.
- Maps use repeat 1: each patient is drawn with the readout of the fold in which that patient was held out. Pick up to `n_each` correctly and `n_each` wrongly classified patients with scores furthest from 0.5. Upsample each map to 224×112, draw it over the left half of the first frame and mirrored over the right half.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_bilateral_report.py -q`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add generate_bilateral_report.py tests/test_bilateral_report.py
git commit -m "feat(bilateral): result tables and asymmetry maps"
```

---

### Task 13: Full run on the real cohort

**Files:**
- Create (generated): `outputs/bilateral_v2/results.json`, `audit.json`, `arm_table.csv`, `audit_table.csv`, `asymmetry_maps.png`

**Interfaces:**
- Consumes: the CLI from Task 11 and the report from Task 12.

- [ ] **Step 1: Build the cache and features**

Run: `python run_bilateral.py cache && python run_bilateral.py features`
Expected: prints 56 exams (37 malignant, 19 healthy), 1,120 dynamic frames, 8 exams with a static frame dropped; writes `dataset/dmrir_radiometric_v2.pt` and `outputs/bilateral_v2/cell_features.pt`.

- [ ] **Step 2: Run the untrained arms and the audit**

Run: `python run_bilateral.py arms --arms asym_full,uni_full,pair_classical,pair_fourier,pair_fourier_full,pair_circuit_frozen && python run_bilateral.py audit`
Expected: `results.json` lists those six arms; `audit.json` reports `single_variable_auc.mean_tissue_temp` of at least 0.85.

- [ ] **Step 3: Time one trained fit before the long run**

Run: `python run_bilateral.py arms --arms pair_circuit_trained --repeats 1`
Expected: completes 15 fits and prints seconds per fit. Multiply by 300 for both trained arms over 10 repeats. If the estimate exceeds 24 hours, stop and report the figure to the owner; do not shorten the protocol.

- [ ] **Step 4: Run the trained arms, the audit and the report**

Run: `python run_bilateral.py all && python generate_bilateral_report.py`
Expected: `results.json` lists all 8 arms and 7 comparisons; the three report files exist.

- [ ] **Step 5: Check the invariants**

Run: `python -m pytest tests -q`
Expected: all tests pass, none skipped.

Run: `git status --short prepare_radiometric_dataset.py run_path_b_qml_ablation.py run_round3_updates.py evaluate_paper_metrics.py generate_paper_assets.py generate_path_b_figures.py train_pennylane_quantum.py paper outputs/path_b_qml && git diff --stat 9def2de -- prepare_radiometric_dataset.py run_path_b_qml_ablation.py run_round3_updates.py evaluate_paper_metrics.py generate_paper_assets.py generate_path_b_figures.py train_pennylane_quantum.py paper outputs/path_b_qml`
Expected: no output.

- [ ] **Step 6: Commit**

```bash
git add outputs/bilateral_v2/results.json outputs/bilateral_v2/audit.json outputs/bilateral_v2/arm_table.csv outputs/bilateral_v2/audit_table.csv outputs/bilateral_v2/asymmetry_maps.png
git commit -m "results(bilateral): comparator arms and confound audit on the 56-patient cohort"
```
