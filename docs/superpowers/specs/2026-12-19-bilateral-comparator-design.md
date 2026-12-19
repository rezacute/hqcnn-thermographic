# Two-stream bilateral comparator model: design

Date: 2026-12-19. Status: approved by the owner on 2026-12-19, including the 56-patient cohort. No code has been written.

## Intent and why

The current model cannot show whether the quantum circuit contributes anything:

1. The last ResNet block is fine-tuned against the labels before any head runs, so a plain linear layer already reaches 97.2% AUC and all ten heads finish within three patients of each other.
2. The circuit (40 parameters) sits behind a trained 4,104-parameter linear layer and receives angles capped at ±π/4, where it is nearly linear.
3. "Left" and "right" features both come from a feature map computed on the whole image, so they are not side-pure, and they are averaged over space before the comparison.

The new model compares the left chest with the mirrored right chest locally, before pooling, with nothing label-trained ahead of the comparison. The comparison step is a slot. A parameter-free difference fills it first; the circuit and its controls are then swapped in under identical folds.

## Goals

1. A data inventory and confound audit that states how far any result on this cohort can be read as pathology signal.
2. A classical base model in which each side's features contain only that side and are compared cell by cell.
3. A comparator slot with one interface, so every arm shares inputs, pooling, readout and folds.
4. A fair, paired test of a mirror-pair circuit against matched classical controls.
5. A per-cell asymmetry map for the base model.

## Non-goals (this round)

- Ordered temporal models, exam-level standardisation and rewarming features. The rewarming rise alone separates the classes at AUC 0.846 and may reflect cooling practice, so it waits for the audit.
- The existing 8-qubit circuit in the new slot, quantum kernels, real hardware.
- Fine-tuning the trunk, other datasets, the `thermo_classifier` package, CLI or API.
- Rewriting the manuscript.

## Anti-goals

- Any label-trained layer ahead of the comparator.
- Any training-fold statistic (PCA, scaling, readout, tuning, circuit training) that touches outer-test patients.
- Arms compared on different folds or with unequal tuning budgets.
- Absolute-temperature inputs.
- Reporting an AUC as diagnostic accuracy without the audit numbers beside it.
- Changing the existing paper scripts or their outputs; the paper must stay reproducible.

## Constraints and facts found in the data

- **Cohort.** The archive has 56 patient folders (37 sick, 19 healthy). The current cache holds 55 because folder `241` keeps its matrices in `Matrizes de Temperatura` instead of `Matrizes`, so preprocessing skipped it. Its files are `PAC_25_*` and differ from folder `240` (`PAC_24_*`), so it looks like a distinct patient. There is no folder `139` on disk, although the manuscript describes `0139` as a duplicate of `0138`.
- **Frames.** 48 exams have 20 frames; 7 have a 21st static frame (`ESTATICO`). Frame order is the numeric `DN` index in the filename; the cache order is alphabetical (DN0, DN1, DN10, …).
- **No acquisition dates** exist in the archive (filenames carry patient and frame index only).
- **Non-image variables already separate the classes.** Measured on the 55 cached patients, one variable at a time, no fitting:

| Variable (per exam) | AUC | Direction |
|---|---|---|
| Folder number, 41 portal-style IDs under 300 | 0.937 | sick have later numbers |
| Mean tissue temperature | 0.917 | sick 30.82 °C, healthy 29.26 °C |
| Tissue temperature spread | 0.882 | healthy larger |
| Rewarming rise, last minus first frame | 0.846 | sick larger |
| Frame minimum (background) | 0.810 | sick 22.09 °C, healthy 20.72 °C |
| Frame maximum | 0.807 | sick higher |
| Midline position | 0.597 | — |

  The other 14 folders have round numbers (400–1050) that look assigned by the archive's author and carry no order information.
- **Size.** With 55–56 patients, AUC differences under about 5 points cannot be resolved.
- **Compute.** Trunk on Apple MPS or CPU; circuits simulated on CPU.

## Approaches considered

**A. Two-stream local comparator with a swappable slot (picked).** Fixes facts 2 and 3 above, removes the label-trained stage, and has the best support in the literature (AsymMirai and DisAsymNet in mammography). It stays useful if the circuit loses. Its central contrast, asymmetry against no comparison, is the claim least exposed to acquisition effects, because both sides of a frame share room, camera and date.

**B. Keep today's pipeline and change only the circuit** (trainable input scales, even/odd readout, frozen-circuit arm). Cheapest. The task would still be solved before the circuit runs, so another tie would be uninterpretable.

**C. Quantum kernel with an SVM on today's pooled features.** Removes seed variance. The literature predicts parity with a tuned RBF kernel, and the structural problems of B remain.

Using circuit depth as the time axis was dropped earlier: the literature argues against many encoding layers on few qubits, and quantum sequence models benchmark poorly.

## Design

### Stage 0: inventory and confound audit

1. Rebuild the cache into a new file, leaving the old one in place: include folder `241` after confirming it is a distinct patient, drop static frames, store the `DN` index and a tissue mask.
2. Fit a nuisance-only logistic model on the variables in the table (plus a static-frame flag) under the same folds as the image arms.
3. For each image arm, report its AUC alone and the AUC of nuisance plus the arm's score.
4. Report the within-class rank correlation between each arm's patient score and each nuisance variable.
5. Run a mask-only control: the binary tissue mask through the same pipeline, to detect pose or shape leakage.

Reporting rule: audit numbers sit beside every result. If the nuisance-only interval overlaps an arm's interval, that result is described as not separable from acquisition effects on this cohort. Stages 1 and 2 are built either way; the audit changes the wording of the claims, not the build.

### Stage 1: shared pipeline

1. **Input.** Per-frame standardised 224×224 frames as today, midline at column 112. Left half is columns 0–111; right half is columns 112–223 flipped, so mirrored positions align. Each half is 224×112.
2. **Trunk.** ImageNet ResNet-18, frozen, `conv1` to `layer3`, run on each half separately: 256 channels on a 14×7 grid.
3. **Tolerance.** 3×3 average pooling (stride 1) on each grid, to absorb the roughly 8 px midline error.
4. **Valid cells.** A cell counts only if both it and its mirror cell are at least half tissue.
5. **Comparator slot.** Takes the left and right vectors of one cell and returns swap-invariant features (arms below).
6. **Pooling.** Per feature, the mean of the top 3 valid cells in a frame, then the mean over the exam's dynamic frames. One vector per patient.
7. **Readout.** Features standardised on training patients, then class-weighted L2 logistic regression, with the penalty chosen by inner patient-grouped 5-fold CV. Identical for every arm.

### Comparator arms

Full width (256 channels):

| Arm | Cell features | Purpose |
|---|---|---|
| `asym_full` | \|left − right\| | Base model |
| `uni_full` | (left + right) / 2 | No comparison: tests whether asymmetry carries the signal |

Reduced width. All reduced arms share the same inputs, built without labels on the training fold:

1. A basis of 8 directions is fitted by PCA on left-minus-right differences of valid cells. The differences are not centred (equivalent to fitting on the differences and their negatives), which keeps the basis indifferent to which side is called left.
2. Both sides are projected onto the basis. Per component, the common part *c* = (left + right)/2 is centred and scaled to unit spread; the difference *d* = left − right is scaled by its root-mean-square and not centred, so exchanging the sides still only flips its sign.
3. The comparator inputs are a_L = (c + d)/√2 and a_R = (c − d)/√2. Exchanging the sides exchanges a_L and a_R, and the difference occupies half of each input's range instead of a sliver of it.

Each arm returns 4 swap-invariant features per component, except `pair_fourier_full`.

| Arm | Cell features per component | Trained parameters |
|---|---|---|
| `pair_classical` | mean, \|difference\|, product, squared difference | none |
| `pair_circuit_frozen` | circuit at random initial parameters, 5 draws | none |
| `pair_fourier` | 4 swap-symmetrised harmonics drawn at random from the circuit's frequency set, 5 draws (like-for-like with the frozen circuit) | none |
| `pair_fourier_full` | every swap-symmetrised harmonic in the circuit's frequency set, about 44 per component (secondary; larger readout, so not dimension-matched) | none |
| `pair_circuit_trained` | circuit trained, 3 seeds | 12 |
| `pair_circuit_noent` | circuit trained with the mirror coupling removed, 3 seeds | 8 |

### Mirror-pair circuit

- Two qubits, one per side, one PCA component per circuit instance. The same 12 parameters serve every component, cell and frame.
- Two layers. Layer *l* applies RY(s_l · (π/2) · tanh(a)) to each qubit with its own side's input (a_L or a_R), the same three-angle rotation to both qubits, then ZZ and XX couplings between them.
- Input scales s₁, s₂ are trainable and start at 1 and 3. This replaces the ±π/4 cap. At the starting scales each side carries frequencies −4 to 4.
- Both Fourier arms use the frequency set at the starting scales and do not follow the trained scales.
- Readout observables: (Z_L + Z_R)/2, Z_L Z_R, X_L X_R, and ((Z_L − Z_R)/2)². All are unchanged when the sides are exchanged; squaring the odd term removes the sign freedom suspected behind the seed-to-seed flips.
- Trained arms: circuit parameters trained by Adam on patient-level class-weighted cross-entropy through the pooling and a linear layer, for a fixed epoch budget chosen by inner CV. The circuit is then frozen and the common readout is refitted, so every arm shares one readout procedure.

### Evaluation

- **Splits.** Stratified, patient-grouped 5-fold, repeated 10 times with different shuffles.
- **No ensembling.** Scores are never averaged across seeds, draws or repeats before a metric is computed. Each repeat-and-seed (or repeat-and-draw) gives one out-of-fold score per patient and one AUC.
- **Primary endpoint.** Patient-level out-of-fold ROC-AUC, averaged over repeats and, for circuit and random-feature arms, over seeds or draws. The interval comes from a patient bootstrap that applies the same resampled patients to every repeat and seed and recomputes the average each time.
- **Secondary.** Log loss, Brier score, sensitivity and specificity at 0.5, fold-to-fold spread, seed-to-seed spread, and correlation of patient scores across seeds.
- **Paired tests.** The same bootstrap on the difference between two arms' averaged AUCs. As a secondary check, DeLong on repeat 1 with the first seed or draw, where the existing helpers apply unchanged.
- **Audit scores.** "An arm's score" in Stage 0 means its out-of-fold score within one repeat and one seed; audit numbers are averaged over repeats in the same way.
- **Pre-stated comparisons.**
  1. `asym_full` against `uni_full`.
  2. `pair_circuit_trained` against `pair_classical`.
  3. `pair_circuit_trained` against `pair_circuit_frozen` and `pair_circuit_noent`.
  4. `pair_circuit_frozen` against `pair_fourier`, and `pair_circuit_trained` against `pair_fourier_full`.
  5. `asym_full` against `pair_classical` (cost of the reduction).
- **Pre-stated expectation.** Parity between the circuit and its controls. The paper's published heads are context only; they are not re-paired, because cohort and upstream differ.

### Deliverables

- Results as JSON under `outputs/`, tracked in git like the existing result files.
- Audit table, arm comparison table, and asymmetry maps for a few correctly and wrongly classified patients.

## Required invariants (to be tested)

1. Exchanging the two halves of any input leaves every arm's patient features unchanged.
2. Fold patient sets are disjoint, and nothing fitted on a training fold sees outer-test patients.
3. Static frames are excluded and frames are ordered by `DN` index.
4. If a custom simulator replaces PennyLane for speed, it matches PennyLane on random inputs.
5. Existing paper scripts and outputs are unchanged.

## Calls made by the designer (not yet confirmed by the owner)

- Corrected 56-patient cohort for all new work, with new folds.
- Per-frame standardisation kept; static frames dropped.
- `layer3` grid, 3×3 tolerance pooling, top-3 cell pooling, 8 PCA components fitted on differences.
- Circuit shape, input range (π/2)·tanh, starting scales 1 and 3.
- Common-part and difference scaling of the comparator inputs.
- No ensembling; averaged-AUC endpoint with a shared-patient bootstrap.
- Two Fourier arms: a dimension-matched random one and a full-basis secondary one.
- Audit never blocks the build; it governs wording.

## Left to the builder

- File layout: shared pieces in one small module with thin run scripts.
- Simulator choice, batch sizes, exact tuning grids (equal budget across arms).
- Bootstrap counts and figure styling.
