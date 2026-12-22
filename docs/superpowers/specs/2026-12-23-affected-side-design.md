# Design: which breast is affected, and the reframed paper

Status: draft, awaiting owner approval. No model has been run and no image has been compared with a side label.

## Intent

The 56-patient DMR-IR run showed that acquisition conditions predict the diagnosis (AUC 0.979) and that no image model adds to them. Asking "is this woman ill?" on that data cannot produce a credible positive result.

This design changes the question to one the confounds cannot answer: **given a woman with one affected breast, which side is it?** Both breasts sit in the same picture, so room temperature, camera, scan date, age and body temperature are identical for both and cancel out. It is also the natural task for a left/right comparator.

The second half reframes the paper around what each part of a hybrid quantum model contributes.

## Goals

1. A test, fixed in writing before it runs, of whether thermal images identify the affected side.
2. A fair measurement of what the circuit, its training and its entanglement add on that task.
3. A paper whose main claims hold whether goal 1 succeeds or fails.

## Non-goals

- Screening or diagnosis. The task assumes one breast is known to be affected.
- Expecting or promising a quantum advantage.
- The oblique views, DMR-IR patients, and any fine-tuning of the trunk.

## Anti-goals (these would make it a failure even if it runs)

- Choosing the main model, endpoint or subgroup after seeing results.
- Promoting a secondary model because the main one failed.
- Reporting "no significant difference" as "equivalent".

## The data

`dataset/breast-thermography` (Rodriguez-Guerrero et al., Data in Brief 2024; Mendeley mhrt4svjxc v3; one hospital in Cali, Colombia; FLIR A300). Use only `Benign/<id>/`, `Malignant/<id>/` and `Diagnostics.xlsx`.

- **Labels per breast:** N (no pathology recorded), PB (benign pathology), PM (carcinoma), from pathology reports.
- **Cohort:** 119 women. Two have benign pathology in both breasts and are excluded. The other **117 have exactly one affected breast**:

| Affected breast | Left | Right | Total |
|---|---|---|---|
| Carcinoma | 17 | 18 | 35 |
| Benign | 48 | 34 | 82 |
| All | 65 | 52 | 117 |

- **Real temperatures.** All 357 JPEGs embed the camera's raw 320×240 16-bit data. All decode, with identical settings (emissivity 0.95, 1 m, reflected and air temperature 20 °C). Median temperature per picture is 28.5–34.3 °C.
- **Always answering "left" is right 55.6% of the time** on the 117, so accuracy against 50% is the wrong yardstick. AUC is used instead.
- **Do not use the `train/`, `val/`, `test/` folders.** They label each woman by her left breast only: 34 women with a right-sided benign lesion are filed as "normal", and the 18 with right-sided carcinoma are missing. `breast-thermography-augmented` has the same fault.
- **Left and right.** The article does not say whose left is meant. This design assumes the patient's left, which is on the right of an anterior picture. Trained models do not depend on this; only the `hot_side` rule does.

### What published work suggests

- A study of 35 women with one-sided cancer found the affected breast warmer than the other, with AUCs of 0.571–0.749 ([Springer 2017](https://link.springer.com/article/10.1007/s10916-017-0730-7)).
- A 12-person preprint found side differences above 0.5 °C for cancers but only 0–0.2 °C for benign lesions ([Research Square](https://www.researchsquare.com/article/rs-1442497/v1)).

So a modest effect is plausible for cancers and may be absent for benign lesions.

## Approaches considered

| Approach | For | Against |
|---|---|---|
| **A. Side prediction on this dataset (chosen)** | Shared confounds cancel; data and labels are on disk | 35 cancers; one site |
| B. Diagnosis on the larger DMR-IR set, adjusted for date | More patients | The confound is already published and nearly determines the label |
| C. A new matched cohort | Strongest evidence | Needs a clinical partner and years |

The owner chose A, with the reframed paper alongside it.

## Main test

- **Main model:** `diff_full` (below). Fixed now.
- **Score:** one out-of-fold number per woman; higher means "left affected".
- **Endpoint:** AUC of that score for left-affected against right-affected women, averaged over repeats.
- **Two co-primary groups**, both scored by the same models trained on all 117:
  1. the 35 women with carcinoma;
  2. all 117 women.
- **p-value:** permutation test. Shuffle left/right labels among women within lesion type (carcinoma, benign), refit the whole pipeline, repeat 1,000 times. Two-sided: `min(1, 2·(1 + number of permuted AUCs ≥ observed)/1001)`, counting in the direction of the observed AUC. An AUC below 0.5 is never a success.
- **Multiplicity:** Holm across the two groups at 0.05 overall.
- **Interval:** 95% patient bootstrap, resampling women within lesion type and side.

Why two groups: the owner first approved the 117-woman test alone. The published benign result makes that risky, and simulation shows why. Each row assumes a true accuracy for each lesion type. The simulation used rank tests on independent scores, so real power will be somewhat lower.

| True accuracy, cancer / benign | Cancer test alone | 117 test alone | Either, with Holm |
|---|---|---|---|
| 60% / 50% | 0.29 | 0.13 | 0.23 |
| 65% / 50% | 0.58 | 0.22 | 0.49 |
| 70% / 50% | 0.83 | 0.37 | 0.76 |
| 70% / 60% | 0.84 | 0.93 | 0.93 |
| 65% / 65% | 0.56 | 0.98 | 0.97 |

### What each outcome will be called

| Result | Claim |
|---|---|
| Cancer group passes | Thermal images carry information about which breast has cancer that shared acquisition conditions cannot explain |
| Only the 117 pass | The same claim for affected breasts in general, not for cancer |
| Neither passes | No detectable side information at this sample size; reported as the result |
| `mask_only` or `side_nuisance` has a 95% interval above 0.5 in the group that passed | The claim says "image", not "temperature pattern", and shape or positioning is named as a possible cause |

## Pipeline

1. **Decode** the anterior picture to °C using its embedded constants.
2. **Prepare.** Tissue mask by Otsu threshold with holes filled; midline halfway between the left and right torso edges; crop around the midline and resize to 224×224; standardise with one mean and one spread for the whole torso, so side differences survive. The DMR-IR function is not reused: its crop constants assume 480×640 pixels and it removes a sternal marker that these pictures do not have.
3. **Label-blind quality check.** A contact sheet of all 117 with mask and midline, without diagnosis or side. Preparation may be corrected at this stage only. No woman is dropped for poor quality; if a picture cannot be prepared, work stops and the owner decides.
4. **Trunk, tolerance and valid cells** as in the previous design: frozen ImageNet ResNet-18 to `layer3` on each half separately with the image-right half mirrored, 14×7 grid, 3×3 average pooling, and cells valid only where both sides are at least half tissue.
5. **Orientation.** *L* is the patient's left breast and *R* the right.
6. **Comparator** (below) gives features that **change sign when the breasts are swapped**.
7. **Pooling** that keeps the sign flip: `top3(x) − top3(−x)` per feature, where `top3` is the existing mean of the three largest valid cells.
8. **Readout.** L2 logistic regression with no intercept and no class weights. Features are divided by their root-mean-square on training women and not centred. The penalty is chosen by inner 5-fold log loss over the existing grid.

Because every step flips sign, swapping the breasts turns the probability *p* into exactly 1 − *p*. Anything identical for both breasts therefore cannot, by itself, favour a side. It can still change how strongly a real side difference counts, as with c·d below.

**Splits:** 5-fold × 10 repeats, stratified by lesion type and side. No averaging of scores across seeds, draws or repeats before computing a metric.

## Models

| Model | Cell features | Trained circuit parameters |
|---|---|---|
| `diff_full` (main) | *L* − *R*, 256 channels | none |
| `hot_side` | No learning: mean tissue temperature of left minus right over valid cells, in °C | none |
| `odd_classical` | per component: d, c·d, d·\|d\|, c²·d | none |
| `odd_circuit_trained` | circuit, 3 seeds | 12 |
| `odd_circuit_noent` | circuit without coupling, 3 seeds | 8 |
| `odd_circuit_frozen` | circuit at random parameters, 5 draws | none |
| `odd_fourier` | 4 random sign-flipping harmonics shared by all components, 5 draws | none |
| `odd_fourier_full` | all 36 sign-flipping harmonics per component | none |

Here c and d are the scaled common part and difference of the 8 components from the previous design; the 8-direction basis is refitted on each training fold without labels.

- **Circuit:** the same two-qubit circuit. Only the readout changes, to quantities that flip sign on exchange: (Z_L − Z_R)/2, (X_L − X_R)/2, (Y_L − Y_R)/2 and (Z_L X_R − X_L Z_R)/2. Training follows the previous procedure with an intercept-free linear layer and no class weights.
- **Harmonics:** cos(mφ_L + nφ_R) − cos(nφ_L + mφ_R), and the same with sin, for m, n in −4…4, one per equivalence class, dropping those that vanish: 16 cos and 20 sin.

### Controls

- `mask_only`: `diff_full` on the tissue outline instead of temperatures.
- `side_nuisance`: the same readout on left-minus-right tissue area, left-minus-right torso width at five heights, midline offset from the picture centre, and left-minus-right background temperature.

## Secondary comparisons

Fixed now, reported on both groups with paired bootstrap intervals, not corrected for multiplicity, and never used as the headline:

1. `diff_full` against `hot_side` and against `mask_only`.
2. `odd_circuit_trained` against `odd_classical`, `odd_fourier_full`, `odd_circuit_noent` and `odd_circuit_frozen`.
3. `odd_circuit_frozen` against `odd_fourier`.

Two models are called **equivalent** only if the whole 95% interval of their AUC difference lies within ±0.05. Otherwise the wording is "no difference detected". The expectation is parity between the circuit and its classical matches.

## Locking the test

1. Build and test everything on synthetic pictures with planted side differences.
2. Run the label-blind quality check and fix preparation.
3. Commit code, settings and this document. That commit is the lock; its hash is written into the results.
4. Only then may the runner join side labels to images. It refuses to run if the code differs from the lock commit.
5. After the first real run, any change is reported as exploratory.

A public timestamp (pushing the lock commit) is the owner's decision.

**Already seen before the lock:** counts of labels by side and lesion type; 12 randomly chosen anterior pictures without their side; temperature ranges over all files. Older scripts in this repository default to this dataset with the faulty folders; whether they were ever run on it is not recorded.

## The reframed paper

Working title: *What does the quantum layer contribute? A confound-audited component test of hybrid models in breast thermography.*

| Claim | Evidence | Limit to state |
|---|---|---|
| The common benchmark can be solved without reading the breast | 56-patient audit: acquisition variables 0.979, outline 0.851 | Gallo et al. already showed the scan-date confound on 236 patients; ours adds temperatures, outline and quantum models |
| Matched controls show what each quantum component adds | Training +0.10 [0.06, 0.15]; entanglement +0.004 [−0.018, 0.025]; trained circuit against full Fourier +0.003 [−0.043, 0.050] | One cohort; not separable from acquisition effects; no equivalence margin was fixed beforehand |
| A within-patient task removes shared confounds | This experiment, whatever it shows | 35 cancers, one site, not screening |

- The old headline numbers (95.61%, 97.22%, 97.81%) stay only as the starting point the audit explains, not as performance claims.
- Before the component test is called new, a literature search must look for earlier matched-control protocols in quantum machine learning.
- Cohort corrections: 56 patients on disk (37 sick, 19 healthy); folder `241` was skipped; no folder `139` exists; healthy counts per split need correcting.
- **Order:** experiment first, then the manuscript. Nothing under `paper/` changes until the results exist, and the owner reviews the text.

## Constraints

- Existing modules under `bilateral/`, the paper scripts, and all existing outputs keep their behaviour. New code may import them.
- Python 3.9-compatible syntax; no new dependencies. The raw thermal data is decoded without `exiftool`, which is not installed.
- Dataset licence is non-commercial with attribution (the article says CC BY-NC 4.0, the data page 3.0).
- The GitHub repository is public. No patient picture, and no table linking a dataset ID to a prediction, is committed.

## Required invariants (to be tested)

1. Swapping the two breasts of any input negates every feature and turns *p* into 1 − *p*, for every model and control.
2. Adding the same temperature to the whole picture leaves every score unchanged.
3. Nothing fitted on a training fold sees held-out women; the permutation test refits everything that uses labels.
4. With labels shuffled on synthetic data, the test rejects at about its nominal rate; with a planted side difference it rejects reliably.
5. The circuit matches PennyLane, including the four new readouts.
6. The runner refuses to join labels when the code is not at the lock commit.

## Known limits

- Scan timing is unclear: the article says pathology came "a few days" after imaging in one place and about a month in another, and lists no exclusions for earlier biopsy or surgery. An earlier procedure could warm or reshape one breast. This cannot be checked from the data.
- N means no pathology was recorded, not that the breast was proven healthy.
- One hospital and one camera.

## Calls made by the designer (please check)

1. **Two co-primary groups instead of the 117 alone.** This changes what was approved.
2. `diff_full` is the main model; the circuit is secondary.
3. Models train on benign and cancer cases together.
4. Anterior pictures only.
5. ±0.05 AUC as the equivalence margin; 1,000 permutations.
6. Experiment before manuscript.

## Left to the builder

- File layout, caching, parallelism and batch sizes, reusing the existing resumable-runner pattern.
- Mask details, provided they are fixed at the label-blind stage.
- Figures: aggregate plots only.
