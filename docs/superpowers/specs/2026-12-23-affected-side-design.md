# Design: which breast is affected, and the reframed paper

Status: approved by the owner on 2026-12-23, including the changed main test and publishing the lock tag. No image has been compared with a side label. Before the lock, only the planted-warmth checks, the label-blind picture checks, the comparison of outline methods and two rehearsals with shuffled sides were run. Changes made after that approval are listed in the last section; the owner confirmed them, and keeping the pictures with known flaws, before the lock.

## Intent

The 56-patient DMR-IR run showed that acquisition conditions predict the diagnosis (AUC 0.979) and that no image model adds to them. Asking "is this woman ill?" on that data cannot produce a credible positive result.

This design changes the question to one that shared acquisition conditions are far less able to answer: **given a woman with one affected breast, which side is it?** Both breasts sit in the same picture, so room temperature, camera, scan date, age and body temperature are the same for both. It is also the natural task for a left/right comparator.

The second half reframes the paper around what each part of a hybrid quantum model contributes.

## Goals

1. A test, fixed in writing before it runs, of whether thermal images identify the affected side.
2. A fair measurement of what the circuit, its training and its entanglement add on that task.
3. A paper whose main claims hold whether goal 1 succeeds or fails.

## Non-goals

- Screening or diagnosis. The task assumes one breast is known to be affected.
- Expecting or promising a quantum advantage.
- The oblique views, DMR-IR patients, and any fine-tuning of the ImageNet network.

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
- **Natural left-right difference** in mean breast temperature, measured without side labels: average 0.03 °C, spread (SD) 0.52 °C; 24% of women exceed 0.5 °C. These numbers were made with the earlier mask (see Pipeline, step 2); the run reports the offset again with the final outline.
- **Do not use the `train/`, `val/`, `test/` folders.** They label each woman by her left breast only: 34 women with a right-sided benign lesion are filed as "normal", and the 18 with right-sided carcinoma are missing. `breast-thermography-augmented` has the same fault.
- **Left and right.** The article does not say whose left is meant. This design assumes the patient's left, which is on the right of an anterior picture. The article gives no way to check. Trained models do not depend on this; the direction of the `hot_side` result does (see the outcome table).

### What published work suggests

- A study of 35 women with one-sided cancer found the affected breast warmer than the other, with AUCs of 0.571–0.749 ([Springer 2017](https://link.springer.com/article/10.1007/s10916-017-0730-7)).
- A 12-person preprint found side differences above 0.5 °C for cancers but only 0–0.2 °C for benign lesions ([Research Square](https://www.researchsquare.com/article/rs-1442497/v1)).

So a modest effect is plausible for cancers and may be absent for benign lesions.

## Approaches considered

| Approach | For | Against |
|---|---|---|
| **A. Side prediction on this dataset (chosen)** | Both breasts share the same conditions; data and labels are on disk | 35 cancers; one site |
| B. Diagnosis on the larger DMR-IR set, adjusted for date | More patients | The confound is already published and nearly determines the label |
| C. A new matched cohort | Strongest evidence | Needs a clinical partner and years |

The owner chose A, with the reframed paper alongside it.

## Main test

- **Main model:** `hot_side`, which learns nothing. Score = mean temperature of the left breast minus the right, in °C.
- **Main group:** the 35 women with carcinoma.
- **Endpoint:** AUC of that score for left-affected against right-affected women. 0.5 is chance.
- **p-value:** two-sided permutation test, shuffling side labels among those 35 women 100,000 times. Threshold 0.05.
- **Second step:** only if the main test passes with an AUC above 0.5, the same test on the 82 women with benign lesions, also at 0.05. Testing in this fixed order needs no further correction.
- **Interval:** 95% bootstrap, resampling women within side.
- All 117 together are reported without a test, because a pass there could come from the cancers alone.

**Why not the first draft's test.** The owner first approved a learned model on all 117 women. Before any side label was opened, artificial warm areas were planted on random sides of the real pictures in 35 randomly chosen women. The numbers are the average AUC in those 35 and the share of runs reaching p < 0.05. **The table was made with the earlier mask** (Otsu threshold with holes filled), which was replaced on 2026-12-25; the acceptance check before the lock repeats, for `hot_side` with the final outline, the share of runs reaching p < 0.05 at 0 and 0.3 °C whole-breast warmth. It does not repeat the AUC.

| Planted warmth | `hot_side` | Learned, 4 regional temperatures | Learned, 256 network features (first draft) |
|---|---|---|---|
| None | 0.51 / 4% | 0.47 / 2% | 0.49 / 4% |
| Whole breast, 0.2 °C | 0.74 / 73% | 0.61 / 29% | not run |
| Whole breast, 0.3 °C | 0.82 / 93% | 0.71 / 63% | 0.55 / 12% |
| Whole breast, 0.5 °C | 0.91 / 100% | 0.87 / 97% | 0.63 / 30% |
| Small spot, peak 1 °C | 0.65 / 33% | 0.53 / 11% | 0.50 / 4% |
| Small spot, peak 2 °C | 0.77 / 84% | 0.64 / 35% | 0.57 / 11% |

The whole-breast rows favour `hot_side`, because the planted area matches the measured one; the spot rows are the harder case. The published AUC range of 0.571–0.749 corresponds to a detection chance from roughly one in ten to about three in four. **A null result is a realistic outcome.**

### What each outcome will be called

| Main result | Claim |
|---|---|
| Passes, AUC above 0.5 | The breast with cancer tends to be the warmer one |
| Passes, AUC below 0.5 | Temperature differs by side, but either cancer is on the cooler side or the label sides are reversed. Reported as unresolved, not as a success |
| Does not pass | No detectable difference at this sample size |

If the benign step is run, its result is described with the same three outcomes, for benign lesions instead of cancer. It is reported as a second step, and without the size-and-position adjustment below, which is made for the cancer group only.

Two checks are always printed beside the claim:

1. **Breast size and position.** The left-right temperature difference is adjusted for the `side_nuisance` variables, using a fit across all 117 women that never sees side labels, and retested. The plain claim needs the adjusted test to pass in the same direction: adjusted p below 0.05 and adjusted AUC above 0.5. If either fails, the claim adds "which may reflect breast size or position".
2. **Shared conditions.** A shared condition can only imitate this result if two things hold: it predicts the side, and women have a consistent natural left-right offset for it to act on. That offset is close to zero here (0.03 °C with the earlier mask). The natural offset is always stated. `shared_only` measures the first part, and its AUC and interval are stated. It is judged on all 117 women; its result for the 35 with cancer is description only. Only an interval wholly above 0.5 counts as evidence that shared conditions predict the side.
   - If the interval is not wholly above 0.5, the wording is "not explained by the shared conditions we could measure", never "cannot be explained".
   - If it is wholly above 0.5, that phrase is not used, and the claim is followed by "shared conditions also predict the side in this cohort".

**Learned models.** An interval wholly above 0.5 for a learned model is descriptive only. On pure noise it lies wholly above 0.5 in about 16% of cohorts for the trained circuit and 10% for the circuit without coupling (98 invented cohorts), and in 3% for `odd_classical` (1,000 invented cohorts). Only `odd_classical`, through the gate below, decides whether the task was learnable. About 10 to 17% of the intervals on pure noise fall wholly below 0.5. That is a known artefact of cross-validation and is reported as such, not as a finding.

## Pipeline

1. **Decode** the anterior picture to °C using its embedded constants.
2. **Prepare.** Body outline by a seeded watershed (`side/outline.py`, described below); midline halfway between the left and right torso edges; crop around the midline and resize to 224×224. The DMR-IR function is not reused: its crop constants assume 480×640 pixels and it removes a sternal marker that these pictures do not have.
3. **Breast region:** rows 70–180 of the crop, only where a pixel and its mirror are both tissue.
4. **Label-blind quality check.** A contact sheet of all 117 with mask, midline and region, without diagnosis or side. A listing names pictures with breast-region pixels no warmer than the estimated local wall plus 0.3 °C, because these may be wall inside the outline. Mask, midline and region may be corrected at this stage only. No woman is dropped for poor quality; if a picture cannot be prepared, work stops and the owner decides.
5. **Regional temperatures.** Each breast is split into four regions (upper/lower × inner/outer). Each region's mean is taken relative to the whole-torso mean.
6. **Orientation.** *L* is the patient's left breast and *R* the right, mirrored so regions line up.
7. **Comparator** (below) gives features that **change sign when the breasts are swapped**.
8. **Readout.** L2 logistic regression with no intercept and no class weights. Features are divided by their root-mean-square on training women and not centred. The penalty is chosen by inner 5-fold log loss over the existing grid.

**The body outline.** The first label-blind check of the real pictures, on 2026-12-25, showed that the original rule (Otsu threshold with holes filled) cut away cool breast skin in about 20 women. The mirrored area is dropped too, so the cooler part of a breast went missing from the measurement. The rule was replaced at that stage, the only one where this design allows it.

- **How it works.** The local wall temperature is a plane fitted to smooth, cool areas at the picture border. Areas that are certainly wall and certainly body are marked, and a watershed puts the line between them on the strongest temperature edge. An area that is warmer than the wall and parted from the body by soft shading only is given back to the body. It runs on the picture and on its mirror image, so flipping a picture flips the outline exactly.
- **How it was chosen.** Three methods were drawn on all 117 pictures. Three judges, which were separate runs of an AI tool and not people, and which did not know which method was which, looked at outline quality only, and all three chose this one. No left-right temperature difference was computed while choosing, and no side label was read.
- **Stability.** Adding 2 °C to the whole picture changes no pixel. Warming one side by 0.3 °C let the Otsu outline grow on the warmed side by more than 100 pixels in the rows of the breasts in 32 women (37 of 234 cases, each side warmed in turn). The new outline changes by at most 80 pixels in those rows. Outside them it can change by up to about 1,300 pixels (IIR0043). In one woman (IIR0119) smooth cool skin at the picture edge was close to being taken for the wall. A guard now leaves out such an area when only soft shading parts it from warm skin. The guard changes no pixel in any of the 117 real outlines.
- **When it fails.** Without a wall or a body it stops and names the woman. It never goes back to the Otsu outline. The weaker rules it may use when little wall or little certain body is visible (two for the wall, one for the body) are written in the module.
- **Known small flaws, left as they are.** IIR0070: a strip of the chair is inside. IIR0117: ECG leads, and a strip of cloth. IIR0035: a few pixels at the edge. IIR0046: the outline is right, but one arm is down. In the lower rows the outer part of one breast, with its nipple, is not measured, because its mirror pixels are wall. In the upper rows the upper arm is inside the breast region. No outline is edited by hand.
- **Off-centre midlines.** The midline is halfway between the torso edges, which is not the breastbone when a woman stands slightly turned. By eye it is about 12 to 15 columns off (of 224) in IIR0019 and IIR0037, and about 8 or 9 in IIR0035 and IIR0118. The automatic listing does not flag these midlines, because they lie near the picture centre. They are decided by name at the repeated label-blind check; no midline is corrected by hand.

Swapping the breasts therefore turns the probability *p* into exactly 1 − *p*, so a learned model has no built-in preference for a side.

**Splits for learned models:** 5-fold × 10 repeats, stratified by lesion type and side, trained on all 117 women. No averaging of scores across seeds, draws or repeats before computing a metric.

## Models

| Model | Input | Features | Trained circuit parameters |
|---|---|---|---|
| `hot_side` (main) | mean breast temperature | L − R, no learning | none |
| `region_linear` | 4 regions | d | none |
| `odd_classical` | 4 regions | d, c·d, d·\|d\|, c²·d | none |
| `odd_circuit_trained` | 4 regions | circuit, 3 seeds | 12 |
| `odd_circuit_noent` | 4 regions | circuit without coupling, 3 seeds | 8 |
| `odd_circuit_frozen` | 4 regions | circuit at random parameters, 5 draws | none |
| `odd_fourier` | 4 regions | 4 random sign-flipping harmonics shared by all regions, 5 draws | none |
| `odd_fourier_full` | 4 regions | all 36 sign-flipping harmonics per region | none |
| `diff_full` | frozen ResNet-18, 256 channels | L − R, pooled as `top3(x) − top3(−x)` | none |

For each region, c is the common part (centred and scaled on training women) and d the difference (scaled by its root-mean-square, not centred). The circuit inputs are (c + d)/√2 and (c − d)/√2, as before.

- **Circuit:** the same two-qubit circuit, with the same parameters for every region. Only the readout changes, to quantities that flip sign on exchange: (Z_L − Z_R)/2, (X_L − X_R)/2, (Y_L − Y_R)/2 and (Z_L X_R − X_L Z_R)/2. Training follows the previous procedure without pooling, with an intercept-free linear layer and no class weights.
- **Harmonics:** cos(mφ_L + nφ_R) − cos(nφ_L + mφ_R), and the same with sin, for m, n in −4…4, one per equivalence class, dropping those that vanish: 16 cos and 20 sin.
- **`diff_full`** keeps the link to the earlier CNN pipeline. The planted test predicts it will be weak here.

### Controls

- `side_nuisance`: left-minus-right tissue area, left-minus-right torso width at five heights, midline offset from the picture centre, and left-minus-right background temperature. The background is everything outside the outline that is at most 2 °C warmer than the estimated local wall. This leaves out neck or face skin that is not joined to the outline, warmed clothes and the blurred rim of the body.
- `shared_only`: class-weighted logistic regression, with an intercept, predicting the side from age, weight, height, the listed temperature, torso mean temperature, background temperature (the same background, mean of both sides) and ID order.

## Secondary comparisons

Fixed now, with paired bootstrap intervals, not corrected for multiplicity, and never used as the headline:

1. `region_linear` against `hot_side` and against `diff_full`.
2. `odd_circuit_trained` against `odd_classical`, `odd_fourier_full`, `odd_circuit_noent` and `odd_circuit_frozen`.
3. `odd_circuit_frozen` against `odd_fourier`.

**Comparison 1 gets no verdict.** Its two entries are not gated, so they are reported as 'interval only': the AUC difference and its interval, with no word such as "different". In simulations on pure noise their intervals excluded zero in 26% (`hot_side`) and 19% (`diff_full`) of cohorts instead of 5%, so a verdict would often be false when nothing can be learned.

**Gate.** Comparisons 2 and 3 are judged on all 117 women, and only if `odd_classical` has a 95% interval above 0.5 there. If it does not, the models are all near chance and comparing them says nothing; the paper then says this task could not test the circuit.

Two models are called **equivalent** only if the whole 95% interval of their AUC difference lies within ±0.05. If it does not, and the interval excludes zero, the word is "different", with the limits below. Otherwise the wording is "no difference detected". With 117 women that may well be the outcome. The expectation is parity between the circuit and its classical matches.

**How far the gated verdicts can be trusted.** The paired intervals resample women but keep the cross-validated scores fixed, so they are too narrow. This was measured before the lock on invented cohorts with the real group sizes: about 98 cohorts each for no effect and for a purely linear side effect of 0.2, 0.3 and 0.5 °C, plus 1,000 more noise cohorts for the gate and comparison 1.

| | No effect | 0.2 °C | 0.3 °C | 0.5 °C |
|---|---|---|---|---|
| Gate opens | 3.1% | 98% | 100% | 100% |
| Real coverage of the 95% intervals, five gated comparisons together | 79% | 86% | 90% | 92% |
| "Different" although the average difference is within about 0.015 of zero | – | 16–25% | 0–8% | 0–8% |
| Trained circuit called "different" from `odd_classical`, average difference below zero | – | 58% | 56% | 20% |

- **"Different" is descriptive only.** It is never reported as a significant result, or as evidence of a quantum or non-linear mechanism. With a purely linear effect the trained circuit was still often called different from, and worse than, `odd_classical`. That reflects how well each model learns from 117 women.
- **"Equivalent" can mostly be trusted.** It never appeared for a gated comparison whose average difference was beyond 0.05 (0 of 387 verdicts). It can be wrong when the true difference is close to the margin, and at 0.2 °C it was often missed for models that are truly close.
- **When the gate opens by luck** (38 noise cohorts), it favours `odd_classical`: 53% of those cohorts called the trained circuit "different", always worse, and "equivalent" appeared in up to 24%.
- **Limits:** each rate carries 2–5 points of simulation error (6–8 for the 38 cohorts). One correlation structure was assumed, with the same effect in all four regions and in cancer and benign cases.

## Locking the test

1. Build and test everything on synthetic pictures, and repeat the planted-warmth test with the finished code. It must detect 0.3 °C whole-breast warmth in at least 80% of runs, and give false alarms in no more than 7% of runs with nothing planted.
2. Run the label-blind quality check and fix preparation. Possible wall inside the outline and off-centre midlines are listed, looked at and decided here.
3. Check the label file alone: 35, 82 and 117 women, with the side counts above.
4. Rehearse the full run on the real pictures with shuffled sides. Preparation rules do not change once the first rehearsal has been looked at.
5. Commit and tag the lock. The lock file records hashes of the pictures, label file and network weights, and the package versions.
6. The runner joins side labels to images only if the code matches the tag, no untracked Python files are present, and every hash matches. Each start is appended to a run log that is committed with the results.

**After the lock:**

- A crash counts as a run once `results.json` was written: its folder is kept, and if another run follows, both are reported. A crash before that does not count as a run, but is reported.
- A plain bug found after scores exist may be fixed, but both sets of results are reported.
- Any other change is reported as exploratory.

**Outside proof.** A local tag can be changed, so on its own it convinces nobody else. Pushing the tag to the public repository before the run gives an outside timestamp. The owner approved the first tag push on 2026-12-23, and the runner requires it: it refuses to run unless the tag is on the public repository. A tag for a later lock needs a new approval.

**Already seen before the lock:** counts of labels by side and lesion type; 12 randomly chosen anterior pictures without their side; temperature ranges and the spread of left-right differences without labels; the planted-warmth tests above; the outlines of three mask methods on all 117 pictures, and how they move when warmth is planted, without any left-right temperature difference. The steps before the lock add to this: all 117 anterior pictures and their preparation listing, and the acceptance and rehearsal outputs on the real pictures. The rehearsal outputs show the spread of left-right differences separately for cancers and benign lesions; their sides are shuffled, so they do not show which side is affected. Older scripts in this repository default to this dataset with the faulty folders; whether they were ever run on it is not recorded.

## The reframed paper

Working title: *What does the quantum layer contribute? A confound-audited component test of hybrid models in breast thermography.*

| Claim | Evidence | Limit to state |
|---|---|---|
| The common benchmark can be solved without reading the breast | 56-patient audit: acquisition variables 0.979, outline 0.851 | Gallo et al. already showed the scan-date confound on 236 patients; ours adds temperatures, outline and quantum models |
| Matched controls show what each quantum component adds | Training +0.10 [0.06, 0.15]; entanglement +0.004 [−0.018, 0.025]; trained circuit against full Fourier +0.003 [−0.043, 0.050] | One cohort; not separable from acquisition effects; no equivalence margin was fixed beforehand |
| A within-patient task avoids confounds shared by both breasts | This experiment, whatever it shows | 35 cancers, one site, not screening |

- The old headline numbers (95.61%, 97.22%, 97.81%) stay only as the starting point the audit explains, not as performance claims.
- Before the component test is called new, a literature search must look for earlier matched-control protocols in quantum machine learning.
- Cohort corrections: 56 patients on disk (37 sick, 19 healthy); folder `241` was skipped; no folder `139` exists; healthy counts per split need correcting.
- **Which manuscript:** `main` holds a newer, separate manuscript (nine variants, fine-tuned ResNet-18, multi-seed runs) that this branch has never seen. The old headline numbers above belong to this branch's version. The owner decides which one is reframed before the manuscript is planned.
- **Order:** experiment first, then the manuscript. Nothing under `paper/` changes until the results exist, and the owner reviews the text.

## Constraints

- Existing modules under `bilateral/`, the paper scripts, and all existing outputs keep their behaviour. New code may import them.
- Python 3.9-compatible syntax; no new dependencies. The raw thermal data is decoded without `exiftool`, which is not installed.
- Dataset licence is non-commercial with attribution (the article says CC BY-NC 4.0, the data page 3.0).
- The GitHub repository is public. No patient picture, and no table linking a dataset ID to a prediction, is committed.

## Required invariants (to be tested)

1. Swapping the two breasts of any input negates every feature and turns *p* into 1 − *p*, for every model. `hot_side` changes sign.
2. Adding the same temperature to the whole picture leaves every score unchanged, except `shared_only`.
3. Nothing fitted on a training fold sees held-out women, and the size-and-position adjustment never sees side labels.
4. The planted-warmth thresholds in the locking section are met.
5. The circuit matches PennyLane, including the four new readouts.
6. The runner refuses to join labels when the code, inputs or versions differ from the lock.

## Known limits

- Scan timing is unclear: the article says pathology came "a few days" after imaging in one place and about a month in another, and lists no exclusions for earlier biopsy or surgery. An earlier procedure could warm or reshape one breast. This cannot be checked from the data.
- N means no pathology was recorded, not that the breast was proven healthy.
- One hospital and one camera.

## Calls made by the designer (please check)

1. **Main test changed** from a learned model on all 117 women to the warmer-breast rule on the 35 cancers.
2. **Pushing the lock tag** to the public repository before the run (recommended).
3. The circuit works on regional temperatures, not network features, and is judged only if the task proves learnable.
4. Learned models train on benign and cancer cases together; anterior pictures only.
5. ±0.05 AUC as the equivalence margin.
6. Experiment before manuscript.

## Left to the builder

- File layout, caching, parallelism and batch sizes, reusing the existing resumable-runner pattern.
- Mask details, provided they are fixed at the label-blind stage.
- Figures: aggregate plots only.

## Changes after approval (2026-12-25), confirmed by the owner before the lock

These came from the review of the finished code, from simulations on invented data and, for items 15, 16 and 18, from the first label-blind check of the real pictures and the comparison of outline methods that followed it. No side label was compared with a picture.

1. The plain claim needs the adjusted test to pass in the same direction (adjusted p below 0.05 and adjusted AUC above 0.5).
2. For `shared_only`, only an interval wholly above 0.5 counts as evidence. For the learned models such an interval is descriptive only, because it appears on pure noise in about 16% of cohorts for the trained circuit and 10% without coupling (98 cohorts), and 3% for `odd_classical` (1,000 cohorts); only `odd_classical`, through the gate, decides whether the task was learnable. About 10 to 17% of intervals fall wholly below 0.5 on pure noise.
3. `region_linear` against `hot_side` and against `diff_full` is reported as 'interval only', without a verdict.
4. The word "different", which the code uses when an interval excludes zero, is now defined and is descriptive only. The simulated reliability of the gated verdicts is stated.
5. The list of what was seen before the lock includes the preparation listing and the acceptance and rehearsal outputs on real pictures, with the spread by lesion type. It also includes the outlines of three mask methods on all 117 pictures, also with planted warmth.
6. Possible wall inside the outline (at first: filled-in background) and off-centre midlines are listed and decided at the label-blind check, not dropped by an automatic rule.
7. Preparation rules do not change once the first rehearsal has been looked at.
8. A crash counts as a run once `results.json` was written.
9. `shared_only` is described as class-weighted, which is what the code does.
10. The crop is now centred exactly when the midline falls between two pixel columns. This removes an error of about 0.04 °C, so the planted-warmth table above cannot be reproduced to the last digit.
11. The real run always writes its log and results to `outputs/side_v1`, and a separate `verify` command checks the lock without reading a side label.
12. `shared_only` is judged on all 117 women; its result for the 35 is description. If its interval is wholly above 0.5, "not explained by the shared conditions we could measure" is not used and the claim is followed by "shared conditions also predict the side in this cohort". The natural offset is always stated.
13. The benign step runs only if the main test passes with an AUC above 0.5. Its result is described with the same three outcomes, as a second step, without the size-and-position adjustment.
14. The outside-proof paragraph now says that the first tag push was approved on 2026-12-23 and that the runner requires it. A tag for a later lock needs a new approval.
15. The body outline is no longer an Otsu threshold with holes filled, which cut cool breast skin in about 20 women. It is a seeded watershed that follows the temperature edges, chosen by three blind AI judges (not people) on outline quality only, plus a guard against taking smooth cool skin for the wall. The planted-warmth table and the natural left-right difference in this document were made with the earlier mask. Known flaws stay: IIR0070, IIR0117, IIR0035 and IIR0046. Four off-centre midlines (IIR0019, IIR0037, IIR0035, IIR0118) are decided by name at the repeated check.
16. `prepare` lists breast-region pixels no warmer than the estimated local wall plus 0.3 °C, instead of pixels that were tissue only because holes were filled. Inside the body the wall temperature is an estimate from the visible wall, so cool skin can be listed too.
17. `results.json` stores the AUC and interval on which the shared conditions are judged, with the fixed sentence when the claim says that the breast with cancer tends to be the warmer one. `run` prints that sentence and the natural offset (mean and SD).
18. The background temperature leaves out anything outside the outline that is more than 2 °C warmer than the estimated local wall. The Otsu mask contained all warm pixels; the new outline keeps only the connected body, so neck skin behind a collar would have counted as background. The rule moves the background mean of one picture side by 0.06 °C in the median woman and 0.39 °C at most. It affects only one `side_nuisance` variable and one `shared_only` variable, not the main score, the regions or the network features.

**Correction added after the run (2026-12-25).** The first published version of this document said only "judges". They were separate runs of an AI tool, and the contact sheets of all 117 pictures were also looked through by an AI tool before the lock. Nothing else in this document was changed after the run.
