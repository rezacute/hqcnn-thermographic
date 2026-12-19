# Strict Reflection-Equivariant Bilateral Data-Reuploading Quantum Circuits vs. Classical Multi-Harmonic and Random Fourier Surrogates for Radiometric Breast Thermography: A Nested Patient-Level Ablation Study

**Authors:** Riza Alaudin Syah$^{1}$, Haza Nuzly Bin Abdul Hamed$^{1}$, and Irwan A. Kautsar$^{2}$  
**Affiliations:**  
$^{1}$Faculty of Computing, Universiti Teknologi Malaysia (UTM), 81310 Johor Bahru, Johor, Malaysia (`syahriza@graduate.utm.my`, `haza@utm.my`)  
$^{2}$Department of Informatics, Universitas Muhammadiyah Sidoarjo (UMSIDA), 61271 Sidoarjo, East Java, Indonesia (`irwan@umsida.ac.id`)  
**Repository & Reproducibility Archive:** https://github.com/rezacute/hqcnn-thermographic

---

## Abstract

Hybrid quantum-classical neural networks (HQCNNs) are frequently claimed to outperform classical deep learning in medical imaging, yet prior breast thermography studies evaluate unstructured single-layer circuits on pseudo-color frames with image-level splits that leak patient identity or conflate classical bypass projections with quantum circuit effects. We present a leakage-free methodological and empirical evaluation of a strictly reflection-equivariant bilateral data-reuploading parameterized quantum circuit (PQC) against parameter-matched classical networks and de-quantized Fourier surrogates on the dynamic-protocol raw radiometric DMR-IR breast thermography archive ($N = 55$ unique patients: $36$ malignant, $19$ normal; $1,107$ IEEE-754 floating-point Celsius matrices). First, we implement automated Otsu torso segmentation, xiphoid fiducial masking, and foreground tissue $z$-score standardization that achieves approximate sternal midline centering within $8.27 \pm 5.70\text{ px}$ at the patient level ($3.69\% \pm 2.54\%$ of crop width across $46/55$ patients with visible fiducial markers; $7.81 \pm 5.88\text{ px}$ across $799$ frames), extracting reflection-standardized hemithorax embeddings via horizontal reflection ($\mathcal{R}_x$) without manual region-of-interest cropping. Second, we remove the classical concatenation bypass so classification relies exclusively on a $20$-observable quantum readout, and we prove exact reflection equivariance ($\Pi_{LR}|\psi(\mathcal{R}_x \tilde{T})\rangle = |\psi(\tilde{T})\rangle$) on centered inputs alongside a free-variable truncated trigonometric expansion showing that shared cross-register phase reuploading extends the interaction-angle frequency range to $\{-2L, \dots, 2L\}$. Third, using nested patient-grouped hold-out validation within outer five-fold cross-validation across $3$ random seeds ($15$ outer runs per model) and threshold-free patient-level ROC-AUC as the pre-specified primary endpoint, we benchmark ten architectures, including an additive multi-harmonic Fourier baseline, a joint-spectrum random Fourier feature (RFF) surrogate, a retrained diagonal-only bilateral PQC ($\langle X_i X_{i+4} \rangle \equiv 0$), and an unconstrained $512$-dimensional linear reference. Across $N = 55$ patients, the classical additive multi-harmonic Fourier baseline achieves the highest out-of-fold (OOF) ensemble ROC-AUC of $97.81\%$ (single-seed mean $\pm$ sample SD: $96.49\% \pm 0.67\%$, $51/55$ patients), followed by the unconstrained $512$-dimensional linear reference ($97.22\%$, $50/55$), classical 1D MLP ($96.35\%$, $50/55$), joint-spectrum RFF surrogate ($96.05\%$, $50/55$), classical bilateral MLP ($96.05\%$, $49/55$), unstructured 1D PQC ($95.91\%$, $49/55$), retrained diagonal-only bilateral PQC ($95.76\%$, $48/55$), proposed $\Pi_{LR}$-equivariant bilateral PQC ($95.61\%$, single-seed: $94.64\% \pm 1.40\%$, $48/55$), single-upload bilateral PQC ($95.32\%$, $49/55$), and separable product-state PQC ($95.32\%$, $48/55$). Analytical DeLong, paired bootstrap, and exact McNemar tests detect no statistically significant quantum advantage over any classical or separable baseline ($|\Delta\text{AUC}| \le 2.19\%$, all $p_{\text{DeLong}} \ge 0.116, p_{\text{boot}} \ge 0.134$; McNemar $p \ge 0.250$). Furthermore, retraining without $\langle X_i X_{i+4} \rangle$ yields similar observed performance to the full circuit ($\Delta\text{AUC} = -0.15\%$, $p_{\text{DeLong}} = 0.933$), and per-seed observable analyses reveal that cross-register Pauli correlators invert polarity across random seeds while bipartite entropy ($S(\rho_L) \approx 0.39\text{--}0.42 \ll S_{\text{Page}} = 2.275\text{ nats}$) shows no class separation ($p \ge 0.626$).

---

## 1. Machine-Generated Parameter Audit (ResNet-18 Backbone & All 10 Head Variants)

| Module / Architecture Variant | Internal Layer Specification | Encoder | Quantum | Readout | Registered | Trainable | Unique / Active | Buffers |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 Frozen Trunk (`conv1..layer3`)** | `conv1+bn1` (`9,536`) + `layer1` (`147,968`) + `layer2` (`525,568`) + `layer3` (`2,099,712`) | `0` | `0` | `0` | `2,782,784` | `0` (Frozen) | `2,782,784` | `4,495` |
| **ResNet-18 Stage-1 Trainable `layer4`** | `layer4` (`8,393,728`) [adapted in Stage 1 with `Linear(512,2)` probe (`1,026`)] | `0` | `0` | `0` | `8,393,728` | `8,393,728` | `8,393,728` | `5,125` |
| **1. Additive Multi-Harmonic Fourier (`classical_fourier`)** | `hemi` (`2,052`) + `diff` (`2,052`) $\to$ 36 explicit harmonics $\to$ `BN1d(36)` (`72`) + `Linear(36,2)` (`74`) | `4,104` | `0` | `146` | `4,250` | `4,250` | `4,250` | `73` |
| **2. Unconstrained 512-Dim Ref (`classical_512_linear`)** | Direct $[\frac{1}{2}(\mathbf{h}_L+\mathbf{h}_R), |\mathbf{h}_L-\mathbf{h}_R|] \in \mathbb{R}^{1024} \to$ `BN1d(1024)` (`2,048`) + `Linear(1024,2)` (`2,050`) | `0` | `0` | `4,098` | `4,098` | `4,098` | `4,098` | `2,049` |
| **3. Classical Standard 1D MLP (`classical_1d`)** | `global` `Linear(512,8)` (`4,104`) $\to$ `Linear(8,20)` (`180`) + `SiLU` + `BN1d(20)` (`40`) + `Linear(20,2)` (`42`) | `4,104` | `0` | `262` | `4,366` | `4,366` | `4,366` | `41` |
| **4. Joint-Spectrum RFF Surrogate (`classical_rff_joint`)** | `hemi` (`2,052`) + `diff` (`2,052`) $\to$ 36 joint RFFs $\to$ `BN1d(36)` (`72`) + `Linear(36,2)` (`74`) | `4,104` | `0` | `146` | `4,250` | `4,250` | `4,250` | `73` |
| **5. Classical Bilateral MLP (`classical_bilateral`)** | `hemi` (`2,052`) + `diff` (`2,052`) $\to$ 20 features $\to$ `Linear(20,20)` (`420`) + `SiLU` + `BN1d(20)` (`40`) + `Linear(20,2)` (`42`) | `4,104` | `0` | `502` | `4,606` | `4,606` | `4,606` | `41` |
| **6. Standard 1D PQC (`quantum_1d`, $L=2$)** | `global` `Linear(512,8)` (`4,104`) $\to$ `StronglyEntangling(2,8,3)` (`48`) $\to$ `BN1d(20)` (`40`) + `Linear(20,2)` (`42`) | `4,104` | `48` | `82` | `4,234` | `4,234` | `4,234` | `41` |
| **7. Retrained Diagonal PQC (`quantum_diagonal_retrained`)** | `hemi` (`2,052`) + `diff` (`2,052`) $\to$ $\bm{\omega}(2,4,3)$ (`24`) + $\bm{\gamma}(2,4,2)$ (`16`), $\langle XX \rangle \equiv 0 \to$ `BN1d(20)` (`40`) + `Linear(20,2)` (`42`) | `4,104` | `40` | `82` | `4,226` | `4,226` | `4,226` | `41` |
| **8. $\Pi_{LR}$-Equivariant Bilateral PQC (`quantum_equivariant`, $L=2$)** | `hemi` (`2,052`) + `diff` (`2,052`) $\to$ $\bm{\omega}(2,4,3)$ (`24`) + $\bm{\gamma}(2,4,2)$ (`16`) $\to$ `BN1d(20)` (`40`) + `Linear(20,2)` (`42`) | `4,104` | `40` | `82` | `4,226` | `4,226` | `4,226` | `41` |
| **9. Bilateral PQC Single-Upload (`quantum_1layer`, $L=1$)** | `hemi` (`2,052`) + `diff` (`2,052`) $\to$ $\bm{\omega}(1,4,3)$ (`12`) + $\bm{\gamma}(1,4,2)$ (`8`) $\to$ `BN1d(20)` (`40`) + `Linear(20,2)` (`42`) | `4,104` | `20` | `82` | `4,206` | `4,206` | `4,206` | `41` |
| **10. Bilateral Separable PQC (`quantum_separable`, $U_{\text{contra}}=\mathbb{I}$)** | `hemi` (`2,052`) + `diff` (`2,052`) $\to$ $\bm{\omega}(2,4,3)$ (`24`), $\bm{\gamma}=\text{None}$ (`0`) $\to$ `BN1d(20)` (`40`) + `Linear(20,2)` (`42`) | `4,104` | `24` | `82` | `4,210` | `4,210` | `4,210` | `41` |

---

## 2. Primary 10-Model Nested Patient-Grouped Hold-Out Benchmark ($N = 55$ Patients)

| Rank & Architecture Variant | Head Params (`Enc/Q/Read`) | Single-Seed AUC (`ddof=1`) | Single-Seed Acc (`ddof=1`) | OOF Ensemble AUC `[95% Boot CI]` | OOF Ensemble Acc ($n/55$) | Paired $\Delta\text{AUC}$ ($p_{\text{DeLong}} / p_{\text{boot}}$) | Paired $\Delta\text{Acc}$ ($p_{\text{McN}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Additive Multi-Harmonic Fourier Baseline** | `4,250` (`4104/0/146`) | **96.49% ± 0.67%** | **90.30% ± 2.10%** | **97.81%** `[93.7, 100.0]` | **92.73%** (`51/55`) | `-2.19%` (`0.116 / 0.134`) | `-5.45%` (`0.250`) |
| **2. Unconstrained 512-Dim Linear Reference** | `4,098` (`0/0/4098`) | `96.39% ± 1.22%` | `89.70% ± 2.78%` | `97.22%` `[92.8, 100.0]` | `90.91%` (`50/55`) | `-1.61%` (`0.203 / 0.236`) | `-3.64%` (`0.625`) |
| **3. Classical Standard 1D MLP** | `4,366` (`4104/0/262`) | `96.05% ± 0.64%` | `88.48% ± 1.05%` | `96.35%` `[91.2, 99.8]` | `90.91%` (`50/55`) | `-0.73%` (`0.569 / 0.598`) | `-3.64%` (`0.625`) |
| **4. Joint-Spectrum RFF Surrogate** | `4,250` (`4104/0/146`) | `94.98% ± 0.51%` | `89.70% ± 1.05%` | `96.05%` `[90.5, 99.7]` | `90.91%` (`50/55`) | `-0.44%` (`0.746 / 0.764`) | `-3.64%` (`0.625`) |
| **5. Classical Bilateral MLP** | `4,606` (`4104/0/502`) | `95.32% ± 1.46%` | `87.88% ± 2.10%` | `96.05%` `[90.6, 99.4]` | `89.09%` (`49/55`) | `-0.44%` (`0.808 / 0.817`) | `-1.82%` (`1.000`) |
| **6. Standard 1D PQC ($L=2$)** | `4,234` (`4104/48/82`) | `96.00% ± 0.66%` | `87.88% ± 3.78%` | `95.91%` `[90.5, 99.4]` | `89.09%` (`49/55`) | `-0.29%` (`0.840 / 0.849`) | `-1.82%` (`1.000`) |
| **7. Retrained Diagonal-Only PQC ($\langle XX \rangle \equiv 0$)** | `4,226` (`4104/40/82`) | `93.52% ± 2.58%` | `86.06% ± 2.10%` | `95.76%` `[90.1, 99.4]` | `87.27%` (`48/55`) | `-0.15%` (`0.933 / 0.936`) | `0.00%` (`1.000`) |
| **8. $\Pi_{LR}$-Equivariant Bilateral PQC ($L=2$)** | `4,226` (`4104/40/82`) | `94.64% ± 1.40%` | `86.06% ± 2.10%` | `95.61%` `[89.8, 99.7]` | `87.27%` (`48/55`) | `Ref.` | `Ref.` |
| **9. Bilateral PQC Single-Upload ($L=1$, $R_{ZZ}+R_{XX}$)** | `4,206` (`4104/20/82`) | `94.44% ± 1.55%` | `84.24% ± 1.05%` | `95.32%` `[89.5, 99.3]` | `89.09%` (`49/55`) | `+0.29%` (`0.821 / 0.833`) | `-1.82%` (`1.000`) |
| **10. Bilateral Separable PQC ($U_{\text{contra}}=\mathbb{I}$)** | `4,210` (`4104/24/82`) | `94.25% ± 1.11%` | `86.67% ± 3.78%` | `95.32%` `[89.1, 99.3]` | `87.27%` (`48/55`) | `+0.29%` (`0.814 / 0.829`) | `0.00%` (`1.000`) |

---

## 3. Per-Seed Out-of-Fold Patient-Level Quantum Observables ($N = 55$, No Cross-Seed Averaging)

| Seed | Observable | Normal ($N=19$) | Malignant ($N=36$) | Welch $t$ | Raw $p_{\text{Welch}}$ | Bonferroni $p_{\text{Bonf}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Seed 42** | Bipartite Entropy $S(\rho_L)$ (nats) | `0.3858 ± 0.0991` | `0.3871 ± 0.0988` | `+0.05` | `0.963` | `1.000` |
| **Seed 42** | Total Contralateral Parity $\langle Z_i Z_{i+4} \rangle$ | `0.0792 ± 0.0665` | `0.1187 ± 0.1072` | `+1.68` | `0.098` | `0.492` |
| **Seed 42** | Classical Product $\langle Z_i \rangle \langle Z_{i+4} \rangle$ | `0.0716 ± 0.0572` | `0.1032 ± 0.0902` | `+1.58` | `0.120` | `0.598` |
| **Seed 42** | Connected Covariance $\mathrm{Cov}_\psi(Z_i, Z_{i+4})$ | `0.0076 ± 0.0111` | `0.0155 ± 0.0184` | `+2.00` | `0.050` | `0.252` |
| **Seed 42** | $X$-Basis Correlator $\langle X_i X_{i+4} \rangle$ | `0.0561 ± 0.0252` | `0.0408 ± 0.0334` | `-1.91` | `0.063` | `0.314` |
| **Seed 142** | Bipartite Entropy $S(\rho_L)$ (nats) | `0.4148 ± 0.1223` | `0.4165 ± 0.1361` | `+0.05` | `0.962` | `1.000` |
| **Seed 142** | Total Contralateral Parity $\langle Z_i Z_{i+4} \rangle$ | `0.0731 ± 0.0576` | `0.0850 ± 0.0716` | `+0.67` | `0.508` | `1.000` |
| **Seed 142** | Classical Product $\langle Z_i \rangle \langle Z_{i+4} \rangle$ | `0.0655 ± 0.0507` | `0.0808 ± 0.0663` | `+0.96` | `0.343` | `1.000` |
| **Seed 142** | Connected Covariance $\mathrm{Cov}_\psi(Z_i, Z_{i+4})$ | `0.0076 ± 0.0093` | `0.0042 ± 0.0088` | `-1.34` | `0.190` | `0.951` |
| **Seed 142** | $X$-Basis Correlator $\langle X_i X_{i+4} \rangle$ | `0.0648 ± 0.0279` | `0.0607 ± 0.0424` | `-0.43` | `0.668` | `1.000` |
| **Seed 242** | Bipartite Entropy $S(\rho_L)$ (nats) | `0.3743 ± 0.1009` | `0.3884 ± 0.1024` | `+0.49` | `0.626` | `1.000` |
| **Seed 242** | Total Contralateral Parity $\langle Z_i Z_{i+4} \rangle$ | `0.1279 ± 0.0916` | `0.0733 ± 0.0570` | `-2.37` | `0.026` | `0.129` |
| **Seed 242** | Classical Product $\langle Z_i \rangle \langle Z_{i+4} \rangle$ | `0.1153 ± 0.0808` | `0.0690 ± 0.0564` | `-2.23` | `0.034` | `0.172` |
| **Seed 242** | Connected Covariance $\mathrm{Cov}_\psi(Z_i, Z_{i+4})$ | `0.0126 ± 0.0146` | `0.0043 ± 0.0114` | `-2.17` | `0.038` | `0.192` |
| **Seed 242** | $X$-Basis Correlator $\langle X_i X_{i+4} \rangle$ | `0.0304 ± 0.0137` | `0.0420 ± 0.0168` | `+2.77` | `0.008` | `0.041` |
