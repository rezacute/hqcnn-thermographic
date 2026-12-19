#!/usr/bin/env python3
"""
Generate all Round-3 Referee-compliant publication figures (PNG + PDF) and CSV tables
from outputs/path_b_qml/path_b_complete_results.json into paper/figures/ and paper/data/.
"""

import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import json
import shutil
import numpy as np
import torch
from sklearn.metrics import roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    with open('outputs/path_b_qml/path_b_complete_results.json') as fp:
        res = json.load(fp)

    os.makedirs('paper/figures', exist_ok=True)
    os.makedirs('paper/data', exist_ok=True)

    with open('paper/data/paper_metrics_summary.json', 'w') as fp:
        json.dump(res, fp, indent=2)

    models_dict = res['models']
    order = [
        'classical_512_linear',
        'classical_1d',
        'classical_bilateral',
        'classical_rff_joint',
        'classical_fourier',
        'quantum_1d',
        'quantum_separable',
        'quantum_1layer',
        'quantum_diagonal_retrained',
        'quantum_equivariant'
    ]
    short_labels = {
        'classical_512_linear': 'Unconstrained 512-Dim Linear Ref\n(4,098 params, no 8-angle bottleneck)',
        'classical_1d': 'Classical Standard 1D MLP\n(4,366 params, Q=0)',
        'classical_bilateral': 'Classical Bilateral MLP\n(4,606 params, Q=0)',
        'classical_rff_joint': 'Joint-Spectrum RFF Surrogate\n(4,250 params, Q=0)',
        'classical_fourier': 'Additive Multi-Harmonic Fourier\nBaseline (4,250 params, Q=0)',
        'quantum_1d': 'Quantum Standard 1D PQC\n(4,234 params, Q=48)',
        'quantum_separable': 'Quantum Separable ($U_{\\mathrm{contra}}=I$)\n(4,210 params, Q=24)',
        'quantum_1layer': 'Quantum Bilateral ($L=1$)\n(4,206 params, Q=20)',
        'quantum_diagonal_retrained': 'Quantum Diagonal-Only\n(Retrained, 4,226 params, Q=40)',
        'quantum_equivariant': 'Quantum Equivariant ($L=2$)\n(Full, 4,226 params, Q=40)'
    }

    # Export CSV Table 1: 10-Model Nested Hold-Out Patient-Level Ablation & Exact Parameter Breakdown
    for t1_name in ['paper/data/table1_ablation_patient_level.csv', 'paper/data/table1_single_model_ablation.csv']:
        with open(t1_name, 'w') as f:
            f.write(
                'Model_Key,Model_Name,Encoder_Params,Quantum_Params,Readout_Params,Total_Trainable_Params,'
                'Unique_Params,NonTrainable_Buffers,Seed_AUC_Mean,Seed_AUC_SD,Seed_Acc_Mean,Seed_Acc_SD,'
                'Seed_F1_Mean,Seed_F1_SD,Fold_Acc_SD,OOF_AUC,OOF_Acc,OOF_F1,OOF_Sens,OOF_Spec\n'
            )
            for k in order:
                m = models_dict[k]
                pb = res['parameter_breakdowns'][k]
                e = m['oof_patient_ensemble']
                f.write(
                    f'{k},"{m["name"]}",{pb["encoder_params"]},{pb["quantum_circuit_params"]},{pb["readout_head_params"]},{pb["total_active_params"]},'
                    f'{pb["unique_params"]},{pb["non_trainable_buffers"]},'
                    f'{m["seed_auc_mean"]:.2f},{m["seed_auc_sd_sample"]:.2f},'
                    f'{m["seed_acc_mean"]:.2f},{m["seed_acc_sd_sample"]:.2f},'
                    f'{m["seed_f1_mean"]:.2f},{m["seed_f1_sd_sample"]:.2f},'
                    f'{m["fold_acc_sd_sample"]:.2f},'
                    f'{e["auc"]:.2f},{e["acc"]:.2f},{e["f1"]:.2f},{e["sensitivity"]:.2f},{e["specificity"]:.2f}\n'
                )

    # Export CSV Table 2: Paired Patient-Level Statistical Tests (Analytical DeLong + Paired Bootstrap + McNemar)
    with open('paper/data/table2_paired_statistical_tests.csv', 'w') as f:
        f.write(
            'Comparison,Delta_AUC_Pct,Boot_CI95_Low,Boot_CI95_High,Boot_p,'
            'DeLong_SE_Pct,DeLong_CI95_Low,DeLong_CI95_High,DeLong_z,DeLong_p,'
            'Delta_Acc_Pct,Acc_Boot_CI95_Low,Acc_Boot_CI95_High,McNemar_n10,McNemar_n01,McNemar_Exact_p\n'
        )
        for k_comp, comp in res['paired_patient_comparisons'].items():
            if 'delong_se_pct' not in comp:
                continue
            f.write(
                f'{k_comp},{comp["delta_auc"]:.2f},{comp["delta_auc_ci95"][0]:.2f},{comp["delta_auc_ci95"][1]:.2f},{comp["paired_auc_p"]:.3f},'
                f'{comp["delong_se_pct"]:.2f},{comp["delong_ci95_pct"][0]:.2f},{comp["delong_ci95_pct"][1]:.2f},{comp["delong_z"]:.2f},{comp["delong_p"]:.3f},'
                f'{comp["delta_acc"]:.2f},{comp["delta_acc_ci95"][0]:.2f},{comp["delta_acc_ci95"][1]:.2f},'
                f'{comp["mcnemar_n10_A_only"]},{comp["mcnemar_n01_B_only"]},{comp["mcnemar_exact_p"]:.3f}\n'
            )

    # Export CSV Table 3: Per-Seed Patient-Level (N=55) Quantum Observable Decomposition (Seeds 42, 142, 242)
    for t3_name in ['paper/data/table3_quantum_observables_patient_level.csv', 'paper/data/table3_quantum_observables_stats.csv']:
        with open(t3_name, 'w') as f:
            f.write('Seed,Quantity,Normal_Mean_N19,Normal_SD_Sample,Malignant_Mean_N36,Malignant_SD_Sample,Welch_t,Welch_p_Uncorrected,Welch_p_Bonferroni,MannWhitney_p_Uncorrected\n')
            pso = res['patient_level_quantum_observables_N56']['per_seed_observables']
            for s_key in ['seed_42', 'seed_142', 'seed_242']:
                s_obj = pso[s_key]
                for k_obs, label_obs in [
                    ('von_neumann_entropy_nats', 'Bipartite Entropy S(rho_L) [nats]'),
                    ('contralateral_zz_total', 'Total Contralateral Parity <Z_i Z_{i+4}>'),
                    ('classical_z_product_term', 'Classical Product Term <Z_i><Z_{i+4}>'),
                    ('connected_zz_covariance', 'Connected Covariance Cov(Z_i, Z_{i+4})'),
                    ('off_diagonal_xx_coherence', 'Off-Diagonal Coherence <X_i X_{i+4}>')
                ]:
                    d = s_obj[k_obs]
                    f.write(
                        f'{s_obj["seed"]},"{label_obs}",{d["normal_mean"]:.4f},{d["normal_sd_sample"]:.4f},'
                        f'{d["malignant_mean"]:.4f},{d["malignant_sd_sample"]:.4f},'
                        f'{d["welch_t"]:.2f},{d["welch_p_uncorrected"]:.4f},{d["welch_p_bonferroni"]:.4f},{d["mannwhitney_p_uncorrected"]:.4f}\n'
                    )

    # Export CSV Table 4: Machine-Generated Parameter Audit
    with open('paper/data/table4_parameter_audit.csv', 'w') as f:
        f.write('Component_Or_Model,Encoder_Params,Quantum_Params,Readout_Params,Registered_Params,Trainable_Params,Unique_Params,Forward_Active_Params,NonTrainable_Buffers\n')
        ba = res['backbone_parameter_audit']
        fr = ba['frozen_stages_conv1_to_layer3']
        tr4 = ba['stage1_trainable_layer4']
        f.write(f'"ResNet-18 Frozen Trunk (conv1..layer3)",0,0,0,{fr["total_frozen_params"]},0,{fr["total_frozen_params"]},{fr["total_frozen_params"]},{fr["frozen_buffers"]}\n')
        f.write(f'"ResNet-18 Stage-1 Trainable layer4",0,0,0,{tr4["layer4_trainable_params"]},{tr4["layer4_trainable_params"]},{tr4["layer4_trainable_params"]},{tr4["layer4_trainable_params"]},{tr4["layer4_buffers"]}\n')
        for k in order:
            pb = res['parameter_breakdowns'][k]
            f.write(
                f'"{models_dict[k]["name"]}",{pb["encoder_params"]},{pb["quantum_circuit_params"]},{pb["readout_head_params"]},'
                f'{pb["registered_params"]},{pb["trainable_params"]},{pb["unique_params"]},{pb["forward_active_params"]},{pb["non_trainable_buffers"]}\n'
            )

    plt.rcParams.update({
        'font.size': 9.2,
        'axes.titlesize': 10.2,
        'axes.labelsize': 9.2,
        'figure.dpi': 300
    })

    # ========================================================================
    # FIGURE 1: Nested Patient-Level ROC Curves, 10-Model Ablation, & Shot/Dephasing
    # ========================================================================
    fig1, axes1 = plt.subplots(1, 3, figsize=(18.6, 5.8))

    # Panel (a): Patient-Level Out-of-Fold ROC Curves (N = 55 independent patients)
    ax = axes1[0]
    roc_styles = [
        ('classical_fourier', '#2980b9', '-', 2.5, 'Additive Multi-Harmonic Fourier'),
        ('classical_512_linear', '#1f618d', '-.', 2.0, 'Unconstrained 512-Dim Linear Ref'),
        ('classical_1d', '#7f8c8d', ':', 1.8, 'Classical 1D MLP'),
        ('classical_rff_joint', '#117a65', '--', 2.1, 'Joint-Spectrum RFF Surrogate'),
        ('classical_bilateral', '#27ae60', '--', 1.9, 'Classical Bilateral MLP'),
        ('quantum_1d', '#16a085', '-.', 1.5, 'Quantum Standard 1D PQC'),
        ('quantum_diagonal_retrained', '#8e44ad', ':', 2.0, 'Quantum Diagonal-Only (Retrained)'),
        ('quantum_equivariant', '#e74c3c', '-', 2.3, 'Quantum Equivariant ($L=2$, Full)'),
        ('quantum_1layer', '#e67e22', '--', 1.5, 'Quantum Bilateral ($L=1$)'),
        ('quantum_separable', '#d35400', '-.', 1.5, 'Quantum Separable ($U_{\\mathrm{contra}}=I$)')
    ]
    for k, col, ls, lw, lbl in roc_styles:
        ens = models_dict[k]['oof_patient_ensemble']
        y_t = (np.array(ens['p_true']) == 0).astype(int)
        y_p = np.array(ens['mal_prob'])
        fpr, tpr, _ = roc_curve(y_t, y_p)
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw,
                label=f"{lbl} ({ens['auc']:.1f}%)")
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.35, linewidth=1)
    ax.set_xlabel('False Positive Rate (1 - Specificity)')
    ax.set_ylabel('True Positive Rate (Sensitivity)')
    ax.set_title('(a) Nested Hold-Out Patient ROC Curves\n($N = 55$ Unique Patients: 36 Mal, 19 Norm)', fontweight='bold')
    ax.legend(loc='lower right', fontsize=7.0, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (b): 10-Model Ablation Separating Single-Seed Mean +/- Sample SD Bars from OOF Ensemble Markers
    ax = axes1[1]
    y_pos = np.arange(len(order))
    seed_auc_m = [models_dict[k]['seed_auc_mean'] for k in order]
    seed_auc_sd = [models_dict[k]['seed_auc_sd_sample'] for k in order]
    oof_auc = [models_dict[k]['oof_patient_ensemble']['auc'] for k in order]

    seed_acc_m = [models_dict[k]['seed_acc_mean'] for k in order]
    seed_acc_sd = [models_dict[k]['seed_acc_sd_sample'] for k in order]
    oof_acc = [models_dict[k]['oof_patient_ensemble']['acc'] for k in order]

    h = 0.37
    ax.barh(y_pos + h/2, seed_auc_m, h, xerr=seed_auc_sd, capsize=2.2, color='#e74c3c', alpha=0.78, edgecolor='k',
            label='Single-Seed AUC (Mean $\\pm$ SD)')
    ax.barh(y_pos - h/2, seed_acc_m, h, xerr=seed_acc_sd, capsize=2.2, color='#3498db', alpha=0.78, edgecolor='k',
            label='Single-Seed Acc (Mean $\\pm$ SD)')
    ax.scatter(oof_auc, y_pos + h/2, color='#922b21', marker='D', s=38, zorder=5, edgecolors='white', linewidth=0.8,
               label='OOF 3-Seed Ensemble AUC')
    ax.scatter(oof_acc, y_pos - h/2, color='#1b4f72', marker='o', s=38, zorder=5, edgecolors='white', linewidth=0.8,
               label='OOF 3-Seed Ensemble Acc')

    ax.set_yticks(y_pos)
    ax.set_yticklabels([short_labels[k] for k in order], fontsize=7.4)
    ax.set_xlim(76, 101.5)
    ax.set_xlabel('Patient-Level Score (%) [$N = 55$]')
    ax.set_title('(b) Controlled Ablation & 512-Dim Reference\n(Bars: Single-Seed Mean $\\pm$ SD; Markers: OOF Ensemble)', fontweight='bold')
    ax.legend(loc='lower left', fontsize=7.2, framealpha=0.92)
    ax.grid(axis='x', alpha=0.25)

    # Panel (c): Consistent-Estimand Dephasing, Readout-Zeroing, & Joint-Bitstring Shot Scaling
    # Plots BOTH Single-Seed ROC-AUC (Mean +/- SD) AND 3-Seed OOF Ensemble ROC-AUC as separate curves (zero estimand mixing!)
    ax = axes1[2]
    ds = res['dephasing_and_shot_noise_ablation']
    shots_dict = ds['finite_shots_multi_seed_20reps']
    regimes = [
        'Classical\nReadout-0',
        'Quantum\nPost-Deph',
        'Quantum\nDiag-Retr',
        '64 Shots\n/Setting',
        '256 Shots\n/Setting',
        '1024 Shots\n/Setting',
        '4096 Shots\n/Setting',
        '$\\infty$ Shots\n(Statevec)'
    ]
    single_seed_aucs = [
        ds['post_training_4feat_zeroing_classical_readout_matched']['seed_auc_mean'],
        ds['post_training_z_dephasing_quantum']['seed_auc_mean'],
        ds['retrained_diagonal_only_quantum']['seed_auc_mean'],
        shots_dict['64']['seed_auc_mean'],
        shots_dict['256']['seed_auc_mean'],
        shots_dict['1024']['seed_auc_mean'],
        shots_dict['4096']['seed_auc_mean'],
        ds['analytic_infinite_shots']['seed_auc_mean']
    ]
    single_seed_sds = [
        ds['post_training_4feat_zeroing_classical_readout_matched']['seed_auc_sd'],
        ds['post_training_z_dephasing_quantum']['seed_auc_sd'],
        ds['retrained_diagonal_only_quantum']['seed_auc_sd'],
        shots_dict['64']['seed_auc_sd'],
        shots_dict['256']['seed_auc_sd'],
        shots_dict['1024']['seed_auc_sd'],
        shots_dict['4096']['seed_auc_sd'],
        ds['analytic_infinite_shots']['seed_auc_sd']
    ]
    oof_ens_aucs = [
        ds['post_training_4feat_zeroing_classical_readout_matched']['oof_auc'],
        ds['post_training_z_dephasing_quantum']['oof_auc'],
        ds['retrained_diagonal_only_quantum']['oof_auc'],
        shots_dict['64']['auc_mean'],
        shots_dict['256']['auc_mean'],
        shots_dict['1024']['auc_mean'],
        shots_dict['4096']['auc_mean'],
        ds['analytic_infinite_shots']['oof_auc']
    ]
    oof_ens_sds = [
        0.0,
        0.0,
        0.0,
        shots_dict['64']['auc_sd'],
        shots_dict['256']['auc_sd'],
        shots_dict['1024']['auc_sd'],
        shots_dict['4096']['auc_sd'],
        0.0
    ]
    rx = np.arange(len(regimes))
    ax.errorbar(rx, oof_ens_aucs, yerr=oof_ens_sds, fmt='D-', color='#922b21', linewidth=2.0, markersize=6, capsize=3,
                label='3-Seed OOF Ensemble ROC-AUC (%)')
    ax.errorbar(rx, single_seed_aucs, yerr=single_seed_sds, fmt='s--', color='#e74c3c', linewidth=1.8, markersize=5.5, capsize=3,
                label='Single-Seed ROC-AUC (Mean $\\pm$ SD %)')
    ax.axhline(models_dict['classical_fourier']['oof_patient_ensemble']['auc'],
               color='#2980b9', linestyle=':', linewidth=1.6, label='Additive Fourier OOF AUC (97.8%)')
    ax.set_xticks(rx)
    ax.set_xticklabels(regimes, fontsize=7.4)
    ax.set_ylim(81, 100.5)
    ax.set_ylabel('Patient-Level ROC-AUC (%) [$N = 55$]')
    ax.set_title('(c) Readout-Zeroing, Dephasing & Joint-Shot Scaling\n(Separated Single-Seed vs. 3-Seed OOF Estimands)', fontweight='bold')
    ax.legend(loc='lower right', fontsize=7.3, framealpha=0.92)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig1.savefig('paper/figures/fig1_roc_and_fold_stability.png', dpi=300, bbox_inches='tight')
    fig1.savefig('paper/figures/fig1_roc_and_fold_stability.pdf', bbox_inches='tight')
    plt.close(fig1)

    # ========================================================================
    # FIGURE 2: Per-Seed Entanglement vs Page Limit, Per-Seed Correlators, & Gradients
    # ========================================================================
    fig2, axes2 = plt.subplots(1, 3, figsize=(18.0, 5.3))
    qp = res['patient_level_quantum_observables_N56']
    pso = qp['per_seed_observables']
    s42_raw = pso['seed_42']['raw_patient_arrays']
    s242_raw = pso['seed_242']['raw_patient_arrays']
    p_lbl = np.array(s42_raw['labels'])
    mal_idx = (p_lbl == 0)
    norm_idx = (p_lbl == 1)

    # Panel (a): Per-Seed Bipartite Entropy S(rho_L) vs Page Limit (2.275 nats) & Max (2.773 nats)
    ax = axes2[0]
    ent_42 = np.array(s42_raw['entropy'])
    sns.kdeplot(ent_42[norm_idx], ax=ax, fill=True, color='#2ecc71', alpha=0.45, linewidth=2,
                label=f"Normal ($N=19$, Seed 42: {ent_42[norm_idx].mean():.2f}$\\pm${ent_42[norm_idx].std(ddof=1):.2f})")
    sns.kdeplot(ent_42[mal_idx], ax=ax, fill=True, color='#e74c3c', alpha=0.45, linewidth=2,
                label=f"Malignant ($N=36$, Seed 42: {ent_42[mal_idx].mean():.2f}$\\pm${ent_42[mal_idx].std(ddof=1):.2f})")
    ax.axvline(qp['s_page_haar_16x16_nats'], color='#8e44ad', linestyle='--', linewidth=2,
               label="Page Haar Average ($S_{\\mathrm{Page}}=2.275$ nats)")
    ax.axvline(qp['s_max_4ln2_nats'], color='black', linestyle=':', linewidth=1.8,
               label="Max Subsystem Entropy ($4\\ln 2=2.773$ nats)")
    ax.set_xlabel('Bipartite Von Neumann Entropy $S(\\rho_L)$ [nats]')
    ax.set_ylabel('Patient Density')
    ax.set_title('(a) Per-Seed Bipartite Entropy ($N=55$)\n($S(\\rho_L) \\approx 0.39$--$0.42 \\ll S_{\\mathrm{Page}}$, All Seeds $p \\geq 0.63$)', fontweight='bold')
    ax.legend(loc='upper right', fontsize=7.6)
    ax.grid(alpha=0.25)

    # Panel (b): Per-Seed Observable Decomposition (Seed 42 vs Seed 242, showing sign-inversion across seeds!)
    ax = axes2[1]
    comp_keys = ['contralateral_zz_total', 'classical_z_product_term', 'connected_zz_covariance', 'off_diagonal_xx_coherence']
    comp_names = [
        "Total Parity\n$\\langle Z_i Z_{i+4} \\rangle$",
        "Product Term\n$\\langle Z_i \\rangle\\langle Z_{i+4} \\rangle$",
        "Connected Cov\n$\\mathrm{Cov}(Z_i, Z_{i+4})$",
        "$X$-Correlator\n$\\langle X_i X_{i+4} \\rangle$"
    ]
    cx = np.arange(len(comp_keys))
    w = 0.20
    s42_n = [pso['seed_42'][k]['normal_mean'] for k in comp_keys]
    s42_m = [pso['seed_42'][k]['malignant_mean'] for k in comp_keys]
    s242_n = [pso['seed_242'][k]['normal_mean'] for k in comp_keys]
    s242_m = [pso['seed_242'][k]['malignant_mean'] for k in comp_keys]

    ax.bar(cx - 1.5*w, s42_n, w, color='#2ecc71', alpha=0.9, edgecolor='k', label='Seed 42 Normal ($N=19$)')
    ax.bar(cx - 0.5*w, s42_m, w, color='#e74c3c', alpha=0.9, edgecolor='k', label='Seed 42 Malignant ($N=36$)')
    ax.bar(cx + 0.5*w, s242_n, w, color='#82e0aa', alpha=0.9, edgecolor='k', hatch='//', label='Seed 242 Normal ($N=19$)')
    ax.bar(cx + 1.5*w, s242_m, w, color='#f1948a', alpha=0.9, edgecolor='k', hatch='//', label='Seed 242 Malignant ($N=36$)')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(cx)
    ax.set_xticklabels(comp_names, fontsize=8.0)
    ax.set_ylabel('Per-Seed Patient Expectation Mean')
    ax.set_title('(b) Per-Seed Observable Decomposition ($N=55$)\n(Opposite Mal$-$Norm Polarity Across Seeds; Product Term Dominates)', fontweight='bold')
    ax.legend(loc='upper right', fontsize=7.4)
    ax.grid(axis='y', alpha=0.25)

    # Panel (c): Optimization Gradient Trajectory Across Epochs
    ax = axes2[2]
    gh = res['gradient_norm_history']
    ep_range = np.arange(1, len(gh['1']) + 1)
    ax.plot(ep_range, gh['1'], 'o--', color='#e67e22', linewidth=2, markersize=5,
            label='Single-Upload Bilateral PQC ($L=1$: $[0.012, 0.156]$)')
    ax.plot(ep_range, gh['2'], 's-', color='#e74c3c', linewidth=2, markersize=5,
            label='Data-Reuploading Bilateral PQC ($L=2$: $[0.014, 0.385]$)')
    ax.set_xlabel('Training Epoch')
    ax.set_ylabel('Quantum Gradient Norm $\\|\\nabla_{\\mathbf{\\omega}} \\mathcal{L}\\|_2$')
    ax.set_title('(c) Quantum Parameter Gradient Norm ($n=8$)\n(Convergence From $0.385$ to $0.014$ Over $25$ Epochs)', fontweight='bold')
    ax.legend(loc='upper right', fontsize=7.6)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig2.savefig('paper/figures/fig2_quantum_entanglement_analysis.png', dpi=300, bbox_inches='tight')
    fig2.savefig('paper/figures/fig2_quantum_entanglement_analysis.pdf', bbox_inches='tight')
    plt.close(fig2)

    # ========================================================================
    # FIGURE 3: Patient-Level Confusion Matrices (N = 55 Independent Patients)
    # ========================================================================
    cm_keys = [
        'classical_fourier',
        'classical_512_linear',
        'classical_rff_joint',
        'classical_bilateral',
        'quantum_diagonal_retrained',
        'quantum_equivariant'
    ]
    cm_titles = [
        '(a) Additive Multi-Harmonic Fourier',
        '(b) Unconstrained 512-Dim Ref',
        '(c) Joint-Spectrum RFF Surrogate',
        '(d) Classical Bilateral MLP',
        '(e) Quantum Diag-Only (Retrained)',
        '(f) Quantum Equivariant ($L=2$)'
    ]
    fig3, axes3 = plt.subplots(1, 6, figsize=(20.5, 3.7))
    for idx, (k, title) in enumerate(zip(cm_keys, cm_titles)):
        ax = axes3[idx]
        ens = models_dict[k]['oof_patient_ensemble']
        cm = np.array(ens['cm'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    xticklabels=['Malignant', 'Normal'], yticklabels=['Malignant', 'Normal'],
                    annot_kws={'size': 12.5, 'weight': 'bold'})
        ax.set_title(f"{title}\nAcc: {ens['acc']:.1f}% | AUC: {ens['auc']:.1f}%", fontweight='bold', fontsize=8.8)
        ax.set_xlabel('Predicted Patient Class')
        if idx == 0:
            ax.set_ylabel('True Patient Class ($N=55$)')
        else:
            ax.set_ylabel('')

    plt.tight_layout()
    fig3.savefig('paper/figures/fig3_confusion_matrices.png', dpi=300, bbox_inches='tight')
    fig3.savefig('paper/figures/fig3_confusion_matrices.pdf', bbox_inches='tight')
    plt.close(fig3)

    # ========================================================================
    # FIGURE 4: Bilateral Radiometric Celsius Thermograms & Per-Seed Readout Space
    # ========================================================================
    records = torch.load('dataset/dmrir_radiometric_56patients.pt', weights_only=False)
    norm_candidates = [r for r in records if r['label'] == 1]
    mal_candidates = [r for r in records if r['label'] == 0]

    def calc_bilateral_diff(rec):
        arr = rec['tensor'][0].numpy()
        valid = (np.abs(arr) > 1e-5) & (np.abs(arr[:, ::-1]) > 1e-5)
        diff = np.zeros_like(arr)
        diff[valid] = np.abs(arr[valid] - arr[:, ::-1][valid])
        return diff[80:190, :].mean(), arr, diff

    norm_scored = sorted([calc_bilateral_diff(r) for r in norm_candidates], key=lambda x: x[0])
    mal_scored = sorted([calc_bilateral_diff(r) for r in mal_candidates], key=lambda x: x[0], reverse=True)

    _, norm_img_raw, norm_asym = norm_scored[2]
    _, mal_img_raw, mal_asym = mal_scored[2]

    norm_img = np.where(np.abs(norm_img_raw) < 1e-5, -2.2, norm_img_raw)
    mal_img = np.where(np.abs(mal_img_raw) < 1e-5, -2.2, mal_img_raw)

    fig4, axes4 = plt.subplots(1, 4, figsize=(18.2, 4.6))

    # Panel (a): Normal Full-Frame Bilateral Radiometric Matrix
    ax = axes4[0]
    im_a = ax.imshow(norm_img, cmap='inferno', vmin=-2.2, vmax=2.2)
    ax.axvspan(96, 128, color='cyan', alpha=0.18)
    ax.axvline(96, color='cyan', linestyle='--', linewidth=1.5)
    ax.axvline(128, color='cyan', linestyle='--', linewidth=1.5)
    ax.text(6, 22, '$\\mathbf{h}_L$: $\\mathcal{F}(\\tilde{T})_{0..2}$', color='cyan', fontweight='bold', fontsize=8.0,
            bbox=dict(facecolor='black', alpha=0.78, pad=2))
    ax.text(129, 22, '$\\mathbf{h}_R$: $\\mathcal{F}(\\mathcal{R}_x\\tilde{T})_{0..2}$', color='cyan', fontweight='bold', fontsize=8.0,
            bbox=dict(facecolor='black', alpha=0.78, pad=2))
    ax.text(68, 208, 'Masked Xiphoid Fiducial', color='white', fontsize=7.5,
            bbox=dict(facecolor='black', alpha=0.75, pad=1.5))
    ax.set_title('(a) Normal Standardized Thermogram\n(Patient Offset: $3.69\\% \\pm 2.54\\%$ of Width)', fontweight='bold')
    ax.axis('off')
    plt.colorbar(im_a, ax=ax, fraction=0.046, pad=0.03)

    # Panel (b): Malignant Full-Frame Bilateral Radiometric Matrix
    ax = axes4[1]
    im_b = ax.imshow(mal_img, cmap='inferno', vmin=-2.2, vmax=2.2)
    ax.axvspan(96, 128, color='cyan', alpha=0.18)
    ax.axvline(96, color='cyan', linestyle='--', linewidth=1.5)
    ax.axvline(128, color='cyan', linestyle='--', linewidth=1.5)
    ax.text(6, 22, '$\\mathbf{h}_L$: $\\mathcal{F}(\\tilde{T})_{0..2}$', color='cyan', fontweight='bold', fontsize=8.0,
            bbox=dict(facecolor='black', alpha=0.78, pad=2))
    ax.text(129, 22, '$\\mathbf{h}_R$: $\\mathcal{F}(\\mathcal{R}_x\\tilde{T})_{0..2}$', color='cyan', fontweight='bold', fontsize=8.0,
            bbox=dict(facecolor='black', alpha=0.78, pad=2))
    ax.set_title('(b) Malignant Standardized Thermogram\n(Unilateral Vascular Hyperthermia)', fontweight='bold')
    ax.axis('off')
    plt.colorbar(im_b, ax=ax, fraction=0.046, pad=0.03)

    # Panel (c): Contralateral Thermal Asymmetry Map |T(y,x) - T(y, W-1-x)|
    ax = axes4[2]
    combined_asym = np.concatenate([norm_asym[:, :112], mal_asym[:, 112:]], axis=1)
    im_c = ax.imshow(combined_asym, cmap='magma', vmin=0.0, vmax=2.0)
    ax.axvline(112, color='white', linestyle='-', linewidth=2.0)
    ax.text(8, 24, 'Normal Half\n$|\\tilde{T} - \\mathcal{R}_x \\tilde{T}|$', color='white', fontweight='bold', fontsize=8,
            bbox=dict(facecolor='black', alpha=0.75, pad=2))
    ax.text(118, 24, 'Malignant Half\n$|\\tilde{T} - \\mathcal{R}_x \\tilde{T}|$', color='yellow', fontweight='bold', fontsize=8,
            bbox=dict(facecolor='black', alpha=0.75, pad=2))
    ax.set_title('(c) Contralateral Thermal Asymmetry\n$|\\tilde{T}(y,x) - \\tilde{T}(y, W-1-x)|$ [$\\sigma_{\\mathrm{fg}}$]', fontweight='bold')
    ax.axis('off')
    plt.colorbar(im_c, ax=ax, fraction=0.046, pad=0.03)

    # Panel (d): Per-Seed Patient-Level (N=55, Seed 242) Contralateral Parity <ZZ> vs X-Basis Correlator <XX>
    ax = axes4[3]
    p_zz_242 = np.array(s242_raw['zz_total'])
    p_xx_242 = np.array(s242_raw['xx_coherence'])
    ax.scatter(p_zz_242[norm_idx], p_xx_242[norm_idx], c='#2ecc71', s=55, alpha=0.85, edgecolors='k', label='Normal ($N=19$, Seed 242)')
    ax.scatter(p_zz_242[mal_idx], p_xx_242[mal_idx], c='#e74c3c', s=55, marker='^', alpha=0.85, edgecolors='k', label='Malignant ($N=36$, Seed 242)')
    ax.scatter([p_zz_242[norm_idx].mean()], [p_xx_242[norm_idx].mean()], c='#1e8449', s=160, marker='*', edgecolors='k', zorder=5, label='Normal Centroid')
    ax.scatter([p_zz_242[mal_idx].mean()], [p_xx_242[mal_idx].mean()], c='#922b21', s=160, marker='*', edgecolors='k', zorder=5, label='Malignant Centroid')
    ax.set_xlabel('Seed 242 Parity $\\langle Z_i Z_{i+4} \\rangle$ ($p=0.026, p_{\\mathrm{Bonf}}=0.13$)')
    ax.set_ylabel('Seed 242 Correlator $\\langle X_i X_{i+4} \\rangle$ ($p=0.008, p_{\\mathrm{Bonf}}=0.041$)')
    ax.set_title('(d) Single-Seed Out-of-Fold Readout Space\n($N = 55$ Patients, Seed 242 Without Seed Averaging)', fontweight='bold')
    ax.legend(loc='upper right', fontsize=7.6)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig4.savefig('paper/figures/fig4_clinical_asymmetry_and_observables.png', dpi=300, bbox_inches='tight')
    fig4.savefig('paper/figures/fig4_clinical_asymmetry_and_observables.pdf', bbox_inches='tight')
    plt.close(fig4)

    # Copy updated PNGs to artifact directory
    art_dir = '/Users/syahriza/.gemini/antigravity/brain/065b8e8a-beca-4db2-92c8-baa2d883eebd'
    if os.path.isdir(art_dir):
        for fn in [
            'fig1_roc_and_fold_stability.png',
            'fig2_quantum_entanglement_analysis.png',
            'fig3_confusion_matrices.png',
            'fig4_clinical_asymmetry_and_observables.png'
        ]:
            shutil.copyfile(os.path.join('paper/figures', fn), os.path.join(art_dir, fn))

    print("Generated all 4 Round-3 Referee-compliant figures (PNG + PDF) and CSV tables in paper/")


if __name__ == '__main__':
    main()
