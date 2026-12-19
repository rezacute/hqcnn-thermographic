#!/usr/bin/env python3
"""
Generate all publication assets (PNG + vector PDF figures and CSV tables)
into the self-contained paper/ directory.
"""

import os
import json
import shutil
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from train_pennylane_quantum import (
    HybridQuantumResNet, ThermographyDataset, get_transforms
)


def create_dirs():
    os.makedirs('paper/figures', exist_ok=True)
    os.makedirs('paper/data', exist_ok=True)


def generate_fig4_clinical_and_quantum_Observables():
    """
    Generates Figure 4:
      Row 1: Representative Normal vs. Malignant Test Thermogram (Foreground-Normalized),
             ResNet18 Spatial Feature Map & Contralateral Asymmetry Map |F_L - F_R|,
             and per-sample Contralateral Spin Parity <Z_i Z_{i+4}> profile.
      Row 2: Full 20-Observable Quantum Expectation Heatmap (Normal vs. Malignant, n=240)
             and Fourier Frequency / Hilbert-Space Parity Phase Portrait (<Z_0 Z_4> vs <Z_2 Z_6>).
    """
    device = torch.device('mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu')
    data_path = 'dataset/dataset/breast-thermography-full'
    test_dataset = ThermographyDataset(data_path, 'test', get_transforms('test'), classes=['malignant', 'normal'])

    # Load best Bilateral PQC model (Fold 2)
    model = HybridQuantumResNet(
        num_classes=2, n_qubits=8, use_quantum=True,
        quantum_mode='bilateral', dropout=0.6
    ).to(device)
    ckpt = torch.load('outputs/pennylane_bilateral/fold1_model.pth', map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.eval()

    qlayer = model.quantum_layer
    weights_cpu = qlayer.weights.detach().to('cpu', dtype=torch.float32)
    bip_cpu = qlayer.bipartite_weights.detach().to('cpu', dtype=torch.float32)

    # Collect all 20 observables for all 240 test samples, plus pick 1 clear Malignant and 1 clear Normal example
    all_obs = []
    all_labels = []
    mal_example = None
    norm_example = None

    with torch.no_grad():
        for idx in range(len(test_dataset)):
            img_tensor, label = test_dataset[idx]
            img_batch = img_tensor.unsqueeze(0).to(device)
            fmap = model.spatial_Trunk(img_batch)  # (1, 512, 7, 7)
            w = fmap.size(3)
            mid = w // 2
            feat_left = fmap[:, :, :, :mid + 1].mean(dim=(2, 3))
            feat_right = fmap[:, :, :, mid:].mean(dim=(2, 3))

            theta_L = torch.tanh(qlayer.left_encoder(feat_left)) * (np.pi / 4.0)
            theta_R = torch.tanh(qlayer.right_encoder(feat_right)) * (np.pi / 4.0)
            theta_diff = torch.tanh(qlayer.diff_encoder(torch.abs(feat_left - feat_right))) * (np.pi / 4.0)

            hemi_angles = torch.cat([theta_L, theta_R], dim=1).to('cpu', dtype=torch.float32)
            diff_angles = theta_diff.to('cpu', dtype=torch.float32)

            obs_list = qlayer.circuit(hemi_angles, diff_angles, weights_cpu, bip_cpu)
            obs_vec = torch.stack(obs_list, dim=-1).squeeze(0).numpy()  # (20,)
            all_obs.append(obs_vec)
            all_labels.append(label)

            # Compute spatial activation energy (mean across 512 channels -> 7x7)
            spatial_act = fmap.squeeze(0).abs().mean(dim=0).cpu().numpy()  # (7, 7)
            # Mirror difference |F(y, x) - F(y, W-1-x)|
            spatial_asym = np.abs(spatial_act - np.fliplr(spatial_act))

            # Select the most centered frontal bilateral view for each class
            raw_2d = img_tensor[0].numpy()
            bg_val = np.median([raw_2d[0, 0], raw_2d[0, -1], raw_2d[-1, 0], raw_2d[-1, -1]])
            fg_mask = (np.abs(raw_2d - bg_val) > 1e-2)
            vis_2d = np.where(fg_mask, (raw_2d * 0.229) + 0.485, np.nan)
            left_cov = fg_mask[:, :112].mean()
            right_cov = fg_mask[:, 112:].mean()
            bilateral_score = min(left_cov, right_cov)

            if label == 0 and (mal_example is None or bilateral_score > mal_example['score']):
                mal_example = {
                    'img': vis_2d,
                    'act': spatial_act,
                    'asym': spatial_asym,
                    'obs': obs_vec,
                    'score': bilateral_score,
                    'path': test_dataset.samples[idx][0]
                }
            elif label == 1 and (norm_example is None or bilateral_score > norm_example['score']):
                norm_example = {
                    'img': vis_2d,
                    'act': spatial_act,
                    'asym': spatial_asym,
                    'obs': obs_vec,
                    'score': bilateral_score,
                    'path': test_dataset.samples[idx][0]
                }

    all_obs = np.array(all_obs)      # (240, 20)
    all_labels = np.array(all_labels)  # 0 = malignant, 1 = normal

    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 10.5,
        'axes.labelsize': 10,
        'figure.dpi': 300
    })

    fig = plt.figure(figsize=(17.5, 9.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.08], hspace=0.36, wspace=0.38)

    cmap_therm = plt.cm.inferno.copy()
    cmap_therm.set_bad(color='#14141e')

    # Panel A: Normal Thermogram with Bilateral Split
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(norm_example['img'], cmap=cmap_therm)
    ax1.axvline(x=112, color='cyan', linestyle='--', linewidth=2.0, label='Midline ($x=W/2$)')
    ax1.text(14, 22, '$h_L$ (Q0-Q3)', color='cyan', fontweight='bold', fontsize=8.5,
             bbox=dict(facecolor='black', alpha=0.7, pad=2))
    ax1.text(122, 22, '$h_R$ (Q4-Q7)', color='cyan', fontweight='bold', fontsize=8.5,
             bbox=dict(facecolor='black', alpha=0.7, pad=2))
    ax1.set_title('(a) Normal Thermogram\n(Symmetric Vascular Pattern)', fontweight='bold')
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)

    # Panel B: Malignant Thermogram with Bilateral Split
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(mal_example['img'], cmap=cmap_therm)
    ax2.axvline(x=112, color='cyan', linestyle='--', linewidth=2.0)
    ax2.text(14, 22, '$h_L$ (Q0-Q3)', color='cyan', fontweight='bold', fontsize=8.5,
             bbox=dict(facecolor='black', alpha=0.7, pad=2))
    ax2.text(122, 22, '$h_R$ (Q4-Q7)', color='cyan', fontweight='bold', fontsize=8.5,
             bbox=dict(facecolor='black', alpha=0.7, pad=2))
    ax2.set_title('(b) Malignant Thermogram\n(Contralateral Hyperthermia)', fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)

    # Panel C: Upsampled Contralateral Feature Asymmetry Maps |F_L - F_R|
    ax3 = fig.add_subplot(gs[0, 2])
    norm_asym_up = F.interpolate(
        torch.tensor(norm_example['asym'])[None, None, ...], size=(224, 224), mode='bilinear', align_corners=False
    )[0, 0].numpy()
    mal_asym_up = F.interpolate(
        torch.tensor(mal_example['asym'])[None, None, ...], size=(224, 224), mode='bilinear', align_corners=False
    )[0, 0].numpy()
    combined_asym = np.concatenate([norm_asym_up[:, :112], mal_asym_up[:, 112:]], axis=1)
    im3 = ax3.imshow(combined_asym, cmap='magma', vmin=0, vmax=max(mal_asym_up.max(), 0.25))
    ax3.axvline(x=112, color='white', linestyle='-', linewidth=2.0)
    ax3.text(14, 25, 'Normal\n$|F_L - F_R|$', color='white', fontweight='bold', fontsize=8.5,
             bbox=dict(facecolor='black', alpha=0.65, pad=2))
    ax3.text(122, 25, 'Malignant\n$|F_L - F_R|$', color='yellow', fontweight='bold', fontsize=8.5,
             bbox=dict(facecolor='black', alpha=0.65, pad=2))
    ax3.set_title('(c) Spatial Feature Asymmetry\n$|\\mathcal{F}_{\\mathrm{trunk}}(x) - \\mathcal{R}_x(\\mathcal{F}_{\\mathrm{trunk}}(x))|$', fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.03)

    # Panel D: 2D Quantum Parity Phase Space (<Z_0 Z_4> vs <Z_2 Z_6>)
    ax4 = fig.add_subplot(gs[0, 3])
    mal_mask = (all_labels == 0)
    norm_mask = (all_labels == 1)
    ax4.scatter(all_obs[norm_mask, 8], all_obs[norm_mask, 10],
                c='#2ecc71', alpha=0.75, edgecolors='k', linewidth=0.4, s=42, label='Normal ($n=120$)')
    ax4.scatter(all_obs[mal_mask, 8], all_obs[mal_mask, 10],
                c='#e74c3c', alpha=0.75, edgecolors='k', linewidth=0.4, s=42, marker='^', label='Malignant ($n=120$)')
    ax4.axvline(0.0, color='gray', linestyle=':', alpha=0.7)
    ax4.axhline(0.05, color='gray', linestyle=':', alpha=0.7)
    ax4.set_xlabel('Contralateral Parity $\\langle Z_0 Z_4 \\rangle$')
    ax4.set_ylabel('Contralateral Parity $\\langle Z_2 Z_6 \\rangle$')
    ax4.set_title('(d) Bipartite Quantum Parity Space\n($\\langle Z_0 Z_4 \\rangle$ vs. $\\langle Z_2 Z_6 \\rangle$, $p < 10^{-47}$)', fontweight='bold')
    ax4.legend(loc='lower right', fontsize=8.5)
    ax4.grid(alpha=0.25)

    # Panel E (Bottom Span 4 cols): Full 20-Observable Quantum Expectation Profile (Normal vs Malignant)
    ax5 = fig.add_subplot(gs[1, :])
    obs_names = (
        [f'$\\langle Z_{i} \\rangle$\n(Left)' for i in range(4)] +
        [f'$\\langle Z_{i} \\rangle$\n(Right)' for i in range(4, 8)] +
        [f'$\\langle Z_{i}Z_{i+4} \\rangle$\n(Contra)' for i in range(4)] +
        [f'$\\langle Z_{i}Z_{{(i+1)\\%4}} \\rangle$' for i in range(4)] +
        [f'$\\langle Z_{{4+i}}Z_{{4+(i+1)\\%4}} \\rangle$' for i in range(4)]
    )
    # Use clean explicit pair indices for ring correlations
    obs_names = (
        [f'$\\langle Z_{i} \\rangle$\n(Left)' for i in range(4)] +
        [f'$\\langle Z_{i} \\rangle$\n(Right)' for i in range(4, 8)] +
        [f'$\\langle Z_{i}Z_{i+4} \\rangle$\n(Contra)' for i in range(4)] +
        ['$\\langle Z_0 Z_1 \\rangle$\n(L-Ring)', '$\\langle Z_1 Z_2 \\rangle$\n(L-Ring)', '$\\langle Z_2 Z_3 \\rangle$\n(L-Ring)', '$\\langle Z_3 Z_0 \\rangle$\n(L-Ring)'] +
        ['$\\langle Z_4 Z_5 \\rangle$\n(R-Ring)', '$\\langle Z_5 Z_6 \\rangle$\n(R-Ring)', '$\\langle Z_6 Z_7 \\rangle$\n(R-Ring)', '$\\langle Z_7 Z_4 \\rangle$\n(R-Ring)']
    )
    x = np.arange(20)
    width = 0.36
    norm_means = all_obs[norm_mask].mean(axis=0)
    norm_stds = all_obs[norm_mask].std(axis=0)
    mal_means = all_obs[mal_mask].mean(axis=0)
    mal_stds = all_obs[mal_mask].std(axis=0)

    ax5.bar(x - width/2, norm_means, width, yerr=norm_stds, capsize=3,
            label='Normal Cohort ($n=120$)', color='#2ecc71', alpha=0.85, edgecolor='black', linewidth=0.6)
    ax5.bar(x + width/2, mal_means, width, yerr=mal_stds, capsize=3,
            label='Malignant Cohort ($n=120$)', color='#e74c3c', alpha=0.85, edgecolor='black', linewidth=0.6)

    # Highlight the 3 observable groups
    ax5.axvspan(-0.5, 7.5, color='#3498db', alpha=0.06, label='1-Body Local Spin $\\langle Z_i \\rangle$ (Q0-Q7)')
    ax5.axvspan(7.5, 11.5, color='#f39c12', alpha=0.14, label='2-Body Contralateral Parity $\\langle Z_i Z_{i+4} \\rangle$')
    ax5.axvspan(11.5, 19.5, color='#9b59b6', alpha=0.06, label='2-Body Intra-Hemisphere Ring $\\langle Z_i Z_{j} \\rangle$')
    ax5.axhline(0, color='black', linewidth=0.8)

    ax5.set_xticks(x)
    ax5.set_xticklabels(obs_names, fontsize=8)
    ax5.set_ylabel('Quantum Expectation Value $\\in [-1, +1]$')
    ax5.set_title('(e) Complete 20-Observable Quantum Expectation Spectrum Across Unseen Test Patients ($n = 240$)', fontweight='bold')
    ax5.legend(ncol=4, loc='upper right', fontsize=8.5)
    ax5.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig('paper/figures/fig4_clinical_asymmetry_and_observables.png', dpi=300, bbox_inches='tight')
    fig.savefig('paper/figures/fig4_clinical_asymmetry_and_observables.pdf', bbox_inches='tight')
    plt.close(fig)
    print("Saved paper/figures/fig4_clinical_asymmetry_and_observables.[png|pdf]")


def copy_and_export_existing_figures_and_tables():
    # Copy existing PNG figures to paper/figures/ and also convert/save PDF versions
    for fname in [
        'fig1_roc_and_fold_stability.png',
        'fig2_quantum_entanglement_analysis.png',
        'fig3_confusion_matrices.png',
    ]:
        src = os.path.join('outputs/paper_analysis', fname)
        dst = os.path.join('paper/figures', fname)
        shutil.copy2(src, dst)
        # Also save a vector/PDF container version for LaTeX compilation
        img = Image.open(src)
        pdf_dst = dst.replace('.png', '.pdf')
        img.convert('RGB').save(pdf_dst, 'PDF', resolution=300.0)

    shutil.copy2('outputs/paper_analysis/paper_metrics_summary.json', 'paper/data/paper_metrics_summary.json')

    with open('outputs/paper_analysis/paper_metrics_summary.json') as f:
        summary = json.load(f)

    # Export CSV Table 1: Single-Model Ablation
    with open('paper/data/table1_single_model_ablation.csv', 'w') as f:
        f.write('Model,Test_Acc_Mean,Test_Acc_SD,Macro_F1_Mean,Macro_F1_SD,ROC_AUC_Mean,ROC_AUC_SD,Sensitivity_Mean,Sensitivity_SD,Specificity_Mean,Specificity_SD,Precision_Mean,Precision_SD\n')
        for key in ['Classical ResNet18', 'Standard PennyLane PQC', 'Bilateral Data-Reuploading PQC']:
            m = summary[key]
            f.write(
                f'"{key}",{m["mean_acc"]:.2f},{m["std_acc"]:.2f},'
                f'{m["mean_f1"]:.2f},{m["std_f1"]:.2f},'
                f'{m["mean_auc"]:.2f},{m["std_auc"]:.2f},'
                f'{m["mean_sensitivity"]:.2f},{m["std_sensitivity"]:.2f},'
                f'{m["mean_specificity"]:.2f},{m["std_specificity"]:.2f},'
                f'{m["mean_precision"]:.2f},{m["std_precision"]:.2f}\n'
            )

    # Export CSV Table 2: Per-Fold & Ensemble Stability
    with open('paper/data/table2_ensemble_and_fold_stability.csv', 'w') as f:
        f.write('Model,Fold1_Acc,Fold2_Acc,Fold3_Acc,Fold4_Acc,Fold5_Acc,Ensemble_Acc,Ensemble_F1,Ensemble_AUC,Ensemble_Sensitivity,Ensemble_Specificity\n')
        for key in ['Classical ResNet18', 'Standard PennyLane PQC', 'Bilateral Data-Reuploading PQC']:
            m = summary[key]
            fa = m['fold_acc']
            e = m['ensemble']
            f.write(
                f'"{key}",{fa[0]:.2f},{fa[1]:.2f},{fa[2]:.2f},{fa[3]:.2f},{fa[4]:.2f},'
                f'{e["acc"]:.2f},{e["f1"]:.2f},{e["auc"]:.2f},{e["sensitivity"]:.2f},{e["specificity"]:.2f}\n'
            )

    # Export CSV Table 3: Quantum Observables & Entanglement Statistics
    with open('paper/data/table3_quantum_observables_stats.csv', 'w') as f:
        f.write('Observable,Normal_Mean,Normal_SD,Malignant_Mean,Malignant_SD,Welch_t,Welch_p\n')
        qp = summary['quantum_entanglement_analysis']
        vn = qp['von_neumann_entropy_nats']
        f.write(f'"Von Neumann Entropy S(rho_L) [nats]",{vn["normal_mean"]:.4f},{vn["normal_std"]:.4f},{vn["malignant_mean"]:.4f},{vn["malignant_std"]:.4f},{vn["welch_t_stat"]:.2f},{vn["welch_p_value"]:.3e}\n')
        zz = qp['contralateral_zz_parity_mean']
        f.write(f'"Mean Contralateral Parity <Z_i Z_{{i+4}}>",{zz["normal_mean"]:.4f},{zz["normal_std"]:.4f},{zz["malignant_mean"]:.4f},{zz["malignant_std"]:.4f},{zz["welch_t_stat"]:.2f},{zz["welch_p_value"]:.3e}\n')
        for pair_name, pdata in qp['contralateral_qubit_pairs'].items():
            f.write(f'"Contralateral Pair {pair_name}",{pdata["normal_mean"]:.4f},{pdata["normal_std"]:.4f},{pdata["malignant_mean"]:.4f},{pdata["malignant_std"]:.4f},{pdata["t_stat"]:.2f},{pdata["p_value"]:.3e}\n')

    print("Exported all figures and CSV tables to paper/")


if __name__ == '__main__':
    create_dirs()
    copy_and_export_existing_figures_and_tables()
    generate_fig4_clinical_and_quantum_Observables()
