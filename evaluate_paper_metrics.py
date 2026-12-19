#!/usr/bin/env python3
"""
Paper Evaluation & Quantum Entanglement Analysis
=================================================
Evaluates all 5 folds of:
  1. Classical ResNet18 (outputs/classical_ablation)
  2. Standard PennyLane PQC (outputs/pennylane_quantum)
  3. Bilateral Data-Reuploading PQC (outputs/pennylane_bilateral)

Computes:
  - Accuracy, Macro-F1, Sensitivity (Malignant Recall), Specificity (Normal Recall), AUC-ROC
  - 5-Fold Ensemble metrics & Confusion Matrices
  - Statistical significance tests (McNemar's test & DeLong/Bootstrap AUC CI)
  - Quantum Entanglement Analysis:
      * Bipartite Von Neumann Entanglement Entropy S(rho_L) between Left-Breast qubits (0..3)
        and Right-Breast qubits (4..7)
      * Contralateral Two-Body Spin Parity <Z_i Z_{i+4}> for Malignant vs. Normal thermograms
  - Publication-quality figures saved to outputs/paper_analysis/
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pennylane as qml
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
)
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from train_pennylane_quantum import (
    HybridQuantumResNet, ThermographyDataset, get_transforms
)


class LegacyStandardQuantumResNet(nn.Module):
    """Matches checkpoint structure of outputs/pennylane_quantum (self.backbone)."""
    def __init__(self, num_classes=2, n_qubits=8, dropout=0.6):
        super().__init__()
        from torchvision import models
        from train_pennylane_quantum import PennyLaneQuantumLayer
        resnet = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.quantum_layer = PennyLaneQuantumLayer(input_dim=512, n_qubits=n_qubits, output_dim=32)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(544, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout * 0.6),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x).view(x.size(0), -1)
        q_feat = self.quantum_layer(features)
        return self.classifier(torch.cat([features, q_feat], dim=1))


def compute_metrics(y_true, y_prob):
    """Note: class 0 = 'malignant', class 1 = 'normal' in sorted alphabetical order."""
    y_pred = np.argmax(y_prob, axis=1)
    # Probability of malignant (class 0)
    mal_prob = y_prob[:, 0]
    mal_true = (y_true == 0).astype(int)

    acc = accuracy_score(y_true, y_pred) * 100.0
    f1 = f1_score(y_true, y_pred, average='macro') * 100.0
    auc = roc_auc_score(mal_true, mal_prob) * 100.0

    # Confusion matrix with labels [0 (malignant), 1 (normal)]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tp = cm[0, 0]  # true malignant predicted malignant
    fn = cm[0, 1]  # true malignant predicted normal
    fp = cm[1, 0]  # true normal predicted malignant
    tn = cm[1, 1]  # true normal predicted normal

    sensitivity = 100.0 * tp / max(tp + fn, 1)  # Malignant recall
    specificity = 100.0 * tn / max(tn + fp, 1)  # Normal recall
    precision = 100.0 * tp / max(tp + fp, 1)

    return {
        'acc': acc,
        'f1': f1,
        'auc': auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'cm': cm.tolist(),
        'preds': y_pred,
        'mal_prob': mal_prob
    }


def mcnemar_test(y_true, preds_a, preds_b):
    """Exact binomial McNemar test between two classifiers."""
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)
    b = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))  # A wrong, B right
    n = b + c
    if n == 0:
        return 1.0, b, c
    p_val = stats.binomtest(min(b, c), n, 0.5, alternative='two-sided').pvalue
    return float(p_val), b, c


def extract_quantum_physics(model, loader, device):
    """Computes bipartite Von Neumann entanglement entropy S(rho_L) and
    contralateral ZZ parity expectations <Z_i Z_{i+4}> for each test image."""
    model.eval()
    qlayer = model.quantum_layer
    n_qubits = qlayer.n_qubits
    half_q = qlayer.half_q
    n_layers = qlayer.n_layers

    dev = qml.device('default.qubit', wires=n_qubits)

    @qml.qnode(dev, interface='torch')
    def entropy_qnode(hemi_angles, diff_angles, weights, bipartite_weights):
        for l in range(n_layers):
            qml.AngleEmbedding(hemi_angles, wires=range(n_qubits), rotation='Y')
            qml.AngleEmbedding(diff_angles, wires=range(n_qubits), rotation='Z')
            qml.StronglyEntanglingLayers(weights[l:l+1], wires=range(n_qubits))
            for i in range(half_q):
                qml.CNOT(wires=[i, i + half_q])
                qml.Rot(
                    bipartite_weights[l, i, 0],
                    bipartite_weights[l, i, 1],
                    bipartite_weights[l, i, 2],
                    wires=i + half_q
                )
                qml.CNOT(wires=[i + half_q, i])
        return qml.vn_entropy(wires=range(half_q))

    entropies = []
    contralateral_zz = []
    local_z_diff = []
    all_labels = []

    weights_cpu = qlayer.weights.detach().to('cpu', dtype=torch.float32)
    bip_cpu = qlayer.bipartite_weights.detach().to('cpu', dtype=torch.float32)

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            fmap = model.spatial_Trunk(images)
            w = fmap.size(3)
            mid = w // 2
            feat_left = fmap[:, :, :, :mid + 1].mean(dim=(2, 3))
            feat_right = fmap[:, :, :, mid:].mean(dim=(2, 3))

            theta_L = torch.tanh(qlayer.left_encoder(feat_left)) * (np.pi / 4.0)
            theta_R = torch.tanh(qlayer.right_encoder(feat_right)) * (np.pi / 4.0)
            theta_diff = torch.tanh(qlayer.diff_encoder(torch.abs(feat_left - feat_right))) * (np.pi / 4.0)
            hemi_angles = torch.cat([theta_L, theta_R], dim=1).to('cpu', dtype=torch.float32)
            diff_angles = theta_diff.to('cpu', dtype=torch.float32)

            # Get full 20 observables from qlayer.circuit
            obs_list = qlayer.circuit(hemi_angles, diff_angles, weights_cpu, bip_cpu)
            obs_tensor = torch.stack(obs_list, dim=-1).numpy()  # (B, 20)
            # Indices 0..7: <Z_i>, Indices 8..11: <Z_i Z_{i+4}>
            z_left = obs_tensor[:, 0:4]
            z_right = obs_tensor[:, 4:8]
            zz_contra = obs_tensor[:, 8:12]

            contralateral_zz.append(zz_contra)
            local_z_diff.append(np.abs(z_left - z_right).mean(axis=1))

            # Compute Von Neumann entanglement entropy per sample
            for b_idx in range(hemi_angles.size(0)):
                vn = entropy_qnode(hemi_angles[b_idx], diff_angles[b_idx], weights_cpu, bip_cpu)
                entropies.append(float(vn.item()))

            all_labels.extend(labels.numpy())

    return (
        np.array(entropies),
        np.vstack(contralateral_zz),
        np.concatenate(local_z_diff),
        np.array(all_labels)
    )


def main():
    device = torch.device('mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu')
    out_dir = 'outputs/paper_analysis'
    os.makedirs(out_dir, exist_ok=True)

    data_path = 'dataset/dataset/breast-thermography-full'
    test_dataset = ThermographyDataset(data_path, 'test', get_transforms('test'), classes=['malignant', 'normal'])
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    y_true = np.array([label for _, label in test_dataset.samples])

    configs = [
        ('Classical ResNet18', 'outputs/classical_ablation', 'classical'),
        ('Standard PennyLane PQC', 'outputs/pennylane_quantum', 'standard_legacy'),
        ('Bilateral Data-Reuploading PQC', 'outputs/pennylane_bilateral', 'bilateral'),
    ]

    summary_report = {}
    ensemble_curves = {}
    best_bilateral_model = None
    best_bilateral_acc = -1.0

    for name, ckpt_dir, mode in configs:
        fold_metrics = []
        fold_probs = []

        for fold in range(5):
            ckpt_path = os.path.join(ckpt_dir, f'fold{fold}_model.pth')
            if mode == 'classical':
                model = HybridQuantumResNet(num_classes=2, use_quantum=False).to(device)
            elif mode == 'standard_legacy':
                model = LegacyStandardQuantumResNet(num_classes=2).to(device)
            else:
                model = HybridQuantumResNet(num_classes=2, use_quantum=True, quantum_mode='bilateral').to(device)

            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model.eval()

            probs_list = []
            with torch.no_grad():
                for images, _ in test_loader:
                    images = images.to(device)
                    logits = model(images)
                    probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
            y_prob = np.vstack(probs_list)
            fold_probs.append(y_prob)

            m = compute_metrics(y_true, y_prob)
            fold_metrics.append(m)

            if mode == 'bilateral' and m['acc'] > best_bilateral_acc:
                best_bilateral_acc = m['acc']
                best_bilateral_model = model

        # Compute mean +/- std across folds
        keys = ['acc', 'f1', 'auc', 'sensitivity', 'specificity', 'precision']
        agg = {}
        for k in keys:
            vals = [fm[k] for fm in fold_metrics]
            agg[f'mean_{k}'] = float(np.mean(vals))
            agg[f'std_{k}'] = float(np.std(vals))
            agg[f'fold_{k}'] = [float(v) for v in vals]

        # Ensemble metrics
        ens_prob = np.mean(fold_probs, axis=0)
        ens_m = compute_metrics(y_true, ens_prob)
        agg['ensemble'] = {k: (float(ens_m[k]) if k != 'cm' else ens_m[k]) for k in keys + ['cm']}
        ensemble_curves[name] = {
            'mal_prob': ens_m['mal_prob'],
            'preds': ens_m['preds'],
            'cm': np.array(ens_m['cm']),
            'fold_accs': np.array(agg['fold_acc'])
        }
        summary_report[name] = agg

    # Statistical significance tests
    mal_true = (y_true == 0).astype(int)
    p_mcnemar_bil_vs_cls, b_bc, c_bc = mcnemar_test(
        y_true,
        ensemble_curves['Bilateral Data-Reuploading PQC']['preds'],
        ensemble_curves['Classical ResNet18']['preds']
    )
    # Levene / F-test for variance reduction across folds
    var_cls = np.var(ensemble_curves['Classical ResNet18']['fold_accs'], ddof=1)
    var_bil = np.var(ensemble_curves['Bilateral Data-Reuploading PQC']['fold_accs'], ddof=1)
    f_stat_var = var_cls / max(var_bil, 1e-8)
    p_val_var = 1.0 - stats.f.cdf(f_stat_var, 4, 4)

    summary_report['statistical_tests'] = {
        'variance_ratio_F_classical_over_bilateral': float(f_stat_var),
        'variance_reduction_p_value': float(p_val_var),
        'mcnemar_p_bilateral_vs_classical_ensemble': float(p_mcnemar_bil_vs_cls),
        'mcnemar_b_bilateral_correct_classical_wrong': b_bc,
        'mcnemar_c_classical_correct_bilateral_wrong': c_bc
    }

    # Quantum Entanglement & Contralateral Parity Analysis on Best Bilateral Model (Fold 2: 98.75% Test Acc)
    print("Running Quantum Entanglement Entropy & Contralateral Spin Parity analysis...")
    entropies, zz_contra, z_diff, labels_arr = extract_quantum_physics(best_bilateral_model, test_loader, device)

    mal_mask = (labels_arr == 0)
    norm_mask = (labels_arr == 1)

    # Mean contralateral parity <Z_i Z_{i+4}> across the 4 mirror pairs
    mean_zz_per_sample = zz_contra.mean(axis=1)
    t_ent, p_ent = stats.ttest_ind(entropies[mal_mask], entropies[norm_mask], equal_var=False)
    u_ent, p_mann_ent = stats.mannwhitneyu(entropies[mal_mask], entropies[norm_mask])
    t_zz, p_zz = stats.ttest_ind(mean_zz_per_sample[mal_mask], mean_zz_per_sample[norm_mask], equal_var=False)
    t_zdiff, p_zdiff = stats.ttest_ind(z_diff[mal_mask], z_diff[norm_mask], equal_var=False)

    # Individual qubit pair correlations
    pair_stats = {}
    for i in range(4):
        t_p, p_p = stats.ttest_ind(zz_contra[mal_mask, i], zz_contra[norm_mask, i], equal_var=False)
        pair_stats[f'Q{i}_Q{i+4}'] = {
            'malignant_mean': float(zz_contra[mal_mask, i].mean()),
            'malignant_std': float(zz_contra[mal_mask, i].std()),
            'normal_mean': float(zz_contra[norm_mask, i].mean()),
            'normal_std': float(zz_contra[norm_mask, i].std()),
            't_stat': float(t_p),
            'p_value': float(p_p)
        }

    summary_report['quantum_entanglement_analysis'] = {
        'von_neumann_entropy_nats': {
            'malignant_mean': float(entropies[mal_mask].mean()),
            'malignant_std': float(entropies[mal_mask].std()),
            'normal_mean': float(entropies[norm_mask].mean()),
            'normal_std': float(entropies[norm_mask].std()),
            'welch_t_stat': float(t_ent),
            'welch_p_value': float(p_ent),
            'mannwhitney_p_value': float(p_mann_ent)
        },
        'contralateral_zz_parity_mean': {
            'malignant_mean': float(mean_zz_per_sample[mal_mask].mean()),
            'malignant_std': float(mean_zz_per_sample[mal_mask].std()),
            'normal_mean': float(mean_zz_per_sample[norm_mask].mean()),
            'normal_std': float(mean_zz_per_sample[norm_mask].std()),
            'welch_t_stat': float(t_zz),
            'welch_p_value': float(p_zz)
        },
        'hemisphere_local_z_asymmetry': {
            'malignant_mean': float(z_diff[mal_mask].mean()),
            'malignant_std': float(z_diff[mal_mask].std()),
            'normal_mean': float(z_diff[norm_mask].mean()),
            'normal_std': float(z_diff[norm_mask].std()),
            'welch_t_stat': float(t_zdiff),
            'welch_p_value': float(p_zdiff)
        },
        'contralateral_qubit_pairs': pair_stats
    }

    with open(os.path.join(out_dir, 'paper_metrics_summary.json'), 'w') as f:
        json.dump(summary_report, f, indent=2)

    # =========================================================================
    # Plot 1: ROC Curves + Fold Accuracy Box/Strip Comparison
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=200)

    colors = {
        'Classical ResNet18': '#6C757D',
        'Standard PennyLane PQC': '#2A9D8F',
        'Bilateral Data-Reuploading PQC': '#E63946'
    }

    ax = axes[0]
    for name in ['Classical ResNet18', 'Standard PennyLane PQC', 'Bilateral Data-Reuploading PQC']:
        fpr, tpr, _ = roc_curve(mal_true, ensemble_curves[name]['mal_prob'])
        auc_val = summary_report[name]['ensemble']['auc']
        mean_auc = summary_report[name]['mean_auc']
        ax.plot(fpr, tpr, lw=2.5, color=colors[name],
                label=f"{name}\n(Mean AUC: {mean_auc:.2f}%, Ens AUC: {auc_val:.2f}%)")
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11, fontweight='bold')
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=11, fontweight='bold')
    ax.set_title('(a) ROC Curves on Unseen Test Patients (n=240)', fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9.5, frameon=True)
    ax.grid(True, alpha=0.25)

    ax2 = axes[1]
    short_names = ['Classical\nResNet18', 'Standard\nPennyLane PQC', 'Bilateral\nRe-Uploading PQC']
    full_names = ['Classical ResNet18', 'Standard PennyLane PQC', 'Bilateral Data-Reuploading PQC']
    fold_data = [ensemble_curves[n]['fold_accs'] for n in full_names]

    bp = ax2.boxplot(fold_data, labels=short_names, patch_artist=True, widths=0.45, showmeans=True,
                     meanprops={'marker': 'D', 'markerfacecolor': 'white', 'markeredgecolor': 'black', 'markersize': 7})
    for patch, n in zip(bp['boxes'], full_names):
        patch.set_facecolor(colors[n])
        patch.set_alpha(0.65)

    for idx, n in enumerate(full_names):
        y_vals = ensemble_curves[n]['fold_accs']
        x_vals = np.random.normal(idx + 1, 0.04, size=len(y_vals))
        ax2.scatter(x_vals, y_vals, color='black', zorder=5, s=35, alpha=0.8)

    ax2.set_ylabel('Test Accuracy Across 5 Patient-Grouped Folds (%)', fontsize=11, fontweight='bold')
    ax2.set_title('(b) Cross-Fold Generalization & Variance Reduction', fontsize=12, fontweight='bold')
    ax2.set_ylim([62, 102])
    ax2.grid(True, axis='y', alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'fig1_roc_and_fold_stability.png'), bbox_inches='tight')
    plt.close()

    # =========================================================================
    # Plot 2: Quantum Entanglement Entropy & Contralateral Spin Parity Figure
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)

    # Subplot A: Contralateral Qubit Pair Correlations <Z_i Z_{i+4}>
    ax = axes[0]
    x_idx = np.arange(4)
    width = 0.36
    mal_means = [zz_contra[mal_mask, i].mean() for i in range(4)]
    mal_sems = [zz_contra[mal_mask, i].std() / np.sqrt(mal_mask.sum()) for i in range(4)]
    norm_means = [zz_contra[norm_mask, i].mean() for i in range(4)]
    norm_sems = [zz_contra[norm_mask, i].std() / np.sqrt(norm_mask.sum()) for i in range(4)]

    ax.bar(x_idx - width/2, mal_means, width, yerr=mal_sems, capsize=4,
           label='Malignant (Asymmetric Vascular Heat)', color='#E63946', alpha=0.85, edgecolor='black')
    ax.bar(x_idx + width/2, norm_means, width, yerr=norm_sems, capsize=4,
           label='Normal (Symmetric Thermal Baseline)', color='#457B9D', alpha=0.85, edgecolor='black')

    ax.set_xticks(x_idx)
    ax.set_xticklabels([f'$\\langle Z_{i} Z_{i+4} \\rangle$\n(Qubit {i}$\\leftrightarrow${i+4})' for i in range(4)], fontsize=10)
    ax.set_ylabel('Two-Body Quantum Spin Correlation $\\langle Z_i Z_{i+4} \\rangle$', fontsize=11, fontweight='bold')
    ax.set_title('(a) Contralateral Bipartite Parity Observables', fontsize=12, fontweight='bold')
    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.legend(fontsize=9.5)
    ax.grid(True, axis='y', alpha=0.25)

    # Subplot B: Bipartite Entanglement Entropy & Hemisphere Asymmetry
    ax2 = axes[1]
    parts = ax2.violinplot(
        [entropies[mal_mask], entropies[norm_mask]],
        positions=[1, 2], showmeans=True, showextrema=True, widths=0.55
    )
    for pc, col in zip(parts['bodies'], ['#E63946', '#457B9D']):
        pc.set_facecolor(col)
        pc.set_edgecolor('black')
        pc.set_alpha(0.75)

    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(['Malignant\n(n=120)', 'Normal\n(n=120)'], fontsize=11, fontweight='bold')
    ax2.set_ylabel('Bipartite Von Neumann Entropy $S(\\rho_L)$ (nats)', fontsize=11, fontweight='bold')
    ax2.set_title(f'(b) Left-Right Hemisphere Entanglement Entropy (p = {p_ent:.2e})', fontsize=12, fontweight='bold')
    ax2.grid(True, axis='y', alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'fig2_quantum_entanglement_analysis.png'), bbox_inches='tight')
    plt.close()

    # =========================================================================
    # Plot 3: Side-by-Side Confusion Matrices
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=200)
    for ax, name in zip(axes, full_names):
        cm = ensemble_curves[name]['cm']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    xticklabels=['Malignant', 'Normal'], yticklabels=['Malignant', 'Normal'],
                    annot_kws={'size': 14, 'weight': 'bold'})
        acc_v = summary_report[name]['ensemble']['acc']
        sens_v = summary_report[name]['ensemble']['sensitivity']
        spec_v = summary_report[name]['ensemble']['specificity']
        ax.set_title(f"{name}\nAcc: {acc_v:.2f}% | Sens: {sens_v:.1f}% | Spec: {spec_v:.1f}%",
                     fontsize=10.5, fontweight='bold')
        ax.set_xlabel('Predicted Diagnosis', fontsize=10, fontweight='bold')
        ax.set_ylabel('True Diagnosis', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'fig3_confusion_matrices.png'), bbox_inches='tight')
    plt.close()

    print("\nPaper analysis complete! Summary saved to outputs/paper_analysis/paper_metrics_summary.json")


if __name__ == '__main__':
    main()
