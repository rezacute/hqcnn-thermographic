#!/usr/bin/env python3
"""
PennyLane Hybrid Quantum Layer for Breast Thermography Classification
=====================================================================
Real PennyLane quantum circuits with automatic differentiation.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# PennyLane imports
try:
    import pennylane as qml
    HAS_PENNYLANE = True
    print(f"PennyLane version: {qml.__version__}")
except ImportError:
    HAS_PENNYLANE = False
    print("PennyLane not available. Quantum layers will use classical fallback.")


# =============================================================================
# PennyLane Quantum Layer
# =============================================================================

class PennyLaneQuantumLayer(nn.Module):
    """Standard PyTorch-compatible quantum layer using PennyLane

    Uses AngleEmbedding (with pi/4 scaling to prevent rotation saturation)
    and StronglyEntanglingLayers as the variational ansatz, wrapped with
    qml.qnn.TorchLayer and followed by Linear + BatchNorm1d to resolve
    feature scale mismatch with classical ResNet features.
    """

    def __init__(self, input_dim=512, n_qubits=8, n_layers=2, output_dim=32):
        super().__init__()
        self.input_dim = input_dim
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.output_dim = output_dim

        # Encoding: project input to rotation angles (one per qubit)
        self.encoder = nn.Linear(input_dim, n_qubits)

        # Build PennyLane QNode
        dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(dev, interface='torch', diff_method='backprop')
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits))
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        # Wrap as TorchLayer
        weight_shapes = {'weights': (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

        # Projection: n_qubits -> output_dim with BatchNorm to match classical feature scale
        self.output_proj = nn.Sequential(
            nn.Linear(n_qubits, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        original_device = x.device

        # Encode: project to angles and scale to [-pi/4, pi/4] to prevent barren plateaus
        angles = torch.tanh(self.encoder(x)) * (np.pi / 4.0)

        if HAS_PENNYLANE:
            # PennyLane default.qubit with backprop runs on CPU
            angles_cpu = angles.to('cpu')

            quantum_output = self.qlayer(angles_cpu)

            # Move back to original device
            quantum_output = quantum_output.to(original_device, dtype=x.dtype)
        else:
            # Fallback: quantum-inspired simulation
            batch_size = x.size(0)
            base_measurements = torch.randn(batch_size, self.n_qubits, device=x.device) * 0.1
            quantum_output = torch.tanh(base_measurements)

        # Project to output dimension
        output = self.output_proj(quantum_output)

        return output


class BilateralQuantumLayer(nn.Module):
    """Bilateral Data-Reuploading PQC for Contralateral Breast Asymmetry.

    Splits the spatial feature map vertically into Left-Hemisphere (encoded onto
    qubits 0..K-1) and Right-Hemisphere (encoded onto qubits K..2K-1), plus a
    contralateral difference gate. Applies multi-layer data re-uploading with
    bipartite CNOT entanglement bridging mirror-symmetric qubits (i <-> i+K)
    and measures 16 observables:
      - 8 local Pauli-Z expectations <Z_i>
      - 4 contralateral two-body parity correlations <Z_i Z_{i+K}>
      - 4 intra-hemisphere adjacent correlations <Z_i Z_{i+1}>
    """

    def __init__(self, input_dim=512, n_qubits=8, n_layers=2, output_dim=32):
        super().__init__()
        assert n_qubits % 2 == 0, "n_qubits must be even for bilateral hemisphere split"
        self.input_dim = input_dim
        self.n_qubits = n_qubits
        self.half_q = n_qubits // 2
        self.n_layers = n_layers
        self.output_dim = output_dim
        self.n_obs = n_qubits + self.half_q + n_qubits  # 8 Z + 4 contralateral ZZ + 8 intra-hemisphere ring ZZ = 20

        # Separate hemisphere encoders + contralateral asymmetry encoder
        self.left_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, self.half_q)
        )
        self.right_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, self.half_q)
        )
        self.diff_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, n_qubits)
        )

        # Trainable variational weights
        self.weights = nn.Parameter(torch.randn(n_layers, n_qubits, 3) * 0.1)
        self.bipartite_weights = nn.Parameter(torch.randn(n_layers, self.half_q, 3) * 0.1)

        dev = qml.device('default.qubit', wires=n_qubits)
        half_q = self.half_q

        @qml.qnode(dev, interface='torch', diff_method='backprop')
        def bilateral_circuit(hemi_angles, diff_angles, weights, bipartite_weights):
            for l in range(n_layers):
                # 1. Data Re-Uploading: encode left/right hemisphere states (RY) and contralateral asymmetry (RZ)
                qml.AngleEmbedding(hemi_angles, wires=range(n_qubits), rotation='Y')
                qml.AngleEmbedding(diff_angles, wires=range(n_qubits), rotation='Z')

                # 2. Variational single-qubit rotations + ring entanglement
                qml.StronglyEntanglingLayers(weights[l:l+1], wires=range(n_qubits))

                # 3. Bipartite contralateral entanglement bridging Left (i) <-> Right (i + half_q)
                for i in range(half_q):
                    qml.CNOT(wires=[i, i + half_q])
                    qml.Rot(
                        bipartite_weights[l, i, 0],
                        bipartite_weights[l, i, 1],
                        bipartite_weights[l, i, 2],
                        wires=i + half_q
                    )
                    qml.CNOT(wires=[i + half_q, i])

            # Measure:
            # 1) 8 single-qubit Pauli-Z expectations <Z_i>
            obs = [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
            # 2) 4 contralateral two-body parity correlations <Z_i Z_{i+half_q}>
            for i in range(half_q):
                obs.append(qml.expval(qml.PauliZ(i) @ qml.PauliZ(i + half_q)))
            # 3) 8 intra-hemisphere ring correlations (4 Left ring + 4 Right ring)
            for i in range(half_q):
                obs.append(qml.expval(qml.PauliZ(i) @ qml.PauliZ((i + 1) % half_q)))
                obs.append(qml.expval(qml.PauliZ(i + half_q) @ qml.PauliZ(((i + 1) % half_q) + half_q)))
            return obs

        self.circuit = bilateral_circuit

        self.output_proj = nn.Sequential(
            nn.Linear(self.n_obs, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU()
        )

    def forward(self, feat_left, feat_right):
        original_device = feat_left.device

        # Scale angles to [-pi/4, pi/4]
        theta_L = torch.tanh(self.left_encoder(feat_left)) * (np.pi / 4.0)
        theta_R = torch.tanh(self.right_encoder(feat_right)) * (np.pi / 4.0)
        theta_diff = torch.tanh(self.diff_encoder(torch.abs(feat_left - feat_right))) * (np.pi / 4.0)

        hemi_angles = torch.cat([theta_L, theta_R], dim=1)

        if HAS_PENNYLANE:
            q_out_list = self.circuit(
                hemi_angles.to('cpu', dtype=torch.float32),
                theta_diff.to('cpu', dtype=torch.float32),
                self.weights.to('cpu', dtype=torch.float32),
                self.bipartite_weights.to('cpu', dtype=torch.float32)
            )
            quantum_output = torch.stack(q_out_list, dim=-1).to(dtype=torch.float32).to(original_device)
        else:
            batch_size = feat_left.size(0)
            quantum_output = torch.tanh(torch.randn(batch_size, self.n_obs, device=original_device) * 0.1)

        return self.output_proj(quantum_output)


# =============================================================================
# Hybrid Quantum CNN Model
# =============================================================================

class HybridQuantumResNet(nn.Module):
    """ResNet18 + PennyLane Quantum Layer (Standard or Bilateral) + Classifier"""

    def __init__(self, num_classes=2, backbone='resnet18', use_quantum=True,
                 quantum_mode='bilateral', n_qubits=8, dropout=0.6):
        super().__init__()
        self.use_quantum = use_quantum
        self.quantum_mode = quantum_mode

        # Classical backbone
        if backbone == 'resnet18':
            resnet = models.resnet18(weights='IMAGENET1K_V1')
            feature_dim = 512
        else:
            resnet = models.resnet50(weights='IMAGENET1K_V1')
            feature_dim = 2048

        # Freeze early convolutional blocks (conv1, layer1, layer2, layer3) to prevent
        # memorizing patient body silhouettes; keep layer4 and BatchNorm trainable.
        for name, param in resnet.named_parameters():
            if 'layer4' in name or 'bn' in name or 'downsample.1' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        # Keep spatial conv trunk (up to layer4, outputting B x 512 x 7 x 7) separate from avgpool
        self.spatial_Trunk = nn.Sequential(*list(resnet.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Quantum layer
        if use_quantum:
            if quantum_mode == 'bilateral':
                self.quantum_layer = BilateralQuantumLayer(
                    input_dim=feature_dim,
                    n_qubits=n_qubits,
                    output_dim=32
                )
            else:
                self.quantum_layer = PennyLaneQuantumLayer(
                    input_dim=feature_dim,
                    n_qubits=n_qubits,
                    output_dim=32
                )
            combined_dim = feature_dim + 32
        else:
            combined_dim = feature_dim

        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout * 0.6),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # Spatial feature map: (B, 512, 7, 7)
        fmap = self.spatial_Trunk(x)
        features = self.avgpool(fmap).view(fmap.size(0), -1)

        if self.training:
            features = features + torch.randn_like(features) * 0.01

        if self.use_quantum:
            if self.quantum_mode == 'bilateral':
                # Split 7x7 spatial map along width into Left (cols 0..3) and Right (cols 3..7) hemispheres
                w = fmap.size(3)
                mid = w // 2
                feat_left = fmap[:, :, :, :mid + 1].mean(dim=(2, 3))
                feat_right = fmap[:, :, :, mid:].mean(dim=(2, 3))
                quantum_features = self.quantum_layer(feat_left, feat_right)
            else:
                quantum_features = self.quantum_layer(features)
            combined = torch.cat([features, quantum_features], dim=1)
        else:
            combined = features

        return self.classifier(combined)


# =============================================================================
# Dataset
# =============================================================================

class ForegroundThermalNorm:
    """Normalizes non-zero thermal foreground temperatures per image to remove
    ambient room/camera brightness bias between train and test splits."""

    def __call__(self, img):
        arr = np.array(img, dtype=np.float32)
        mask = arr > 5.0
        if mask.any():
            mean = arr[mask].mean()
            std = arr[mask].std() + 1e-6
            arr = np.where(mask, (arr - mean) / std, 0.0)
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
        else:
            arr = arr / 255.0
        return Image.fromarray((arr * 255.0).clip(0, 255).astype(np.uint8))


def extract_patient_id(filepath):
    """Extract patient identifier from filename to prevent patient leakage across folds."""
    stem = Path(filepath).stem
    parts = stem.split('_')
    if parts[0] == 'PAC' and len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return parts[0]


class ThermographyDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, split='train', transform=None, classes=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        split_dirs = [split] if isinstance(split, str) else list(split)

        # Dynamically discover classes if not provided
        if classes is None:
            discovered = set()
            for sp in split_dirs:
                sp_dir = self.root_dir / sp
                if sp_dir.exists():
                    for d in sp_dir.iterdir():
                        if d.is_dir() and not d.name.startswith('.'):
                            discovered.add(d.name)
            self.classes = sorted(discovered)
        else:
            self.classes = list(classes)

        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples = []
        self.groups = []
        for sp in split_dirs:
            sp_dir = self.root_dir / sp
            if not sp_dir.exists():
                continue
            for class_name in self.classes:
                class_dir = sp_dir / class_name
                if class_dir.exists():
                    img_files = sorted(list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png')))
                    for img_path in img_files:
                        self.samples.append((str(img_path), self.class_to_idx[class_name]))
                        self.groups.append(extract_patient_id(img_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def get_transforms(split='train'):
    if split == 'train':
        return transforms.Compose([
            ForegroundThermalNorm(),
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transforms.Compose([
        ForegroundThermalNorm(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


# =============================================================================
# Training Functions
# =============================================================================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, 100. * correct / total


def evaluate(model, loader, criterion, device, return_probs=False):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    from sklearn.metrics import f1_score
    f1 = f1_score(all_labels, all_preds, average='macro') * 100
    acc = 100. * correct / total

    if return_probs:
        return running_loss / total, acc, f1, np.vstack(all_probs), np.array(all_labels)
    return running_loss / total, acc, f1


def stratified_group_k_fold(labels, groups, n_folds=5, seed=42):
    """Generate patient-grouped stratified k-fold indices so no patient leaks between train and val."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    unique_groups = len(set(groups))
    if unique_groups >= n_folds:
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(sgkf.split(np.zeros(len(labels)), labels, groups))
    else:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(skf.split(np.zeros(len(labels)), labels))


# =============================================================================
# Main Training with Patient-Grouped K-Fold CV
# =============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='dataset/dataset/breast-thermography-full')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--n-qubits', type=int, default=8)
    parser.add_argument('--quantum-mode', type=str, default='bilateral', choices=['bilateral', 'standard'])
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--no-quantum', action='store_true')
    parser.add_argument('--output', type=str, default='outputs/pennylane_quantum')
    args = parser.parse_args()

    # Device detection: CUDA > MPS > CPU
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    print(f"Device: {device}, PennyLane: {HAS_PENNYLANE}, Mode: {'Classical' if args.no_quantum else args.quantum_mode}")

    os.makedirs(args.output, exist_ok=True)

    # Load full dataset (pool train + val if val exists, then split strictly by patient ID)
    train_splits = ['train', 'val'] if (Path(args.data) / 'val').exists() else ['train']
    full_train_dataset = ThermographyDataset(args.data, train_splits, get_transforms('train'))
    full_val_dataset = ThermographyDataset(args.data, train_splits, get_transforms('test'), classes=full_train_dataset.classes)
    test_dataset = ThermographyDataset(args.data, 'test', get_transforms('test'), classes=full_train_dataset.classes)

    num_classes = len(full_train_dataset.classes)
    unique_train_patients = len(set(full_train_dataset.groups))
    unique_test_patients = len(set(test_dataset.groups))
    print(f"Classes ({num_classes}): {full_train_dataset.classes}")
    print(f"Train+Val Pool: {len(full_train_dataset)} images ({unique_train_patients} patients) | Test: {len(test_dataset)} images ({unique_test_patients} patients)")

    # Patient-grouped K-fold cross-validation
    labels = [label for _, label in full_train_dataset.samples]
    groups = full_train_dataset.groups
    folds = stratified_group_k_fold(labels, groups, args.n_folds)

    fold_results = []
    ensemble_probs = []
    test_labels = None

    for fold, (train_idx, val_idx) in enumerate(folds):
        val_patients = len(set(groups[i] for i in val_idx))
        print(f"\n{'='*50}")
        print(f"FOLD {fold + 1}/{args.n_folds} (Train: {len(train_idx)} imgs, Val: {len(val_idx)} imgs / {val_patients} unseen patients)")
        print(f"{'='*50}")

        # Create fold datasets (val uses deterministic test transforms)
        train_dataset = torch.utils.data.Subset(full_train_dataset, train_idx)
        val_dataset = torch.utils.data.Subset(full_val_dataset, val_idx)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

        # Create model
        model = HybridQuantumResNet(
            num_classes=num_classes,
            use_quantum=not args.no_quantum,
            quantum_mode=args.quantum_mode,
            n_qubits=args.n_qubits,
            dropout=args.dropout
        ).to(device)

        # Class weights computed dynamically from fold training split
        class_counts = [0] * num_classes
        for idx in train_idx:
            _, label = full_train_dataset.samples[idx]
            class_counts[label] += 1
        class_weights = torch.tensor([max(class_counts) / max(c, 1) for c in class_counts], dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

        # Differential learning rates (only trainable parameters)
        backbone_params = []
        quantum_params = []
        head_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'spatial_Trunk' in name or 'backbone' in name:
                backbone_params.append(param)
            elif 'quantum_layer' in name:
                quantum_params.append(param)
            else:
                head_params.append(param)

        # Quantum params get higher LR; backbone gets conservative LR + strong weight decay
        if args.no_quantum:
            optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': 1e-5},
                {'params': head_params, 'lr': 1e-4}
            ], weight_decay=8e-4)
        else:
            optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': 1e-5},
                {'params': head_params, 'lr': 1e-4},
                {'params': quantum_params, 'lr': 1e-2}
            ], weight_decay=8e-4)

        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val_acc = 0.0
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            print(f"Epoch {epoch:2d}/{args.epochs} | Train: {train_acc:.1f}% | Val: {val_acc:.1f}% | F1: {val_f1:.1f}%")

            if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc = val_acc
                best_val_loss = min(val_loss, best_val_loss)
                patience_counter = 0
                torch.save(model.state_dict(), f"{args.output}/fold{fold}_model.pth")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        # Load best and evaluate on test
        model.load_state_dict(torch.load(f"{args.output}/fold{fold}_model.pth"))
        _, test_acc, test_f1, probs, labels_arr = evaluate(model, test_loader, criterion, device, return_probs=True)
        ensemble_probs.append(probs)
        test_labels = labels_arr

        print(f"\nFold {fold + 1} - Best Val: {best_val_acc:.2f}%, Test: {test_acc:.2f}%, F1: {test_f1:.2f}%")

        fold_results.append({
            'fold': fold + 1,
            'best_val_acc': best_val_acc,
            'test_acc': test_acc,
            'test_f1': test_f1
        })

    # Summary
    print("\n" + "="*60)
    print("CROSS-VALIDATION SUMMARY")
    print("="*60)

    val_accs = [r['best_val_acc'] for r in fold_results]
    test_accs = [r['test_acc'] for r in fold_results]
    test_f1s = [r['test_f1'] for r in fold_results]

    # Compute K-fold ensemble accuracy on test set
    from sklearn.metrics import accuracy_score, f1_score
    avg_probs = np.mean(ensemble_probs, axis=0)
    ens_preds = np.argmax(avg_probs, axis=1)
    ens_acc = accuracy_score(test_labels, ens_preds) * 100.0
    ens_f1 = f1_score(test_labels, ens_preds, average='macro') * 100.0

    model_label = f"PennyLane Quantum ({args.quantum_mode})" if not args.no_quantum else "Classical ResNet18"
    print(f"Model: {model_label}")
    print(f"Mean Val Accuracy:  {np.mean(val_accs):.2f}% ± {np.std(val_accs):.2f}%")
    print(f"Mean Test Accuracy: {np.mean(test_accs):.2f}% ± {np.std(test_accs):.2f}%")
    print(f"Mean Test F1:       {np.mean(test_f1s):.2f}% ± {np.std(test_f1s):.2f}%")
    print(f"Ensemble Test Acc:  {ens_acc:.2f}% (F1: {ens_f1:.2f}%)")

    # Save results
    results = {
        'model': model_label,
        'classes': full_train_dataset.classes,
        'fold_results': fold_results,
        'mean_val_acc': float(np.mean(val_accs)),
        'mean_test_acc': float(np.mean(test_accs)),
        'mean_test_f1': float(np.mean(test_f1s)),
        'ensemble_test_acc': float(ens_acc),
        'ensemble_test_f1': float(ens_f1)
    }

    with open(f"{args.output}/cv_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {args.output}/cv_results.json")


if __name__ == '__main__':
    main()
