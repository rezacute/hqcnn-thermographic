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
    """PyTorch-compatible quantum layer using PennyLane

    Uses AngleEmbedding for data encoding and StronglyEntanglingLayers
    as the variational ansatz, wrapped with qml.qnn.TorchLayer for
    seamless PyTorch integration.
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

        # Projection: n_qubits -> output_dim
        self.output_proj = nn.Linear(n_qubits, output_dim)

    def forward(self, x):
        original_device = x.device

        # Encode: project to angles and scale to [-pi, pi]
        angles = torch.tanh(self.encoder(x)) * np.pi

        if HAS_PENNYLANE:
            # PennyLane default.qubit with backprop runs on CPU
            angles_cpu = angles.to('cpu')

            quantum_output = self.qlayer(angles_cpu)

            # Move back to original device
            quantum_output = quantum_output.to(original_device)
        else:
            # Fallback: quantum-inspired simulation
            batch_size = x.size(0)
            base_measurements = torch.randn(batch_size, self.n_qubits, device=x.device) * 0.1
            quantum_output = torch.tanh(base_measurements)

        # Project to output dimension
        output = self.output_proj(quantum_output)
        output = torch.relu(output)

        return output


# =============================================================================
# Hybrid Quantum CNN Model
# =============================================================================

class HybridQuantumResNet(nn.Module):
    """ResNet18 + PennyLane Quantum Layer + Classifier"""

    def __init__(self, num_classes=3, backbone='resnet18', use_quantum=True,
                 n_qubits=8, dropout=0.5):
        super().__init__()
        self.use_quantum = use_quantum

        # Classical backbone
        if backbone == 'resnet18':
            self.backbone = models.resnet18(weights='IMAGENET1K_V1')
            feature_dim = 512
        else:
            self.backbone = models.resnet50(weights='IMAGENET1K_V1')
            feature_dim = 2048

        # Remove final FC
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        # Quantum layer
        if use_quantum:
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
            nn.LayerNorm(256),
            nn.Dropout(dropout * 0.6),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # Classical features
        features = self.backbone(x)
        features = features.view(features.size(0), -1)

        if self.use_quantum:
            # Quantum features
            quantum_features = self.quantum_layer(features)
            # Concatenate
            combined = torch.cat([features, quantum_features], dim=1)
        else:
            combined = features

        return self.classifier(combined)


# =============================================================================
# Dataset
# =============================================================================

class ThermographyDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = Path(root_dir) / split
        self.transform = transform
        self.classes = ['benign', 'malignant', 'normal']
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob('*.jpg'):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
                for img_path in class_dir.glob('*.png'):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))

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
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transforms.Compose([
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


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    from sklearn.metrics import f1_score, accuracy_score
    f1 = f1_score(all_labels, all_preds, average='macro') * 100
    acc = 100. * correct / total

    return running_loss / total, acc, f1


def stratified_k_fold(labels, n_folds=5, seed=42):
    """Generate stratified k-fold indices"""
    from sklearn.model_selection import StratifiedKFold
    import numpy as np
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for train_idx, val_idx in skf.split(np.zeros(len(labels)), labels):
        folds.append((train_idx, val_idx))

    return folds


# =============================================================================
# Main Training with K-Fold CV
# =============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='dataset/breast-thermography')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--n-qubits', type=int, default=8)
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

    print(f"Device: {device}, PennyLane: {HAS_PENNYLANE}")

    os.makedirs(args.output, exist_ok=True)

    # Load full dataset
    full_dataset = ThermographyDataset(args.data, 'train', get_transforms('train'))
    test_dataset = ThermographyDataset(args.data, 'test', get_transforms('test'))

    print(f"Train: {len(full_dataset)}, Test: {len(test_dataset)}")

    # K-fold cross-validation
    labels = [label for _, label in full_dataset.samples]
    folds = stratified_k_fold(labels, args.n_folds)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(folds):
        print(f"\n{'='*50}")
        print(f"FOLD {fold + 1}/{args.n_folds}")
        print(f"{'='*50}")

        # Create fold datasets
        train_dataset = torch.utils.data.Subset(full_dataset, train_idx)
        val_dataset = torch.utils.data.Subset(full_dataset, val_idx)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

        # Create model
        model = HybridQuantumResNet(
            num_classes=3,
            use_quantum=not args.no_quantum,
            n_qubits=args.n_qubits,
            dropout=args.dropout
        ).to(device)

        # Class weights
        class_counts = [0, 0, 0]
        for _, label in full_dataset.samples:
            class_counts[label] += 1
        class_weights = torch.tensor([max(class_counts) / c for c in class_counts], dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

        # Differential learning rates
        backbone_params = []
        quantum_params = []
        head_params = []

        for name, param in model.named_parameters():
            if 'backbone' in name:
                backbone_params.append(param)
            elif 'quantum_layer' in name or 'encoder' in name or 'output_proj' in name:
                quantum_params.append(param)
            else:
                head_params.append(param)

        # Quantum params get higher LR
        if args.no_quantum:
            optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': 1e-5},
                {'params': head_params, 'lr': 1e-4}
            ], weight_decay=1e-4)
        else:
            optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': 1e-4},
                {'params': head_params, 'lr': 1e-3},
                {'params': quantum_params, 'lr': 1e-2}
            ], weight_decay=1e-4)

        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val_acc = 0
        patience_counter = 0

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            print(f"Epoch {epoch:2d}/{args.epochs} | Train: {train_acc:.1f}% | Val: {val_acc:.1f}% | F1: {val_f1:.1f}%")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(model.state_dict(), f"{args.output}/fold{fold}_model.pth")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        # Load best and evaluate on test
        model.load_state_dict(torch.load(f"{args.output}/fold{fold}_model.pth"))
        _, test_acc, test_f1 = evaluate(model, test_loader, criterion, device)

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

    print(f"Model: {'PennyLane Quantum' if not args.no_quantum else 'Classical ResNet18'}")
    print(f"Mean Val Accuracy: {np.mean(val_accs):.2f}% ± {np.std(val_accs):.2f}%")
    print(f"Mean Test Accuracy: {np.mean(test_accs):.2f}% ± {np.std(test_accs):.2f}%")
    print(f"Mean Test F1: {np.mean(test_f1s):.2f}% ± {np.std(test_f1s):.2f}%")

    # Save results
    results = {
        'model': 'PennyLane Quantum' if not args.no_quantum else 'Classical',
        'fold_results': fold_results,
        'mean_val_acc': np.mean(val_accs),
        'mean_test_acc': np.mean(test_accs),
        'mean_test_f1': np.mean(test_f1s)
    }

    with open(f"{args.output}/cv_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {args.output}/cv_results.json")


if __name__ == '__main__':
    main()
