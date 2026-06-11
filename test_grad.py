import torch
import sys
import os

sys.path.insert(0, os.path.abspath('src'))
from thermo_classifier.models.hq_cnn import HQCNN, QuantumFeatureLayer
from train_pennylane_quantum import HybridQuantumResNet

def test_gradients():
    model = HybridQuantumResNet(num_classes=3, use_quantum=True, n_qubits=8)
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print(f"Testing on device: {device}")
    model = model.to(device)

    x = torch.randn(2, 3, 224, 224).to(device)
    out = model(x)
    loss = out.sum()
    loss.backward()

    # Check gradients
    no_grad = []
    zero_grad = []
    for name, param in model.named_parameters():
        if param.grad is None:
            no_grad.append(name)
        elif param.grad.abs().sum() == 0:
            zero_grad.append(name)

    if no_grad:
        print(f"NO GRAD: {no_grad}")
    if zero_grad:
        print(f"ZERO GRAD: {zero_grad}")
    
    if not no_grad and not zero_grad:
        print("Gradients are flowing correctly to all parameters.")
        
test_gradients()
