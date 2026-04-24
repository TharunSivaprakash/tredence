import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

class PrunableLinear(nn.Module):

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def sparsity(self, threshold: float=0.01) -> float:
        """Fraction of gates currently below threshold (i.e., pruned)."""
        with torch.no_grad():
            g = torch.sigmoid(self.gate_scores)
            return (g < threshold).float().mean().item()

class SelfPruningNet(nn.Module):
    """
    Simple MLP for CIFAR-10 (32×32×3 = 3072-dim input, 10 classes).
    Three hidden layers, all using PrunableLinear.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        self.out = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.out(x)

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of ALL gate values (sum of sigmoid(gate_scores))."""
        total = torch.tensor(0.0)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total = total + torch.sigmoid(module.gate_scores).sum()
        return total

    def overall_sparsity(self, threshold: float=0.01) -> float:
        """Mean fraction of pruned weights across all prunable layers."""
        sparsities = [m.sparsity(threshold) for m in self.modules() if isinstance(m, PrunableLinear)]
        return float(np.mean(sparsities)) if sparsities else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Return a flat numpy array of all gate values (for plotting)."""
        vals = []
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                with torch.no_grad():
                    vals.append(torch.sigmoid(m.gate_scores).cpu().numpy().ravel())
        return np.concatenate(vals) if vals else np.array([])

def get_loaders(batch_size: int=128):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.2435, 0.2616))])
    train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    return (train_loader, test_loader)

def train_one_epoch(model, loader, optimizer, lam, device):
    model.train()
    total_loss = 0.0
    for (images, labels) in loader:
        (images, labels) = (images.to(device), labels.to(device))
        optimizer.zero_grad()
        logits = model(images)
        cls_loss = F.cross_entropy(logits, labels)
        spar_loss = model.sparsity_loss().to(device)
        loss = cls_loss + lam * spar_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    (correct, total) = (0, 0)
    for (images, labels) in loader:
        (images, labels) = (images.to(device), labels.to(device))
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total

def run_experiment(lam: float, epochs: int, device, train_loader, test_loader):
    """Train one model with a given lambda and return (accuracy, sparsity, gates)."""
    print(f"\n{'=' * 55}")
    print(f'  lambda = {lam}   |   epochs = {epochs}')
    print(f"{'=' * 55}")
    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, lam, device)
        scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            acc = evaluate(model, test_loader, device)
            spar = model.overall_sparsity()
            print(f'  Epoch {epoch:>3}/{epochs}  |  loss={loss:.4f}  |  acc={acc * 100:.2f}%  |  sparsity={spar * 100:.1f}%')
    final_acc = evaluate(model, test_loader, device)
    final_spar = model.overall_sparsity()
    gates = model.all_gate_values()
    print(f'\n  Final → acc={final_acc * 100:.2f}%  sparsity={final_spar * 100:.1f}%')
    return (final_acc, final_spar, gates)

def plot_gate_distribution(gates: np.ndarray, lam: float, save_path: str):
    (fig, ax) = plt.subplots(figsize=(8, 4))
    ax.hist(gates, bins=80, color='#2563eb', edgecolor='white', linewidth=0.4)
    ax.set_xlabel('Gate value  (sigmoid output)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'Gate value distribution  –  λ = {lam}', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'  [saved] {save_path}')
if __name__ == '__main__':
    EPOCHS = 30
    LAMBDAS = [1e-05, 0.0001, 0.0005]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    (train_loader, test_loader) = get_loaders(batch_size=128)
    results = {}
    (best_acc, best_lam, best_gates) = (-1, None, None)
    for lam in LAMBDAS:
        (acc, spar, gates) = run_experiment(lam, EPOCHS, device, train_loader, test_loader)
        results[lam] = (acc, spar, gates)
        if acc > best_acc:
            (best_acc, best_lam, best_gates) = (acc, lam, gates)
    print('\n\n' + '=' * 55)
    print(f"{'Lambda':>12} | {'Test Acc (%)':>12} | {'Sparsity (%)':>12}")
    print('-' * 55)
    for (lam, (acc, spar, _)) in sorted(results.items()):
        print(f'{lam:>12.0e} | {acc * 100:>12.2f} | {spar * 100:>12.1f}')
    print('=' * 55)
    os.makedirs('outputs', exist_ok=True)
    plot_gate_distribution(best_gates, best_lam, f'outputs/gate_dist_lambda_{best_lam:.0e}.png')
    print('\nDone.  Results and plot saved to ./outputs/')