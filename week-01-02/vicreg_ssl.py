"""
VICReg self-supervised learning experiment.
Task 3 — Week 1-2: train the ViT encoder without labels using VICReg,
then probe the frozen embeddings with a linear classifier.

Run:
    python vicreg_ssl.py                  # train SSL + linear probe
    python vicreg_ssl.py --probe-only     # skip SSL, just probe a random encoder
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np

from vit_encoder import ViT, get_cifar10_loaders


# ── VICReg Loss ───────────────────────────────────────────────────────────────

def vicreg_loss(z1, z2, lam=25.0, mu=25.0, nu=1.0):
    """
    VICReg: Variance–Invariance–Covariance Regularization.
    Bardes, Ponce, LeCun (2022), Algorithm 1.

    z1, z2: (B, D) projected embeddings from two views.

    Three terms, each with a clear failure mode if removed:
      - Invariance (lam): MSE between views. Without this the two views
        can encode unrelated information.
      - Variance (mu):  hinge on per-dim std >= 1. Without this, some
        embedding dimensions collapse to a constant (partial collapse).
      - Covariance (nu): off-diagonal covariance -> 0. Without this,
        dimensions become redundant (the encoder wastes capacity encoding
        the same information multiple times).
    """
    B, D = z1.shape

    # Invariance: MSE between the two views
    inv = F.mse_loss(z1, z2)

    # Variance: hinge loss — each dimension should have std >= 1
    def var_loss(z):
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        return torch.mean(F.relu(1.0 - std))

    var = var_loss(z1) + var_loss(z2)

    # Covariance: off-diagonal terms of the (D x D) covariance matrix
    def cov_loss(z):
        z = z - z.mean(dim=0)
        cov = (z.T @ z) / (B - 1)
        off_diag = cov.pow(2)
        off_diag.fill_diagonal_(0.0)
        return off_diag.sum() / D

    cov = cov_loss(z1) + cov_loss(z2)

    return lam * inv + mu * var + nu * cov, {
        "inv": inv.item(),
        "var": var.item(),
        "cov": cov.item(),
    }


# ── Projector ─────────────────────────────────────────────────────────────────

class Projector(nn.Module):
    """3-layer MLP projector, same architecture as the VICReg paper."""
    def __init__(self, in_dim=192, proj_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x):
        return self.net(x)


# ── Two-View Augmentation ─────────────────────────────────────────────────────

class TwoViewTransform:
    """Returns two independently augmented views of the same image."""
    def __init__(self):
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.2, 0.1),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                  (0.2470, 0.2435, 0.2616)),
        ])

    def __call__(self, x):
        return self.tf(x), self.tf(x)


# ── SSL Training ──────────────────────────────────────────────────────────────

def train_ssl(encoder, projector, loader, optimizer, device, epoch):
    encoder.train()
    projector.train()
    total_loss = 0.0
    for (x1, x2), _ in loader:
        x1, x2 = x1.to(device), x2.to(device)

        z1 = projector(encoder.forward_features(x1))
        z2 = projector(encoder.forward_features(x2))

        loss, _ = vicreg_loss(z1, z2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"[SSL epoch {epoch:3d}] loss = {total_loss / len(loader):.4f}")


# ── Ablation helpers ──────────────────────────────────────────────────────────

def train_ssl_ablation(encoder, projector, loader, optimizer, device,
                       epochs=50, mu=25.0, proj_layers=3):
    """
    Run SSL with modified settings for ablations:
      mu=0   → drop variance term (expect collapse)
      proj_layers=1 → weaker projector (expect degraded probe accuracy)
    """
    for epoch in range(1, epochs + 1):
        encoder.train(); projector.train()
        for (x1, x2), _ in loader:
            x1, x2 = x1.to(device), x2.to(device)
            z1 = projector(encoder.forward_features(x1))
            z2 = projector(encoder.forward_features(x2))
            loss, _ = vicreg_loss(z1, z2, mu=mu)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()


# ── Linear Probe ──────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_features(encoder, loader, device):
    encoder.eval()
    feats, labels = [], []
    for imgs, lbls in loader:
        feats.append(encoder.forward_features(imgs.to(device)).cpu())
        labels.append(lbls)
    return torch.cat(feats), torch.cat(labels)


def linear_probe(encoder, train_loader, test_loader, device, epochs=20):
    """Freeze the encoder and train a single linear layer on top."""
    X_train, y_train = extract_features(encoder, train_loader, device)
    X_test,  y_test  = extract_features(encoder, test_loader,  device)

    dim = X_train.shape[1]
    clf = nn.Linear(dim, 10).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)

    ds = torch.utils.data.TensorDataset(X_train, y_train)
    dl = DataLoader(ds, batch_size=256, shuffle=True)

    for _ in range(epochs):
        clf.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(clf(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()

    clf.eval()
    with torch.no_grad():
        X_test, y_test = X_test.to(device), y_test.to(device)
        acc = (clf(X_test).argmax(1) == y_test).float().mean().item()
    return acc


# ── Singular value spread ─────────────────────────────────────────────────────

@torch.no_grad()
def embedding_rank(encoder, loader, device, n_samples=1000):
    """
    Compute the singular values of the (n_samples x D) embedding matrix.
    A healthy SSL run should show spread singular values, not a spike at dim 0.
    """
    encoder.eval()
    feats = []
    for imgs, _ in loader:
        feats.append(encoder.forward_features(imgs.to(device)).cpu())
        if sum(f.shape[0] for f in feats) >= n_samples:
            break
    Z = torch.cat(feats)[:n_samples]
    Z = Z - Z.mean(0)
    _, S, _ = torch.linalg.svd(Z, full_matrices=False)
    return S.numpy()


# ── Main ──────────────────────────────────────────────────────────────────────

def main(probe_only=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Standard loaders for linear probe evaluation
    train_loader, test_loader = get_cifar10_loaders(batch_size=256)

    # Two-view loader for SSL training
    ssl_dataset = __import__("torchvision").datasets.CIFAR10(
        "data/", train=True, download=True, transform=TwoViewTransform()
    )
    ssl_loader = DataLoader(ssl_dataset, batch_size=256, shuffle=True,
                            num_workers=4, pin_memory=True, drop_last=True)

    encoder  = ViT(embed_dim=192, depth=6, num_heads=6, drop_rate=0.0).to(device)
    projector = Projector(in_dim=192, proj_dim=512).to(device)

    if not probe_only:
        optimizer = torch.optim.AdamW(
            list(encoder.parameters()) + list(projector.parameters()),
            lr=3e-4, weight_decay=1e-4
        )

        print("=== SSL Training (VICReg) ===")
        for epoch in range(1, 101):
            train_ssl(encoder, projector, ssl_loader, optimizer, device, epoch)

        torch.save(encoder.state_dict(), "vit_ssl.pt")
        print("Saved vit_ssl.pt")

    print("\n=== Linear Probe ===")
    acc = linear_probe(encoder, train_loader, test_loader, device)
    print(f"Linear probe accuracy: {acc:.4f}")

    # Baseline: random encoder
    random_enc = ViT(embed_dim=192, depth=6, num_heads=6, drop_rate=0.0).to(device)
    baseline = linear_probe(random_enc, train_loader, test_loader, device)
    print(f"Random encoder baseline: {baseline:.4f}")

    print("\n=== Singular Value Spread ===")
    S = embedding_rank(encoder, test_loader, device)
    print(f"Top-5 singular values: {S[:5]}")
    print(f"Ratio s1/s10: {S[0]/S[9]:.2f}  (lower = more isotropic)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    main(probe_only=args.probe_only)
