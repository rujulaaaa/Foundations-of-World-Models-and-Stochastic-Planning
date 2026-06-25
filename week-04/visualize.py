"""
Week 4 visualizations: decoded dream rollouts and t-SNE of the LeWM latent space.

Usage:
    python visualize.py --ckpt lewm_final.pt --data data/pusht/pusht.hdf5
"""

import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path


@torch.no_grad()
def dream_rollout(model, obs0, actions, device, steps=15):
    """
    Autoregressively unroll the LeWM predictor for `steps` steps.
    Returns decoded frames as uint8 numpy arrays.
    """
    model.eval()
    obs0 = obs0.unsqueeze(0).to(device)   # (1, C, H, W)
    z = model.encode(obs0)                # (1, D)

    frames = [model.decode(z).squeeze(0).cpu()]
    for t in range(steps):
        a = actions[t].unsqueeze(0).to(device)
        z = model.predict(z, a)
        frames.append(model.decode(z).squeeze(0).cpu())

    # Convert from [-1, 1] to [0, 255]
    frames = [(f.permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0, 1) for f in frames]
    return frames


def plot_rollout(frames, save_path="rollout.png"):
    n = len(frames)
    fig, axes = plt.subplots(2, n // 2, figsize=(n * 1.5, 4))
    for i, (ax, frame) in enumerate(zip(axes.flat, frames)):
        ax.imshow(frame)
        ax.set_title(f"t={i}", fontsize=8)
        ax.axis("off")
    fig.suptitle("LeWM decoded dream rollout", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved {save_path}")
    plt.close()


@torch.no_grad()
def extract_latents(model, loader, device, n=2000):
    """Encode observations from the dataset and return (latents, pseudo-labels)."""
    model.eval()
    zs, labels = [], []
    for obs, act, obs_t1 in loader:
        z = model.encode(obs.to(device)).cpu()
        zs.append(z)
        # Pseudo-label: discretise the y-coordinate of the action as a proxy
        # for task phase (approach=0, contact=1, push=2). Used only for colouring.
        phase = (act[:, 1] > 0.3).long() + (act[:, 1] > 0.7).long()
        labels.append(phase)
        if sum(z.shape[0] for z in zs) >= n:
            break
    return torch.cat(zs)[:n], torch.cat(labels)[:n]


def plot_tsne(model, loader, device, save_path="latent_tsne.png"):
    from sklearn.manifold import TSNE

    zs, labels = extract_latents(model, loader, device)
    Z2d = TSNE(n_components=2, perplexity=40, random_state=42).fit_transform(
        zs.numpy()
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    phase_names = ["approach", "contact", "push"]
    for phase in range(3):
        mask = labels == phase
        ax.scatter(Z2d[mask, 0], Z2d[mask, 1],
                   c=colors[phase], label=phase_names[phase],
                   s=8, alpha=0.7, linewidths=0)
    ax.legend(title="task phase", fontsize=9)
    ax.set_title("t-SNE of LeWM latent space (Push-T)", fontsize=12, fontweight="bold")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.axis("equal")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved {save_path}")
    plt.close()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        from lewm import LeWM
    except ImportError:
        raise ImportError("Install le-wm first (see train_lewm.py).")

    from train_lewm import PushTDataset

    model = LeWM(img_size=64, patch_size=8, embed_dim=256,
                 depth=4, num_heads=4, action_dim=2).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    print(f"Loaded checkpoint: {args.ckpt}")

    dataset = PushTDataset(args.data, img_size=64)
    loader  = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)

    # Dream rollout from a random episode start
    obs0, acts, _ = dataset[0]
    action_seq = torch.stack([dataset[i][1] for i in range(15)])
    frames = dream_rollout(model, obs0, action_seq, device, steps=15)
    plot_rollout(frames, save_path="rollout.png")

    # t-SNE
    plot_tsne(model, loader, device, save_path="latent_tsne.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lewm_final.pt")
    ap.add_argument("--data", default="data/pusht/pusht.hdf5")
    main(ap.parse_args())
