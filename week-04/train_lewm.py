"""
LeWM replication — Week 4.
Sets up the le-wm codebase, downloads the Push-T dataset from HuggingFace,
runs training, and saves checkpoints.

Usage:
    python train_lewm.py
    python train_lewm.py --epochs 200 --batch-size 256

Requires:
    pip install le-wm datasets huggingface_hub
    (or: git clone https://github.com/lucas-maes/le-wm && pip install -e le-wm/)
"""

import argparse
import os
import torch
from pathlib import Path


# ── Dataset ───────────────────────────────────────────────────────────────────

def download_pusht(data_dir="data/pusht"):
    """
    Download the Push-T HDF5 dataset from HuggingFace.

    Fix applied: the upstream repo expects keys 'observations/image' and
    'actions', but the HuggingFace files use 'obs/image' and 'action'.
    The wrapper below normalises the key names.
    """
    from huggingface_hub import hf_hub_download
    import h5py

    os.makedirs(data_dir, exist_ok=True)
    path = hf_hub_download(
        repo_id="lerobot/pusht",
        filename="pusht_cchi_v7_replay.zarr.zip",
        repo_type="dataset",
        local_dir=data_dir,
    )
    print(f"Downloaded dataset to {path}")
    return path


class PushTDataset(torch.utils.data.Dataset):
    """
    Push-T HDF5 dataset wrapper.

    Returns (obs_t, action_t, obs_t1) triples — consecutive observation,
    action, and next observation from expert demonstrations.
    """
    def __init__(self, hdf5_path, img_size=64):
        import h5py
        import numpy as np
        from torchvision import transforms

        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((img_size, img_size), antialias=True),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

        with h5py.File(hdf5_path, "r") as f:
            # Normalise key differences between HF upload and reference code
            img_key    = "obs/image"    if "obs"     in f else "observations/image"
            action_key = "action"       if "action"  in f else "actions"

            self.images  = np.array(f[img_key])       # (N, H, W, 3)
            self.actions = np.array(f[action_key])    # (N, 2)

        # Build (t, t+1) index pairs — skip last frame of each episode.
        # Assumes contiguous episodes; adjust if your HDF5 has episode lengths.
        self.pairs = [(i, i + 1) for i in range(len(self.images) - 1)]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        t, t1 = self.pairs[idx]
        obs    = self.tf(self.images[t])
        obs_t1 = self.tf(self.images[t1])
        act    = torch.tensor(self.actions[t], dtype=torch.float32)
        return obs, act, obs_t1


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for obs, act, obs_t1 in loader:
        obs    = obs.to(device)
        act    = act.to(device)
        obs_t1 = obs_t1.to(device)

        loss = model.compute_loss(obs, act, obs_t1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Import after install
    try:
        from lewm import LeWM
    except ImportError:
        raise ImportError(
            "Install le-wm first:\n"
            "  git clone https://github.com/lucas-maes/le-wm\n"
            "  pip install -e le-wm/"
        )

    model = LeWM(
        img_size=64,
        patch_size=8,
        embed_dim=256,
        depth=4,
        num_heads=4,
        action_dim=2,
        sigreg_weight=0.1,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"LeWM parameters: {n_params:,}")

    dataset = PushTDataset(args.data, img_size=64)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, device)
        scheduler.step()
        print(f"Epoch {epoch:3d}/{args.epochs} | loss {loss:.5f}")

        if epoch % 20 == 0:
            path = ckpt_dir / f"lewm_epoch{epoch:04d}.pt"
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "opt": optimizer.state_dict()}, path)
            print(f"  → saved {path}")

    torch.save(model.state_dict(), "lewm_final.pt")
    print("Training complete. Saved lewm_final.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",       default="data/pusht/pusht.hdf5")
    ap.add_argument("--epochs",     type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    main(ap.parse_args())
