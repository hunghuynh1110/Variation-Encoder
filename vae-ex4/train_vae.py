# =========================
# Config (edit here)
# =========================
DATA_ROOT      = "/home/groups/comp3710/OASIS"  # PNGs in train/validate/test subfolders
IMG_SIZE       = 128
Z_DIM          = 16
BATCH_SIZE     = 64
EPOCHS         = 100
LR             = 1e-3
WEIGHT_DECAY   = 1e-4
NUM_WORKERS    = 4
PATIENCE       = 10
OUT_FIGS_DIR   = "figs"
OUT_CKPTS_DIR  = "ckpts"
SEED           = 0
USE_CUDA_BENCH = True  # can set False on unstable runs
# =========================

import os, torch, random
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image, make_grid
from dataset import PngSlices

# Reproducibility
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

# Device & backend
device = "cuda" if torch.cuda.is_available() else "cpu"
if USE_CUDA_BENCH:
    torch.backends.cudnn.benchmark = True
print("device:", device)

# ---------------------------
# Model
# ---------------------------
class Encoder(nn.Module):
    def __init__(self, z_dim: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(64,128, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(128,256,3, 2, 1), nn.ReLU(True),
        )
        self.mu     = nn.Linear(256*8*8, z_dim)
        self.logvar = nn.Linear(256*8*8, z_dim)

    def forward(self, x):
        h = self.body(x).flatten(1)
        return self.mu(h), self.logvar(h)

class Decoder(nn.Module):
    def __init__(self, z_dim: int):
        super().__init__()
        self.fc = nn.Linear(z_dim, 256*8*8)
        self.body = nn.Sequential(
            nn.ConvTranspose2d(256,128,4,2,1), nn.ReLU(True),
            nn.ConvTranspose2d(128,64, 4,2,1), nn.ReLU(True),
            nn.ConvTranspose2d(64,32, 4,2,1), nn.ReLU(True),
            nn.ConvTranspose2d(32,16, 4,2,1), nn.ReLU(True),
            nn.Conv2d(16,1,3,1,1), nn.Sigmoid()
        )

    def forward(self, z):
        h = self.fc(z).view(-1,256,8,8)
        return self.body(h)

class VAE(nn.Module):
    def __init__(self, z_dim: int):
        super().__init__()
        self.enc, self.dec = Encoder(z_dim), Decoder(z_dim)

    def reparam(self, mu, logvar):
        std = (0.5*logvar).exp()
        eps = torch.randn_like(std)
        return mu + eps*std

    def forward(self, x):
        mu, logvar = self.enc(x)
        z = self.reparam(mu, logvar)
        xhat = self.dec(z)
        return xhat, mu, logvar

def vae_loss(x, xhat, mu, logvar):
    bce = nn.functional.binary_cross_entropy(xhat, x, reduction="sum")
    kl  = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return bce + kl

# ---------------------------
# Train / Val
# ---------------------------
def main():
    ds = PngSlices(DATA_ROOT, IMG_SIZE)
    n_val = max(32, int(0.1 * len(ds)))
    train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val])

    train_dl = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
    )
    val_dl = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    model = VAE(Z_DIM).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    os.makedirs(OUT_FIGS_DIR, exist_ok=True)
    os.makedirs(OUT_CKPTS_DIR, exist_ok=True)

    best = float("inf"); bad = 0

    def save_recon(ep, x, xhat, n=8):
        grid = make_grid(torch.cat([x[:n], xhat[:n]], 0), nrow=n)
        save_image(grid, os.path.join(OUT_FIGS_DIR, f"recon_e{ep:03d}.png"))

    for ep in range(1, EPOCHS + 1):
        # Train
        model.train(); run = 0.0
        for x in train_dl:
            x = x.to(device)
            opt.zero_grad(set_to_none=True)
            xhat, mu, logvar = model(x)
            loss = vae_loss(x, xhat, mu, logvar)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item()

        # Val
        model.eval(); v = 0.0
        with torch.no_grad():
            for x in val_dl:
                x = x.to(device)
                xhat, mu, logvar = model(x)
                v += vae_loss(x, xhat, mu, logvar).item()
        v /= max(1, len(val_ds))
        print(f"epoch {ep}: train_sum={run:.0f}  val_per_sample={v:.6f}")

        if ep == 1 or ep % 10 == 0:
            with torch.no_grad():
                xb = next(iter(val_dl))[:8].to(device)
                xh, *_ = model(xb)
                save_recon(ep, xb, xh)

        if v < best:
            best = v; bad = 0
            torch.save(model.state_dict(), os.path.join(OUT_CKPTS_DIR, "vae_best.pt"))
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stop"); break

if __name__ == "__main__":
    main()