import os, torch
from torchvision.utils import save_image, make_grid
from dataset import PngSlices
from train_vae import VAE, Z_DIM  # uses the class you defined

z_dim = Z_DIM


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = os.environ.get("CKPT", "ckpts/vae_best.pt")
OUTDIR = "figs"; os.makedirs(OUTDIR, exist_ok=True)

# ---- Load model ----
model = VAE(z_dim)   # match what you used during training!
model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
model = model.to(DEVICE).eval()

# ---- Load a few images from the whole dataset ----
DATA_ROOT = "/home/groups/comp3710/OASIS"
ds = PngSlices(DATA_ROOT, 128)
val_dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
x = next(iter(val_dl)).to(DEVICE)

# ---- Interpolation ----
with torch.no_grad():
    mu1, logv1 = model.enc(x[0:1])
    mu2, logv2 = model.enc(x[1:2])
    z1, z2 = mu1, mu2
    zs = [(1-t)*z1 + t*z2 for t in torch.linspace(0,1,11,device=DEVICE)]
    x_interp = torch.sigmoid(model.dec(torch.cat(zs,0))).cpu()
    save_image(make_grid(x_interp, nrow=11, normalize=True, value_range=(0,1)),
               os.path.join(OUTDIR, "interp.png"))

# ---- Random samples ----
with torch.no_grad():
    z = torch.randn(16, z_dim, device=DEVICE)   
    x_samples = torch.sigmoid(model.dec(z)).cpu()
    save_image(make_grid(x_samples, nrow=8, normalize=True),
               os.path.join(OUTDIR, "samples.png"))