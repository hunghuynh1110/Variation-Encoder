# plot_latent.py (colored)
import os, re, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from dataset import PngSlices
from train_vae import VAE, DATA_ROOT, IMG_SIZE, NUM_WORKERS, Z_DIM, OUT_FIGS_DIR as OUTDIR
from sklearn.decomposition import PCA

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT   = os.environ.get("CKPT", "ckpts/vae_best.pt")
os.makedirs(OUTDIR, exist_ok=True)

# 1) Load model
model = VAE(z_dim=Z_DIM).to(DEVICE).eval()
state = torch.load(CKPT, map_location=DEVICE)
model.load_state_dict(state)

# 2) Build a val split
ds = PngSlices(DATA_ROOT, IMG_SIZE)
n_val = max(32, int(0.1*len(ds)))
_, val_ds = random_split(ds, [len(ds)-n_val, n_val])
val_dl = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=NUM_WORKERS)

# Helper: try to pull original file paths for just the validation indices
# Assumes PngSlices has an attribute 'files' aligned with indices
val_indices = val_ds.indices if hasattr(val_ds, "indices") else list(range(len(val_ds)))  # random_split stores .indices
all_files   = getattr(val_ds.dataset, "files", None)

def parse_labels_from_path(p):
    """
    Try a few common patterns; return (subject_id, slice_idx) as strings/ints.
    Adjust the regex to your actual filenames by printing a few paths first.
    """
    fname = os.path.basename(p)
    # pattern A: sub-123_slice-045.png
    m = re.search(r"sub[-_]?(\d+).*slice[-_]?(\d+)", fname, re.IGNORECASE)
    if m:
        return f"sub{m.group(1)}", int(m.group(2))
    # pattern B: OASIS-xxxx_..._s###.png
    m = re.search(r"(OASIS[-_]\d+).*?slice[-_]?(\d+)", fname, re.IGNORECASE)
    if m:
        return m.group(1), int(m.group(2))
    # fallback: use parent dir as subject, numeric chunk in filename as slice
    subj = os.path.basename(os.path.dirname(p))
    mm   = re.findall(r"\d+", fname)
    slc  = int(mm[-1]) if mm else -1
    return subj, slc

subjects, slices = [], []
if all_files is not None:
    for idx in val_indices:
        subj, slc = parse_labels_from_path(all_files[idx])
        subjects.append(subj)
        slices.append(slc)
else:
    # If dataset doesn't expose file paths, fall back to simple indexing
    subjects = [f"id{i}" for i in range(len(val_indices))]
    slices   = list(range(len(val_indices)))

# 3) Encode all val images to get mu (2D)
mus = []
with torch.no_grad():
    for xb in val_dl:
        xb = xb.to(DEVICE)
        mu, logvar = model.enc(xb)
        mus.append(mu.detach().cpu())
mus = torch.cat(mus, dim=0).numpy()

use_pca = (mus.shape[1] > 2)
if use_pca:
    print("[note] z_dim > 2 — projecting μ to 2D with PCA for plotting.")

mus2 = mus if not use_pca else PCA(n_components=2).fit_transform(mus)
label_x, label_y = ("μ1", "μ2") if not use_pca else ("PC1 (μ)", "PC2 (μ)")

# Make sure labels length matches mus length (random_split keeps order)
subjects = subjects[:len(mus)]
slices   = slices[:len(mus)]

# --- Choose a coloring: by subject OR by slice index ---
# A) Color by subject (too many subjects => many colors; we’ll map to small palette)
unique_subj = sorted(set(subjects))
subj_to_int = {s:i for i,s in enumerate(unique_subj)}
color_subj  = [subj_to_int[s] for s in subjects]

plt.figure(figsize=(6.5,6))
sc = plt.scatter(mus2[:,0], mus2[:,1], c=color_subj, s=8, cmap="tab20", alpha=0.7)
plt.xlabel(label_x); plt.ylabel(label_y); plt.title("VAE Latent Space (μ) — colored by subject")
plt.grid(True, alpha=0.2)
cb = plt.colorbar(sc, ticks=range(min(len(unique_subj), 20)))
cb.set_label("subject (mapped)")
plt.savefig(os.path.join(OUTDIR, "latent_scatter_by_subject.png"), dpi=200, bbox_inches="tight")
plt.close()

# B) Color by slice index (continuous colormap)
plt.figure(figsize=(6.5,6))
sc = plt.scatter(mus2[:,0], mus2[:,1], c=slices, s=8, cmap="viridis", alpha=0.7)
plt.xlabel(label_x); plt.ylabel(label_y); plt.title("VAE Latent Space (μ) — colored by slice index")
plt.grid(True, alpha=0.2)
cb = plt.colorbar(sc); cb.set_label("slice idx")
plt.savefig(os.path.join(OUTDIR, "latent_scatter_by_slice.png"), dpi=200, bbox_inches="tight")
print(f"Saved: {os.path.join(OUTDIR,'latent_scatter_by_subject.png')} and {os.path.join(OUTDIR,'latent_scatter_by_slice.png')}")