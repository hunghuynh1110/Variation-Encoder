# Params
DATA_ROOT = "/home/groups/comp3710/OASIS"  # change to your path
IMG_SIZE = 128
BATCH_SIZE = 64
NUM_WORKERS = 4
SPLIT = "validate"  # one of: "train", "validate", "test"
CKPT = "ckpts/unet_best.pt"
OUT_DIR = "figs"
NUM_QUAL = 24  # images to show in qualitative grid
EVAL_MAX_BATCHES = 3  # limit number of batches for quick demo; set None for full run

# Imports & setup (inference only)
import os, csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from torchvision.utils import save_image as tv_save_image
from dataset import SegmentationDataset

import matplotlib
matplotlib.use("Agg")  # save to files
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

os.makedirs(OUT_DIR, exist_ok=True)

# Model definition (minimal UNet matching training)
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.d1 = DoubleConv(1, 64)
        self.d2 = DoubleConv(64, 128)
        self.d3 = DoubleConv(128, 256)
        self.d4 = DoubleConv(256, 512)
        self.bottom = DoubleConv(512, 1024)
        self.u4 = DoubleConv(1024+512, 512)
        self.u3 = DoubleConv(512+256, 256)
        self.u2 = DoubleConv(256+128, 128)
        self.u1 = DoubleConv(128+64, 64)
        self.out = nn.Conv2d(64, n_classes, 1)
    def forward(self, x):
        c1 = self.d1(x); p1 = F.max_pool2d(c1, 2)
        c2 = self.d2(p1); p2 = F.max_pool2d(c2, 2)
        c3 = self.d3(p2); p3 = F.max_pool2d(c3, 2)
        c4 = self.d4(p3); p4 = F.max_pool2d(c4, 2)
        cb = self.bottom(p4)
        u4 = F.interpolate(cb, scale_factor=2, mode="bilinear", align_corners=True)
        u4 = self.u4(torch.cat([u4, c4], dim=1))
        u3 = F.interpolate(u4, scale_factor=2, mode="bilinear", align_corners=True)
        u3 = self.u3(torch.cat([u3, c3], dim=1))
        u2 = F.interpolate(u3, scale_factor=2, mode="bilinear", align_corners=True)
        u2 = self.u2(torch.cat([u2, c2], dim=1))
        u1 = F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=True)
        u1 = self.u1(torch.cat([u1, c1], dim=1))
        return self.out(u1)

# Metrics & helpers
@torch.no_grad()
def dice_per_class(logits: torch.Tensor, target_onehot: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    pred_idx = probs.argmax(dim=1, keepdim=True)
    pred_onehot = torch.zeros_like(probs).scatter_(1, pred_idx, 1)
    dims = (0, 2, 3)
    intersect = (pred_onehot * target_onehot).sum(dim=dims)
    pred_area = pred_onehot.sum(dim=dims)
    tgt_area = target_onehot.sum(dim=dims)
    dice_c = (2 * intersect + eps) / (pred_area + tgt_area + eps)
    return dice_c


def load_history(history_csv):
    if not os.path.exists(history_csv):
        return None
    epochs, tr, va, md, lrs, per_class = [], [], [], [], [], {}
    with open(history_csv, "r") as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            return None
        cls_keys = [k for k in r.fieldnames if k.startswith("dsc_c")]
        for k in cls_keys:
            per_class[k] = []
        for row in r:
            epochs.append(int(row["epoch"]))
            tr.append(float(row["train_loss"]))
            va.append(float(row["val_loss"]))
            md.append(float(row["mean_dsc"]))
            lrs.append(float(row.get("lr", 0.0)))
            for k in per_class:
                per_class[k].append(float(row[k]))
    return {
        "epoch": np.array(epochs),
        "train_loss": np.array(tr),
        "val_loss": np.array(va),
        "mean_dsc": np.array(md),
        "lr": np.array(lrs),
        "per_class": per_class,
    }


def plot_history(history, out_dir):
    if history is None:
        print("[note] No history.csv found; skipping training curves.")
        return
    ep = history["epoch"]
    plt.figure(figsize=(6.5, 4.5))
    plt.plot(ep, history["train_loss"], label="train loss")
    plt.plot(ep, history["val_loss"], label="val loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("Loss vs Epoch")
    plt.grid(True, alpha=0.3); plt.legend()
    plt.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=200, bbox_inches="tight"); plt.close()

    plt.figure(figsize=(6.5, 4.5))
    plt.plot(ep, history["mean_dsc"], label="mean DSC")
    plt.xlabel("epoch"); plt.ylabel("DSC (↑)"); plt.title("Mean Dice vs Epoch")
    plt.grid(True, alpha=0.3); plt.legend()
    plt.savefig(os.path.join(out_dir, "dsc_mean_curve.png"), dpi=200, bbox_inches="tight"); plt.close()

    if history["per_class"]:
        plt.figure(figsize=(6.5, 4.5))
        for k, v in history["per_class"].items():
            cls_id = int(k.split("c")[-1])
            plt.plot(ep, v, label=f"class {cls_id}")
        plt.xlabel("epoch"); plt.ylabel("DSC (↑)"); plt.title("Per-class Dice vs Epoch")
        plt.grid(True, alpha=0.3); plt.legend(ncol=min(4, len(history["per_class"])) )
        plt.savefig(os.path.join(out_dir, "dsc_per_class.png"), dpi=200, bbox_inches="tight"); plt.close()

    if np.any(history["lr"]):
        plt.figure(figsize=(6.5, 4.5))
        plt.plot(ep, history["lr"]) 
        plt.xlabel("epoch"); plt.ylabel("learning rate"); plt.title("LR vs Epoch")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(out_dir, "lr_curve.png"), dpi=200, bbox_inches="tight"); plt.close()

# Run inference-only demo
# 1) DataLoader
val_ds = SegmentationDataset(DATA_ROOT, SPLIT, IMG_SIZE)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(device=="cuda"))

# 2) Infer classes and build model
xb0, yb0 = next(iter(val_dl))
n_classes = yb0.shape[1]
model = UNet(n_classes).to(device).eval()

# 3) Load checkpoint
state = torch.load(CKPT, map_location=device)
model.load_state_dict(state)

# 4) Evaluate (limited batches for speed)
per_class_sum = torch.zeros(n_classes, device=device)
count_imgs = 0
ce = nn.CrossEntropyLoss(reduction="mean")
losses = []

qual_inputs, qual_preds, qual_gts = [], [], []

with torch.no_grad():
    for bidx, (xb, yb) in enumerate(val_dl):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        dpc = dice_per_class(logits, yb)
        per_class_sum += dpc * xb.size(0)
        loss = (1.0 - dpc.mean()).item() + ce(logits, yb.argmax(1)).item()
        losses.append(loss)
        count_imgs += xb.size(0)

        if len(qual_inputs) < NUM_QUAL:
            pred_idx = logits.softmax(dim=1).argmax(dim=1, keepdim=True).float()
            gt_idx = yb.argmax(dim=1, keepdim=True).float()
            for i in range(min(xb.size(0), NUM_QUAL - len(qual_inputs))):
                qual_inputs.append(xb[i:i+1].detach().cpu())
                qual_preds.append(pred_idx[i:i+1].detach().cpu())
                qual_gts.append(gt_idx[i:i+1].detach().cpu())

        if EVAL_MAX_BATCHES is not None and (bidx + 1) >= EVAL_MAX_BATCHES:
            break

mean_dpc = (per_class_sum / max(1, count_imgs)).detach().cpu().numpy().tolist()
mean_dsc = float(np.mean(mean_dpc)) if len(mean_dpc) else 0.0
mean_loss = float(np.mean(losses)) if losses else 0.0

print({"mean_dsc": mean_dsc, "mean_loss_proxy": mean_loss, "per_class": mean_dpc})

# 5) Save qualitative grid
if qual_inputs:
    x_cat = torch.cat(qual_inputs, dim=0)
    p_cat = torch.cat(qual_preds, dim=0)
    g_cat = torch.cat(qual_gts, dim=0)
    x_norm = (x_cat - x_cat.min()) / (x_cat.max() - x_cat.min() + 1e-8)
    grid = make_grid(torch.cat([x_norm, p_cat, g_cat], dim=0), nrow=min(8, NUM_QUAL), padding=2)
    tv_save_image(grid, os.path.join(OUT_DIR, f"demo_qual_{SPLIT}.png"))

# 6) Per-class Dice bar plot
import matplotlib.pyplot as plt
plt.figure(figsize=(6.5, 4.2))
cls_ids = list(range(len(mean_dpc)))
plt.bar(cls_ids, mean_dpc, color="#4C78A8")
plt.ylim(0, 1)
plt.xlabel("class id"); plt.ylabel("Dice (↑)"); plt.title(f"Per-class Dice — {SPLIT}")
for i, v in enumerate(mean_dpc):
    plt.text(i, min(0.98, v + 0.02), f"{v:.2f}", ha="center", va="bottom", fontsize=8)
plt.grid(True, axis="y", alpha=0.3)
plt.savefig(os.path.join(OUT_DIR, f"demo_dice_bar_{SPLIT}.png"), dpi=200, bbox_inches="tight"); plt.close()

# 7) Optional: plot history if exists
history = load_history(os.path.join(os.path.dirname(CKPT) or ".", "history.csv"))
plot_history(history, OUT_DIR)

# 8) Display in-notebook previews (if running interactively)
from IPython.display import Image, display
for fn in [
    f"demo_qual_{SPLIT}.png",
    f"demo_dice_bar_{SPLIT}.png",
    "loss_curves.png",
    "dsc_mean_curve.png",
    "dsc_per_class.png",
    "lr_curve.png",
]:
    p = os.path.join(OUT_DIR, fn)
    if os.path.exists(p):
        display(Image(filename=p))


