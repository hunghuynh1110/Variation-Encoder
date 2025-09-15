import os, glob, numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

class PngSlices(Dataset):
    def __init__(self, root: str, size: int = 128):
        self.files = sorted(glob.glob(os.path.join(root, "*.png")))
        if not self.files:
            raise FileNotFoundError(f"no .png files in {root}")
        self.size = size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x = Image.open(self.files[i]).convert("L").resize((self.size, self.size))
        x = np.asarray(x, dtype="float32") / 255.0
        return torch.from_numpy(x).unsqueeze(0)  # shape (1, H, W)