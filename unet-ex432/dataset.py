import os, glob, numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

class PngSlices(Dataset):
    def __init__(self, root: str, size: int = 128):
        # NOTE: **recursive** so you can give it /home/groups/comp3710/OASIS
        self.files = sorted(glob.glob(os.path.join(root, "**", "*.png"), recursive=True))
        if not self.files:
            raise FileNotFoundError(f"no .png files under {root}")
        self.size = size
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        x = Image.open(self.files[i]).convert("L").resize((self.size, self.size))
        x = np.asarray(x, dtype="float32") / 255.0
        return torch.from_numpy(x).unsqueeze(0)  # (1,H,W)


import os, glob, numpy as np, torch
import torch.nn.functional as F
from PIL import Image

SPLIT_MAP = {
    "train":    ("keras_png_slices_train",    "keras_png_slices_seg_train"),
    "validate": ("keras_png_slices_validate", "keras_png_slices_seg_validate"),
    "val":      ("keras_png_slices_validate", "keras_png_slices_seg_validate"),
    "test":     ("keras_png_slices_test",     "keras_png_slices_seg_test"),
}

def _paths_for_split(root: str, split: str):
    split = split.lower()
    if split not in SPLIT_MAP:
        raise ValueError(f"Unknown split {split}, choose from {list(SPLIT_MAP)}")
    img_dir, msk_dir = SPLIT_MAP[split]
    return os.path.join(root, img_dir), os.path.join(root, msk_dir)

class SegmentationDataset(torch.utils.data.Dataset):
    """
    Pairs OASIS PNG images with segmentation masks by filename.
    Returns:
      x: (1,H,W) float32 in [0,1]
      y: (C,H,W) float32 one-hot (C = num_classes)
    """
    def __init__(self, root: str, split: str, img_size: int, num_classes: int | None = None):
        self.img_dir, self.msk_dir = _paths_for_split(root, split)
        self.img_size = int(img_size)

        self.img_files = sorted(glob.glob(os.path.join(self.img_dir, "*.png")))
        if not self.img_files:
            raise RuntimeError(f"No PNGs found in {self.img_dir}")

                # Build mask paths by replacing the 'case_' prefix with 'seg_'
        self.msk_files = []
        missing = []
        for ip in self.img_files:
            base = os.path.basename(ip)                          # e.g. case_001_slice_0.nii.png
            mname = base.replace("case_", "seg_", 1)             # -> seg_001_slice_0.nii.png
            mp = os.path.join(self.msk_dir, mname)
            if os.path.exists(mp):
                self.msk_files.append(mp)
            else:
                missing.append(base)
        if missing:
            sample = "\n  ".join(missing[:10])
            raise RuntimeError(
                "Mask not found for the following image basenames (showing up to 10):\n"
                f"  {sample}\nChecked in: {self.msk_dir}"
            )

                # Auto-detect true label set (e.g., {0,85,170,255}) and build a LUT → {0..C-1}
        if num_classes is None:
            m0 = np.array(Image.open(self.msk_files[0]).convert("L"), dtype=np.uint8)
            uniq = np.unique(m0)                         # e.g., [0, 85, 170, 255]
            self.label_values = uniq.tolist()
            self.num_classes = len(uniq)
        else:
            self.num_classes = int(num_classes)
            # assume common OASIS values if not detected externally
            self.label_values = [0, 85, 170, 255][: self.num_classes]

        # 256-entry look-up table (value → class id)
        lut = np.full(256, -1, dtype=np.int64)
        for i, v in enumerate(self.label_values):
            lut[int(v)] = i
        self._lut = torch.from_numpy(lut)  # used in _load_mask_onehot

    def __len__(self):
        return len(self.img_files)

    def _load_img(self, path: str):
        # grayscale → (H,W) float32 in [0,1], then add channel -> (1,H,W)
        im = Image.open(path).convert("L").resize((self.img_size, self.img_size), Image.BILINEAR)
        x = torch.from_numpy(np.array(im, dtype=np.float32) / 255.0)[None, ...]
        return x

    def _load_mask_onehot(self, path: str):
        # labels as ints (H,W), resize with NEAREST to keep label IDs intact
        im = Image.open(path).convert("L").resize((self.img_size, self.img_size), Image.NEAREST)
        m = torch.from_numpy(np.array(im, dtype=np.uint8))               # raw labels (0,85,170,255)
        ids = self._lut[m.long()].clamp_min(0)                           # map → {0..C-1}
        y = F.one_hot(ids, num_classes=self.num_classes).permute(2, 0, 1).float()
        return y

    def __getitem__(self, i):
        x = self._load_img(self.img_files[i])
        y = self._load_mask_onehot(self.msk_files[i])
        return x, y