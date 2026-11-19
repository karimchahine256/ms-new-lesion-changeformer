# [early version of the package]
# dataset.py: loads 2D slice pairs (T1, T2) + lesion mask from disk and applies the training augmentation.
"""Bi-temporal slice dataset.
Augmentation = paper list (flips, re-scale 0.8-1.2, crop, Gaussian blur, color jitter) implemented the way the
official ChangeFormer CDDataAugmentation does it (label padding = 255 = ignored by the loss).
v2: --strong_aug adds a random rotation of +-15 degrees (label fill 255 = ignored)."""
import csv, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageFilter
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

BIC, NN = TF.InterpolationMode.BICUBIC, TF.InterpolationMode.NEAREST
JITTER = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.3)


def augment(a, b, m, size, strong=False):
    if strong:  # v2: small random rotation, identical for both time points and the label
        ang = random.uniform(-15, 15)
        a, b = TF.rotate(a, ang, TF.InterpolationMode.BILINEAR, fill=0), TF.rotate(b, ang, TF.InterpolationMode.BILINEAR, fill=0)
        m = TF.rotate(m, ang, NN, fill=255)
    if random.random() > 0.5:
        a, b, m = TF.hflip(a), TF.hflip(b), TF.hflip(m)
    if random.random() > 0.5:
        a, b, m = TF.vflip(a), TF.vflip(b), TF.vflip(m)
    # random crop (official: RandomResizedCrop, scale 0.8-1, square)
    i, j, h, w = T.RandomResizedCrop.get_params(a, scale=(0.8, 1.0), ratio=(1.0, 1.0))
    a, b = TF.resized_crop(a, i, j, h, w, [size, size], BIC), TF.resized_crop(b, i, j, h, w, [size, size], BIC)
    m = TF.resized_crop(m, i, j, h, w, [size, size], NN)
    # random re-scale 0.8-1.2 (paper) then crop / pad back to size
    n = int(size * random.uniform(0.8, 1.2))
    a, b, m = TF.resize(a, [n, n], BIC), TF.resize(b, [n, n], BIC), TF.resize(m, [n, n], NN)
    if n < size:
        p = size - n; l, t = random.randint(0, p), random.randint(0, p)
        pad = [l, t, p - l, p - t]
        a, b, m = TF.pad(a, pad, fill=0), TF.pad(b, pad, fill=0), TF.pad(m, pad, fill=255)
    else:
        i, j = random.randint(0, n - size), random.randint(0, n - size)
        a, b, m = TF.crop(a, i, j, size, size), TF.crop(b, i, j, size, size), TF.crop(m, i, j, size, size)
    # Gaussian blur (same radius for both time points)
    r = random.random()
    a, b = a.filter(ImageFilter.GaussianBlur(r)), b.filter(ImageFilter.GaussianBlur(r))
    # color jitter (independent per image, simulates scanner intensity drift)
    return JITTER(a), JITTER(b), m


class MSChangeDataset(Dataset):
    """lesion_only=True -> only slices containing new lesions (paper setting)."""

    def __init__(self, root, split, lesion_only, augment=False, size=256, strong_aug=False):
        self.d = Path(root) / split
        with open(self.d / "slices.csv") as f:
            rows = list(csv.DictReader(f))
        self.names = [r["name"] for r in rows if (not lesion_only or r["has_lesion"] == "1")]
        self.augment, self.size, self.strong = augment, size, strong_aug

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        a = Image.open(self.d / "A" / n).convert("RGB")
        b = Image.open(self.d / "B" / n).convert("RGB")
        m = Image.fromarray((np.array(Image.open(self.d / "label" / n).convert("L")) > 127).astype(np.uint8))
        if self.augment:
            a, b, m = augment(a, b, m, self.size, self.strong)
        norm = lambda x: TF.normalize(TF.to_tensor(x), [0.5] * 3, [0.5] * 3)
        return norm(a), norm(b), torch.from_numpy(np.array(m, dtype=np.int64)), n
