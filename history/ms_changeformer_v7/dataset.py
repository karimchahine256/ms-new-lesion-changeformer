# [v7: 2.5D input --slices25d (NB09)]
# dataset.py: loads 2D slice pairs (T1, T2) + lesion mask from disk and applies the training augmentation.
"""Bi-temporal slice dataset (PHASE 1, paper-faithful).
Augmentation = paper list (flips, re-scale 0.8-1.2, crop, Gaussian blur, color jitter) in the order and form of the
official ChangeFormer CDDataAugmentation used for training: hflip, vflip, scale_random_crop, blur, color jitter
(label padding = 255 = ignored by the loss). Normalisation mean/std 0.5 as in the official code."""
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
# 2.5D: the 3 channels are different slices, so saturation/hue jitter would mix them -> brightness/contrast only
JITTER_25D = T.ColorJitter(brightness=0.3, contrast=0.3)


def augment(a, b, m, size, jitter=JITTER):
    if random.random() > 0.5:
        a, b, m = TF.hflip(a), TF.hflip(b), TF.hflip(m)
    if random.random() > 0.5:
        a, b, m = TF.vflip(a), TF.vflip(b), TF.vflip(m)
    # random re-scale + crop/pad back to size (official "with_scale_random_crop"; range 0.8-1.2 as stated in the
    # paper, the official default is 1.0-1.2). The official RandomResizedCrop branch is NOT enabled for training.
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
    return jitter(a), jitter(b), m


def strong_augment(a, b, m):
    """OUR ADDITION (--strong_aug), applied after the paper augmentation on tensors in [0,1]:
    rotation +-10 deg (p=0.5), elastic deformation alpha 30 / sigma 5 (p=0.3) - both identical for T1, T2 and mask -
    and an independent random gamma 0.7-1.5 per time point (p=0.5). Mask fill = 255 (ignored by the loss)."""
    m = m[None].to(torch.uint8)
    if random.random() < 0.5:
        ang = random.uniform(-10, 10)
        a, b = TF.rotate(a, ang, TF.InterpolationMode.BILINEAR, fill=[0.0]), TF.rotate(b, ang, TF.InterpolationMode.BILINEAR, fill=[0.0])
        m = TF.rotate(m, ang, NN, fill=[255.0])
    if random.random() < 0.3:
        disp = T.ElasticTransform.get_params([30.0, 30.0], [5.0, 5.0], list(a.shape[-2:]))
        a = TF.elastic_transform(a, disp, TF.InterpolationMode.BILINEAR, fill=[0.0])
        b = TF.elastic_transform(b, disp, TF.InterpolationMode.BILINEAR, fill=[0.0])
        m = TF.elastic_transform(m, disp, NN, fill=[255.0])
    if random.random() < 0.5:
        a = a.clamp(0, 1) ** random.uniform(0.7, 1.5)
    if random.random() < 0.5:
        b = b.clamp(0, 1) ** random.uniform(0.7, 1.5)
    return a, b, m[0].long()


class MSChangeDataset(Dataset):
    """lesion_only=True -> only slices containing new lesions (paper setting)."""

    def __init__(self, root, split, lesion_only, augment=False, size=256, strong=False, ctx=False):
        self.d = Path(root) / split
        with open(self.d / "slices.csv") as f:
            rows = list(csv.DictReader(f))
        self.names = [r["name"] for r in rows if (not lesion_only or r["has_lesion"] == "1")]
        self.augment, self.size, self.strong, self.ctx = augment, size, strong, ctx

    def load(self, n, t):
        """1 slice copied to 3 channels (paper) or, with ctx (2.5D, ours), channels = slices z-1, z, z+1 of the same
        patient and time point; a missing neighbour (volume edge / dropped non-brain slice) is replaced by slice z."""
        if not self.ctx:
            return Image.open(self.d / t / n).convert("RGB")
        pid, z = n[:-4].split("__"); z = int(z)
        def get(k):
            f = self.d / t / f"{pid}__{k:03d}.png"
            return Image.open(f if f.exists() else self.d / t / n).convert("L")
        return Image.merge("RGB", (get(z - 1), get(z), get(z + 1)))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        a, b = self.load(n, "A"), self.load(n, "B")
        m = Image.fromarray((np.array(Image.open(self.d / "label" / n).convert("L")) > 127).astype(np.uint8))
        if self.augment:
            a, b, m = augment(a, b, m, self.size, JITTER_25D if self.ctx else JITTER)
        a, b, m = TF.to_tensor(a), TF.to_tensor(b), torch.from_numpy(np.array(m, dtype=np.int64))
        if self.augment and self.strong:
            a, b, m = strong_augment(a, b, m)
        norm = lambda x: TF.normalize(x, [0.5] * 3, [0.5] * 3)
        return norm(a), norm(b), m, n
