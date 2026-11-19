# [phase 1: exact paper reproduction + first deviations (NB01/NB02)]
# visualize.py: plots predictions next to the ground truth.
"""Labelled prediction figures, one per test slice - evaluation only, no effect on training.

Each figure (white background) shows, side by side:
  Baseline (T1) | Follow-up (T2) | Ground truth (new lesions, cyan) | Prediction overlay (TP yellow, FP red, FN green)
with the slice's Dice score (0-1) in the title.

  python visualize.py --ckpt RUN/best.pth --data /content/data --out RUN/figures            # lesion slices
  python visualize.py --ckpt RUN/best.pth --data /content/data --out RUN/figures --all_slices

Writes <out>/<patient>__<slice>.png and <out>/figures_index.csv (name, patient, slice, dice), sorted by Dice.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from torch.utils.data import DataLoader
from dataset import MSChangeDataset
from model import ChangeFormerV6

TP, FP, FN, GT = (1.0, 0.85, 0.0), (0.9, 0.1, 0.1), (0.1, 0.8, 0.2), (0.0, 0.75, 1.0)  # yellow, red, green, cyan


def gray(t):  # normalised tensor (3,H,W) -> grayscale [0,1]
    return (t[0] * 0.5 + 0.5).clamp(0, 1).cpu().numpy()


def dice(p, g):  # Dice = 2*(pred*m).sum() / (pred.sum() + m.sum() + 1e-8), between 0 and 1
    if not g.any() and not p.any():
        return float("nan")  # nothing to score on this slice
    return 2 * (p & g).sum() / (p.sum() + g.sum() + 1e-8)


def figure(a, b, g, p, title, path):
    A, B = gray(a), gray(b)
    gt = np.stack([B] * 3, -1); gt[g] = GT
    ov = np.stack([B] * 3, -1); ov[p & g] = TP; ov[p & ~g] = FP; ov[~p & g] = FN
    fig, ax = plt.subplots(1, 4, figsize=(14, 4.2), facecolor="white")
    for x, im, t in zip(ax, [A, B, gt, ov], ["Baseline (T1)", "Follow-up (T2)", "Ground truth (new lesions)",
                                             "Prediction"]):
        x.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        x.set_title(t, fontsize=11); x.axis("off")
    fig.legend(handles=[Patch(color=GT, label="Ground-truth new lesion"), Patch(color=TP, label="True positive"), Patch(color=FP, label="False positive"),
                        Patch(color=FN, label="False negative / missed")],
               loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=110, facecolor="white"); plt.close(fig)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--all_slices", action="store_true", help="also lesion-free slices (shows false positives)")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChangeFormerV6().to(dev).eval()
    model.load_state_dict(torch.load(a.ckpt, map_location=dev))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dl = DataLoader(MSChangeDataset(a.data, a.split, lesion_only=not a.all_slices), 8, num_workers=2)
    rows = []
    for x1, x2, m, names in dl:
        prob = model(x1.to(dev), x2.to(dev))[-1].float().softmax(1)[:, 1]
        for i, n in enumerate(names):
            p, g = (prob[i] > a.thr).cpu().numpy(), (m[i] == 1).numpy()
            d = dice(p, g)
            pid, z = n[:-4].split("__")
            title = (f"{pid} · slice {int(z)} · Dice = {d:.3f}" if g.any()
                     else f"{pid} · slice {int(z)} · no new lesion in ground truth · {int(p.sum())} FP pixels")
            figure(x1[i], x2[i], g, p, title, out / n)
            rows.append(dict(name=n, patient=pid, slice=int(z), dice=d, gt_pixels=int(g.sum()),
                             pred_pixels=int(p.sum())))
    rows.sort(key=lambda r: -1 if np.isnan(r["dice"]) else -r["dice"])
    with open(out / "figures_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    d = np.array([r["dice"] for r in rows if not np.isnan(r["dice"])])
    print(f"{len(rows)} figures in {out} | mean slice Dice {d.mean():.3f} (min {d.min():.3f}, max {d.max():.3f})")


if __name__ == "__main__":
    main()
