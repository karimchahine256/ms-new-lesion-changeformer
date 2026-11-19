# [v7: 2.5D input --slices25d (NB09)]
# figures.py: draws per-slice test figures (T1, T2, ground truth, prediction).
"""Per-slice figure: white background, 4 labelled panels, slice Dice (0-1) in the title. Evaluation only."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TP, FP, FN, GT = (1.0, 0.85, 0.0), (0.9, 0.1, 0.1), (0.1, 0.8, 0.2), (0.0, 0.75, 1.0)  # yellow, red, green, cyan


def gray(t):  # normalised tensor (3,H,W) -> grayscale [0,1]
    return (t[t.shape[0] // 2] * 0.5 + 0.5).clamp(0, 1).cpu().numpy()   # middle channel = slice z (also in 2.5D)


def save_figure(a, b, g, p, title, path):
    """a, b: normalised image tensors; g, p: bool arrays (ground truth, prediction)."""
    A, B = gray(a), gray(b)
    gt = np.stack([B] * 3, -1); gt[g] = GT
    ov = np.stack([B] * 3, -1); ov[p & g] = TP; ov[p & ~g] = FP; ov[~p & g] = FN
    fig, ax = plt.subplots(1, 4, figsize=(14, 4.2), facecolor="white")
    for x, im, t in zip(ax, [A, B, gt, ov],
                        ["Baseline (T1)", "Follow-up (T2)", "Ground truth (new lesions)", "Prediction"]):
        x.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        x.set_title(t, fontsize=11); x.axis("off")
    fig.legend(handles=[Patch(color=GT, label="Ground-truth new lesion"), Patch(color=TP, label="True positive"),
                        Patch(color=FP, label="False positive"), Patch(color=FN, label="False negative / missed")],
               loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=110, facecolor="white"); plt.close(fig)
