# [phase 1: exact paper reproduction + first deviations (NB01/NB02)]
# eval_voxel.py: voxel-level evaluation of saved predictions.
"""Voxel-level (3D) Dice per patient — evaluation only, no effect on training.

For every patient of the chosen split, the trained model is run on EVERY brain slice of the volume, using exactly
the preprocessing of preprocess.py (raw 3rd axis, per-slice min-max to 0-255, same brain test, bilinear resize to
256x256, gray -> RGB, normalise 0.5/0.5). The lesion probability of each slice is resized back to the slice's native
size (bilinear), thresholded, and the slices are stacked into a 3D prediction in the original voxel grid. Slices that
preprocess.py drops (no brain) are predicted as 0. Dice is computed against Segmentation-label in native voxels.

  python eval_voxel.py --ckpt RUN/best.pth --patients /content/drive/MyDrive/patients.txt --split test --out RUN/voxel

Writes <out>/voxel_dice.csv (per patient + mean/std + pooled) and <out>/<ID>_pred.nii.gz (prediction in T1 space).
"""
import argparse, csv, shlex
from pathlib import Path
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from model import ChangeFormerV6


def read_patients(path):  # same "--patient ID SPLIT T1 T2 GT" lines as preprocess.py
    out = []
    for line in open(path):
        tok = shlex.split(line.split("#", 1)[0].strip())
        if tok and tok[0] == "--patient":
            out.append(tok[1:6])
    return out


def slice_to_uint8(s):  # identical to preprocess.py
    lo, hi = float(s.min()), float(s.max())
    return np.zeros(s.shape, np.uint8) if hi <= lo else ((s - lo) / (hi - lo) * 255).astype(np.uint8)


def to_input(s, size):  # PNG round trip of preprocess.py + dataset.py, without writing files
    im = Image.fromarray(np.ascontiguousarray(slice_to_uint8(s))).resize((size, size), Image.BILINEAR).convert("RGB")
    return TF.normalize(TF.to_tensor(im), [0.5] * 3, [0.5] * 3)


def scores(p, g):
    tp = float((p & g).sum()); fp = float((p & ~g).sum()); fn = float((~p & g).sum())
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")  # nan: no lesion and none predicted
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return dice, prec, rec, tp, fp, fn


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--patients", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5, help="lesion-probability threshold (0.5 = argmax)")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--min_brain", type=float, default=0.05, help="must match preprocess.py")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChangeFormerV6().to(dev).eval()
    model.load_state_dict(torch.load(a.ckpt, map_location=dev))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows, tot = [], np.zeros(3)
    for pid, split, t1, t2, gt in read_patients(a.patients):
        if split != a.split:
            continue
        i1 = nib.load(t1)
        v1, v2 = i1.get_fdata(dtype=np.float32), nib.load(t2).get_fdata(dtype=np.float32)
        g = nib.load(gt).get_fdata(dtype=np.float32) > 0.5
        assert v1.shape == v2.shape == g.shape, f"{pid}: shape mismatch"
        thr_b = 0.1 * np.percentile(v1, 99)  # same brain test as preprocess.py
        zs = [z for z in range(v1.shape[2]) if (v1[:, :, z] > thr_b).mean() >= a.min_brain]
        pred = np.zeros(v1.shape, bool)
        H, W = v1.shape[:2]
        for k in range(0, len(zs), a.bs):
            zb = zs[k:k + a.bs]
            x1 = torch.stack([to_input(v1[:, :, z], a.size) for z in zb]).to(dev)
            x2 = torch.stack([to_input(v2[:, :, z], a.size) for z in zb]).to(dev)
            prob = model(x1, x2)[-1].float().softmax(1)[:, 1:2]                     # (b,1,256,256)
            prob = F.interpolate(prob, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            for j, z in enumerate(zb):
                pred[:, :, z] = (prob[j] > a.thr).cpu().numpy()
        dice, prec, rec, tp, fp, fn = scores(pred, g)
        vox_ml = abs(np.linalg.det(i1.affine[:3, :3])) / 1000.0
        lost = int(g[:, :, [z for z in range(v1.shape[2]) if z not in set(zs)]].sum())
        rows.append(dict(patient=pid, dice=dice, precision=prec, recall=rec,
                         gt_ml=g.sum() * vox_ml, pred_ml=pred.sum() * vox_ml, gt_voxels_in_dropped_slices=lost))
        tot += [tp, fp, fn]
        nib.save(nib.Nifti1Image(pred.astype(np.uint8), i1.affine), str(out / f"{pid}_pred.nii.gz"))
        print(f"{pid:>10}: voxel Dice {100 * dice:6.2f} | Precision {100 * prec:6.2f} | Recall {100 * rec:6.2f} | "
              f"GT {rows[-1]['gt_ml']:.2f} mL, pred {rows[-1]['pred_ml']:.2f} mL"
              + (f" | {lost} GT voxels in dropped slices" if lost else ""))

    d = np.array([r["dice"] for r in rows], float); d = d[~np.isnan(d)]
    pooled = 2 * tot[0] / (2 * tot[0] + tot[1] + tot[2]) if tot.sum() else float("nan")
    print(f"\nvoxel Dice ({a.split}, {len(rows)} patients, threshold {a.thr}): "
          f"mean {100 * d.mean():.2f} ± {100 * d.std(ddof=1) if len(d) > 1 else 0:.2f} (std) | pooled {100 * pooled:.2f}")
    with open(out / "voxel_dice.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
        f.write(f"mean,{d.mean()},,,,,\nstd,{d.std(ddof=1) if len(d) > 1 else 0},,,,,\npooled,{pooled},,,,,\n")
    print(f"saved {out / 'voxel_dice.csv'} and per-patient predictions *_pred.nii.gz")


if __name__ == "__main__":
    main()
