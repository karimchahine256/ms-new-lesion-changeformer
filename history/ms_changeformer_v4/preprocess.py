# [v4: validation on all slices, per-patient test folders, Dice=1 for empty slices (NB06)]
# preprocess.py: converts each patient's 3D FLAIR scans + ground-truth mask into normalized 2D slices and the train/val/test split.
"""3D FLAIR pairs -> 2D slice triplets. YOU choose each patient's files and split.

Usage (one --patient per patient: ID SPLIT T1 T2 GT):
  python preprocess.py --dst data \
      --patient P01 train /d/P01/t1.nii.gz /d/P01/t2_aligned.nii.gz /d/P01/gt.nii.gz \
      --patient P08 val   ... \
      --patient P10 test  ...
or put those lines in a text file and run:  python preprocess.py --dst data @patients.txt

Per paper: 2D slices made the way med2image makes them (raw 3rd axis, no reorientation/rotation,
each slice min-max scaled to 0-255 on save), drop slices without clear brain, resize 256x256.
All brain slices are saved; slices.csv marks which contain new lesions, so training can use lesion-only
slices (as in the paper) and evaluation can report both lesion-only and all-slice metrics.
"""
import argparse, csv, shlex, shutil
from pathlib import Path
import numpy as np
import nibabel as nib
from PIL import Image

SPLITS = ("train", "val", "test")


class Parser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, line):  # allow "--patient ID split t1 t2 gt" per line, '#' comments
        line = line.split("#", 1)[0].strip()
        return shlex.split(line) if line else []


def load(p):  # as stored on disk, like med2image (no reorientation)
    img = nib.load(str(p))
    return img.get_fdata(dtype=np.float32), img.affine


def slice_to_uint8(s):  # med2image saves via matplotlib imsave -> each slice min-max scaled on its own
    lo, hi = float(s.min()), float(s.max())
    return np.zeros(s.shape, np.uint8) if hi <= lo else ((s - lo) / (hi - lo) * 255).astype(np.uint8)


def save(arr, path, size, is_mask=False):
    im = Image.fromarray(np.ascontiguousarray(arr))
    im.resize((size, size), Image.NEAREST if is_mask else Image.BILINEAR).save(path)


def main():
    ap = Parser(fromfile_prefix_chars="@")
    ap.add_argument("--patient", nargs=5, action="append", required=True,
                    metavar=("ID", "SPLIT", "T1", "T2", "GT"))
    ap.add_argument("--dst", default="data")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--min_brain", type=float, default=0.05, help="min brain-pixel fraction to keep a slice")
    a = ap.parse_args()

    # ---- validate assignment
    pts, ids = [], set()
    for pid, split, t1, t2, gt in a.patient:
        if split not in SPLITS:
            ap.error(f"{pid}: split must be one of {SPLITS}, got '{split}'")
        if pid in ids:
            ap.error(f"duplicate patient id {pid}")
        for f in (t1, t2, gt):
            if not Path(f).is_file():
                ap.error(f"{pid}: file not found: {f}")
        ids.add(pid); pts.append((pid, split, Path(t1), Path(t2), Path(gt)))
    for s in ("train", "val"):
        if not any(p[1] == s for p in pts):
            ap.error(f"no patient assigned to '{s}'")

    dst = Path(a.dst)
    for s in SPLITS:  # fresh output so an old split never leaks in
        shutil.rmtree(dst / s, ignore_errors=True)
        for d in ("A", "B", "label"):
            (dst / s / d).mkdir(parents=True)
    rows = {s: [] for s in SPLITS}

    # ---- slice
    for pid, split, t1, t2, gt in pts:
        (v1, aff1), (v2, aff2), (g, affg) = load(t1), load(t2), load(gt)
        if not (v1.shape == v2.shape == g.shape):
            raise SystemExit(f"{pid}: shape mismatch T1{v1.shape} T2{v2.shape} GT{g.shape} (T2 must be aligned to T1)")
        if not (np.allclose(aff1, aff2, atol=1e-3) and np.allclose(aff1, affg, atol=1e-3)):
            print(f"WARNING {pid}: affines differ between T1/T2/GT - check alignment")
        g = (g > 0.5).astype(np.uint8) * 255
        thr = 0.1 * np.percentile(v1, 99)  # "brain present" test only; does not change intensities
        n_all = n_les = 0
        for z in range(v1.shape[2]):  # med2image default: slices along the 3rd (z) axis
            if (v1[:, :, z] > thr).mean() < a.min_brain:
                continue
            s1, s2, m = slice_to_uint8(v1[:, :, z]), slice_to_uint8(v2[:, :, z]), g[:, :, z]
            name = f"{pid}__{z:03d}.png"
            save(s1, dst / split / "A" / name, a.size)
            save(s2, dst / split / "B" / name, a.size)
            save(m, dst / split / "label" / name, a.size, is_mask=True)
            les = int((m > 0).sum())
            rows[split].append([name, pid, z, int(les > 0), les])
            n_all += 1; n_les += les > 0
        print(f"{pid:>8} [{split:5}] {n_all} brain slices, {n_les} with new lesions")

    for s in SPLITS:
        with open(dst / s / "slices.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["name", "patient", "z", "has_lesion", "lesion_px"]); w.writerows(rows[s])
    with open(dst / "split_manifest.csv", "w", newline="") as f:  # record of who went where
        w = csv.writer(f); w.writerow(["patient", "split", "t1", "t2", "gt"])
        w.writerows([[p, s, t1, t2, g] for p, s, t1, t2, g in pts])
    for s in SPLITS:
        print(f"{s}: {len({r[1] for r in rows[s]})} patients, {len(rows[s])} slices, "
              f"{sum(r[3] for r in rows[s])} lesion slices")


if __name__ == "__main__":
    main()
