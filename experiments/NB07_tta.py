# ---------------------------------------------------------------------------------------------------------------
# NB07_tta.py
# What it does: Test-time augmentation for NB07: predicts each slice 4 times (original + 3 flips), flips back, averages the lesion probabilities.
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ---- NB7 test-time augmentation (TTA). Run AFTER NB7_threshold_cell in the same runtime. ----
# Each slice is predicted 4x (original, left-right flip, up-down flip, both); predictions are flipped back
# and the lesion probabilities averaged. Threshold re-chosen on VALIDATION with TTA, applied once to TEST.
from google.colab import drive; drive.mount('/content/drive')   # threshold cell unmounted Drive
import torch, json, numpy as np, pandas as pd
from torch.utils.data import DataLoader
from dataset import MSChangeDataset
FLIPS = [[], [3], [2], [2, 3]]                            # dims of (B,C,H,W): none, W (left-right), H (up-down), both

@torch.no_grad()
def counts_tta(split):
    dl = DataLoader(MSChangeDataset('/content/data', split, lesion_only=False), 8, num_workers=2)
    out, pids = [], []
    for a, b, m, n in dl:
        a, b = a.to(dev), b.to(dev); p = 0
        for f in FLIPS:
            fl = (lambda t: t.flip(f)) if f else (lambda t: t)
            p = p + fl(model(fl(a), fl(b))[-1].float().softmax(1)[:, 1:2])   # predict flipped, flip back
        p = p / len(FLIPS)
        g = (m.to(dev) == 1)[:, None]
        pr = p > T
        out.append(torch.stack([(pr & g).sum((2, 3)), (pr & ~g).sum((2, 3)), (~pr & g).sum((2, 3))], -1).cpu().numpy())
        pids += [x[:-4].split('__')[0] for x in n]
    return np.concatenate(out), np.array(pids)

val_t = summarize(*counts_tta('val'))
best_t = float(val_t.loc[val_t.F1.idxmax(), 'threshold'])
print('VALIDATION with TTA - chosen threshold = best val F1:', best_t); print(val_t.to_string(index=False))
test_t = summarize(*counts_tta('test'))
print('\nTEST with TTA - 0.50 vs chosen', best_t)
print(test_t[test_t.threshold.isin([0.5, best_t])].to_string(index=False))
print('\nTEST without TTA (from threshold cell) - 0.50 vs chosen', best)
print(test[test.threshold.isin([0.5, best])].to_string(index=False))
val_t.to_csv(f'{RUN}/tta_threshold_val.csv', index=False); test_t.to_csv(f'{RUN}/tta_threshold_test.csv', index=False)
json.dump(dict(chosen_threshold=best_t, flips='none, left-right, up-down, both; mean softmax',
               rule='max pooled F1 on validation (all slices)'), open(f'{RUN}/tta_choice.json', 'w'))
drive.flush_and_unmount()
print('\nsaved tta_threshold_val.csv, tta_threshold_test.csv, tta_choice.json in', RUN)
