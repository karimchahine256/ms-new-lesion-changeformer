# ---------------------------------------------------------------------------------------------------------------
# NB07_threshold_tuning.py
# What it does: Tries decision thresholds 0.05-0.95 for the NB07 model: picks the best one on validation, then applies it once to test (no retraining).
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ---- NB7 threshold tuning (no retraining). Pick on VALIDATION, apply once to TEST. ----
# Run after NB7 setup cells 1-5 (Drive mounted, v5 unzipped, /content/data preprocessed).
%cd /content/ms_changeformer_v5
import torch, json, numpy as np, pandas as pd
from torch.utils.data import DataLoader
from model import ChangeFormerV6Skip
from dataset import MSChangeDataset
RUN = '/content/drive/MyDrive/ms_changeformer_runs/nb7_skip/FINAL_lr1e-4_wce_wd1e-3'
THR = np.round(np.arange(0.05, 0.96, 0.05), 2)            # 0.05 ... 0.95 (0.50 = default argmax)
dev = torch.device('cuda')
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
model = ChangeFormerV6Skip().to(dev)
model.load_state_dict(torch.load(f'{RUN}/best_ckpt.pth', map_location=dev)); model.eval()
T = torch.tensor(THR, device=dev, dtype=torch.float32)[None, :, None, None]

@torch.no_grad()
def counts(split):                                       # per slice x threshold: tp, fp, fn (+ patient id)
    dl = DataLoader(MSChangeDataset('/content/data', split, lesion_only=False), 8, num_workers=2)
    out, pids = [], []
    for a, b, m, n in dl:
        p = model(a.to(dev), b.to(dev))[-1].float().softmax(1)[:, 1:2]      # lesion probability
        g = (m.to(dev) == 1)[:, None]
        pr = p > T
        out.append(torch.stack([(pr & g).sum((2, 3)), (pr & ~g).sum((2, 3)), (~pr & g).sum((2, 3))], -1).cpu().numpy())
        pids += [x[:-4].split('__')[0] for x in n]
    return np.concatenate(out), np.array(pids)

def summarize(C, pids):
    tp, fp, fn = (C[..., i].astype(float) for i in range(3)); e = 1e-10
    TP, FP, FN = tp.sum(0), fp.sum(0), fn.sum(0)
    d = np.where(tp + fp + fn == 0, 1.0, 2 * tp / (2 * tp + fp + fn + e))
    les = (tp + fn) > 0
    d3 = []                                               # per-patient 3D Dice, mean over patients
    for p in np.unique(pids):
        k = pids == p; a_, b_, c_ = tp[k].sum(0), fp[k].sum(0), fn[k].sum(0)
        d3.append(np.where(a_ + b_ + c_ == 0, 1.0, (2 * a_ + 1e-8) / (2 * a_ + b_ + c_ + 1e-8)))
    d3 = np.array(d3)
    return pd.DataFrame(dict(threshold=THR, F1=100 * 2 * TP / (2 * TP + FP + FN + e), Precision=100 * TP / (TP + FP + e),
                             Recall=100 * TP / (TP + FN + e), Dice_lesion=[d[les[:, k], k].mean() for k in range(len(THR))],
                             Dice3D_mean=d3.mean(0), Dice3D_median=np.median(d3, 0),
                             FP_slices=((tp + fn == 0) & (fp > 0)).sum(0))).round(3)

val = summarize(*counts('val'))
best = float(val.loc[val.F1.idxmax(), 'threshold'])       # chosen on validation only (same rule as NB6)
print('VALIDATION (all slices) - chosen threshold = best val F1:', best); print(val.to_string(index=False))
test = summarize(*counts('test'))
print('\nTEST (all 9,400 slices) - default 0.50 vs chosen', best)
print(test[test.threshold.isin([0.5, best])].to_string(index=False))
val.to_csv(f'{RUN}/threshold_val.csv', index=False); test.to_csv(f'{RUN}/threshold_test.csv', index=False)
json.dump(dict(chosen_threshold=best, rule='max pooled F1 on validation (all slices)'), open(f'{RUN}/threshold_choice.json', 'w'))
from google.colab import drive; drive.flush_and_unmount()
print('\nsaved threshold_val.csv, threshold_test.csv, threshold_choice.json in', RUN)
