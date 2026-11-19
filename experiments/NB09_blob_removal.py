# ---------------------------------------------------------------------------------------------------------------
# NB09_blob_removal.py
# What it does: Post-processing for NB09: deletes predicted 3D blobs smaller than a size chosen on validation, then re-scores the test set.
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ================= CELL A – predict val + test once with the best NB9 checkpoint (~5-10 min, no training) =================
# Run in the NB9 notebook AFTER cells 1-5 (Drive mounted, /content/data ready, code in /content/ms_code). Uses RUNS from cell 2.
%cd /content/ms_code
import sys; [sys.modules.pop(m, None) for m in ('dataset', 'model')]
import torch, numpy as np, collections
from torch.utils.data import DataLoader
from model import ARCHS
from dataset import MSChangeDataset
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
model = ARCHS['changeformer']().to(dev)
model.load_state_dict(torch.load(f'{RUNS}/best_ckpt.pth', map_location=dev)); model.eval()

@torch.no_grad()
def predict(split):   # -> {patient: (lesion probability volume (Z,H,W) float16, ground truth bool)}
    dl = DataLoader(MSChangeDataset('/content/data', split, lesion_only=False, ctx=True), 8, num_workers=2)
    buf = collections.defaultdict(list)
    for a, b, m, names in dl:
        p = model(a.to(dev), b.to(dev))[-1].float().softmax(1)[:, 1].cpu().numpy().astype(np.float16)
        for i, n in enumerate(names):
            pid, z = n[:-4].split('__'); buf[pid].append((int(z), p[i], m[i].numpy() == 1))
    return {pid: (np.stack([t[1] for t in sorted(v, key=lambda t: t[0])]),
                  np.stack([t[2] for t in sorted(v, key=lambda t: t[0])])) for pid, v in buf.items()}

VAL, TEST = predict('val'), predict('test')
print(f'predicted: val {len(VAL)} patients, test {len(TEST)} patients')


# ================= CELL B – choose the blob-removal rule on VALIDATION, apply it ONCE to TEST (~5 min, CPU) =================
import pandas as pd
# ---- blob-removal core (pure numpy/scipy; shared by the notebook cell) ----
import numpy as np, itertools
from scipy import ndimage
ST = np.ones((3, 3, 3), bool)                                   # 26-connectivity, same as the lesion-wise metric

def components(pred, prob):
    """3D blobs of one patient's prediction -> label volume + per-blob size, max prob, number of slices."""
    lab, n = ndimage.label(pred, ST)
    if n == 0: return lab, np.zeros(0), np.zeros(0), np.zeros(0)
    idx = np.arange(1, n + 1)
    size = ndimage.sum(np.ones_like(lab), lab, idx)
    pmax = ndimage.maximum(prob, lab, idx)
    objs = ndimage.find_objects(lab)
    nz = np.array([o[0].stop - o[0].start for o in objs])
    return lab, size, pmax, nz

def apply_rule(lab, size, pmax, nz, min_size, p_keep, keep_multi):
    """Keep a blob if size >= min_size, OR (p_keep and its max prob >= p_keep), OR (keep_multi and it spans >= 2 slices)."""
    keep = size >= min_size
    if p_keep is not None: keep |= pmax >= p_keep
    if keep_multi: keep |= nz >= 2
    lut = np.concatenate([[False], keep])
    return lut[lab]

def scores(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    d3 = (2 * tp + 1e-8) / (2 * tp + fp + fn + 1e-8)               # per-patient 3D Dice (same as train.py)
    lg, ng = ndimage.label(gt, ST); lp, npr = ndimage.label(pred, ST)
    det = len(np.unique(lg[pred & (lg > 0)])); ok = len(np.unique(lp[gt & (lp > 0)]))
    return dict(d3=d3, tp=tp, fp=fp, fn=fn, n_gt=ng, found=det, n_pred=npr, false=npr - ok)

def summarize(per):
    d = np.array([v['d3'] for v in per.values()]); T = {k: sum(v[k] for v in per.values()) for k in ('tp','fp','fn','n_gt','found','n_pred','false')}
    rec = T['found'] / max(T['n_gt'], 1); prec = (T['n_pred'] - T['false']) / max(T['n_pred'], 1)
    return dict(d3_mean=d.mean(), d3_median=np.median(d), pixF1=2*T['tp']/max(2*T['tp']+T['fp']+T['fn'],1),
                found=T['found'], n_gt=T['n_gt'], false=T['false'], lesF1=2*rec*prec/max(rec+prec,1e-10))

def evaluate(vols, rule):
    per = {}
    for pid, (prob, gt) in vols.items():
        pred = prob > 0.5
        if rule is not None:
            lab, size, pmax, nz = components(pred, prob)
            pred = apply_rule(lab, size, pmax, nz, *rule)
        per[pid] = scores(pred, gt)
    return per

GRID = [(s, p, m) for s, p, m in itertools.product([0, 5, 10, 20, 30, 50, 75, 100], [None, 0.9, 0.95], [False, True])
        if not (s == 0 and (p is not None or m))]                 # (0, None, False) = no removal (baseline)

F32 = lambda vols: {k: (p.astype(np.float32), g) for k, (p, g) in vols.items()}
VALf, TESTf = F32(VAL), F32(TEST)

# 1) diagnostic on VALIDATION: how big are correct vs false predicted blobs?
tp_s, fp_s = [], []
for prob, gt in VALf.values():
    lab, size, pmax, nz = components(prob > 0.5, prob)
    for j in range(len(size)):
        (tp_s if (gt & (lab == j + 1)).any() else fp_s).append(size[j])
q = lambda x: np.percentile(x, [10, 25, 50, 75, 90]).round(0).tolist() if len(x) else '-'
print(f'VAL blobs  correct: {len(tp_s):3d}  size percentiles 10/25/50/75/90 = {q(tp_s)}')
print(f'VAL blobs  false  : {len(fp_s):3d}  size percentiles 10/25/50/75/90 = {q(fp_s)}')

# 2) grid search on VALIDATION (choose by mean per-patient 3D Dice, tie -> lesion F1)
rows = []
for rule in [None] + GRID:
    s = summarize(evaluate(VALf, rule))
    rows.append(dict(rule='none' if rule is None else f'min {rule[0]} vox' + (f' | keep p>={rule[1]}' if rule[1] else '') + (' | keep 2+ slices' if rule[2] else ''),
                     _r=rule, **s))
val = pd.DataFrame(rows).sort_values(['d3_mean', 'lesF1'], ascending=False)
base = val[val.rule == 'none'].iloc[0]
best = val.iloc[0] if val.iloc[0].d3_mean > base.d3_mean + 1e-6 else base
cols = ['rule', 'd3_mean', 'd3_median', 'pixF1', 'found', 'n_gt', 'false', 'lesF1']
print('\nVALIDATION - top 5 rules + no removal:')
print(pd.concat([val.head(5), val[val.rule == 'none']])[cols].round(3).to_string(index=False))
print(f'\nCHOSEN on validation: {best.rule}')

# 3) apply ONCE to TEST
pb, pa = evaluate(TESTf, None), evaluate(TESTf, best._r)
sb, sa = summarize(pb), summarize(pa)
print('\nTEST (40 patients)        3D Dice mean / median | pixel F1 | lesions found | false lesions | lesion F1')
for name, s in (('before (no removal)', sb), ('after  (' + best.rule + ')', sa)):
    print(f"{name:26} {s['d3_mean']:.3f} / {s['d3_median']:.3f}     | {100*s['pixF1']:.2f}    | {s['found']}/{s['n_gt']}        | {s['false']}           | {100*s['lesF1']:.1f}")
print('\nPER-PATIENT 3D DICE  before -> after')
for pid in pb:
    print(f"  {pid:10} {pb[pid]['d3']:.3f} -> {pa[pid]['d3']:.3f}")
pd.DataFrame(rows).drop(columns='_r').to_csv(f'{RUNS}/blob_removal_val_grid.csv', index=False)
pd.DataFrame([dict(patient=k, d3_before=pb[k]['d3'], d3_after=pa[k]['d3'], found_before=pb[k]['found'], found_after=pa[k]['found'],
                   false_before=pb[k]['false'], false_after=pa[k]['false'], n_gt=pb[k]['n_gt']) for k in pb]
             ).to_csv(f'{RUNS}/blob_removal_test.csv', index=False)
from google.colab import drive; drive.flush_and_unmount(); drive.mount('/content/drive')
print('saved blob_removal_val_grid.csv and blob_removal_test.csv in', RUNS)
