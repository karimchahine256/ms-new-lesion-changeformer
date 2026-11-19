# ---------------------------------------------------------------------------------------------------------------
# NB11_train.py
# What it does: NB11 training block (same experiment as NB11_volume_normalization.py, ready to run after the NB10 test).
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ===================== BLOCK 2 – NB11 = NB9 + PER-VOLUME NORMALIZATION =====================
# Fresh runtime. Run your existing cells first: 1 (mount), 2 (paths/split - the ORIGINAL old split), the folder cell,
# the 5 %%writefile cells, the pip/model cell.  Do NOT run cells 4/5/5b or any training cell. Then run this block.
# Changes vs NB9: intensity scaling once per 3D scan (not per slice); 33k-iteration budget + early stopping.

# 1) new results folder
import os
RUNS = '/content/drive/MyDrive/changeformer_runs/nb11_volnorm'
RUN = RUNS; os.makedirs(RUNS, exist_ok=True)
assert len(TRAIN_IDS) == 51 and len(VAL_IDS) == 9 and len(TEST_IDS) == 40, 'cell 2 must have the ORIGINAL old split'
assert 'P006' in TRAIN_IDS and 'P060' in VAL_IDS, 'the NB10 swap is still active - rerun cell 2 first, then this block'
print('split (before exclusions):', len(TRAIN_IDS), len(VAL_IDS), len(TEST_IDS))
open(f'{RUNS}/NOTE.txt', 'w').write('NB11 = NB9 + per-volume intensity normalization (preprocess.py --norm volume: '
    'one scaling per 3D scan, clip to brain [1st, 99.5th] percentile), 33k-iteration budget (29 epochs) with early '
    'stopping (patience 8 epochs, min 8). Otherwise identical to NB9 (old split).\n')

# 2) PATCH preprocess.py: add --norm volume (one intensity scaling per 3D scan instead of per slice) =====
P = '/content/ms_code/preprocess.py'
s = open(P).read()
if '--norm' not in s:
    old_fn = '''def save(arr, path, size, is_mask=False):'''
    new_fn = '''def volume_scaler(v, lo_pct=1.0, hi_pct=99.5):
    """OUR CHANGE (--norm volume): one scaling for the whole 3D scan. Brain voxels = above 10% of the scan's 99th
    percentile (same brain test as the slice filter); clip to their [1st, 99.5th] percentile and map to 0-255
    (only the brightest 0.5% - e.g. lesion cores - saturate at 255).
    Every slice of the scan uses the same mapping, so the same tissue gets the same value on every slice."""
    brain = v[v > 0.1 * np.percentile(v, 99)]
    lo, hi = (float(np.percentile(brain, lo_pct)), float(np.percentile(brain, hi_pct))) if brain.size else (0.0, 1.0)
    if hi <= lo and brain.size:
        lo, hi = float(brain.min()), float(brain.max())          # fallback for near-constant volumes
    if hi <= lo:
        return lambda s: np.zeros(s.shape, np.uint8)
    return lambda s: (np.clip((s - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


''' + old_fn
    assert old_fn in s, 'save() not found - send me this error'
    s = s.replace(old_fn, new_fn, 1)
    old_arg = '''    ap.add_argument("--min_brain",'''
    assert old_arg in s, 'argparse not found - send me this error'
    s = s.replace(old_arg, '''    ap.add_argument("--norm", choices=["slice", "volume"], default="slice",
                    help="slice = paper (each slice min-max on its own); volume = ours (one scaling per 3D scan)")
''' + old_arg, 1)
    old_loop = '''        n_all = n_les = 0
        for z in range(v1.shape[2]):'''
    new_loop = '''        n_all = n_les = 0
        if a.norm == "volume":
            f1, f2 = volume_scaler(v1), volume_scaler(v2)          # T1 and T2 each scaled once, over their own volume
        else:
            f1 = f2 = slice_to_uint8                               # paper: every slice scaled on its own
        for z in range(v1.shape[2]):'''
    assert old_loop in s, 'slice loop not found - send me this error'
    s = s.replace(old_loop, new_loop, 1)
    old_cv = '''            s1, s2, m = slice_to_uint8(v1[:, :, z]), slice_to_uint8(v2[:, :, z]), g[:, :, z]'''
    assert old_cv in s, 'slice conversion not found - send me this error'
    s = s.replace(old_cv, '''            s1, s2, m = f1(v1[:, :, z]), f2(v2[:, :, z]), g[:, :, z]''', 1)
    open(P, 'w').write(s)
print('preprocess.py patched:', '--norm' in open(P).read())

# 3) patient list + preprocessing WITH --norm volume (same code as cells 4 and 5)
!rm -rf /content/data
import os, re, shlex
NII = r'\.nii(\.gz)?$'
base = lambda f: re.sub(r'_\d+$', '', f)
splits = {'train': TRAIN_IDS, 'val': VAL_IDS, 'test': TEST_IDS}
folders = sorted(d for d in os.listdir(ALL) if os.path.isdir(os.path.join(ALL, d)))
listed = {f for ids in splits.values() for f in ids}
siblings = {f: s for s, ids in splits.items() for f in folders
            if f not in listed and base(f) in {base(i) for i in ids}}
print(f'{len(folders)} folders in ALL; listed: {len(listed)}')
print('same-ID folders not in your list:', siblings or 'none', '-> INCLUDED' if INCLUDE_SAME_ID_FOLDERS and siblings else '')
if INCLUDE_SAME_ID_FOLDERS:
    for f, s in siblings.items(): splits[s] = splits[s] + [f]

lines, problems = [], []
for split, ids in splits.items():
    for f in ids:
        d = os.path.join(ALL, f)
        if not os.path.isdir(d): problems.append(f'{f}: folder not found'); continue
        b = base(f); files = [x for x in os.listdir(d) if os.path.isfile(os.path.join(d, x))]
        raw = {re.match(rf'^{b}_(\d{{8}}){NII}', x).group(1): x for x in files if re.match(rf'^{b}_(\d{{8}}){NII}', x)}
        reg = {re.match(rf'^{b}_(\d{{8}})_to_FLAIR_?1{NII}', x).group(1): x for x in files if re.match(rf'^{b}_(\d{{8}})_to_FLAIR_?1{NII}', x)}
        gt = [x for x in files if re.match(rf'^Segmentation.*label.*{NII}', x)]
        # T1 = earliest raw scan; T2 = the one registered later scan. The raw later scan itself is not needed.
        if len(raw) not in (1, 2): problems.append(f'{f}: expected 1-2 dated raw scans, found {sorted(raw.values())}'); continue
        if len(reg) != 1: problems.append(f'{f}: expected 1 _to_FLAIR1 file, found {sorted(reg.values())}'); continue
        early, late = min(raw), next(iter(reg))
        if late <= early or (len(raw) == 2 and late != max(raw)):
            problems.append(f'{f}: dates do not fit (raw {sorted(raw)}, registered {late})'); continue
        if len(gt) != 1: problems.append(f'{f}: expected 1 Segmentation label file, found {gt}'); continue
        t1, t2, g = (os.path.join(d, x) for x in (raw[early], reg[late], gt[0]))
        lines.append(' '.join(['--patient', f, split] + [shlex.quote(p) for p in (t1, t2, g)]))
        print(f'{split:5} {f:11} T1 {raw[early]:28} T2 {reg[late]:38} GT {gt[0]}')

if problems:
    print('\nPROBLEMS - fix or tell me how to handle these, then rerun:'); print('\n'.join(problems))
    raise SystemExit('fix the problems above')
open('/content/patients_large.txt', 'w').write('\n'.join(lines) + '\n')
open('/content/patients_cell4.txt', 'w').write('\n'.join(lines) + '\n')   # untouched copy for cell 4b
os.makedirs(RUNS, exist_ok=True); open(f'{RUNS}/patients_large.txt', 'w').write('\n'.join(lines) + '\n')  # file paths only
print(f'\nOK: {len(lines)} folders ->', {s: sum(f' {s} ' in l for l in lines) for s in splits})

%cd /content/ms_code
import subprocess, re, shlex, csv, collections
EXCLUDE = ['P002', 'P014', 'P020', 'P033', 'P042', 'P044',   # mask size differs
           'P048', 'P050', 'P051', 'P053',
           'P024', 'P031']                                                # mask header offset ~20-25 mm
lines = open('/content/patients_large.txt').readlines()
while True:
    keep = [l for l in lines if shlex.split(l)[1] not in EXCLUDE]
    open('/content/patients_use.txt', 'w').writelines(keep)
    p = subprocess.run(['python', 'preprocess.py', '--dst', '/content/data', '--norm', 'volume', '@/content/patients_use.txt'], capture_output=True, text=True)
    print(p.stdout[-3000:])
    m = re.search(r'^(\S+): shape mismatch.*$', p.stdout + p.stderr, re.M)
    if p.returncode == 0: break
    if not m: print(p.stderr); raise SystemExit('preprocess failed for another reason - send me this output')
    print('EXCLUDING ->', m.group(0)); EXCLUDE.append(m.group(1))
open(f'{RUNS}/patients_large.txt', 'w').writelines(keep)
open(f'{RUNS}/excluded_in_preprocess.txt', 'w').write('\n'.join(EXCLUDE) + '\n')
print('\nEXCLUDED in preprocessing:', EXCLUDE or 'none')
sp = collections.defaultdict(set)
for r in csv.DictReader(open('/content/data/split_manifest.csv')):
    sp[re.sub(r'_\d+$', '', r['patient'])].add(r['split'])
assert not {p: s for p, s in sp.items() if len(s) > 1}, 'same patient in more than one split'
print('OK: every patient ID is in exactly one split')

# 4) 2.5D self-test (same as cell 5b)
%cd /content/ms_code
import torch, random
from dataset import MSChangeDataset
ds = MSChangeDataset('/content/data', 'train', lesion_only=False, augment=True, ctx=True)
ref = MSChangeDataset('/content/data', 'train', lesion_only=False, augment=False, ctx=True)
random.seed(0); torch.manual_seed(0); differ = 0
for i in range(64):
    a, b, m, n = ds[random.randrange(len(ds))]
    assert a.shape == b.shape == (3, 256, 256) and m.shape == (256, 256), (a.shape, b.shape, m.shape)
    assert set(m.unique().tolist()) <= {0, 1, 255}, m.unique()
    a0 = ref[random.randrange(len(ref))][0]
    differ += int(not torch.equal(a0[0], a0[1]))            # neighbour slice differs from the centre slice
print(f'{differ}/64 samples have a neighbour channel different from the centre (should be most of them)')
assert differ > 32, 'channels look identical - 2.5D not active'
print('OK - 2.5D input works')

# 5) train (NB9 settings: lr 1e-4, wCE x3, wd 1e-3, 2.5D, checkpoint by val mF1) + test
#    budget 33k iterations (-> 29 epochs) with early stopping: stop after 8 epochs without a new best, never before epoch 8
%cd /content/ms_code
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 '
        '--iters 33000 --patience_iters 9300 --min_iters 9300 '
        '--train_all_slices --val_all_slices '
        '--dice_empty_one --per_patient_dirs '
        '--arch changeformer --lesion_metrics --slices25d '
        '--fig_lesions_only --quiet_test')
EXTRA = ' --resume' if os.path.exists(f'{RUN}/last.pth') else ''
print('resuming' if EXTRA else 'new run', '->', RUN)
!python -u train.py --data /content/data --out "$RUN" $ARGS $EXTRA

# 6) save everything to Drive and shut the runtime down (no clicks needed)
from google.colab import drive, runtime
drive.flush_and_unmount()
try:
    runtime.unassign()
except Exception as e:
    print('auto-shutdown failed - use Runtime -> Disconnect and delete runtime:', e)
