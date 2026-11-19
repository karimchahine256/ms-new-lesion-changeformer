# ---------------------------------------------------------------------------------------------------------------
# NB10_signed_diff_groupnorm.py
# What it does: NB10 experiment: new val/train split, decoder that only sees T2 - T1 features, and GroupNorm instead of BatchNorm. One paste-in block.
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ===================== NB10 – ONE BLOCK (run AFTER your existing cells 1–5b and after picking the swap) =====================
# 1) PUT YOUR 6 IDS HERE
SWAP_TO_VAL   = ['P006', 'P011', 'P001']   # 3 train patients with small lesions -> val
SWAP_TO_TRAIN = ['P060', 'P055', 'P058']         # 3 val patients -> train

# 2) new split + new results folder
EXCLUDED = ['P002','P014','P020','P033','P042','P044','P048','P050','P051',
            'P053','P024','P031']
assert all(p in TRAIN_IDS for p in SWAP_TO_VAL), 'a SWAP_TO_VAL id is not in TRAIN_IDS'
assert all(p in VAL_IDS for p in SWAP_TO_TRAIN), 'a SWAP_TO_TRAIN id is not in VAL_IDS'
assert not set(SWAP_TO_VAL + SWAP_TO_TRAIN) & set(EXCLUDED), 'you picked an excluded folder'
TRAIN_IDS = [p for p in TRAIN_IDS if p not in SWAP_TO_VAL] + SWAP_TO_TRAIN
VAL_IDS   = [p for p in VAL_IDS if p not in SWAP_TO_TRAIN] + SWAP_TO_VAL
RUNS = '/content/drive/MyDrive/changeformer_runs/nb10_diff_gn'    # NEW folder, NB9 untouched
RUN = RUNS
import os; os.makedirs(RUNS, exist_ok=True)
print(len(TRAIN_IDS), len(VAL_IDS), len(TEST_IDS)); print('val now:', VAL_IDS)

# 3) append the NB10 model to model.py (only once)
if 'changeformer_diff_gn' not in open('/content/ms_code/model.py').read():
    open('/content/ms_code/model.py', 'a').write(r'''

# ----------------------------------------------------------------------------- v9: NB10 = signed difference + GroupNorm
# OUR MODIFICATION. (1) Signed temporal difference: each level's difference module receives the explicit feature
# difference T2 - T1 (after the shared per-level MLP) instead of the concatenation [T1, T2], so the decoder can only
# use CHANGE, not each patient's anatomy (direction kept: lesions appear in T2). (2) GroupNorm instead of BatchNorm in
# the decoder: per-slice statistics, identical in training and testing, independent of the batch of 8 slices.
import math


def bn_to_gn(module, groups=32):
    """Replace every BatchNorm2d inside `module` by GroupNorm(gcd(groups, C), C)."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            setattr(module, name, nn.GroupNorm(math.gcd(groups, c), c))
        else:
            bn_to_gn(child, groups)
    return module


class DecoderSignedDiff(DecoderTransformer_v3):
    def __init__(self, in_channels=(64, 128, 320, 512), embedding_dim=256, output_nc=2):
        super().__init__(in_channels, embedding_dim, output_nc)
        e = embedding_dim
        for i in range(1, 5):
            setattr(self, f"diff_c{i}", conv_diff(e, e))      # input: T2 - T1 (e channels) instead of [T1, T2] (2e)

    def forward(self, x1, x2):
        size = x1[0].shape[2:]
        up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        outputs, ups, prev = [], [], None
        for i in (4, 3, 2, 1):
            lin = getattr(self, f"linear_c{i}")
            d = getattr(self, f"diff_c{i}")(lin(x2[i - 1]) - lin(x1[i - 1]))   # signed temporal difference
            if prev is not None:
                d = d + F.interpolate(prev, scale_factor=2, mode="bilinear")
            outputs.append(getattr(self, f"make_pred_c{i}")(d))
            ups.append(d if i == 1 else up(d))
            prev = d
        x = self.linear_fuse(torch.cat(ups, 1))
        x = self.dense_2x(self.convd2x(x))
        x = self.dense_1x(self.convd1x(x))
        outputs.append(self.change_probability(x))
        return outputs


class ChangeFormerV6DiffGN(nn.Module):
    def __init__(self, input_nc=3, output_nc=2, embed_dim=256):
        super().__init__()
        self.Tenc_x2 = EncoderTransformer_v3(in_chans=input_nc)                       # unchanged encoder
        self.TDec_x2 = bn_to_gn(DecoderSignedDiff(embedding_dim=embed_dim, output_nc=output_nc))
        self.apply(_init_normal)                                                      # GroupNorm keeps weight 1 / bias 0

    def forward(self, x1, x2):
        return self.TDec_x2(self.Tenc_x2(x1), self.Tenc_x2(x2))


ARCHS["changeformer_diff_gn"] = ChangeFormerV6DiffGN
''')
print('model.py ready')

# 4) rebuild the patient list and the preprocessed slices with the NEW split (same code as cells 4 and 5)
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
    p = subprocess.run(['python', 'preprocess.py', '--dst', '/content/data', '@/content/patients_use.txt'], capture_output=True, text=True)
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

# 5) GPU self-test of the new model
%cd /content/ms_code
import sys; [sys.modules.pop(m, None) for m in ('model',)]
import torch
from model import ARCHS
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
m = ARCHS['changeformer_diff_gn']().to(dev).train()
assert not any(isinstance(x, torch.nn.BatchNorm2d) for x in m.TDec_x2.modules()), 'BatchNorm left in the decoder'
x1, x2 = torch.randn(8, 3, 256, 256, device=dev), torch.randn(8, 3, 256, 256, device=dev)
out = m(x1, x2); assert tuple(out[-1].shape) == (8, 2, 256, 256) and len(out) == 5
sum(o.float().mean() for o in out).backward()
assert all(p.grad is not None for p in m.parameters() if p.requires_grad), 'parameter without gradient'
print(f"params {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M (NB9: 41.03M)")
print('OK - signed-difference + GroupNorm model works'); del m, out, x1, x2; torch.cuda.empty_cache()

# 6) train NB10 (full 35 epochs) + test
FIGURES = True
%cd /content/ms_code
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 '
        '--train_all_slices --val_all_slices '
        '--dice_empty_one --per_patient_dirs '
        '--arch changeformer_diff_gn --lesion_metrics --slices25d '
        '--fig_lesions_only --quiet_test')
EXTRA = ('' if FIGURES else ' --no_figures') + (' --resume' if os.path.exists(f'{RUN}/last.pth') else '')
print('resuming' if '--resume' in EXTRA else 'new run', '->', RUN)
!python -u train.py --data /content/data --out "$RUN" $ARGS $EXTRA
from google.colab import drive; drive.flush_and_unmount(); drive.mount('/content/drive')
