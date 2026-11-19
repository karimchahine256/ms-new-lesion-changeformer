# ---------------------------------------------------------------------------------------------------------------
# NB14_decoder128_two_accounts.py
# What it does: NB14 split over two Colab accounts: trains one epoch per call within a time budget, then continues on a second account.
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# =====================================================================================================================
# NB14 = NB12 (no encoder stage 4) + DECODER WIDTH 256 -> 128   (~21.5M -> ~13M params; self-test prints exact number)
# Everything else identical to NB9/NB12: old split, per-slice normalization, 2.5D, lr 1e-4, wCE x3, wd 1e-3,
# LR schedule planned for 35 epochs (40,915 iterations), no early stopping, checkpoint by val mF1, seed 0.
#
# PLAN: start on YOUR account (time-limited, stops cleanly before your credits run out), continue on the second account.
#   Training runs ONE EPOCH PER CALL and checks the clock between epochs -> it never gets cut off mid-save.
#
# A) YOUR ACCOUNT (fresh runtime, NB9 self-contained notebook, L4 GPU):
#    1. Run setup cells 1 -> 5b as usual (1 mount, 2 split, folder cell, 5 %%writefile cells, pip/model, 4, 5, 5b).
#       Your Drive needs the "All MRI scans" shortcut in My Drive (cell 2 checks it).
#    2. Set HOURS in BLOCK A (see the comment there), paste, run. It trains whole epochs until the time is used,
#       saves to YOUR Drive (MyDrive/ms_changeformer_runs/nb14_nos4_dec128) and shuts the runtime down.
#
# B) MOVE THE RUN TO THE SECOND ACCOUNT (2 min, in the Drive website):
#    1. Your account: right-click the folder ms_changeformer_runs/nb14_nos4_dec128 -> Share -> <second account email>
#       (Viewer is enough).
#    2. second account: Drive -> "Shared with me" -> right-click nb14_nos4_dec128 -> Organize -> Add shortcut -> My Drive.
#       (Run BLOCK B with your run stopped - never train the same folder on two accounts at once.)
#
# C) SECOND ACCOUNT (fresh runtime, NB9 self-contained notebook) - ONLY AFTER NB12 HAS FINISHED:
#    1. Run setup cells 1 -> 5b.  2. Paste BLOCK B, run: copies the run into changeformer_runs/nb14_nos4_dec128,
#       continues to epoch 35, tests, saves, shuts down.  3. BLOCK C = comparison with NB9 and NB12.
# =====================================================================================================================


# ===================================== BLOCK A – YOUR ACCOUNT: model + self-test + time-limited training =============
HOURS = 4.0   # training time to use. Rule: (your units left / units-per-hour shown in Runtime -> View resources) - 0.75.
              # 10 units on an L4 (~1.7-2 units/h) -> 4.0 is safe.
RUN = '/content/drive/MyDrive/ms_changeformer_runs/nb14_nos4_dec128'      # YOUR Drive

# ---------- shared part (identical in BLOCK B) ----------
import os, json, time, math, torch
os.makedirs(RUN, exist_ok=True)
assert len(TRAIN_IDS) == 51 and len(VAL_IDS) == 9 and len(TEST_IDS) == 40, 'cell 2 must have the ORIGINAL old split'
assert 'P006' in TRAIN_IDS and 'P060' in VAL_IDS, 'the NB10 swap is active - rerun cells 2, 4, 5, 5b first'
assert os.path.isdir('/content/data/train'), 'run cells 4, 5 and 5b first (no preprocessed data found)'
open(f'{RUN}/NOTE.txt', 'w').write(
    'NB14 = NB12 (no encoder stage 4) + decoder width 128 instead of 256. Everything else identical to NB9/NB12: old\n'
    'split, per-slice normalization, 2.5D, lr 1e-4, wCE x3, wd 1e-3, LR schedule for 35 epochs (40,915 it), no early\n'
    'stopping, checkpoint by val mF1, seed 0. Trained one epoch per call (time-limited), started on Karim\'s account,\n'
    'continued on the second account. Main metric: lesion-wise detection.\n')

M = '/content/ms_code/model.py'
if 'changeformer_nos4' not in open(M).read():
    open(M, 'a').write(r'''

# ----------------------------------------------------------------------------- v10: NB12 = no encoder stage 4
class EncoderNoS4(EncoderTransformer_v3):
    def __init__(self, in_chans=3):
        super().__init__(in_chans=in_chans)
        del self.patch_embed4, self.block4, self.norm4              # stage 4 removed

    def forward(self, x):  # -> [H/4, H/8, H/16]
        B, outs = x.shape[0], []
        for i in range(1, 4):
            x, H, W = getattr(self, f"patch_embed{i}")(x)
            for blk in getattr(self, f"block{i}"):
                x = blk(x, H, W)
            x = getattr(self, f"norm{i}")(x).reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


class Decoder3(DecoderTransformer_v3):
    def __init__(self, embedding_dim=256, output_nc=2):
        super().__init__(in_channels=(64, 128, 320), embedding_dim=embedding_dim, output_nc=output_nc)
        e = embedding_dim
        self.linear_fuse = nn.Sequential(nn.Conv2d(3 * e, e, 1), nn.BatchNorm2d(e))   # fuse 3 levels (3e -> e)

    def forward(self, x1, x2):  # same as DecoderTransformer_v3.forward, levels 3, 2, 1
        size = x1[0].shape[2:]
        up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        outputs, ups, prev = [], [], None
        for i in (3, 2, 1):
            lin = getattr(self, f"linear_c{i}")
            d = getattr(self, f"diff_c{i}")(torch.cat((lin(x1[i - 1]), lin(x2[i - 1])), 1))
            if prev is not None:
                d = d + F.interpolate(prev, scale_factor=2, mode="bilinear")
            outputs.append(getattr(self, f"make_pred_c{i}")(d))
            ups.append(d if i == 1 else up(d))
            prev = d
        x = self.linear_fuse(torch.cat(ups, 1))
        x = self.dense_2x(self.convd2x(x))
        x = self.dense_1x(self.convd1x(x))
        outputs.append(self.change_probability(x))       # [p_c3, p_c2, p_c1, final]
        return outputs


class ChangeFormerV6NoS4(nn.Module):
    def __init__(self, input_nc=3, output_nc=2, embed_dim=256):
        super().__init__()
        self.Tenc_x2 = EncoderNoS4(in_chans=input_nc)
        self.TDec_x2 = Decoder3(embedding_dim=embed_dim, output_nc=output_nc)
        self.apply(_init_normal)

    def forward(self, x1, x2):
        return self.TDec_x2(self.Tenc_x2(x1), self.Tenc_x2(x2))


ARCHS["changeformer_nos4"] = ChangeFormerV6NoS4
''')
assert 'nn.Conv2d(3 * e, e, 1)' in open(M).read(), 'old NB12 code without the fuse fix - restart the runtime'
if 'changeformer_nos4_d128' not in open(M).read():
    open(M, 'a').write(r'''

# ----------------------------------------------------------------------------- v11: NB14 = NB12 + decoder width 128
class ChangeFormerV6NoS4D128(ChangeFormerV6NoS4):
    def __init__(self, input_nc=3, output_nc=2):
        super().__init__(input_nc, output_nc, embed_dim=128)     # every decoder layer 256 -> 128 channels


ARCHS["changeformer_nos4_d128"] = ChangeFormerV6NoS4D128
''')
P = '/content/ms_code/train.py'
s = open(P).read()
if 'WEIGHTS[-len(preds):]' not in s:      # deep-supervision weights aligned from the end (4 outputs: 0.5/0.5/0.8/1.0)
    s = s.replace('for w, p in zip(WEIGHTS, preds):', 'for w, p in zip(WEIGHTS[-len(preds):], preds):', 1)
    open(P, 'w').write(s)
assert 'WEIGHTS[-len(preds):]' in open(P).read(), 'train.py patch failed - send me this error'
print('model.py + train.py ready')

%cd /content/ms_code
import sys; [sys.modules.pop(m, None) for m in ('model',)]
from model import ARCHS
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
m = ARCHS['changeformer_nos4_d128']().to(dev).train()
n = sum(p.numel() for p in m.parameters())
x1, x2 = torch.randn(8, 3, 256, 256, device=dev), torch.randn(8, 3, 256, 256, device=dev)
out = m(x1, x2)
assert len(out) == 4 and tuple(out[-1].shape) == (8, 2, 256, 256), [tuple(o.shape) for o in out]
sum(o.float().mean() for o in out).backward()
assert all(p.grad is not None for p in m.parameters() if p.requires_grad), 'parameter without gradient'
print(f'params {n / 1e6:.2f}M (NB12 21.51M, NB9 41.03M) - OK, model works'); del m, out, x1, x2; torch.cuda.empty_cache()

IPE, FINAL = 1169, 35                      # iterations per epoch (checked below), planned epochs
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 --train_all_slices --val_all_slices --dice_empty_one --per_patient_dirs '
        '--arch changeformer_nos4_d128 --lesion_metrics --slices25d --fig_lesions_only --quiet_test')

def done_epochs():
    r = f'{RUN}/result.json'
    return json.load(open(r))['epoch'] if os.path.exists(r) and os.path.exists(f'{RUN}/last.pth') else 0

def allow_resume():                        # a run stopped by --stop_at is marked 'budget'; mark it running again
    ck = torch.load(f'{RUN}/last.pth', map_location='cpu', weights_only=False)
    if ck['S']['status'] == 'budget':
        ck['S']['status'] = 'running'; torch.save(ck, f'{RUN}/last.pth')

def train_for(hours):                      # whole epochs only; stops before an epoch that would not fit in `hours`
    t_start, per = time.time(), None
    while (ep := done_epochs()) < FINAL:
        if per and time.time() - t_start + 1.15 * per > hours * 3600:
            print(f'\nTIME BUDGET USED: stopping after epoch {ep} ({(time.time() - t_start) / 3600:.2f} h)'); return False
        extra = ''
        if os.path.exists(f'{RUN}/last.pth'):
            allow_resume(); extra = ' --resume'
        t0 = time.time()
        get_ipython().system(f'python -u train.py --data /content/data --out "{RUN}" {ARGS} '
                             f'--stop_at {(ep + 1) * IPE} --no_test --seed {ep}{extra}')   # new seed per epoch -> new shuffle/augmentation
        if done_epochs() != ep + 1:
            raise SystemExit(f'epoch {ep + 1} did not finish - send me the output above')
        if ep == 0:
            assert f'{IPE} iterations/epoch' in open(f'{RUN}/log.txt').read(), 'iterations/epoch is not 1169 - send me log.txt'
        per = time.time() - t0
        print(f'==> epoch {ep + 1}/{FINAL} done in {per / 60:.1f} min | used {(time.time() - t_start) / 3600:.2f} h of {hours}')
    return True
# ---------- end of shared part ----------

finished = train_for(HOURS)
from google.colab import drive, runtime
drive.flush_and_unmount()
print('saved to your Drive. Next: share the folder with the second account and run BLOCK B there.')
try:
    runtime.unassign()
except Exception as e:
    print('auto-shutdown failed - use Runtime -> Disconnect and delete runtime:', e)


# ===================================== BLOCK B – SECOND ACCOUNT: copy the run, continue to epoch 35, test ===============
# Before: step B (share + shortcut) done, and setup cells 1 -> 5b run in a fresh runtime.
SRC = '/content/drive/MyDrive/nb14_nos4_dec128'                     # the shortcut you added in the second account's My Drive
RUN = '/content/drive/MyDrive/changeformer_runs/nb14_nos4_dec128'   # the second account's run folder (where it continues)
HOURS = 24                                                           # no limit -> runs to epoch 35
import os, shutil
if not os.path.exists(f'{RUN}/last.pth'):                            # first time on this account: copy the run over
    assert os.path.exists(f'{SRC}/last.pth'), f'no last.pth in {SRC} - check the shortcut name/location'
    shutil.copytree(SRC, RUN, dirs_exist_ok=True)
    print('copied:', sorted(os.listdir(RUN)))
# ---------- shared part (identical in BLOCK B) ----------
import os, json, time, math, torch
os.makedirs(RUN, exist_ok=True)
assert len(TRAIN_IDS) == 51 and len(VAL_IDS) == 9 and len(TEST_IDS) == 40, 'cell 2 must have the ORIGINAL old split'
assert 'P006' in TRAIN_IDS and 'P060' in VAL_IDS, 'the NB10 swap is active - rerun cells 2, 4, 5, 5b first'
assert os.path.isdir('/content/data/train'), 'run cells 4, 5 and 5b first (no preprocessed data found)'
open(f'{RUN}/NOTE.txt', 'w').write(
    'NB14 = NB12 (no encoder stage 4) + decoder width 128 instead of 256. Everything else identical to NB9/NB12: old\n'
    'split, per-slice normalization, 2.5D, lr 1e-4, wCE x3, wd 1e-3, LR schedule for 35 epochs (40,915 it), no early\n'
    'stopping, checkpoint by val mF1, seed 0. Trained one epoch per call (time-limited), started on Karim\'s account,\n'
    'continued on the second account. Main metric: lesion-wise detection.\n')

M = '/content/ms_code/model.py'
if 'changeformer_nos4' not in open(M).read():
    open(M, 'a').write(r'''

# ----------------------------------------------------------------------------- v10: NB12 = no encoder stage 4
class EncoderNoS4(EncoderTransformer_v3):
    def __init__(self, in_chans=3):
        super().__init__(in_chans=in_chans)
        del self.patch_embed4, self.block4, self.norm4              # stage 4 removed

    def forward(self, x):  # -> [H/4, H/8, H/16]
        B, outs = x.shape[0], []
        for i in range(1, 4):
            x, H, W = getattr(self, f"patch_embed{i}")(x)
            for blk in getattr(self, f"block{i}"):
                x = blk(x, H, W)
            x = getattr(self, f"norm{i}")(x).reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


class Decoder3(DecoderTransformer_v3):
    def __init__(self, embedding_dim=256, output_nc=2):
        super().__init__(in_channels=(64, 128, 320), embedding_dim=embedding_dim, output_nc=output_nc)
        e = embedding_dim
        self.linear_fuse = nn.Sequential(nn.Conv2d(3 * e, e, 1), nn.BatchNorm2d(e))   # fuse 3 levels (3e -> e)

    def forward(self, x1, x2):  # same as DecoderTransformer_v3.forward, levels 3, 2, 1
        size = x1[0].shape[2:]
        up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        outputs, ups, prev = [], [], None
        for i in (3, 2, 1):
            lin = getattr(self, f"linear_c{i}")
            d = getattr(self, f"diff_c{i}")(torch.cat((lin(x1[i - 1]), lin(x2[i - 1])), 1))
            if prev is not None:
                d = d + F.interpolate(prev, scale_factor=2, mode="bilinear")
            outputs.append(getattr(self, f"make_pred_c{i}")(d))
            ups.append(d if i == 1 else up(d))
            prev = d
        x = self.linear_fuse(torch.cat(ups, 1))
        x = self.dense_2x(self.convd2x(x))
        x = self.dense_1x(self.convd1x(x))
        outputs.append(self.change_probability(x))       # [p_c3, p_c2, p_c1, final]
        return outputs


class ChangeFormerV6NoS4(nn.Module):
    def __init__(self, input_nc=3, output_nc=2, embed_dim=256):
        super().__init__()
        self.Tenc_x2 = EncoderNoS4(in_chans=input_nc)
        self.TDec_x2 = Decoder3(embedding_dim=embed_dim, output_nc=output_nc)
        self.apply(_init_normal)

    def forward(self, x1, x2):
        return self.TDec_x2(self.Tenc_x2(x1), self.Tenc_x2(x2))


ARCHS["changeformer_nos4"] = ChangeFormerV6NoS4
''')
assert 'nn.Conv2d(3 * e, e, 1)' in open(M).read(), 'old NB12 code without the fuse fix - restart the runtime'
if 'changeformer_nos4_d128' not in open(M).read():
    open(M, 'a').write(r'''

# ----------------------------------------------------------------------------- v11: NB14 = NB12 + decoder width 128
class ChangeFormerV6NoS4D128(ChangeFormerV6NoS4):
    def __init__(self, input_nc=3, output_nc=2):
        super().__init__(input_nc, output_nc, embed_dim=128)     # every decoder layer 256 -> 128 channels


ARCHS["changeformer_nos4_d128"] = ChangeFormerV6NoS4D128
''')
P = '/content/ms_code/train.py'
s = open(P).read()
if 'WEIGHTS[-len(preds):]' not in s:      # deep-supervision weights aligned from the end (4 outputs: 0.5/0.5/0.8/1.0)
    s = s.replace('for w, p in zip(WEIGHTS, preds):', 'for w, p in zip(WEIGHTS[-len(preds):], preds):', 1)
    open(P, 'w').write(s)
assert 'WEIGHTS[-len(preds):]' in open(P).read(), 'train.py patch failed - send me this error'
print('model.py + train.py ready')

%cd /content/ms_code
import sys; [sys.modules.pop(m, None) for m in ('model',)]
from model import ARCHS
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
m = ARCHS['changeformer_nos4_d128']().to(dev).train()
n = sum(p.numel() for p in m.parameters())
x1, x2 = torch.randn(8, 3, 256, 256, device=dev), torch.randn(8, 3, 256, 256, device=dev)
out = m(x1, x2)
assert len(out) == 4 and tuple(out[-1].shape) == (8, 2, 256, 256), [tuple(o.shape) for o in out]
sum(o.float().mean() for o in out).backward()
assert all(p.grad is not None for p in m.parameters() if p.requires_grad), 'parameter without gradient'
print(f'params {n / 1e6:.2f}M (NB12 21.51M, NB9 41.03M) - OK, model works'); del m, out, x1, x2; torch.cuda.empty_cache()

IPE, FINAL = 1169, 35                      # iterations per epoch (checked below), planned epochs
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 --train_all_slices --val_all_slices --dice_empty_one --per_patient_dirs '
        '--arch changeformer_nos4_d128 --lesion_metrics --slices25d --fig_lesions_only --quiet_test')

def done_epochs():
    r = f'{RUN}/result.json'
    return json.load(open(r))['epoch'] if os.path.exists(r) and os.path.exists(f'{RUN}/last.pth') else 0

def allow_resume():                        # a run stopped by --stop_at is marked 'budget'; mark it running again
    ck = torch.load(f'{RUN}/last.pth', map_location='cpu', weights_only=False)
    if ck['S']['status'] == 'budget':
        ck['S']['status'] = 'running'; torch.save(ck, f'{RUN}/last.pth')

def train_for(hours):                      # whole epochs only; stops before an epoch that would not fit in `hours`
    t_start, per = time.time(), None
    while (ep := done_epochs()) < FINAL:
        if per and time.time() - t_start + 1.15 * per > hours * 3600:
            print(f'\nTIME BUDGET USED: stopping after epoch {ep} ({(time.time() - t_start) / 3600:.2f} h)'); return False
        extra = ''
        if os.path.exists(f'{RUN}/last.pth'):
            allow_resume(); extra = ' --resume'
        t0 = time.time()
        get_ipython().system(f'python -u train.py --data /content/data --out "{RUN}" {ARGS} '
                             f'--stop_at {(ep + 1) * IPE} --no_test --seed {ep}{extra}')   # new seed per epoch -> new shuffle/augmentation
        if done_epochs() != ep + 1:
            raise SystemExit(f'epoch {ep + 1} did not finish - send me the output above')
        if ep == 0:
            assert f'{IPE} iterations/epoch' in open(f'{RUN}/log.txt').read(), 'iterations/epoch is not 1169 - send me log.txt'
        per = time.time() - t0
        print(f'==> epoch {ep + 1}/{FINAL} done in {per / 60:.1f} min | used {(time.time() - t_start) / 3600:.2f} h of {hours}')
    return True
# ---------- end of shared part ----------

finished = train_for(HOURS)
if finished:                               # all 35 epochs done -> test the best checkpoint
    os.chdir('/content/ms_code')
    get_ipython().system(f'python train.py --data /content/data --out "{RUN}" --test_only {ARGS}')
from google.colab import drive, runtime
drive.flush_and_unmount()
try:
    runtime.unassign()
except Exception as e:
    print('auto-shutdown failed - use Runtime -> Disconnect and delete runtime:', e)


# ===================================== BLOCK C – COMPARE NB9 / NB12 / NB14 on test (no GPU needed) ====================
from google.colab import drive; drive.mount('/content/drive')
import json, os, numpy as np
from scipy.stats import wilcoxon
R = '/content/drive/MyDrive/changeformer_runs'
runs = {'NB9 (41M)': R, 'NB12 (21.5M)': f'{R}/nb12_nostage4', 'NB14 (~13M)': f'{R}/nb14_nos4_dec128'}
S = {k: json.load(open(f'{v}/test_summary.json')) for k, v in runs.items() if os.path.exists(f'{v}/test_summary.json')}
print(f"{'':24}" + ''.join(f'{k:>14}' for k in S))
for k, lab in [('gt_detected', 'lesions found (of 221)'), ('false_lesions', 'false lesions'),
               ('lesion_recall', 'lesion recall'), ('lesion_precision', 'lesion precision'), ('lesion_F1', 'lesion F1')]:
    print(f'{lab:24}' + ''.join(f"{S[r]['lesion_wise'][k]:14d}" if k in ('gt_detected', 'false_lesions')
                                else f"{100 * S[r]['lesion_wise'][k]:14.1f}" for r in S))
for k, lab in [('F1', 'pixel F1'), ('Precision', 'pixel precision'), ('Recall', 'pixel recall')]:
    print(f'{lab:24}' + ''.join(f"{100 * S[r]['extra_all_slices'][k]:14.1f}" for r in S))
print(f"{'3D Dice mean':24}" + ''.join(f"{S[r]['patient_3d_dice']['mean']:14.3f}" for r in S))
print(f"{'3D Dice median':24}" + ''.join(f"{S[r]['patient_3d_dice']['median']:14.3f}" for r in S))
base = S['NB9 (41M)']['patient_3d_dice']['per_patient']
for r in list(S)[1:]:
    p = S[r]['patient_3d_dice']['per_patient']; ids = sorted(set(base) & set(p))
    a, b = np.array([base[i] for i in ids]), np.array([p[i] for i in ids]); d = b - a
    print(f'{r} vs NB9: better {int((d > 1e-3).sum())} | worse {int((d < -1e-3).sum())} | Wilcoxon p = {wilcoxon(b, a).pvalue:.4f}')
drive.flush_and_unmount()
