# ---------------------------------------------------------------------------------------------------------------
# NB12_no_stage4.py
# What it does: NB12 experiment: removes the deepest encoder stage (1/32 resolution) and its decoder level (41M -> 21.5M parameters). Blocks A (train), B (test only), C (compare with NB9).
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# =====================================================================================================================
# NB12 = NB9 WITHOUT ENCODER STAGE 4 (fewer parameters: ~41M -> ~half; the self-test prints the exact number)
#
# Why: stage 4 works at 1/32 resolution (256x256 slice -> 8x8 grid, one cell = 32x32 pixels), far coarser than most new
#      lesions, and it holds the largest share of the parameters (512 channels). With only 40 training patients the
#      model memorizes; a smaller model has less room to memorize. Everything else identical to NB9.
#
# HOW TO RUN (fresh runtime, open the NB9 self-contained notebook):
#   1. Run your existing cells IN ORDER: 1 (mount), 2 (paths/split - ORIGINAL old split), the folder cell,
#      the 5 %%writefile cells, the pip/model cell, 4 (patient list), 5 (preprocess), 5b (2.5D self-test).
#      Do NOT run the NB9 training cell or the test-only cell (they write into the NB9 folder).
#   2. New cell -> paste BLOCK A -> run. It trains, tests, saves to Drive and shuts the runtime down.
#      Disconnected? Redo step 1 + BLOCK A: it resumes from last.pth.
#   3. When test_summary.json exists in nb12_nostage4: run BLOCK C (comparison with NB9). BLOCK B only if needed.
# =====================================================================================================================


# ===================================== BLOCK A – setup + model + self-test + train + test + shutdown ===================
# 1) new results folder (NB9 folder untouched)
import os
RUNS = '/content/drive/MyDrive/changeformer_runs/nb12_nostage4'
RUN = RUNS; os.makedirs(RUNS, exist_ok=True)
assert len(TRAIN_IDS) == 51 and len(VAL_IDS) == 9 and len(TEST_IDS) == 40, 'cell 2 must have the ORIGINAL old split'
assert 'P006' in TRAIN_IDS and 'P060' in VAL_IDS, 'the NB10 swap is active - rerun cells 2, 4, 5, 5b first'
assert os.path.isdir('/content/data/train'), 'run cells 4, 5 and 5b first (no preprocessed data found)'
open(f'{RUNS}/NOTE.txt', 'w').write(
    'NB12 = NB9 without encoder stage 4 (1/32 resolution, 512 channels). Encoder: 3 stages (64/128/320, depths 3/3/4),\n'
    'decoder fuses 3 levels; deep supervision 3 heads + final, weights 0.5/0.5/0.8/1.0. Everything else identical to NB9:\n'
    'old split, per-slice normalization, 2.5D, lr 1e-4, wCE x3, wd 1e-3, 40k-iteration budget (35 epochs), no early\n'
    'stopping, checkpoint by val mF1, seed 0. Main metric: lesion-wise detection (found / missed / false lesions).\n')

# 2) append the NB12 model to model.py (only once)
if 'changeformer_nos4' not in open('/content/ms_code/model.py').read():
    open('/content/ms_code/model.py', 'a').write(r'''

# ----------------------------------------------------------------------------- v10: NB12 = no encoder stage 4
# OUR MODIFICATION. Same ChangeFormerV6 with the deepest stage removed: encoder stages 1-3 only (H/4, H/8, H/16;
# dims 64/128/320, depths 3/3/4, same blocks and drop-path rates as before), decoder fuses 3 levels instead of 4.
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
        x = self.linear_fuse(torch.cat(ups, 1))          # H/4  (order c3, c2, c1)
        x = self.dense_2x(self.convd2x(x))               # H/2
        x = self.dense_1x(self.convd1x(x))               # H
        outputs.append(self.change_probability(x))       # [p_c3, p_c2, p_c1, final]
        return outputs


class ChangeFormerV6NoS4(nn.Module):
    def __init__(self, input_nc=3, output_nc=2, embed_dim=256):
        super().__init__()
        self.Tenc_x2 = EncoderNoS4(in_chans=input_nc)
        self.TDec_x2 = Decoder3(embedding_dim=embed_dim, output_nc=output_nc)
        self.apply(_init_normal)

    def forward(self, x1, x2):
        return self.TDec_x2(self.Tenc_x2(x1), self.Tenc_x2(x2))  # Siamese, as NB9


ARCHS["changeformer_nos4"] = ChangeFormerV6NoS4
''')
print('model.py ready')

# 3) patch train.py: deep-supervision weights aligned from the END, so 4 outputs get 0.5/0.5/0.8/1.0
#    (final output keeps weight 1.0). With 5 outputs (NB9) nothing changes.
P = '/content/ms_code/train.py'
s = open(P).read()
old = 'for w, p in zip(WEIGHTS, preds):'
if old in s:
    s = s.replace(old, 'for w, p in zip(WEIGHTS[-len(preds):], preds):  # aligned from the end (NB12: 4 outputs)', 1)
    open(P, 'w').write(s)
assert 'WEIGHTS[-len(preds):]' in open(P).read(), 'train.py patch failed - send me this error'
print('train.py patched')

# 4) GPU self-test (must print OK before training starts)
%cd /content/ms_code
import sys; [sys.modules.pop(m, None) for m in ('model',)]
import torch
from model import ARCHS
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
m = ARCHS['changeformer_nos4']().to(dev).train()
n = sum(p.numel() for p in m.parameters()); n9 = sum(p.numel() for p in ARCHS['changeformer']().parameters())
assert not hasattr(m.Tenc_x2, 'block4'), 'stage 4 still present'
x1, x2 = torch.randn(8, 3, 256, 256, device=dev), torch.randn(8, 3, 256, 256, device=dev)
out = m(x1, x2)
assert len(out) == 4 and tuple(out[-1].shape) == (8, 2, 256, 256), [tuple(o.shape) for o in out]
sum(o.float().mean() for o in out).backward()
assert all(p.grad is not None for p in m.parameters() if p.requires_grad), 'parameter without gradient'
print(f'params {n / 1e6:.2f}M vs NB9 {n9 / 1e6:.2f}M  (-{100 * (1 - n / n9):.0f}%) | outputs {[tuple(o.shape[2:]) for o in out]}')
print('OK - no-stage-4 model works'); del m, out, x1, x2; torch.cuda.empty_cache()

# 5) train (exactly NB9's settings, only --arch changes) + test. Rerun after a disconnect -> resumes from last.pth
FIGURES = True     # False -> no images at all (numbers only)
%cd /content/ms_code
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 '
        '--train_all_slices --val_all_slices '
        '--dice_empty_one --per_patient_dirs '
        '--arch changeformer_nos4 --lesion_metrics --slices25d '
        '--fig_lesions_only --quiet_test')
EXTRA = ('' if FIGURES else ' --no_figures') + (' --resume' if os.path.exists(f'{RUN}/last.pth') else '')
print('resuming' if '--resume' in EXTRA else 'new run', '->', RUN)
!python -u train.py --data /content/data --out "$RUN" $ARGS $EXTRA

# 6) save everything to Drive and shut the runtime down (no clicks needed)
from google.colab import drive, runtime
drive.flush_and_unmount()
try:
    runtime.unassign()
except Exception as e:
    print('auto-shutdown failed - use Runtime -> Disconnect and delete runtime:', e)


# ===================================== BLOCK B – TEST ONLY (only if training finished but the test did not) ==========
# Fresh runtime: run setup cells 1 -> 5b, then parts 1-3 of BLOCK A (folder, model.py, train.py patch) – NOT training.
%cd /content/ms_code
RUN = '/content/drive/MyDrive/changeformer_runs/nb12_nostage4'
!python train.py --data /content/data --out "$RUN" --test_only --train_all_slices --val_all_slices --dice_empty_one --per_patient_dirs --arch changeformer_nos4 --lesion_metrics --slices25d --fig_lesions_only --quiet_test
from google.colab import drive; drive.flush_and_unmount()


# ===================================== BLOCK C – COMPARE NB12 vs NB9 (no GPU needed, any runtime) =====================
# Main question: does it FIND lesions as well with fewer parameters? (lesion-wise first, Dice second)
from google.colab import drive; drive.mount('/content/drive')
import json, numpy as np
from scipy.stats import wilcoxon
R = '/content/drive/MyDrive/changeformer_runs'
S9 = json.load(open(f'{R}/test_summary.json')); S12 = json.load(open(f'{R}/nb12_nostage4/test_summary.json'))
print(f"{'':24}{'NB9':>8}{'NB12':>8}")
for k, lab in [('gt_detected', 'lesions found (of 221)'), ('false_lesions', 'false lesions'),
               ('lesion_recall', 'lesion recall'), ('lesion_precision', 'lesion precision'), ('lesion_F1', 'lesion F1')]:
    a, b = S9['lesion_wise'][k], S12['lesion_wise'][k]
    f = (lambda v: f'{v:8d}') if isinstance(a, int) else (lambda v: f'{100 * v:8.1f}')
    print(f'{lab:24}{f(a)}{f(b)}')
for k, lab in [('F1', 'pixel F1'), ('Precision', 'pixel precision'), ('Recall', 'pixel recall')]:
    print(f"{lab:24}{100 * S9['extra_all_slices'][k]:8.1f}{100 * S12['extra_all_slices'][k]:8.1f}")
p9, p12 = S9['patient_3d_dice']['per_patient'], S12['patient_3d_dice']['per_patient']
ids = sorted(set(p9) & set(p12)); assert len(ids) == 40, f'{len(ids)} common test patients (expected 40)'
a = np.array([p9[i] for i in ids]); b = np.array([p12[i] for i in ids]); d = b - a
print(f"{'3D Dice mean / median':24}{a.mean():8.3f}{b.mean():8.3f}   / {np.median(a):.3f} vs {np.median(b):.3f}")
print(f'3D Dice per patient: better {int((d > 1e-3).sum())} | worse {int((d < -1e-3).sum())} | '
      f'Wilcoxon p = {wilcoxon(b, a).pvalue:.4f}')
drive.flush_and_unmount()
