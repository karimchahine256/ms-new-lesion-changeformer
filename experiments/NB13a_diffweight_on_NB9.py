# ---------------------------------------------------------------------------------------------------------------
# NB13a_diffweight_on_NB9.py
# What it does: Difference Weighting (after Rokuss et al. 2024) on the NB09 model: T2 features re-weighted by InstanceNorm(T2 - T1) at every encoder stage. Prepared, not run.
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# =====================================================================================================================
# NB13 = NB9 + DIFFERENCE WEIGHTING (Rokuss et al. 2024, "Longitudinal Segmentation of MS Lesions via Temporal
#        Difference Weighting", arXiv 2409.13416). Implemented by us from the paper's equation - no code/weights taken.
#
# HOW TO RUN (fresh runtime, open the NB9 self-contained notebook):
#   1. Run your existing cells IN ORDER: 1 (mount), 2 (paths/split - ORIGINAL old split), the folder cell,
#      the 5 %%writefile cells, the pip/model cell, 4 (patient list), 5 (preprocess), 5b (2.5D self-test).
#      Do NOT run the NB9 training cell or the test-only cell (they write into the NB9 folder).
#   2. New cell -> paste BLOCK A -> run. It trains, tests, saves to Drive and shuts the runtime down.
#   3. Next session: rerun step 1 + BLOCK A again only if it stopped early (it resumes from last.pth).
#   4. When test_summary.json exists in nb13_diffweight: run BLOCK C (comparison with NB9). BLOCK B only if needed.
# =====================================================================================================================


# ===================================== BLOCK A – setup + model + self-test + train + test + shutdown ===================
# 1) new results folder (NB9 folder untouched)
import os
RUNS = '/content/drive/MyDrive/changeformer_runs/nb13_diffweight'
RUN = RUNS; os.makedirs(RUNS, exist_ok=True)
assert len(TRAIN_IDS) == 51 and len(VAL_IDS) == 9 and len(TEST_IDS) == 40, 'cell 2 must have the ORIGINAL old split'
assert 'P006' in TRAIN_IDS and 'P060' in VAL_IDS, 'the NB10 swap is active - rerun cell 2, 4, 5, 5b first'
assert os.path.isdir('/content/data/train'), 'run cells 4, 5 and 5b first (no preprocessed data found)'
open(f'{RUNS}/NOTE.txt', 'w').write(
    'NB13 = NB9 + Difference Weighting (Rokuss et al. 2024, arXiv 2409.13416), implemented from the equation.\n'
    'At each of the 4 encoder stages: T2 = T2 * InstanceNorm(T2 - T1) + T2 (no learnable parameters), then the\n'
    'unchanged ChangeFormerV6 decoder. Everything else identical to NB9: old split, per-slice normalization, 2.5D,\n'
    'lr 1e-4, wCE x3, wd 1e-3, 40k-iteration budget (35 epochs), no early stopping, checkpoint by val mF1, seed 0.\n')

# 2) append the NB13 model to model.py (only once)
if 'changeformer_dw' not in open('/content/ms_code/model.py').read():
    open('/content/ms_code/model.py', 'a').write(r'''

# ----------------------------------------------------------------------------- v10: NB13 = Difference Weighting
# OUR MODIFICATION, after Rokuss et al. 2024 (arXiv 2409.13416), written from their equation:
#     x_cur' = x_cur * InstanceNorm(x_cur - x_prev) + x_cur
# Applied to the follow-up (T2) features at every encoder stage, before the unchanged ChangeFormerV6 decoder.
# The T1 features are left as they are. Unlike NB10, nothing is replaced: the decoder still sees full T1 and T2
# features; the normalized change only AMPLIFIES T2 where it differs from T1 (residual "+ x_cur" keeps the rest).
# InstanceNorm without affine weights -> 0 extra parameters (still 41.03M).
def diff_weight(cur, prev, eps=1e-5):
    return cur * F.instance_norm(cur - prev, eps=eps) + cur


class ChangeFormerV6DW(nn.Module):
    def __init__(self, input_nc=3, output_nc=2, embed_dim=256):
        super().__init__()
        self.Tenc_x2 = EncoderTransformer_v3(in_chans=input_nc)                        # unchanged encoder
        self.TDec_x2 = DecoderTransformer_v3(embedding_dim=embed_dim, output_nc=output_nc)  # unchanged decoder
        self.apply(_init_normal)

    def forward(self, x1, x2):
        f1, f2 = self.Tenc_x2(x1), self.Tenc_x2(x2)                                    # Siamese, same as NB9
        f2 = [diff_weight(c, p) for c, p in zip(f2, f1)]                                # T2 weighted by its change
        return self.TDec_x2(f1, f2)


ARCHS["changeformer_dw"] = ChangeFormerV6DW
''')
print('model.py ready')

# 3) GPU self-test (must print OK before training starts)
%cd /content/ms_code
import sys; [sys.modules.pop(m, None) for m in ('model',)]
import torch
from model import ARCHS
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
m = ARCHS['changeformer_dw']().to(dev)
n = sum(p.numel() for p in m.parameters())
assert abs(n / 1e6 - 41.03) < 0.01, f'{n / 1e6:.2f}M params - should be the same as NB9 (41.03M)'
# a) no change (T1 == T2) -> difference weighting does nothing -> output identical to plain ChangeFormerV6
ref = ARCHS['changeformer']().to(dev); ref.load_state_dict(m.state_dict()); m.eval(); ref.eval()
x = torch.randn(2, 3, 256, 256, device=dev)
with torch.no_grad():
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(m(x, x), ref(x, x))), 'T1 == T2 should give NB9 output'
# b) shapes + every parameter gets a gradient (training mode, batch 8 like training)
m.train(); x1, x2 = torch.randn(8, 3, 256, 256, device=dev), torch.randn(8, 3, 256, 256, device=dev)
out = m(x1, x2); assert tuple(out[-1].shape) == (8, 2, 256, 256) and len(out) == 5
sum(o.float().mean() for o in out).backward()
assert all(p.grad is not None for p in m.parameters() if p.requires_grad), 'parameter without gradient'
print(f'params {n / 1e6:.2f}M (NB9: 41.03M) | no-change test passed | gradients OK')
print('OK - difference-weighting model works'); del m, ref, out, x, x1, x2; torch.cuda.empty_cache()

# 4) train (exactly NB9's settings, only --arch changes) + test. Rerun after a disconnect -> resumes from last.pth
FIGURES = True     # False -> no images at all (numbers only)
%cd /content/ms_code
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 '
        '--train_all_slices --val_all_slices '
        '--dice_empty_one --per_patient_dirs '
        '--arch changeformer_dw --lesion_metrics --slices25d '
        '--fig_lesions_only --quiet_test')
EXTRA = ('' if FIGURES else ' --no_figures') + (' --resume' if os.path.exists(f'{RUN}/last.pth') else '')
print('resuming' if '--resume' in EXTRA else 'new run', '->', RUN)
!python -u train.py --data /content/data --out "$RUN" $ARGS $EXTRA

# 5) save everything to Drive and shut the runtime down (no clicks needed)
from google.colab import drive, runtime
drive.flush_and_unmount()
try:
    runtime.unassign()
except Exception as e:
    print('auto-shutdown failed - use Runtime -> Disconnect and delete runtime:', e)


# ===================================== BLOCK B – TEST ONLY (only if training finished but the test did not) ==========
# Fresh runtime: run setup cells 1 -> 5b, then the first two parts of BLOCK A (folder + model.py) – NOT its training.
%cd /content/ms_code
RUN = '/content/drive/MyDrive/changeformer_runs/nb13_diffweight'
!python train.py --data /content/data --out "$RUN" --test_only --train_all_slices --val_all_slices --dice_empty_one --per_patient_dirs --arch changeformer_dw --lesion_metrics --slices25d --fig_lesions_only --quiet_test
from google.colab import drive; drive.flush_and_unmount()


# ===================================== BLOCK C – COMPARE NB13 vs NB9 (no GPU needed, any runtime) =====================
from google.colab import drive; drive.mount('/content/drive')
import json, numpy as np
from scipy.stats import wilcoxon
R = '/content/drive/MyDrive/changeformer_runs'
nb9 = json.load(open(f'{R}/test_summary.json'))['patient_3d_dice']
nb12 = json.load(open(f'{R}/nb13_diffweight/test_summary.json'))['patient_3d_dice']
ids = sorted(set(nb9['per_patient']) & set(nb12['per_patient']))
assert len(ids) == 40, f'{len(ids)} common test patients (expected 40)'
a = np.array([nb9['per_patient'][i] for i in ids]); b = np.array([nb12['per_patient'][i] for i in ids])
print(f"{'patient':10} {'NB9':>6} {'NB13':>6}  diff")
for i, x, y in zip(ids, a, b):
    print(f'{i:10} {x:6.3f} {y:6.3f} {y - x:+.3f}')
d = b - a
print(f'\nNB9  3D Dice mean {a.mean():.3f} | median {np.median(a):.3f}')
print(f'NB13 3D Dice mean {b.mean():.3f} | median {np.median(b):.3f}')
print(f'better {int((d > 1e-3).sum())} | worse {int((d < -1e-3).sum())} | same {int((abs(d) <= 1e-3).sum())}')
print(f'Wilcoxon signed-rank p = {wilcoxon(b, a).pvalue:.4f}  (p < 0.05 -> difference unlikely to be chance)')
drive.flush_and_unmount()
