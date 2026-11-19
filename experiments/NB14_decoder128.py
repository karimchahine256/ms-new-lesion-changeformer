# ---------------------------------------------------------------------------------------------------------------
# NB14_decoder128.py
# What it does: NB14 experiment: NB12 with every decoder layer at 128 channels instead of 256 (13.96M parameters).
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ===================== NB14 = NB12 (no stage 4) + DECODER WIDTH 256 -> 128 – ONE BLOCK (overnight) =====================
# Run in the SAME runtime right after the NB12 test (data + model.py already there), or in a fresh runtime after
# setup cells 1 -> 5b. Trains to epoch 24 (same stopping point as NB12), tests the best checkpoint, saves, shuts down.
# Only change vs NB12: every decoder layer has 128 channels instead of 256 (~21.5M -> ~12-13M params).
from google.colab import drive; drive.mount('/content/drive')          # re-mount (the NB12 test cell unmounted it)
import os
RUN = '/content/drive/MyDrive/changeformer_runs/nb14_nos4_dec128'
os.makedirs(RUN, exist_ok=True)
assert len(TRAIN_IDS) == 51 and len(VAL_IDS) == 9 and len(TEST_IDS) == 40, 'cell 2 must have the ORIGINAL old split'
assert os.path.isdir('/content/data/train'), 'run cells 4, 5 and 5b first (no preprocessed data found)'
open(f'{RUN}/NOTE.txt', 'w').write(
    'NB14 = NB12 (no encoder stage 4) + decoder width 128 instead of 256. Everything else identical to NB12: old split,\n'
    '2.5D, lr 1e-4, wCE x3, wd 1e-3, LR schedule for 35 epochs, stopped after epoch 24 (--stop_at 28056) like NB12,\n'
    'checkpoint by val mF1, seed 0. Main metric: lesion-wise detection.\n')

# 1) model.py: NB12 model (if this is a fresh runtime) + NB14 model
M = '/content/ms_code/model.py'
if 'changeformer_nos4' not in open(M).read():
    open(M, 'a').write(r'''

class EncoderNoS4(EncoderTransformer_v3):
    def __init__(self, in_chans=3):
        super().__init__(in_chans=in_chans)
        del self.patch_embed4, self.block4, self.norm4

    def forward(self, x):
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
        self.linear_fuse = nn.Sequential(nn.Conv2d(3 * e, e, 1), nn.BatchNorm2d(e))

    def forward(self, x1, x2):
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
        outputs.append(self.change_probability(x))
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
assert 'nn.Conv2d(3 * e, e, 1)' in open(M).read(), 'old NB12 code without the fuse fix - run the NB12 fix cell first'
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
if 'WEIGHTS[-len(preds):]' not in s:           # deep-supervision weights aligned from the end (4 outputs)
    open(P, 'w').write(s.replace('for w, p in zip(WEIGHTS, preds):', 'for w, p in zip(WEIGHTS[-len(preds):], preds):', 1))
assert 'WEIGHTS[-len(preds):]' in open(P).read(), 'train.py patch failed - send me this error'
print('model.py + train.py ready')

# 2) GPU self-test (must print OK)
%cd /content/ms_code
import sys; [sys.modules.pop(m, None) for m in ('model',)]
import torch
from model import ARCHS
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
m = ARCHS['changeformer_nos4_d128']().to(dev).train()
n = sum(p.numel() for p in m.parameters())
assert n < 16e6, f'{n / 1e6:.2f}M params - decoder was not narrowed'
x1, x2 = torch.randn(8, 3, 256, 256, device=dev), torch.randn(8, 3, 256, 256, device=dev)
out = m(x1, x2); assert len(out) == 4 and tuple(out[-1].shape) == (8, 2, 256, 256)
sum(o.float().mean() for o in out).backward()
assert all(p.grad is not None for p in m.parameters() if p.requires_grad), 'parameter without gradient'
print(f'params {n / 1e6:.2f}M (NB12 21.51M, NB9 41.03M) | gradients OK')
print('OK - NB14 model works'); del m, out, x1, x2; torch.cuda.empty_cache()

# 3) train to epoch 24 (like NB12) + test. Rerun this block after a disconnect -> resumes from last.pth
%cd /content/ms_code
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 --train_all_slices --val_all_slices --dice_empty_one --per_patient_dirs '
        '--arch changeformer_nos4_d128 --lesion_metrics --slices25d --fig_lesions_only --quiet_test '
        '--stop_at 28056')                       # 24 epochs x 1169; LR schedule still planned for 35 epochs (as NB12)
EXTRA = ' --resume' if os.path.exists(f'{RUN}/last.pth') else ''
print('resuming' if EXTRA else 'new run', '->', RUN)
!python -u train.py --data /content/data --out "$RUN" $ARGS $EXTRA

# 4) save to Drive and shut the runtime down
from google.colab import drive, runtime
drive.flush_and_unmount()
try:
    runtime.unassign()
except Exception as e:
    print('auto-shutdown failed - use Runtime -> Disconnect and delete runtime:', e)
