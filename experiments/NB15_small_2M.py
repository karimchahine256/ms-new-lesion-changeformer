# ---------------------------------------------------------------------------------------------------------------
# NB15_small_2M.py
# What it does: NB15 experiment: small 1.99M-parameter model (widths 32/64/160, depths 2/2/2, 3x3 patch embeddings in stages 2-3, decoder 64).
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ===================== NB15 = SMALL ~2M MODEL (NB14 slimmed: SegFormer-B0-like widths) – ONE BLOCK =====================
# Fresh runtime, NB9 self-contained notebook (second account): run setup cells 1 -> 5b, then this block.
# Trains to epoch 24 (same stopping point as NB12/NB14), tests the best checkpoint, saves, shuts the runtime down.
#
# Changes vs NB14 (13.96M), everything else identical (old split, 2.5D, lr 1e-4, wCE x3, wd 1e-3, LR schedule for
# 35 epochs, stop after epoch 24, checkpoint by val mF1, seed 0):
#   encoder widths 64/128/320 -> 32/64/160 (heads 1/2/5, as SegFormer-B0)   depths 3/3/4 -> 2/2/2 blocks
#   patch embeddings of stages 2-3: 7x7 -> 3x3 (as SegFormer; stage 1 keeps 7x7, stride 4)   decoder width 128 -> 64
#   kept: 3 stages (no stage 4), stage 1 at 1/4 resolution, Siamese encoder, 3-level decoder with deep supervision
from google.colab import drive; drive.mount('/content/drive')
import os
RUN = '/content/drive/MyDrive/changeformer_runs/nb15_small2m'
os.makedirs(RUN, exist_ok=True)
assert len(TRAIN_IDS) == 51 and len(VAL_IDS) == 9 and len(TEST_IDS) == 40, 'cell 2 must have the ORIGINAL old split'
assert os.path.isdir('/content/data/train'), 'run cells 4, 5 and 5b first (no preprocessed data found)'
open(f'{RUN}/NOTE.txt', 'w').write(
    'NB15 = small ChangeFormer (~2M): 3 encoder stages, widths 32/64/160, heads 1/2/5, depths 2/2/2, patch embeddings\n'
    '7x7 (stage 1, stride 4) and 3x3 (stages 2-3, stride 2), decoder width 64, 3-level decoder + deep supervision.\n'
    'Everything else identical to NB12/NB14: old split, 2.5D, lr 1e-4, wCE x3, wd 1e-3, LR schedule for 35 epochs,\n'
    'stopped after epoch 24 (--stop_at 28056), checkpoint by val mF1, seed 0. Main metric: lesion-wise detection.\n')

# 1) model.py: add the NB15 model (only once)
M = '/content/ms_code/model.py'
if 'changeformer_small2m' not in open(M).read():
    open(M, 'a').write(r'''

# ----------------------------------------------------------------------------- v12: NB15 = small ~2M ChangeFormer
# OUR MODIFICATION. Same building blocks as ChangeFormerV6 (overlapping patch embedding, efficient self-attention with
# sequence reduction, Mix-FFN, MLP decoder with difference modules, deep supervision), scaled down like SegFormer-B0.
class EncoderSmall(nn.Module):
    def __init__(self, in_chans=3, embed_dims=(32, 64, 160), num_heads=(1, 2, 5), mlp_ratios=(4, 4, 4),
                 depths=(2, 2, 2), sr_ratios=(8, 4, 2), patch_sizes=(7, 3, 3), drop_rate=0.1, attn_drop_rate=0.1,
                 drop_path_rate=0.1):
        super().__init__()
        self.n = len(embed_dims)
        dpr = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        cur = 0
        for i in range(self.n):
            setattr(self, f"patch_embed{i + 1}", OverlapPatchEmbed(
                patch_sizes[i], 4 if i == 0 else 2, in_chans if i == 0 else embed_dims[i - 1], embed_dims[i]))
            setattr(self, f"block{i + 1}", nn.ModuleList([
                Block(embed_dims[i], num_heads[i], mlp_ratios[i], drop_rate, attn_drop_rate, dpr[cur + j], sr_ratios[i])
                for j in range(depths[i])]))
            setattr(self, f"norm{i + 1}", LN(embed_dims[i]))
            cur += depths[i]

    def forward(self, x):  # -> [H/4, H/8, H/16]
        B, outs = x.shape[0], []
        for i in range(1, self.n + 1):
            x, H, W = getattr(self, f"patch_embed{i}")(x)
            for blk in getattr(self, f"block{i}"):
                x = blk(x, H, W)
            x = getattr(self, f"norm{i}")(x).reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


class DecoderSmall(DecoderTransformer_v3):
    def __init__(self, in_channels=(32, 64, 160), embedding_dim=64, output_nc=2):
        super().__init__(in_channels=in_channels, embedding_dim=embedding_dim, output_nc=output_nc)
        e = embedding_dim
        self.linear_fuse = nn.Sequential(nn.Conv2d(len(in_channels) * e, e, 1), nn.BatchNorm2d(e))
        self.n = len(in_channels)

    def forward(self, x1, x2):  # same as DecoderTransformer_v3.forward, for n levels
        size = x1[0].shape[2:]
        up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        outputs, ups, prev = [], [], None
        for i in range(self.n, 0, -1):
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


class ChangeFormerSmall2M(nn.Module):
    def __init__(self, input_nc=3, output_nc=2):
        super().__init__()
        self.Tenc_x2 = EncoderSmall(in_chans=input_nc)
        self.TDec_x2 = DecoderSmall(output_nc=output_nc)
        self.apply(_init_normal)

    def forward(self, x1, x2):
        return self.TDec_x2(self.Tenc_x2(x1), self.Tenc_x2(x2))   # Siamese, as NB9/NB12/NB14


ARCHS["changeformer_small2m"] = ChangeFormerSmall2M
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
m = ARCHS['changeformer_small2m']().to(dev).train()
n = sum(p.numel() for p in m.parameters())
assert n < 3e6, f'{n / 1e6:.2f}M params - expected about 1.5-2M'
x1, x2 = torch.randn(8, 3, 256, 256, device=dev), torch.randn(8, 3, 256, 256, device=dev)
out = m(x1, x2)
assert len(out) == 4 and tuple(out[-1].shape) == (8, 2, 256, 256), [tuple(o.shape) for o in out]
sum(o.float().mean() for o in out).backward()
assert all(p.grad is not None for p in m.parameters() if p.requires_grad), 'parameter without gradient'
print(f'params {n / 1e6:.2f}M (NB14 13.96M, NB12 21.51M, NB9 41.03M) | outputs {[tuple(o.shape[2:]) for o in out]}')
print('OK - NB15 model works'); del m, out, x1, x2; torch.cuda.empty_cache()

# 3) train to epoch 24 (like NB12/NB14) + test. Rerun this block after a disconnect -> resumes from last.pth
%cd /content/ms_code
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 --train_all_slices --val_all_slices --dice_empty_one --per_patient_dirs '
        '--arch changeformer_small2m --lesion_metrics --slices25d --fig_lesions_only --quiet_test '
        '--stop_at 28056')                       # 24 epochs x 1169; LR schedule still planned for 35 epochs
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
