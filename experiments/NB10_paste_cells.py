# ---------------------------------------------------------------------------------------------------------------
# NB10_paste_cells.py
# What it does: NB10 as separate cells (same content as the one-block version).
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# =====================================================================================================
# NB10 = NB9 (2.5D) + signed temporal difference + GroupNorm decoder  –  cells to paste into the NB9 notebook
# Start a FRESH runtime (L4). Paste/replace as described in each block, then run from the top.
# =====================================================================================================


# ---------- 1) CELL 2 (Paths and split): change the RUNS line, add the swap block right AFTER the TEST_IDS list ----------
RUNS = '/content/drive/MyDrive/changeformer_runs/nb10_diff_gn'      # NEW folder (keeps NB9 results untouched)

SWAP_TO_VAL   = ['TRAIN_ID_1', 'TRAIN_ID_2', 'TRAIN_ID_3']           # your 3 train patients with small lesions -> val
SWAP_TO_TRAIN = ['VAL_ID_1', 'VAL_ID_2', 'VAL_ID_3']                 # your 3 val patients -> train
assert all(p in TRAIN_IDS for p in SWAP_TO_VAL) and all(p in VAL_IDS for p in SWAP_TO_TRAIN), 'check the IDs'
TRAIN_IDS = [p for p in TRAIN_IDS if p not in SWAP_TO_VAL] + SWAP_TO_TRAIN
VAL_IDS   = [p for p in VAL_IDS if p not in SWAP_TO_TRAIN] + SWAP_TO_VAL
# (also delete the 3 lines at the end of cell 2 that check last.pth / best_ckpt.pth / result.json / log.txt – not needed)


# ---------- 2) NEW CELL, placed right AFTER the "%%writefile /content/ms_code/model.py" cell (appends the new model) ----------
%%writefile -a /content/ms_code/model.py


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



# ---------- 3) NEW CELL, after cell 5b: GPU self-test of the new model (~1 min) – must print OK before training ----------
%cd /content/ms_code
import sys; [sys.modules.pop(m, None) for m in ('model',)]
import torch
from model import ARCHS
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
m = ARCHS['changeformer_diff_gn']().to(dev).train()
assert not any(isinstance(x, torch.nn.BatchNorm2d) for x in m.TDec_x2.modules()), 'BatchNorm left in the decoder'
x1, x2 = torch.randn(8, 3, 256, 256, device=dev), torch.randn(8, 3, 256, 256, device=dev)
out = m(x1, x2); shapes = [tuple(o.shape) for o in out]; print('outputs', shapes)
assert shapes[-1] == (8, 2, 256, 256) and len(out) == 5
sum(o.float().mean() for o in out).backward()
assert all(p.grad is not None for p in m.parameters() if p.requires_grad), 'parameter without gradient'
print(f"params {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M (NB9: 41.03M)")
print('OK - signed-difference + GroupNorm model works'); del m, out; torch.cuda.empty_cache()


# ---------- 4) REPLACE the training cell (fresh run, NOT a resume) ----------
FIGURES = True
%cd /content/ms_code
import os
RUN = f'{RUNS}/FINAL_lr1e-4_wce_wd1e-3'
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 '                          # same as NB6 / NB9
        '--train_all_slices --val_all_slices '
        '--dice_empty_one --per_patient_dirs '
        '--arch changeformer_diff_gn --lesion_metrics --slices25d ' # NEW architecture + 2.5D (as NB9)
        '--fig_lesions_only --quiet_test')
# no early stopping -> full 35 epochs, same budget as the full NB9 run
EXTRA = ('' if FIGURES else ' --no_figures') + (' --resume' if os.path.exists(f'{RUN}/last.pth') else '')
print('resuming' if '--resume' in EXTRA else 'new run', '->', RUN)
!python -u train.py --data /content/data --out "$RUN" $ARGS $EXTRA
from google.colab import drive; drive.flush_and_unmount(); drive.mount('/content/drive')


# ---------- 5) REPLACE the test-only cell ----------
%cd /content/ms_code
RUN = f'{RUNS}/FINAL_lr1e-4_wce_wd1e-3'
!python train.py --data /content/data --out "$RUN" --test_only --train_all_slices --val_all_slices --dice_empty_one --per_patient_dirs --arch changeformer_diff_gn --lesion_metrics --slices25d --fig_lesions_only --quiet_test
from google.colab import drive; drive.flush_and_unmount(); drive.mount('/content/drive')


# ---------- 6) OPTIONAL, separate session: NB9 baseline retrained on the NEW split (needed for a fair NB9 vs NB10 comparison) ----------
# same as block 4 but:   RUN = '/content/drive/MyDrive/changeformer_runs/nb9_newsplit/FINAL_lr1e-4_wce_wd1e-3'
#                        and '--arch changeformer' instead of '--arch changeformer_diff_gn'
