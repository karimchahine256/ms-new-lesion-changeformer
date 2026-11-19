# ---------------------------------------------------------------------------------------------------------------
# NB16_lesion_f2_selection.py
# What it does: NB16 experiment: NB15 retrained with the best checkpoint chosen by lesion-wise F2 on validation; also tests the pixel-mF1 checkpoint for comparison.
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ===================== NB16 = NB15 (~2M) + CHECKPOINT BY VAL LESION-WISE F2 – ONE BLOCK =====================
# Fresh runtime, NB9 self-contained notebook (second account): run setup cells 1 -> 5b, then this block.
# NO automatic shutdown: when it finishes, disconnect yourself (Runtime -> Disconnect and delete runtime).
#
# Only change vs NB15: the best checkpoint is chosen by val LESION-WISE F2 (whole 3D lesions, recall counted twice as
# much as precision) instead of val pixel mF1. Same model (1.99M), same seed, 35 epochs, everything else identical.
# The mF1-best checkpoint of the same run is ALSO saved and tested -> direct comparison of the two selection rules.
from google.colab import drive; drive.mount('/content/drive')
import os
RUN = '/content/drive/MyDrive/changeformer_runs/nb16_small2m_lesionF2'
os.makedirs(RUN, exist_ok=True)
assert len(TRAIN_IDS) == 51 and len(VAL_IDS) == 9 and len(TEST_IDS) == 40, 'cell 2 must have the ORIGINAL old split'
assert os.path.isdir('/content/data/train'), 'run cells 4, 5 and 5b first (no preprocessed data found)'
open(f'{RUN}/NOTE.txt', 'w').write(
    'NB16 = NB15 (small ChangeFormer, 1.99M) with checkpoint selection by val lesion-wise F2 = 5PR/(4P+R) (P, R =\n'
    'lesion precision/recall, 3D connected components per val patient, as in the test; val pixel mF1 only breaks ties).\n'
    'Everything else identical to NB15: old split, 2.5D, lr 1e-4, wCE x3, wd 1e-3, 35 epochs, seed 0.\n'
    'Also saved: best_mf1_ckpt.pth (the old rule) -> tested into test_mf1_ckpt/ for comparison.\n')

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

# 2) train.py: lesion-wise val metrics + --select lesion_f2 (+ deep-supervision weight fix)
P = '/content/ms_code/train.py'
s = open(P).read()
if 'WEIGHTS[-len(preds):]' not in s:           # deep-supervision weights aligned from the end (4 outputs)
    s = s.replace('for w, p in zip(WEIGHTS, preds):', 'for w, p in zip(WEIGHTS[-len(preds):], preds):', 1)
if '--select' not in s:
    old_val = '''@torch.no_grad()
def validate(model, dl, dev):
    model.eval()
    c = np.zeros(4)
    for a, b, m, _ in dl:
        p = model(a.to(dev), b.to(dev))[-1].argmax(1)
        m = m.to(dev)
        c += [((p == 1) & (m == 1)).sum().item(), ((p == 1) & (m == 0)).sum().item(),
              ((p == 0) & (m == 1)).sum().item(), ((p == 0) & (m == 0)).sum().item()]
    return metrics(*c)
'''
    new_val = '''@torch.no_grad()
def validate(model, dl, dev):
    """Pixel metrics (as before) + OUR ADDITION: lesion-wise metrics on the val patients, computed exactly like the
    test (per patient 3D connected components, 26-connectivity): lesR, lesP, lesF1, lesF2 = 5PR/(4P+R)."""
    model.eval()
    c = np.zeros(4); vols = {}
    for a, b, m, names in dl:
        p = model(a.to(dev), b.to(dev))[-1].argmax(1)
        m = m.to(dev)
        c += [((p == 1) & (m == 1)).sum().item(), ((p == 1) & (m == 0)).sum().item(),
              ((p == 0) & (m == 1)).sum().item(), ((p == 0) & (m == 0)).sum().item()]
        pc, mc = (p == 1).cpu().numpy(), (m == 1).cpu().numpy()
        for i, n in enumerate(names):
            pid, z = n[:-4].split("__")
            vols.setdefault(pid, []).append((int(z), pc[i], mc[i]))
    res = metrics(*c)
    tot = dict(n_gt=0, gt_detected=0, n_pred=0, pred_true=0)
    for pid, v in vols.items():
        v.sort(key=lambda t: t[0])
        lc = lesion_counts(np.stack([t[1] for t in v]), np.stack([t[2] for t in v]))
        for k in tot:
            tot[k] += lc[k]
    e = 1e-10
    R, Pr = tot["gt_detected"] / (tot["n_gt"] + e), tot["pred_true"] / (tot["n_pred"] + e)
    res.update(lesR=R, lesP=Pr, lesF1=2 * Pr * R / (Pr + R + e), lesF2=5 * Pr * R / (4 * Pr + R + e),
               les_found=tot["gt_detected"], les_gt=tot["n_gt"], les_false=tot["n_pred"] - tot["pred_true"])
    return res
'''
    assert old_val in s, 'validate() not found - send me this error'
    s = s.replace(old_val, new_val, 1)
    old_arg = '''    a = ap.parse_args()
'''
    new_arg = '''    ap.add_argument("--select", choices=["mf1", "lesion_f2"], default="mf1",
                    help="checkpoint selection: val pixel mF1 (official) or val lesion-wise F2 (ours)")
    a = ap.parse_args()
'''
    assert s.count(old_arg) == 1, 'parse_args not found - send me this error'
    s = s.replace(old_arg, new_arg, 1)
    old_dev = '''                "2.5D input z-1/z/z+1 (ours)" if a.slices25d else ""]'''
    new_dev = '''                "2.5D input z-1/z/z+1 (ours)" if a.slices25d else "",
                "checkpoint by val lesion-wise F2 (ours)" if a.select == "lesion_f2" else ""]'''
    assert old_dev in s, 'deviation list not found - send me this error'
    s = s.replace(old_dev, new_dev, 1)
    old_sel = '''            S["hist"].append([S["epoch"], S["it"], v["mF1"], v["F1"]])
            S["seconds"] = S.get("seconds", 0.0) + time.time() - t0; t0 = time.time()  # measured wall time
            new = v["mF1"] > S["best"]
            if new:
                S.update(best=v["mF1"], best_f1=v["F1"], best_epoch=S["epoch"], best_it=S["it"])
                torch.save(model.state_dict(), out / "best_ckpt.pth")
            log(f"VAL epoch {S['epoch']} it {S['it']}: {fmt(v)}" + ("  -> best (saved)" if new else ""))'''
    new_sel = '''            S["hist"].append([S["epoch"], S["it"], v["mF1"], v["F1"], v["lesF2"], v["lesR"], v["lesP"]])
            S["seconds"] = S.get("seconds", 0.0) + time.time() - t0; t0 = time.time()  # measured wall time
            score = v["lesF2"] + 1e-4 * v["mF1"] if a.select == "lesion_f2" else v["mF1"]   # mF1 only breaks ties
            new = score > S["best"]
            if new:
                S.update(best=score, best_f1=v["F1"], best_epoch=S["epoch"], best_it=S["it"])
                torch.save(model.state_dict(), out / "best_ckpt.pth")
            if a.select != "mf1" and v["mF1"] > S.get("best_mf1", -1.0):   # also keep the mF1-best, for comparison
                S.update(best_mf1=v["mF1"], best_mf1_epoch=S["epoch"])
                torch.save(model.state_dict(), out / "best_mf1_ckpt.pth")
            log(f"VAL epoch {S['epoch']} it {S['it']}: {fmt(v)} | lesions {v['les_found']}/{v['les_gt']} found, "
                f"{v['les_false']} false | lesR {100 * v['lesR']:.1f} lesP {100 * v['lesP']:.1f} lesF2 {100 * v['lesF2']:.2f}"
                + ("  -> best (saved)" if new else ""))'''
    assert old_sel in s, 'selection block not found - send me this error'
    s = s.replace(old_sel, new_sel, 1)
open(P, 'w').write(s)
assert 'WEIGHTS[-len(preds):]' in open(P).read() and '--select' in open(P).read(), 'train.py patch failed'
print('model.py + train.py ready')

# 3) self-test (GPU model + the new validation on a few real val slices) - must print OK
%cd /content/ms_code
import sys; [sys.modules.pop(x, None) for x in ('model', 'train')]
import torch
from torch.utils.data import DataLoader, Subset
from model import ARCHS
from dataset import MSChangeDataset
import train as TR
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
m = ARCHS['changeformer_small2m']().to(dev)
n = sum(p.numel() for p in m.parameters()); assert n < 3e6, f'{n / 1e6:.2f}M params'
va = MSChangeDataset('/content/data', 'val', lesion_only=False, ctx=True)
r = TR.validate(m, DataLoader(Subset(va, range(0, len(va), 10)), 8, num_workers=2), dev)
assert all(k in r for k in ('mF1', 'lesF2', 'lesR', 'lesP', 'les_found', 'les_gt', 'les_false')), r.keys()
print(f"params {n / 1e6:.2f}M | val check on {len(range(0, len(va), 10))} slices (untrained model): "
      f"lesions {r['les_found']}/{r['les_gt']} found, {r['les_false']} false, lesF2 {100 * r['lesF2']:.1f}")
print('OK - NB16 setup works'); del m; torch.cuda.empty_cache()

# 4) train 35 epochs, checkpoint by val lesion F2, then test it. Rerun this block after a disconnect -> resumes
%cd /content/ms_code
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 --train_all_slices --val_all_slices --dice_empty_one --per_patient_dirs '
        '--arch changeformer_small2m --lesion_metrics --slices25d --fig_lesions_only --quiet_test --select lesion_f2')
EXTRA = ' --resume' if os.path.exists(f'{RUN}/last.pth') else ''
print('resuming' if EXTRA else 'new run', '->', RUN)
!python -u train.py --data /content/data --out "$RUN" $ARGS $EXTRA

# 5) also test the mF1-best checkpoint of the SAME run (old rule) into a subfolder, for the comparison
!python train.py --data /content/data --out "$RUN/test_mf1_ckpt" --ckpt "$RUN/best_mf1_ckpt.pth" --test_only $ARGS

# 6) save to Drive (no shutdown - disconnect yourself when done)
from google.colab import drive
drive.flush_and_unmount(); drive.mount('/content/drive')
print('all saved. Remember: Runtime -> Disconnect and delete runtime when you are done (credits).')
