# ---------------------------------------------------------------------------------------------------------------
# NB17_ensemble_tta.py
# What it does: Evaluates existing checkpoints with test-time augmentation and two fixed ensembles on the test set (no training).
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ===================== ENSEMBLE + TEST-TIME AUGMENTATION on the existing checkpoints (no training) =====================
# Fresh runtime, NB9 self-contained notebook (second account): run setup cells 1 -> 5b, then this cell. ~30-60 min.
# Loads the best checkpoints of NB9, NB12, NB14, NB15, NB16 and evaluates on the 40 TEST patients (all 9,400 slices):
#   - each model alone (should reproduce its saved test result = sanity check)
#   - each model + TTA (mean lesion probability over 4 flips: none, left-right, up-down, both)
#   - 2 ensembles fixed BEFORE looking at test: all 5 models, and the 2 small models (NB15 + NB16, ~4M params)
#     (ensemble = mean of the members' lesion probabilities), each with and without TTA
# Threshold fixed at 0.5 (= argmax). Metrics as in the test: per-patient 3D Dice, lesion-wise (3D components).
# Same trained weights everywhere -> differences are NOT training noise, so the Wilcoxon tests are meaningful.
from google.colab import drive; drive.mount('/content/drive')
import os, sys, json, time, numpy as np, torch
R = '/content/drive/MyDrive/changeformer_runs'
OUT = f'{R}/ensemble_tta'; os.makedirs(OUT, exist_ok=True)
assert os.path.isdir('/content/data/test'), 'run setup cells 4, 5 and 5b first (no preprocessed data found)'

# 1) make sure model.py has every architecture
M = '/content/ms_code/model.py'
if 'changeformer_nos4' not in open(M).read():
    open(M, 'a').write(r"""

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
""")
assert 'nn.Conv2d(3 * e, e, 1)' in open(M).read(), 'old NB12 code without the fuse fix - restart the runtime'
if 'changeformer_nos4_d128' not in open(M).read():
    open(M, 'a').write(r"""

# ----------------------------------------------------------------------------- v11: NB14 = NB12 + decoder width 128
class ChangeFormerV6NoS4D128(ChangeFormerV6NoS4):
    def __init__(self, input_nc=3, output_nc=2):
        super().__init__(input_nc, output_nc, embed_dim=128)     # every decoder layer 256 -> 128 channels


ARCHS["changeformer_nos4_d128"] = ChangeFormerV6NoS4D128
""")
if 'changeformer_small2m' not in open(M).read():
    open(M, 'a').write(r"""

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
""")
%cd /content/ms_code
[sys.modules.pop(x, None) for x in ('model', 'train')]
from model import ARCHS
from dataset import MSChangeDataset
from train import lesion_counts
from torch.utils.data import DataLoader
from scipy.stats import wilcoxon

# 2) load the 5 best checkpoints
dev = torch.device('cuda'); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
SPEC = {'NB9': ('changeformer', R), 'NB12': ('changeformer_nos4', f'{R}/nb12_nostage4'),
        'NB14': ('changeformer_nos4_d128', f'{R}/nb14_nos4_dec128'), 'NB15': ('changeformer_small2m', f'{R}/nb15_small2m'),
        'NB16': ('changeformer_small2m', f'{R}/nb16_small2m_lesionF2')}
models = {}
for k, (arch, d) in SPEC.items():
    m = ARCHS[arch]().to(dev); m.load_state_dict(torch.load(f'{d}/best_ckpt.pth', map_location=dev)); models[k] = m.eval()
    print(f'{k:5} {arch:24} {sum(p.numel() for p in m.parameters()) / 1e6:6.2f}M loaded')
ENS = {'ENS_all5': list(SPEC), 'ENS_small(NB15+NB16)': ['NB15', 'NB16']}
CFG = [f'{k}{t}' for k in list(SPEC) + list(ENS) for t in ('', '+TTA')]
FLIPS = [[3], [2], [2, 3]]

# 3) one pass over the test set; per patient, every configuration's prediction volume
stats = {c: dict(tp=0, fp=0, fn=0, n_gt=0, gt_detected=0, n_pred=0, pred_true=0, dice={}) for c in CFG}
buf, cur = {c: [] for c in CFG}, None
gt_buf = []
def flush(pid):
    zs = np.argsort([z for z, _ in gt_buf]); g = np.stack([gt_buf[i][1] for i in zs])
    for c in CFG:
        p = np.stack([buf[c][i] for i in zs]); s = stats[c]
        tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
        s['tp'] += tp; s['fp'] += fp; s['fn'] += fn
        s['dice'][pid] = (2 * tp + 1e-8) / (2 * tp + fp + fn + 1e-8)          # per-patient 3D Dice (empty & none -> 1)
        for kk, v in lesion_counts(p, g).items(): s[kk] += v
        buf[c] = []
    gt_buf.clear()

dl = DataLoader(MSChangeDataset('/content/data', 'test', lesion_only=False, ctx=True), 8, num_workers=2)
t0, done = time.time(), set()
with torch.no_grad():
    for x1, x2, mk, names in dl:
        x1, x2 = x1.to(dev), x2.to(dev)
        prob = {}
        for k, m in models.items():
            p = m(x1, x2)[-1].float().softmax(1)[:, 1]
            pt = p.clone()
            for f in FLIPS:
                pt += m(x1.flip(f), x2.flip(f))[-1].float().softmax(1)[:, 1].flip([d - 1 for d in f])
            prob[k], prob[k + '+TTA'] = p, pt / 4
        for e, mem in ENS.items():
            prob[e] = torch.stack([prob[k] for k in mem]).mean(0)
            prob[e + '+TTA'] = torch.stack([prob[k + '+TTA'] for k in mem]).mean(0)
        pred = {c: (prob[c] > 0.5).cpu().numpy() for c in CFG}
        g = (mk == 1).numpy()
        for i, n in enumerate(names):
            pid, z = n[:-4].split('__')
            if pid != cur:
                if cur is not None: flush(cur); done.add(cur); print(f'{len(done)}/40 patients | {(time.time() - t0) / 60:.1f} min', end='\r')
                assert pid not in done, f'slices of {pid} are not contiguous'
                cur = pid
            gt_buf.append((int(z), g[i]))
            for c in CFG: buf[c].append(pred[c][i])
flush(cur); done.add(cur)
print(f'\n{len(done)} test patients done in {(time.time() - t0) / 60:.1f} min')

# 4) results table + Wilcoxon (per-patient 3D Dice)
ids = sorted(stats['NB9']['dice'])
D = {c: np.array([stats[c]['dice'][i] for i in ids]) for c in CFG}
def wil(a, b):
    d = D[a] - D[b]
    return float('nan') if not np.any(np.abs(d) > 1e-12) else wilcoxon(D[a], D[b]).pvalue
rows = []
print(f"\n{'configuration':24}{'found':>7}{'false':>7}{'lesF1':>7}{'pixF1':>7}{'Dice':>7}{'median':>8}{'p vs NB9':>10}{'p vs own':>10}")
for c in CFG:
    s = stats[c]; e = 1e-10
    lr, lp = s['gt_detected'] / (s['n_gt'] + e), s['pred_true'] / (s['n_pred'] + e)
    lf1 = 2 * lr * lp / (lr + lp + e); pf1 = 2 * s['tp'] / (2 * s['tp'] + s['fp'] + s['fn'] + e)
    own = c.replace('+TTA', '') if c.endswith('+TTA') else ('NB9' if c.startswith('ENS') else None)
    p9, po = wil(c, 'NB9'), (wil(c, own) if own else float('nan'))
    rows.append(dict(config=c, found=s['gt_detected'], n_gt=s['n_gt'], false=s['n_pred'] - s['pred_true'], lesion_recall=lr,
                     lesion_precision=lp, lesion_F1=lf1, pixel_F1=pf1, dice3d_mean=float(D[c].mean()),
                     dice3d_median=float(np.median(D[c])), p_vs_NB9=p9, p_vs_own=po, per_patient=stats[c]['dice']))
    print(f"{c:24}{s['gt_detected']:>4}/{s['n_gt']:<3}{rows[-1]['false']:>6}{100 * lf1:>7.1f}{100 * pf1:>7.1f}"
          f"{D[c].mean():>7.3f}{np.median(D[c]):>8.3f}{p9:>10.3f}{po:>10.3f}")
print("\n'p vs own': TTA rows vs the same model without TTA; ensemble rows (no TTA) vs NB9 alone.")
print('Sanity check: the single-model rows (no TTA) should match each run\'s saved test_summary.json.')
json.dump(rows, open(f'{OUT}/ensemble_tta_results.json', 'w'), indent=1)
drive.flush_and_unmount(); drive.mount('/content/drive')
print(f'saved {OUT}/ensemble_tta_results.json - remember to disconnect the runtime when done (credits).')
