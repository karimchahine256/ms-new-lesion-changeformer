# [v7: 2.5D input --slices25d (NB09)]
# train.py: training loop, validation every epoch, best-checkpoint saving, and the final test with all metrics.
"""ChangeFormerV6 for new MS lesions (Alaoui Belghiti et al., SITA 2023) - train, validate, test.

DEFAULTS = THE EXACT PAPER SETUP. Where the paper is silent, the official ChangeFormer code
(github.com/wgcban/ChangeFormer) is followed. Every deviation is an explicit flag and is printed in the log.

From the paper : ChangeFormer, CE loss, AdamW, lr 1e-3, batch 8, 40k iterations, 256x256, lesion-containing slices
                 only (preprocessing removes lesion-free slices before the split -> train, val AND test are
                 lesion-only), metrics F1 / Precision / Recall / IoU of the new-lesion class + mAcc.
From official  : ChangeFormerV6 (see model.py), multi-scale deep-supervision loss with weights
                 [0.5, 0.5, 0.5, 0.8, 1.0] where the LABEL is nearest-resized to each prediction's size,
                 ignore_index 255, AdamW betas (0.9, 0.999) weight decay 0.01, linear LR decay
                 lr = 1 - epoch / (max_epochs + 1) stepped once per EPOCH, validation every epoch, best checkpoint
                 = highest val mF1 (mean F1 of both classes), test on that checkpoint with argmax of the final
                 output, full precision (no AMP), no gradient clipping, train loader shuffle + drop_last False.
Not from either: 40k iterations -> max_epochs = ceil(40000 / iterations per epoch) (arithmetic); seed 0;
                 checkpoint-saving frequency (infrastructure only).

Deviation flags (all OFF by default):
  --lr X                    learning rate other than 1e-3
  --amp                     mixed precision (speed)
  --clip C                  gradient-norm clipping
  --loss wce                class-weighted CE (lesion x --lesion_weight)
  --loss wce_dice           class-weighted CE (lesion x --lesion_weight) + soft Dice
  --wd X                    weight decay other than the official 0.01
  --train_all_slices        train on all brain slices instead of lesion slices only
  --val_all_slices          validate (checkpoint selection) on all brain slices instead of lesion slices only
  --patience_iters N --min_iters M  early stopping given in ITERATIONS (converted to whole epochs); same rule as above
Metric / output options (no effect on training):
  --dice_empty_one          per-slice Dice = 1 when a slice has no ground-truth lesion AND no predicted lesion
                            (default: such slices have no Dice). Lesion-slice Dice is reported separately as well.
  --per_patient_dirs        test figures + per-slice CSV saved in test_figures/<patient>/ (one folder per patient)
v7 (our additions): --slices25d  2.5D input: the 3 input channels = neighbouring slices z-1, z, z+1
v6 (our additions): --strong_aug  rotation +-10, elastic (alpha 30, sigma 5), per-time-point gamma 0.7-1.5
v5 (our additions):
  --arch changeformer_skip  ChangeFormerV6 + Siamese CNN stem and full/half-resolution skip connections (model.py)
  --lesion_metrics          lesion-wise detection metrics per test patient (3D connected components, 26-connectivity):
                            a ground-truth lesion is detected if any predicted voxel overlaps it; a predicted lesion is
                            a false positive if it overlaps no ground-truth voxel
  --ckpt PATH               test this checkpoint instead of <out>/best_ckpt.pth (e.g. evaluate an older run)
  --patience_epochs N --min_epochs M  early stopping: stop when val mF1 has not improved for N epochs (never before M)
  --stop_at N               fixed short budget (grid search)
Test output: the paper protocol (lesion-only test slices) AND, clearly labelled as an extra, all brain slices.
  F1 (%)  = pooled over all pixels of the test set, new-lesion class (the paper's metric)
  Dice    = 2*(pred*m).sum() / (pred.sum() + m.sum() + 1e-8) per slice, between 0 and 1, then averaged
  Every test slice is saved: test_slices.csv (numbers) + test_figures/<slice>.png (image with its Dice).
"""
import argparse, csv, json, math, random, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import MSChangeDataset
from model import ARCHS
from figures import save_figure

WEIGHTS = [0.5, 0.5, 0.5, 0.8, 1.0]  # official multi_pred_weights
LOG = None


def log(*s):
    msg = " ".join(map(str, s)); print(msg, flush=True)
    if LOG:
        LOG.write(msg + "\n"); LOG.flush()


# ----------------------------------------------------------------------------------------------------- loss
def loss_fn(preds, gt, a):
    """Official multi-scale training: the label is nearest-resized to each prediction's size."""
    g = gt.unsqueeze(1).float()
    cw = torch.tensor([1.0, a.lesion_weight], device=gt.device) if a.loss in ("wce", "wce_dice") else None
    total = 0.0
    for w, p in zip(WEIGHTS, preds):
        p = p.float()
        t = g if p.shape[-1] == g.shape[-1] else F.interpolate(g, size=p.shape[2:], mode="nearest")
        t = t[:, 0].long()
        l = F.cross_entropy(p, t, weight=cw, ignore_index=255)
        if a.loss == "wce_dice":  # deviation: soft Dice on the lesion class, padded (255) pixels ignored
            valid = (t != 255).float()
            pr, tt = p.softmax(1)[:, 1] * valid, (t == 1).float() * valid
            l = l + 1 - (2 * (pr * tt).sum() + 1) / (pr.sum() + tt.sum() + 1)
        total = total + w * l
    return total


# -------------------------------------------------------------------------------------------------- metrics
def metrics(tp, fp, fn, tn):
    e = 1e-10
    p, r = tp / (tp + fp + e), tp / (tp + fn + e)
    f1 = 2 * tp / (2 * tp + fp + fn + e)
    f1_bg = 2 * tn / (2 * tn + fn + fp + e)
    return {"F1": f1, "Precision": p, "Recall": r, "IoU": tp / (tp + fp + fn + e),
            "mAcc": (r + tn / (tn + fp + e)) / 2, "mF1": (f1 + f1_bg) / 2, "OA": (tp + tn) / (tp + fp + fn + tn + e)}


def fmt(m, keys=("F1", "Precision", "Recall", "IoU", "mAcc", "mF1")):
    return " | ".join(f"{k} {100 * m[k]:6.2f}" for k in keys)


def slice_dice(tp, fp, fn, empty_one=False):  # 2*(pred*m).sum() / (pred.sum() + m.sum() + 1e-8)
    if tp + fp + fn == 0:                            # no lesion in ground truth and none predicted
        return 1.0 if empty_one else None
    return 2 * tp / ((tp + fp) + (tp + fn) + 1e-8)


def lesion_counts(pred, gt):
    """pred, gt: (Z, H, W) bool volumes of one patient. Returns n_gt, gt_detected, n_pred, pred_true."""
    from scipy import ndimage
    st = np.ones((3, 3, 3), bool)                       # 26-connectivity
    lg, ng = ndimage.label(gt, st); lp, npr = ndimage.label(pred, st)
    gt_hit = len(set(np.unique(lg[pred & (lg > 0)])))   # GT lesions touched by the prediction
    pr_ok = len(set(np.unique(lp[gt & (lp > 0)])))      # predicted lesions touching GT
    return dict(n_gt=int(ng), gt_detected=int(gt_hit), n_pred=int(npr), pred_true=int(pr_ok))


def lesion_summary(c):
    e = 1e-10
    rec = c["gt_detected"] / (c["n_gt"] + e); prec = c["pred_true"] / (c["n_pred"] + e)
    return dict(c, lesion_recall=rec, lesion_precision=prec, lesion_F1=2 * rec * prec / (rec + prec + e),
                false_lesions=c["n_pred"] - c["pred_true"])


@torch.no_grad()
def validate(model, dl, dev):
    model.eval()
    c = np.zeros(4)
    for a, b, m, _ in dl:
        p = model(a.to(dev), b.to(dev))[-1].argmax(1)
        m = m.to(dev)
        c += [((p == 1) & (m == 1)).sum().item(), ((p == 1) & (m == 0)).sum().item(),
              ((p == 0) & (m == 1)).sum().item(), ((p == 0) & (m == 0)).sum().item()]
    return metrics(*c)


def finite(state):
    return all(torch.isfinite(v).all().item() for v in state.values() if torch.is_tensor(v) and v.is_floating_point())


# ----------------------------------------------------------------------------------------------------- test
@torch.no_grad()
def test(model, a, dev, out):
    """Every brain slice of the test split: per-slice numbers + figure; summaries for the paper protocol
    (lesion-only slices) and, as an extra, all brain slices."""
    model.eval()
    has = {r["name"]: r["has_lesion"] == "1" for r in csv.DictReader(open(Path(a.data) / "test" / "slices.csv"))}
    dl = DataLoader(MSChangeDataset(a.data, "test", lesion_only=False, ctx=a.slices25d), 8, num_workers=a.workers)
    figdir = out / "test_figures"; figdir.mkdir(parents=True, exist_ok=True)
    rows = []
    main_all = a.train_all_slices or a.val_all_slices
    vols, les = {}, {}                                  # per patient: list of (z, pred, gt) for lesion-wise metrics
    def flush(pid):
        if pid in vols:
            v = sorted(vols.pop(pid), key=lambda t: t[0])
            les[pid] = lesion_counts(np.stack([t[1] for t in v]), np.stack([t[2] for t in v]))
    for x1, x2, m, names in dl:
        p = model(x1.to(dev), x2.to(dev))[-1].argmax(1).cpu()
        for i, n in enumerate(names):
            pi, gi = p[i].numpy() == 1, m[i].numpy() == 1
            tp, fp = int((pi & gi).sum()), int((pi & ~gi).sum())
            fn, tn = int((~pi & gi).sum()), int((~pi & ~gi).sum())
            d = slice_dice(tp, fp, fn, a.dice_empty_one)
            pid, z = n[:-4].split("__")
            if a.lesion_metrics:
                if pid not in vols:
                    for other in list(vols): flush(other)   # slices come patient by patient
                    assert pid not in les, f"slices of {pid} are not contiguous"
                    vols[pid] = []
                vols[pid].append((int(z), pi.copy(), gi.copy()))
            rel = f"{pid}/{n}" if a.per_patient_dirs else n
            if not a.no_figures:
                if gi.any(): title = f"{pid} · slice {int(z)} · Dice = {d:.3f}"
                elif fp == 0: title = f"{pid} · slice {int(z)} · no new lesion, none predicted" + (" · Dice = 1" if d == 1.0 else "")
                else: title = f"{pid} · slice {int(z)} · no new lesion in ground truth · {fp} false-positive pixels · Dice = 0"
                (figdir / rel).parent.mkdir(parents=True, exist_ok=True)
                save_figure(x1[i], x2[i], gi, pi, title, figdir / rel)
            rows.append(dict(slice_name=n, patient=pid, z=int(z), lesion_slice=int(has[n]), tp=tp, fp=fp, fn=fn, tn=tn,
                             dice="" if d is None else round(d, 4),
                             precision="" if tp + fp == 0 else round(tp / (tp + fp), 4),
                             recall="" if tp + fn == 0 else round(tp / (tp + fn), 4),
                             figure="" if a.no_figures else f"test_figures/{rel}"))
    with open(out / "test_slices.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    if a.lesion_metrics:
        for pid in list(vols): flush(pid)
    if a.per_patient_dirs:  # one folder per test patient: its figures + its own per-slice CSV
        for pid in sorted({r["patient"] for r in rows}):
            (figdir / pid).mkdir(parents=True, exist_ok=True)
            with open(figdir / pid / f"{pid}_slices.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows([r for r in rows if r["patient"] == pid])

    summary = {}
    for key, title, sel in (("paper_lesion_only", "TEST - paper protocol: lesion-containing slices only"
                             + (" (extra for this run)" if main_all else ""), [r for r in rows if r["lesion_slice"]]),
                            ("extra_all_slices", "TEST - all brain slices" + (" (MAIN result of this run)" if main_all
                             else " (extra, not in the paper)"), rows)):
        log(f"\n{title} ({len(sel)} slices)")
        groups = {"overall": sel}
        for pid in sorted({r["patient"] for r in sel}):
            groups[pid] = [r for r in sel if r["patient"] == pid]
        summary[key] = {}
        for g, rs in groups.items():
            c = [sum(r[k] for r in rs) for k in ("tp", "fp", "fn", "tn")]
            mt = metrics(*c)
            ds = [r["dice"] for r in rs if r["dice"] != ""]
            dm, dsd = (float(np.mean(ds)), float(np.std(ds))) if ds else (float("nan"), float("nan"))
            dl_ = [r["dice"] for r in rs if r["tp"] + r["fn"] > 0]   # slices with ground-truth lesion: rule-independent
            dlm = float(np.mean(dl_)) if dl_ else float("nan")
            log(f"  {g:10}: F1 {100 * mt['F1']:6.2f} % | Dice {dm:.3f} +- {dsd:.3f} (0-1, mean over {len(ds)} slices)"
                + (f" | Dice lesion slices {dlm:.3f} ({len(dl_)})" if a.dice_empty_one else "") + " | "
                + fmt(mt, ("Precision", "Recall", "IoU", "mAcc")))
            summary[key][g] = dict(mt, dice_mean=dm, dice_std=dsd, dice_slices=len(ds), slices=len(rs),
                                   dice_lesion_slices_mean=dlm, dice_lesion_slices=len(dl_))
    # per-patient 3D Dice: one Dice per patient over all its tested slices (= its brain volume at the
    # 256x256 slice resolution); no lesion in ground truth and none predicted -> 1.0. Mean / std over patients.
    vd = {}
    for pid in sorted({r["patient"] for r in rows}):
        tp, fp, fn = (sum(r[k] for r in rows if r["patient"] == pid) for k in ("tp", "fp", "fn"))
        vd[pid] = (2 * tp + 1e-8) / (2 * tp + fp + fn + 1e-8)
    summary["patient_3d_dice"] = dict(mean=float(np.mean(list(vd.values()))), std=float(np.std(list(vd.values()))),
                                      median=float(np.median(list(vd.values()))), patients=len(vd), per_patient=vd)
    log(f"\nPER-PATIENT 3D DICE (one Dice per patient volume, {len(vd)} patients): mean {np.mean(list(vd.values())):.3f} "
        f"+- {np.std(list(vd.values())):.3f} | median {np.median(list(vd.values())):.3f}")
    if a.lesion_metrics:
        tot = {k: sum(c[k] for c in les.values()) for k in ("n_gt", "gt_detected", "n_pred", "pred_true")}
        summary["lesion_wise"] = {"overall": lesion_summary(tot), **{p: lesion_summary(c) for p, c in sorted(les.items())}}
        o = summary["lesion_wise"]["overall"]
        log(f"\nLESION-WISE (3D, 26-connectivity, {len(les)} patients): ground-truth lesions {o['n_gt']} | detected "
            f"{o['gt_detected']} (recall {100 * o['lesion_recall']:.2f} %) | predicted lesions {o['n_pred']}, true "
            f"{o['pred_true']} (precision {100 * o['lesion_precision']:.2f} %) | false lesions {o['false_lesions']} | "
            f"lesion F1 {100 * o['lesion_F1']:.2f} %")
        with open(out / "test_lesionwise.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["patient", "n_gt", "gt_detected", "n_pred", "pred_true", "false_lesions",
                                           "lesion_recall", "lesion_precision", "lesion_F1"])
            for p, c in summary["lesion_wise"].items():
                w.writerow([p] + [round(c[k], 4) if isinstance(c[k], float) else c[k] for k in
                                  ("n_gt", "gt_detected", "n_pred", "pred_true", "false_lesions", "lesion_recall",
                                   "lesion_precision", "lesion_F1")])
    (out / "test_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"\nper-slice numbers: {out / 'test_slices.csv'}"
        + ("" if a.no_figures else f" | per-slice images: {figdir}"))
    log("F1 = pooled over all pixels of the set (paper metric, %). Dice = per slice, 0-1, averaged over slices where "
        "ground truth or prediction contains lesion (a slice with only false positives has Dice 0)"
        + ("; slices with no lesion and no prediction count as Dice 1 (--dice_empty_one). 'Dice lesion slices' = mean "
           "over slices whose ground truth contains lesion only (not affected by that rule)." if a.dice_empty_one else "."))


# ----------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=40000, help="paper: 40k iterations")
    ap.add_argument("--bs", type=int, default=8, help="paper: 8")
    ap.add_argument("--lr", type=float, default=1e-3, help="paper: 1e-3")
    ap.add_argument("--wd", type=float, default=0.01, help="official: 0.01")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=1000, help="iterations between last.pth saves (infrastructure)")
    # deviations (all off by default)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--loss", choices=["ce", "wce", "wce_dice"], default="ce")
    ap.add_argument("--lesion_weight", type=float, default=3.0, help="only used by --loss wce / wce_dice")
    ap.add_argument("--train_all_slices", action="store_true")
    ap.add_argument("--patience_epochs", type=int, default=0, help="early stopping, in epochs (0 = off)")
    ap.add_argument("--min_epochs", type=int, default=0, help="never early-stop before this epoch")
    ap.add_argument("--stop_at", type=int, default=0, help="fixed short budget in iterations (0 = off)")
    ap.add_argument("--val_all_slices", action="store_true")
    ap.add_argument("--patience_iters", type=int, default=0, help="early stopping patience in iterations (-> epochs)")
    ap.add_argument("--min_iters", type=int, default=0, help="never early-stop before this many iterations (-> epochs)")
    ap.add_argument("--dice_empty_one", action="store_true")
    ap.add_argument("--per_patient_dirs", action="store_true")
    ap.add_argument("--arch", choices=list(ARCHS), default="changeformer")
    ap.add_argument("--lesion_metrics", action="store_true")
    ap.add_argument("--slices25d", action="store_true", help="ours: 2.5D input, channels = slices z-1, z, z+1")
    ap.add_argument("--strong_aug", action="store_true", help="ours: + rotation, elastic, gamma on training slices")
    ap.add_argument("--ckpt", default="", help="checkpoint to test instead of <out>/best_ckpt.pth")
    # run control
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--test_only", action="store_true")
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--no_figures", action="store_true")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # full precision means full precision: on Ampere+ GPUs (A100, L4, ...) PyTorch would otherwise run convolutions in
    # reduced-precision TF32; the paper's V100 has no TF32. (No effect on a T4.)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    global LOG
    LOG = open(out / "log.txt", "a")
    model = ARCHS[a.arch]().to(dev)
    dev_list = [f"lr {a.lr:g}" if a.lr != 1e-3 else "", "AMP" if a.amp else "", f"clip {a.clip:g}" if a.clip else "",
                {"ce": "", "wce": f"loss wCE(x{a.lesion_weight:g})",
                 "wce_dice": f"loss wCE(x{a.lesion_weight:g})+Dice"}[a.loss],
                "train on all slices" if a.train_all_slices else "", "validate on all slices" if a.val_all_slices else "",
                f"early stopping (patience {a.patience_iters} it, min {a.min_iters} it)" if a.patience_iters else "",
                f"early stopping (patience {a.patience_epochs} epochs, min {a.min_epochs} epochs)" if a.patience_epochs else "",
                f"short budget {a.stop_at} it" if a.stop_at else "", f"iters {a.iters}" if a.iters != 40000 else "",
                f"batch {a.bs}" if a.bs != 8 else "", f"wd {a.wd:g}" if a.wd != 0.01 else "",
                f"architecture {a.arch} (ours)" if a.arch != "changeformer" else "",
                "strong augmentation: rotation/elastic/gamma (ours)" if a.strong_aug else "",
                "2.5D input z-1/z/z+1 (ours)" if a.slices25d else ""]
    dev_list = [d for d in dev_list if d]
    log(f"\n{'EXACT PAPER SETUP' if not dev_list else 'DEVIATIONS FROM THE PAPER: ' + ', '.join(dev_list)}"
        f" | GPU {gpu} (TF32 off) | params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | args {vars(a)}")

    if not a.test_only:
        tr = MSChangeDataset(a.data, "train", lesion_only=not a.train_all_slices, augment=True,
                            strong=a.strong_aug, ctx=a.slices25d)
        va = MSChangeDataset(a.data, "val", lesion_only=not a.val_all_slices, ctx=a.slices25d)  # paper: val is lesion-only too
        train_dl = DataLoader(tr, a.bs, shuffle=True, drop_last=False, num_workers=a.workers, pin_memory=True)
        val_dl = DataLoader(va, a.bs, num_workers=a.workers, pin_memory=True)
        ipe = len(train_dl); max_epochs = math.ceil(a.iters / ipe)
        if a.patience_iters:  # early stopping given in iterations -> whole epochs
            a.patience_epochs, a.min_epochs = math.ceil(a.patience_iters / ipe), math.ceil(a.min_iters / ipe)
        log(f"train {'all' if a.train_all_slices else 'lesion'} slices: {len(tr)} | val {'all' if a.val_all_slices else 'lesion'} "
            f"slices: {len(va)} | {ipe} iterations/epoch -> {max_epochs} epochs = {max_epochs * ipe} iterations"
            + (f" | early stopping: patience {a.patience_epochs} epochs, min {a.min_epochs} epochs" if a.patience_epochs else ""))
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0 - e / float(max_epochs + 1))
        scaler = torch.amp.GradScaler("cuda", enabled=a.amp and dev.type == "cuda")
        S = dict(epoch=0, it=0, best=-1.0, best_f1=0.0, best_epoch=0, best_it=0, hist=[], status="running", seconds=0.0)
        if a.resume and (out / "last.pth").exists():
            ck = torch.load(out / "last.pth", map_location=dev, weights_only=False)  # own checkpoint
            if not finite(ck["model"]):
                raise SystemExit("last.pth contains NaN/Inf weights - refusing to resume")
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"]); S = ck["S"]
            log(f"resumed at epoch {S['epoch']}, iteration {S['it']} (best val mF1 {100 * S['best']:.2f})")

        def save_last():
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), S=S), out / "last.pth")

        def write_result():
            (out / "result.json").write_text(json.dumps(dict(S, args=vars(a), deviations=dev_list, gpu=gpu), indent=1))

        last_saved, bad, t0 = S["it"], 0, time.time()
        while S["epoch"] < max_epochs and S["status"] == "running":
            model.train()
            for x1, x2, m, _ in train_dl:
                x1, x2, m = x1.to(dev), x2.to(dev), m.to(dev)
                with torch.autocast(dev.type, enabled=a.amp and dev.type == "cuda"):
                    preds = model(x1, x2)
                loss = loss_fn(preds, m, a)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if a.clip > 0:
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                scaler.step(opt); scaler.update()
                S["it"] += 1
                bad = 0 if torch.isfinite(loss) else bad + 1
                if bad >= 20:
                    S["status"] = "diverged"; log(f"it {S['it']}: loss non-finite for 20 iterations -> DIVERGED"); break
                if S["it"] % 50 == 0:
                    log(f"it {S['it']} (epoch {S['epoch'] + 1}/{max_epochs}) loss {loss.item():.4f} "
                        f"lr {opt.param_groups[0]['lr']:.2e}")
            if S["status"] == "diverged":
                break
            sched.step(); S["epoch"] += 1
            if not finite(model.state_dict()):
                S["status"] = "diverged"; log(f"epoch {S['epoch']}: NaN/Inf weights -> DIVERGED"); break
            v = validate(model, val_dl, dev)
            S["hist"].append([S["epoch"], S["it"], v["mF1"], v["F1"]])
            S["seconds"] = S.get("seconds", 0.0) + time.time() - t0; t0 = time.time()  # measured wall time
            new = v["mF1"] > S["best"]
            if new:
                S.update(best=v["mF1"], best_f1=v["F1"], best_epoch=S["epoch"], best_it=S["it"])
                torch.save(model.state_dict(), out / "best_ckpt.pth")
            log(f"VAL epoch {S['epoch']} it {S['it']}: {fmt(v)}" + ("  -> best (saved)" if new else ""))
            if a.stop_at and S["it"] >= a.stop_at:
                S["status"] = "budget"; log(f"short budget reached ({a.stop_at} iterations)")
            elif (a.patience_epochs and S["epoch"] - S["best_epoch"] >= a.patience_epochs
                  and S["epoch"] >= a.min_epochs):
                S["status"] = "early_stopped"
                log(f"EARLY STOP at epoch {S['epoch']} (iteration {S['it']}): no new best val mF1 for "
                    f"{a.patience_epochs} epochs")
            elif S["epoch"] >= max_epochs:
                S["status"] = "finished"
            if S["status"] != "running" or S["it"] - last_saved >= a.save_every:
                save_last(); last_saved = S["it"]
            write_result()
        if S["status"] == "running":
            S["status"] = "finished"
        write_result()
        log(f"training {S['status']} at epoch {S['epoch']}, iteration {S['it']} "
            f"({S.get('seconds', 0) / 3600:.2f} h measured): best val mF1 {100 * S['best']:.2f} "
            f"(lesion F1 {100 * S['best_f1']:.2f}) at epoch {S['best_epoch']}, iteration {S['best_it']}")
        if a.no_test:
            return
    ck = Path(a.ckpt) if a.ckpt else out / "best_ckpt.pth"
    if not ck.exists():
        raise SystemExit("no best_ckpt.pth - nothing to test")
    model.load_state_dict(torch.load(ck, map_location=dev))
    test(model, a, dev, out)


if __name__ == "__main__":
    main()
