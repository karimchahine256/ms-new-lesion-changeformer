# [early version of the package]
# train.py: training loop, validation every epoch, best-checkpoint saving, and the final test with all metrics.
"""Train / evaluate ChangeFormerV6 on your preprocessed patients.

Paper   : CE loss, AdamW, lr 1e-3, batch 8, 40k iterations, 256x256, 2 classes (Stable/New),
          metrics F1 / Precision / Recall / IoU of the new-lesion class + mAcc.
Official ChangeFormer (where the paper is silent): multi-scale deep-supervision loss with weights
          [0.5, 0.5, 0.5, 0.8, 1.0], weight decay 0.01, betas (0.9, 0.999), linear LR decay,
          ignore_index 255, inference on the final output only.

PHASE 2 options (all off by default -> default run = PHASE 1 paper-faithful baseline; data splits unchanged).
Each one is a deviation from the paper and must only be used for phase-2 runs:
  --loss ce_dice --lesion_weight W   class-weighted CE + soft Dice (fights the background/lesion imbalance)
  --clip 1.0                         gradient-norm clipping
  --strong_aug                       extra +-15 deg rotation augmentation
  --sweep_thr                        pick the lesion-probability threshold on VAL, then apply it to TEST
  --thr T                            fixed threshold (default 0.5 = argmax)

Evaluation is reported twice:
  lesion-only slices -> comparable with the paper's Table I
  all brain slices   -> realistic (includes false positives on lesion-free slices)
"""
import argparse, random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from dataset import MSChangeDataset
from model import ChangeFormerV6

WEIGHTS = [0.5, 0.5, 0.5, 0.8, 1.0]  # official multi_pred_weights
LOG = None


def log(*s):  # print + append to <out>/log.txt (survives Colab disconnects if <out> is on Drive)
    msg = " ".join(map(str, s)); print(msg)
    if LOG:
        LOG.write(msg + "\n"); LOG.flush()


def ce(pred, target, cw=None, dice=False):  # official cross_entropy: upsample prediction to label size
    if pred.shape[-1] != target.shape[-1]:
        pred = F.interpolate(pred, size=target.shape[1:], mode="bilinear", align_corners=True)
    loss = F.cross_entropy(pred, target, weight=cw, ignore_index=255)
    if dice:  # soft Dice on the lesion class, ignoring padded (255) pixels
        valid = (target != 255).float()
        p = pred.softmax(1)[:, 1] * valid
        t = (target == 1).float() * valid
        loss = loss + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return loss


def metrics(tp, fp, fn, tn):
    e = 1e-8
    prec, rec = tp / (tp + fp + e), tp / (tp + fn + e)
    return {"F1": 2 * tp / (2 * tp + fp + fn + e), "Precision": prec, "Recall": rec,
            "IoU": tp / (tp + fp + fn + e), "mAcc": (rec + tn / (tn + fp + e)) / 2}


@torch.no_grad()
def evaluate(model, dl, dev, vis_dir=None, thr=0.5):
    model.eval()
    tot, per = np.zeros(4), defaultdict(lambda: np.zeros(4))
    for a, b, m, names in dl:
        a, b, m = a.to(dev), b.to(dev), m.to(dev)
        p = (model(a, b)[-1].float().softmax(1)[:, 1] > thr).long()
        for i, n in enumerate(names):
            pi, mi = p[i], m[i]
            c = np.array([((pi == 1) & (mi == 1)).sum().item(), ((pi == 1) & (mi == 0)).sum().item(),
                          ((pi == 0) & (mi == 1)).sum().item(), ((pi == 0) & (mi == 0)).sum().item()])
            tot += c; per[n.split("__")[0]] += c
            if vis_dir:
                save_vis(a[i], b[i], mi, pi, Path(vis_dir) / n)
    return metrics(*tot), {k: metrics(*v) for k, v in sorted(per.items())}


@torch.no_grad()
def sweep_threshold(model, dl, dev, thrs):
    """One pass over VAL: TP/FP/FN/TN for every threshold; returns (best_thr, results)."""
    model.eval()
    cnt = np.zeros((len(thrs), 4))
    for a, b, m, _ in dl:
        a, b, m = a.to(dev), b.to(dev), m.to(dev)
        prob = model(a, b)[-1].float().softmax(1)[:, 1]
        for k, t in enumerate(thrs):
            p = prob > t
            cnt[k] += [(p & (m == 1)).sum().item(), (p & (m == 0)).sum().item(),
                       (~p & (m == 1)).sum().item(), (~p & (m == 0)).sum().item()]
    res = [metrics(*c) for c in cnt]
    k = int(np.argmax([r["F1"] for r in res]))
    return thrs[k], list(zip(thrs, res))


def finite(state):  # True if every floating tensor in a state dict is free of NaN/Inf
    return all(torch.isfinite(v).all().item() for v in state.values() if torch.is_tensor(v) and v.is_floating_point())


def save_vis(a, b, gt, pred, path):
    g = lambda t: ((t[0] * 0.5 + 0.5).clamp(0, 1) * 255).byte().cpu().numpy()
    A, B = g(a), g(b)
    gt, pred = gt.cpu().numpy() == 1, pred.cpu().numpy() == 1
    ov = np.stack([B] * 3, -1)
    ov[pred & gt], ov[pred & ~gt], ov[~pred & gt] = [255, 255, 0], [255, 0, 0], [0, 255, 0]  # TP / FP / FN
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([np.stack([A] * 3, -1), np.stack([B] * 3, -1), ov], 1)).save(path)


def fmt(r):
    return " | ".join(f"{k} {100 * v:6.2f}" for k, v in r.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/changeformer")
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--select_on", choices=["lesion", "all"], default="lesion",
                    help="which val F1 picks the best checkpoint")
    ap.add_argument("--train_all_slices", action="store_true", help="also train on lesion-free slices (paper: no)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pth")
    ap.add_argument("--test_only", action="store_true")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--loss", choices=["ce", "ce_dice"], default="ce")
    ap.add_argument("--lesion_weight", type=float, default=1.0, help="CE weight of the lesion class")
    ap.add_argument("--clip", type=float, default=0.0, help="max grad norm (0 = off)")
    ap.add_argument("--strong_aug", action="store_true")
    ap.add_argument("--thr", type=float, default=0.5, help="lesion-probability threshold for test")
    ap.add_argument("--sweep_thr", action="store_true", help="choose threshold on val, apply to test")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    global LOG
    LOG = open(out / "log.txt", "a")
    model = ChangeFormerV6().to(dev)
    cw = torch.tensor([1.0, a.lesion_weight], device=dev)
    log(f"args: {vars(a)}")

    def loader(split, lesion_only, train=False):
        ds = MSChangeDataset(a.data, split, lesion_only, augment=train, strong_aug=a.strong_aug)
        log(f"{split:5} {'lesion-only' if lesion_only else 'all-slices':11}: {len(ds)} slices")
        return DataLoader(ds, a.bs, shuffle=train, drop_last=train, num_workers=a.workers, pin_memory=True)

    if not a.test_only:
        train_dl = loader("train", not a.train_all_slices, train=True)
        val = {"lesion": loader("val", True), "all": loader("val", False)}
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 1 - it / (a.iters + 1))
        use_amp = a.amp and dev.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        it, best, bad = 0, -1.0, 0
        if a.resume and (out / "last.pth").exists():
            s = torch.load(out / "last.pth", map_location=dev)
            if not finite(s["model"]):
                raise SystemExit(f"{out / 'last.pth'} contains NaN/Inf weights - refusing to resume. Start a new run.")
            model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
            sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"])
            it, best = s["it"], s["best"]
            log(f"resumed at iteration {it} (best val F1 {100 * best:.2f})")
        while it < a.iters:
            model.train()
            for x1, x2, m, _ in train_dl:
                x1, x2, m = x1.to(dev), x2.to(dev), m.to(dev)
                with torch.autocast(dev.type, enabled=use_amp):
                    preds = model(x1, x2)
                    loss = sum(w * ce(p.float(), m, cw, a.loss == "ce_dice") for w, p in zip(WEIGHTS, preds))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if a.clip > 0:
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                scaler.step(opt); scaler.update(); sched.step()
                it += 1
                bad = 0 if torch.isfinite(loss) else bad + 1  # AMP may skip an odd inf step; a streak means divergence
                if bad >= 20:
                    log(f"it {it}: loss non-finite for 20 iterations - stopping; last.pth / best.pth were NOT overwritten")
                    raise SystemExit(1)
                if it % 50 == 0:
                    log(f"it {it}/{a.iters} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e}")
                if it % a.val_every == 0 or it == a.iters:
                    if not finite(model.state_dict()):
                        log(f"it {it}: NaN/Inf weights - stopping; last.pth / best.pth were NOT overwritten")
                        raise SystemExit(1)
                    res = {k: evaluate(model, dl, dev)[0] for k, dl in val.items()}
                    for k, r in res.items():
                        log(f"VAL {k:6}: {fmt(r)}")
                    if res[a.select_on]["F1"] > best:
                        best = res[a.select_on]["F1"]; torch.save(model.state_dict(), out / "best.pth")
                        log(f"  -> saved best (val {a.select_on} F1 {100 * best:.2f})")
                    torch.save({"it": it, "best": best, "model": model.state_dict(), "opt": opt.state_dict(),
                                "sched": sched.state_dict(), "scaler": scaler.state_dict()}, out / "last.pth")
                    model.train()
                if it >= a.iters:
                    break
        a.ckpt = a.ckpt or str(out / "best.pth")

    model.load_state_dict(torch.load(a.ckpt, map_location=dev))
    thr = a.thr
    if a.sweep_thr:
        thr, table = sweep_threshold(model, loader("val", a.select_on == "lesion"),
                                     dev, [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)])
        log(f"\nVAL threshold sweep ({a.select_on} slices):")
        for t, r in table:
            log(f"  thr {t:.2f}: {fmt(r)}")
        log(f"  -> using threshold {thr:.2f} on TEST")
    for k, lesion_only in (("lesion-only (paper)", True), ("all slices", False)):
        overall, per = evaluate(model, loader("test", lesion_only), dev,
                                vis_dir=out / "vis" if lesion_only else None, thr=thr)
        log(f"\nTEST {k} (threshold {thr:.2f})\n  overall : {fmt(overall)}")
        for pid, r in per.items():
            log(f"  {pid:8}: {fmt(r)}")
    log(f"\nOverlays (TP yellow, FP red, FN green): {out / 'vis'}")


if __name__ == "__main__":
    main()
