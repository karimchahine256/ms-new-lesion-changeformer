# [phase 1: exact paper reproduction + first deviations (NB01/NB02)]
# train.py: training loop, validation every epoch, best-checkpoint saving, and the final test with all metrics.
"""PHASE 1 - paper-faithful baseline. Train / evaluate ChangeFormerV6 on your preprocessed patients.

Paper   : CE loss, AdamW, lr 1e-3, batch 8, 40k iterations, 256x256, 2 classes (Stable/New),
          metrics F1 / Precision / Recall / IoU of the new-lesion class + mAcc.
Official ChangeFormer (where the paper is silent): multi-scale deep-supervision loss with weights
          [0.5, 0.5, 0.5, 0.8, 1.0], weight decay 0.01, betas (0.9, 0.999), linear LR decay,
          ignore_index 255, inference on the final output only.

Deviations from the paper (documented):
  - lr 1e-4 instead of 1e-3 (1e-3 diverged; 1e-4 is the official ChangeFormer default)
  - optional --amp (mixed precision, speed only)
  - linear decay applied per iteration (paper/official state the schedule, official steps it per epoch)
  - optional --patience N: early stopping after N validations without a new best val F1 (paper: fixed 40k it).
    The LR schedule still decays over the full 40k iterations; only the run is cut short. OFF by default.
Safety (no effect on results): refuses to resume from NaN/Inf weights; stops on divergence without overwriting
checkpoints.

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


def ce(pred, target):  # official cross_entropy: upsample prediction to label size
    if pred.shape[-1] != target.shape[-1]:
        pred = F.interpolate(pred, size=target.shape[1:], mode="bilinear", align_corners=True)
    return F.cross_entropy(pred, target, ignore_index=255)


def metrics(tp, fp, fn, tn):
    e = 1e-8
    prec, rec = tp / (tp + fp + e), tp / (tp + fn + e)
    return {"F1": 2 * tp / (2 * tp + fp + fn + e), "Precision": prec, "Recall": rec,
            "IoU": tp / (tp + fp + fn + e), "mAcc": (rec + tn / (tn + fp + e)) / 2}


@torch.no_grad()
def evaluate(model, dl, dev, vis_dir=None):
    model.eval()
    tot, per = np.zeros(4), defaultdict(lambda: np.zeros(4))
    sd = defaultdict(list)  # per-slice Dice (0-1), only slices whose ground truth contains new lesion
    for a, b, m, names in dl:
        a, b, m = a.to(dev), b.to(dev), m.to(dev)
        p = model(a, b)[-1].argmax(1)
        for i, n in enumerate(names):
            pi, mi = p[i], m[i]
            c = np.array([((pi == 1) & (mi == 1)).sum().item(), ((pi == 1) & (mi == 0)).sum().item(),
                          ((pi == 0) & (mi == 1)).sum().item(), ((pi == 0) & (mi == 0)).sum().item()])
            tot += c; per[n.split("__")[0]] += c
            if c[0] + c[2] > 0:  # TP + FN > 0 -> slice has lesion -> Dice defined
                # Dice = 2*(pred*m).sum() / (pred.sum() + m.sum() + 1e-8)
                sd[n.split("__")[0]].append(2 * c[0] / ((c[0] + c[1]) + (c[0] + c[2]) + 1e-8))
            if vis_dir:
                save_vis(a[i], b[i], mi, pi, Path(vis_dir) / n)
    return metrics(*tot), {k: metrics(*v) for k, v in sorted(per.items())}, dict(sd)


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
    ap.add_argument("--lr", type=float, default=1e-4, help="paper: 1e-3 (diverged) -> 1e-4 (documented deviation)")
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
    ap.add_argument("--patience", type=int, default=0,
                    help="early stopping: validations without a new best val F1 (0 = off, paper setting)")
    ap.add_argument("--min_iters", type=int, default=0, help="never early-stop before this iteration")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    global LOG
    LOG = open(out / "log.txt", "a")
    model = ChangeFormerV6().to(dev)
    log(f"PHASE 1 (paper-faithful) | args: {vars(a)} | params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    def loader(split, lesion_only, train=False):
        ds = MSChangeDataset(a.data, split, lesion_only, augment=train)
        log(f"{split:5} {'lesion-only' if lesion_only else 'all-slices':11}: {len(ds)} slices")
        return DataLoader(ds, a.bs, shuffle=train, drop_last=train, num_workers=a.workers, pin_memory=True)

    if not a.test_only:
        train_dl = loader("train", not a.train_all_slices, train=True)
        val = {"lesion": loader("val", True), "all": loader("val", False)}
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 1 - it / (a.iters + 1))
        use_amp = a.amp and dev.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        it, best, bad, best_it, since_best = 0, -1.0, 0, 0, 0
        if a.resume and (out / "last.pth").exists():
            # own checkpoint (optimizer state + history) -> full unpickling; weights_only=True rejects numpy scalars
            s = torch.load(out / "last.pth", map_location=dev, weights_only=False)
            if not finite(s["model"]):
                raise SystemExit(f"{out / 'last.pth'} contains NaN/Inf weights - refusing to resume. Start a new run.")
            model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
            sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"])
            it, best = s["it"], s["best"]
            best_it, since_best = s.get("best_it", 0), s.get("since_best", 0)
            log(f"resumed at iteration {it} (best val F1 {100 * best:.2f})")
        while it < a.iters:
            model.train()
            for x1, x2, m, _ in train_dl:
                x1, x2, m = x1.to(dev), x2.to(dev), m.to(dev)
                with torch.autocast(dev.type, enabled=use_amp):
                    preds = model(x1, x2)
                    loss = sum(w * ce(p.float(), m) for w, p in zip(WEIGHTS, preds))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                it += 1
                bad = 0 if torch.isfinite(loss) else bad + 1  # AMP may skip an odd inf step; a streak = divergence
                if bad >= 20:
                    log(f"it {it}: loss non-finite for 20 iterations - stopping; checkpoints NOT overwritten")
                    raise SystemExit(1)
                if it % 50 == 0:
                    log(f"it {it}/{a.iters} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e}")
                if it % a.val_every == 0 or it == a.iters:
                    if not finite(model.state_dict()):
                        log(f"it {it}: NaN/Inf weights - stopping; checkpoints NOT overwritten")
                        raise SystemExit(1)
                    res = {k: evaluate(model, dl, dev)[0] for k, dl in val.items()}
                    for k, r in res.items():
                        log(f"VAL {k:6}: {fmt(r)}")
                    if res[a.select_on]["F1"] > best:
                        best, best_it, since_best = float(res[a.select_on]["F1"]), it, 0
                        torch.save(model.state_dict(), out / "best.pth")
                        log(f"  -> saved best (val {a.select_on} F1 {100 * best:.2f})")
                    else:
                        since_best += 1
                    torch.save({"it": it, "best": best, "model": model.state_dict(), "opt": opt.state_dict(),
                                "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                                "best_it": best_it, "since_best": since_best}, out / "last.pth")
                    if a.patience and since_best >= a.patience and it >= a.min_iters:
                        log(f"EARLY STOP at it {it}: no new best val {a.select_on} F1 for {a.patience} validations "
                            f"(best {100 * best:.2f} at it {best_it})")
                        it = a.iters  # leave both loops -> test best.pth
                        break
                    model.train()
                if it >= a.iters:
                    break
        a.ckpt = a.ckpt or str(out / "best.pth")

    model.load_state_dict(torch.load(a.ckpt, map_location=dev))
    for k, lesion_only in (("lesion-only (paper)", True), ("all slices", False)):
        overall, per, sd = evaluate(model, loader("test", lesion_only), dev,
                                vis_dir=out / "vis" if lesion_only else None)
        log(f"\nTEST {k}\n  overall : {fmt(overall)}")
        for pid, r in per.items():
            log(f"  {pid:8}: {fmt(r)}")
        allsd = [d for v in sd.values() for d in v]
        if allsd:
            log(f"  Dice (0-1, mean over {len(allsd)} lesion slices): {np.mean(allsd):.3f} +- {np.std(allsd):.3f} | "
                + " | ".join(f"{k} {np.mean(v):.3f}" for k, v in sorted(sd.items())))
    log(f"\nOverlays (TP yellow, FP red, FN green): {out / 'vis'}")


if __name__ == "__main__":
    main()
