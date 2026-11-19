# ---------------------------------------------------------------------------------------------------------------
# NB10_select_patient_dice.py
# What it does: Adds checkpoint selection by mean per-patient 3D Dice on validation (--select_by) and restarts NB10 training.
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ===================== NB10 RESTART – checkpoint selection by mean per-patient 3D Dice on val =====================
# Run in the SAME runtime (data and model.py already set up). Stop the running training cell first.

# 1) add --select_by to train.py (only once)
p = '/content/ms_code/train.py'; s = open(p).read()
if 'select_by' in s:
    print('train.py already patched')
else:
    old_val = '''@torch.no_grad()
    def validate(model, dl, dev):
        model.eval()
        c = np.zeros(4)
        for a, b, m, _ in dl:
            p = model(a.to(dev), b.to(dev))[-1].argmax(1)
            m = m.to(dev)
            c += [((p == 1) & (m == 1)).sum().item(), ((p == 1) & (m == 0)).sum().item(),
                  ((p == 0) & (m == 1)).sum().item(), ((p == 0) & (m == 0)).sum().item()]
        return metrics(*c)'''
    new_val = '''@torch.no_grad()
    def validate(model, dl, dev):
        model.eval()
        c = np.zeros(4)
        per = {}                                          # per val patient: tp, fp, fn (for the per-patient 3D Dice)
        for a, b, m, names in dl:
            p = model(a.to(dev), b.to(dev))[-1].argmax(1)
            m = m.to(dev)
            c += [((p == 1) & (m == 1)).sum().item(), ((p == 1) & (m == 0)).sum().item(),
                  ((p == 0) & (m == 1)).sum().item(), ((p == 0) & (m == 0)).sum().item()]
            tp_ = ((p == 1) & (m == 1)).sum((1, 2)).tolist(); fp_ = ((p == 1) & (m == 0)).sum((1, 2)).tolist()
            fn_ = ((p == 0) & (m == 1)).sum((1, 2)).tolist()
            for i, n in enumerate(names):
                q = per.setdefault(n[:-4].split("__")[0], [0, 0, 0])
                q[0] += tp_[i]; q[1] += fp_[i]; q[2] += fn_[i]
        r = metrics(*c)
        # mean per-patient 3D Dice: every val patient counts equally, whatever its lesion volume
        r["pDice"] = float(np.mean([(2 * t + 1e-8) / (2 * t + f + n + 1e-8) for t, f, n in per.values()]))
        return r'''
    assert old_val in s; s = s.replace(old_val, new_val)
    old = '            new = v["mF1"] > S["best"]'
    assert old in s
    s = s.replace(old, '            new = v[a.select_by] > S["best"]')
    old = '''            log(f"VAL epoch {S['epoch']} it {S['it']}: {fmt(v)}" + ("  -> best (saved)" if new else ""))'''
    assert old in s
    s = s.replace(old, '''            log(f"VAL epoch {S['epoch']} it {S['it']}: {fmt(v)} | pDice {v['pDice']:.3f}" + ("  -> best (saved)" if new else ""))''')
    old = '''    ap.add_argument("--quiet_test",'''
    assert old in s
    s = s.replace(old, '''    ap.add_argument("--select_by", choices=["mF1", "pDice"], default="mF1",
                        help="checkpoint selection on val: pooled mF1 (paper) or mean per-patient 3D Dice")
    ''' + old)
    old = '''f"architecture {a.arch} (ours)" if a.arch != "changeformer" else "",'''
    assert old in s
    s = s.replace(old, old + '''
                    "checkpoint selection by mean per-patient 3D Dice on val (ours)" if a.select_by == "pDice" else "",''')
    s = s.replace("best val mF1 {100 * S['best']:.2f}", "best val {a.select_by} {100 * S['best']:.2f}")
    s = s.replace("no new best val mF1 for", "no new best val {a.select_by} for")
    open(p, 'w').write(s); print('train.py patched: --select_by available')

# 2) delete the first NB10 attempt (it used mF1 selection) so this is a clean new run
import os, glob
for f in glob.glob(f'{RUNS}/*.pth') + [f'{RUNS}/result.json', f'{RUNS}/log.txt']:
    if os.path.exists(f): os.remove(f); print('removed', os.path.basename(f))

# 3) train NB10 again, selecting the best epoch by mean per-patient 3D Dice on val
FIGURES = True
%cd /content/ms_code
ARGS = ('--lr 1e-4 --loss wce --wd 1e-3 '
        '--train_all_slices --val_all_slices '
        '--dice_empty_one --per_patient_dirs '
        '--arch changeformer_diff_gn --lesion_metrics --slices25d '
        '--fig_lesions_only --quiet_test '
        '--select_by pDice')
EXTRA = ('' if FIGURES else ' --no_figures') + (' --resume' if os.path.exists(f'{RUNS}/last.pth') else '')
print('resuming' if '--resume' in EXTRA else 'new run', '->', RUNS)
!python -u train.py --data /content/data --out "$RUNS" $ARGS $EXTRA
from google.colab import drive; drive.flush_and_unmount(); drive.mount('/content/drive')
