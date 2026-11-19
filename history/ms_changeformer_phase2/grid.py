# [phase 2: grid search (NB03)]
# grid.py: runs the hyper-parameter grid search (short runs over lr / loss / weight decay combinations).
"""PHASE 2 hyper-parameter tuning by grid search (project protocol).

1. Grid  : every combination of the value arrays below (nested loops, no random values; the paper's value is the
           FIRST entry of every array). Each combination trains a short fixed budget (BUDGET iterations, validation
           every VAL_EVERY) - no early stopping. Ranked on validation only.
2. Final : only the best combination is retrained with early stopping (patience 10 validations, >= 10k iterations,
           same rule as phase 1).
3. Test  : the final model is tested ONCE: 2D F1 / pixel Dice (train.py) and 3D voxel Dice (eval_voxel.py).

  python grid.py --data /content/data --root <runs>/phase2_grid                   # 1. grid (resumable)
  python grid.py --data /content/data --root <runs>/phase2_grid --summary         #    ranking table
  python grid.py --data /content/data --root <runs>/phase2_grid --final           # 2. retrain the winner (resumable)
  python grid.py --data /content/data --root <runs>/phase2_grid --test --patients <MyDrive>/patients.txt   # 3.
"""
import argparse, csv, json, subprocess, sys
from pathlib import Path

# ------------------------------------------------------------------ the grid (paper value first in every array)
LEARNING_RATES = [1e-3, 3e-4, 1e-4]           # paper: 1e-3
LOSSES = ["ce", "wce_dice"]                   # paper: CE | weighted CE (lesion x3) + soft Dice
TRAIN_SLICES = ["lesion", "all"]              # paper: lesion-containing slices only | all brain slices
# fixed for every grid run
BUDGET, VAL_EVERY = 2000, 500                 # short run per combination
RANK_ON = "lesion"                            # rank + final checkpoint on val lesion-only F1 (paper metric); "all" = whole-scan view
COMMON = ["--amp", "--clip", "1.0", "--bs", "8"]   # clip: phase-2 deviation, lets lr 1e-3 train instead of diverging
FINAL_ES = ["--patience", "10", "--min_iters", "10000"]

LOSS_ARGS = {"ce": ["--loss", "ce"], "wce_dice": ["--loss", "ce_dice", "--lesion_weight", "3"]}
SLICE_ARGS = {"lesion": [], "all": ["--train_all_slices"]}


def build_grid():
    grid = {}
    for lr in LEARNING_RATES:
        for loss in LOSSES:
            for sl in TRAIN_SLICES:
                name = f"lr{lr:.0e}_{loss}_{sl}".replace("e-0", "e-")
                grid[name] = ["--lr", str(lr)] + LOSS_ARGS[loss] + SLICE_ARGS[sl]
    return grid


GRID = build_grid()
DONE = {"finished", "early_stopped", "budget", "diverged"}


def read(run):
    f = run / "result.json"
    return json.loads(f.read_text()) if f.exists() else None


def stream(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def train(run, args):
    r = read(run)
    if r and r["status"] in DONE:
        print(f"[{run.name}] already {r['status']} - skipping"); return
    cmd = [sys.executable, "-u", "train.py", "--data", A.data, "--out", str(run), "--no_test"] + args
    if (run / "last.pth").exists():
        cmd.append("--resume")
    print(f"\n================ [{run.name}] {' '.join(args)} ================", flush=True)
    code = stream(cmd)
    r = read(run)
    print(f"[{run.name}] exit {code}, status {r['status'] if r else 'no result'}")


def summary(root):
    k = 2 if RANK_ON == "all" else 1  # hist rows: [it, val lesion F1, val all-slices F1]
    rows = []
    for name, args in GRID.items():
        r = read(root / name)
        row = dict(config=name, lr=args[1], loss=args[3] + ("+w3" if "--lesion_weight" in args else ""),
                   slices="all" if "--train_all_slices" in args else "lesion")
        if r is None:
            rows.append(dict(row, status="not run")); continue
        h = r.get("hist", [])
        best = max(h, key=lambda x: x[k]) if h else None
        rows.append(dict(row, status=r["status"],
                         best_val_all_f1=round(100 * best[2], 2) if best else "",
                         best_val_lesion_f1=round(100 * best[1], 2) if best else "",
                         at_it=best[0] if best else "", score=best[k] if best else -1))
    with open(root / "grid_summary.csv", "w", newline="") as f:
        cols = ["config", "lr", "loss", "slices", "status", "best_val_all_f1", "best_val_lesion_f1", "at_it"]
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"\n{'config':28} {'status':9} {'val all F1':>10} {'val lesion F1':>13} {'at it':>6}")
    for r in sorted(rows, key=lambda r: -r.get("score", -1)):
        print(f"{r['config']:28} {r['status']:9} {r.get('best_val_all_f1', ''):>10} "
              f"{r.get('best_val_lesion_f1', ''):>13} {r.get('at_it', ''):>6}")
    ok = [r for r in rows if r["status"] in ("budget", "finished", "early_stopped")]
    win = max(ok, key=lambda r: r["score"])["config"] if ok else None
    print(f"\nranked on best val {'all-slices' if RANK_ON == 'all' else 'lesion-only'} F1; "
          f"{len(ok)}/{len(GRID)} combinations done; winner: {win}")
    return win


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--only", default="", help="comma-separated combination names")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--final", action="store_true", help="retrain the winner with early stopping")
    ap.add_argument("--test", action="store_true", help="test the final model once (2D + voxel)")
    ap.add_argument("--patients", default="", help="patients.txt (for --test voxel Dice)")
    A = ap.parse_args()
    root = Path(A.root); root.mkdir(parents=True, exist_ok=True)

    if A.summary:
        summary(root); return
    if A.final or A.test:
        win = summary(root)
        if win is None or len([n for n in GRID if (read(root / n) or {}).get("status") in DONE]) < len(GRID):
            sys.exit("finish the whole grid first")
        final = root / f"FINAL_{win}"
        if A.final:
            train(final, GRID[win] + COMMON + ["--select_on", RANK_ON, "--val_every", "1000"] + FINAL_ES)
            return
        if not (final / "best.pth").exists():
            sys.exit("run --final first")
        if not A.patients:
            sys.exit("--test needs --patients <path to patients.txt>")
        print(f"\n=== TEST of {final.name} (2D F1 + pixel Dice) ===", flush=True)
        stream([sys.executable, "-u", "train.py", "--data", A.data, "--out", str(final), "--test_only",
                "--ckpt", str(final / "best.pth"), "--select_on", RANK_ON])
        print(f"\n=== TEST of {final.name} (3D voxel Dice) ===", flush=True)
        stream([sys.executable, "-u", "eval_voxel.py", "--ckpt", str(final / "best.pth"), "--patients", A.patients,
                "--split", "test", "--out", str(final / "voxel")])
        return

    names = [n for n in A.only.split(",") if n] or list(GRID)
    for n in names:
        if n not in GRID:
            sys.exit(f"unknown combination {n}; choose from {list(GRID)}")
    print(f"grid: {len(GRID)} combinations x {BUDGET} iterations (val every {VAL_EVERY}), ranked on val {RANK_ON} F1")
    for n in names:
        train(root / n, GRID[n] + COMMON + ["--select_on", RANK_ON, "--val_every", str(VAL_EVERY),
                                            "--stop_at", str(BUDGET)])
    summary(root)


if __name__ == "__main__":
    main()
