# [v4: validation on all slices, per-patient test folders, Dice=1 for empty slices (NB06)]
# grid.py: runs the hyper-parameter grid search (short runs over lr / loss / weight decay combinations).
"""Notebook 3 - hyper-parameter tuning by grid search.

Every combination of the arrays below (nested loops, no random values). The FIRST value of every array is the
paper's, so  lr1e-3_ce_lesion_clip0  is the paper setup and  lr1e-4_ce_lesion_clip0  is our phase-1 setup.
1. grid : each combination trains a short fixed budget (BUDGET iterations, full 40k LR schedule, validation every
          epoch), no early stopping; ranked on its best val mF1 (official checkpoint-selection metric).
2. final: only the best combination is retrained with early stopping (patience 100 epochs, never before epoch 100)
          and tested ONCE (per-slice numbers + figures, F1 and Dice).
Every run: full precision (no AMP), AdamW (paper), no gradient clipping, lesion-only slices (paper protocol).
Each run records its measured wall time; the summary projects the total grid time from those measurements.

  python grid.py --data /content/data --root <runs>/nb3_grid             # 1. grid (resumable)
  python grid.py --data /content/data --root <runs>/nb3_grid --shard 1 --of 3   # same, split over 3 runtimes
  python grid.py --data /content/data --root <runs>/nb3_grid --summary   #    ranking table
  python grid.py --data /content/data --root <runs>/nb3_grid --final     # 2. final run + single test (resumable)
"""
import argparse, csv, json, subprocess, sys
from pathlib import Path

LEARNING_RATES = [1e-3, 1e-4, 1e-5]          # paper 1e-3 | phase 1 1e-4 | 1e-5            (powers of 10)
LOSSES = ["ce", "wce", "wce_dice"]           # paper CE   | weighted CE (lesion x3) | weighted CE (x3) + soft Dice
WEIGHT_DECAYS = [1e-2, 1e-3, 1e-4]           # official 1e-2 | 1e-3 | 1e-4                     (powers of 10)
BUDGET = 2000                                # short run per combination (iterations)
TARGET_HOURS = 20                            # time frame for the whole grid
COMMON = []                                  # no AMP
FINAL = ["--patience_epochs", "100", "--min_epochs", "100"]
DONE = {"finished", "early_stopped", "budget", "diverged"}


def lr_name(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


def build_grid():
    grid = {}
    for lr in LEARNING_RATES:
        for loss in LOSSES:
            for wd in WEIGHT_DECAYS:
                grid[f"lr{lr_name(lr)}_{loss}_wd{lr_name(wd)}"] = ["--lr", str(lr), "--loss", loss, "--wd", str(wd)]
    return grid


GRID = build_grid()
TAGS = {"lr1e-3_ce_wd1e-2": "paper setup", "lr1e-4_ce_wd1e-2": "phase-1 setup"}


def read(run):
    f = run / "result.json"
    return json.loads(f.read_text()) if f.exists() else None


def stream(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def run(run_dir, args, data):
    r = read(run_dir)
    if r and r["status"] in DONE:
        print(f"[{run_dir.name}] already {r['status']} - skipping"); return
    cmd = [sys.executable, "-u", "train.py", "--data", data, "--out", str(run_dir)] + args
    if (run_dir / "last.pth").exists():
        cmd.append("--resume")
    print(f"\n================ [{run_dir.name}] {' '.join(args)} ================", flush=True)
    code = stream(cmd)
    r = read(run_dir)
    print(f"[{run_dir.name}] exit {code}, status {r['status'] if r else 'no result'}")


def summary(root):
    rows = []
    for name in GRID:
        r = read(root / name)
        row = dict(combination=name, note=TAGS.get(name, ""))
        if r is None:
            rows.append(dict(row, status="not run", score=-1)); continue
        rows.append(dict(row, status=r["status"], hours=round(r.get("seconds", 0) / 3600, 2), gpu=r.get("gpu", "?"),
                         best_val_mF1=round(100 * r["best"], 2),
                         lesion_F1_at_best=round(100 * r["best_f1"], 2), best_it=r["best_it"], last_it=r["it"],
                         score=r["best"] if r["status"] != "diverged" else -1))
    rows.sort(key=lambda r: -r["score"])
    with open(root / "grid_summary.csv", "w", newline="") as f:
        cols = ["combination", "note", "status", "best_val_mF1", "lesion_F1_at_best", "best_it", "last_it", "hours", "gpu"]
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"\n{'rank':4} {'combination':30} {'status':9} {'val mF1':>8} {'lesion F1':>9} {'best it':>7}  note")
    for i, r in enumerate(rows, 1):
        print(f"{i:4} {r['combination']:30} {r['status']:9} {r.get('best_val_mF1', ''):>8} "
              f"{r.get('lesion_F1_at_best', ''):>9} {r.get('best_it', ''):>7}  {r['note']}")
    done = [r for r in rows if r["status"] in DONE]
    ok = [r for r in rows if r["status"] in ("budget", "finished", "early_stopped")]
    win = ok[0]["combination"] if ok else None
    print(f"\n{len(done)}/{len(GRID)} combinations done (diverged runs count as done, never as winner). "
          f"Ranked on best val mF1. Winner: {win}")
    by_gpu = {}
    for r in rows:
        if r["status"] == "budget" and r.get("hours"):
            by_gpu.setdefault(r["gpu"], []).append(r["hours"])
    for gname, hs in by_gpu.items():
        per = sum(hs) / len(hs)
        print(f"MEASURED on {gname}: {per * 60:.0f} min per combination ({len(hs)} runs) -> whole grid on one such GPU "
              f"{per * len(GRID):.1f} h (target {TARGET_HOURS} h)")
    if by_gpu:
        print("GPUs used: " + ", ".join(f"{k} ({len(v)} runs)" for k, v in by_gpu.items()))
    else:
        print(f"no measured run yet - projected time unknown (target {TARGET_HOURS} h; estimate, not measured: "
              f"~44 min per combination -> ~{44 * len(GRID) / 60:.0f} h)")
    return win, len(done) == len(GRID)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--only", default="", help="comma-separated combination names")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--shard", type=int, default=1, help="this runtime's part (1..--of) when splitting the grid")
    ap.add_argument("--of", type=int, default=1, help="number of runtimes the grid is split over")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    root = Path(a.root); root.mkdir(parents=True, exist_ok=True)
    if a.summary:
        summary(root); return
    if a.final:
        win, complete = summary(root)
        if not complete or win is None:
            sys.exit("finish the whole grid first")
        run(root / f"FINAL_{win}", GRID[win] + COMMON + FINAL, a.data)  # trains, then tests best_ckpt once
        return
    if not 1 <= a.shard <= a.of:
        sys.exit("--shard must be between 1 and --of")
    names = [n for n in a.only.split(",") if n] or list(GRID)[a.shard - 1::a.of]
    bad = [n for n in names if n not in GRID]
    if bad:
        sys.exit(f"unknown combination(s) {bad}; choose from {list(GRID)}")
    print(f"grid: {len(GRID)} combinations x {BUDGET} iterations, full precision; this runtime: part {a.shard}/{a.of} "
          f"= {len(names)} combinations: {names}")
    for n in names:
        run(root / n, GRID[n] + COMMON + ["--stop_at", str(BUDGET), "--no_test"], a.data)
    summary(root)


if __name__ == "__main__":
    main()
