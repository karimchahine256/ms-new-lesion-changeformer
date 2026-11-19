# Phase 2 — hyper-parameter tuning by grid search (project protocol)

Same data, patients, 7/2/3 split, preprocessing, model (41.0M ChangeFormerV6, from scratch) and paper augmentations
as phase 1. No pretrained weights, no external data. With no phase-2 flags, `train.py` is identical to phase 1.

## Protocol
1. **Grid search** over value arrays with nested loops (no random values). The paper's value is the first entry of
   every array, so the paper configuration is one of the combinations:

   | Hyper-parameter | Values (paper first) |
   |---|---|
   | Learning rate | 1e-3 (paper), 3e-4, 1e-4 |
   | Loss | CE (paper), weighted CE (lesion x3) + soft Dice |
   | Training slices | lesion-containing only (paper), all brain slices |

   3 x 2 x 2 = **12 combinations**. Batch size fixed at the paper's 8 (it interacts with lr and would double the grid).
2. **Short run per combination**: a fixed 2,000 iterations, validation every 500, **no early stopping**. The LR
   schedule is still planned over 40k iterations, so a short run is the start of a full run.
3. **Ranking on validation only**: best val **lesion-only** F1 (the paper's metric); val all-slices F1 is recorded
   too. Saved as `grid_summary.csv`. (Switch `RANK_ON = "all"` in grid.py to rank on the whole-scan view instead.)
4. **Only the winner is retrained, with early stopping** (patience 10 validations, never before 10k iterations,
   the same rule as phase 1), checkpoint chosen on val lesion-only F1.
5. **Tested once**: 2D F1 + mean per-slice pixel Dice (lesion-only and all slices) and 3D voxel Dice per patient.

## Phase-2 deviations from the paper (document in the report)
| Change | Applies to | Why |
|---|---|---|
| Gradient clipping, max norm 1.0 | all runs | stability; without it the paper's lr 1e-3 diverged |
| Learning rate 3e-4 / 1e-4 | grid values | 1e-3 diverged in phase 1 |
| Weighted CE (lesion x3) + soft Dice | grid value | new-lesion pixels are a tiny minority; phase 1 recall 56% |
| Training on all brain slices | grid value | phase 1 trained on lesion slices only and over-segments whole scans (voxel Dice 11.3) |
| Selection on val lesion-only F1 | ranking + final checkpoint | the paper's metric (all-slices F1 recorded too) |
| Early stopping | final run only | project protocol |
| Short 2,000-iteration runs | grid only | project protocol (rank combinations cheaply) |

Kept identical to phase 1: threshold 0.5 (argmax), batch 8, AdamW wd 0.01, linear decay over 40k it, AMP,
deep-supervision weights, augmentations.

## Caveat for the report
A 2,000-iteration run ranks how fast a combination learns, not where it ends up; phase-1 runs peaked at ~1,000
iterations on val, so this budget covers the useful part of training here. Val has 2 patients (466 slices), so
small differences between combinations can be noise.
