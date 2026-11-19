# Protocol — what comes from where

Paper: Alaoui Belghiti, Mikram, Rhanoui, "Transformer-Driven segmentation of New Lesions in Multiple Sclerosis
scans", SITA 2023. Official code: github.com/wgcban/ChangeFormer (ChangeFormerV6).

## From the paper (stated)
| Item | Value |
|---|---|
| Model | ChangeFormer (Siamese hierarchical transformer encoder, 4 difference modules, MLP decoder, 2 classes) |
| Slices | med2image 2D slices; slices without brain and slices **without MS lesions removed in preprocessing, before the train/val/test split** -> train, val and test are all lesion-only |
| Image size | 256 x 256 |
| Augmentation | random flips, random re-scale (0.8-1.2), crop, Gaussian blur, random color jitter |
| Loss / optimizer | cross-entropy, AdamW |
| Learning rate / batch / length | 0.001, 8, 40k iterations |
| Metrics | F1, IoU of the new-lesion class; precision, recall; mAcc; on the test set |

## From the official ChangeFormer code (paper silent)
| Item | Value |
|---|---|
| Architecture details | dims 64/128/320/512, depths 3/3/4/3, heads 1/2/4/8, MLP ratio 4, SR 8/4/2/1, 7x7 patch embeddings (stride 4/2/2/2), dropout/attn-drop/drop-path 0.1, decoder embed 256 -> 41.0M params (official reports 41.03M) |
| Init | normal(0, 0.02) Conv/Linear, BatchNorm weight N(1, 0.02), biases 0 |
| Loss details | multi-scale deep supervision, weights [0.5, 0.5, 0.5, 0.8, 1.0], **label nearest-resized to each prediction size**, ignore index 255 |
| Optimizer details | AdamW betas (0.9, 0.999), weight decay 0.01 |
| LR schedule | linear, lr = 1 - epoch / (max_epochs + 1), stepped **once per epoch** |
| Validation / checkpoint | validate every epoch; keep the checkpoint with the best val **mF1** (mean F1 of both classes); test loads it (`best_ckpt`) |
| Prediction | argmax of the final output |
| Precision / clipping | full precision (no AMP), no gradient clipping |
| Augmentation implementation | hflip p0.5, vflip p0.5, scale + random crop/pad (image fill 0, label fill 255), Gaussian blur radius U(0,1), ColorJitter(0.3,0.3,0.3,0.3) per image, normalise mean/std 0.5 |

## Known difference from the official code that we keep
- The official ChangeFormerV6 training script starts from pretrained ChangeFormer weights. The paper does not say;
  our rules forbid pretrained weights -> **trained from scratch**.

## Not from the paper or the official code (our choices)
| Item | Choice |
|---|---|
| Data | private patient data, 12 scan pairs (10 people), split 7 / 2 / 3 chosen by us |
| Epochs | 40k iterations -> max_epochs = ceil(40000 / iterations per epoch) (arithmetic) |
| Seed | 0 |
| Checkpoint saving | last.pth every ~1000 iterations for resuming (infrastructure, no effect on results) |
| Precision | full FP32 everywhere: no AMP, and TF32 switched off (Ampere+ GPUs would otherwise use reduced-precision TF32; the paper's V100 has none). The GPU name is logged and saved for every run |
| Divergence guard | stops a run whose loss stays NaN/Inf; the best checkpoint before divergence is tested |
| Extra evaluation | all brain slices (labelled "extra, not in the paper"); per-slice Dice 0-1; per-slice CSV + figures |

## The three notebooks
All runs: full precision (no AMP), AdamW, no gradient clipping, lesion-only train/val/test (paper protocol).

| Notebook | Flags | Deviations from the paper |
|---|---|---|
| 1 Exact paper | none | none (except: from scratch, our data/split) |
| 2 Phase 1 | `--lr 1e-4 --patience_epochs 100 --min_epochs 100` | lr 1e-4 (1e-3 collapsed/diverged before), early stopping by epochs |
| 3 Phase 2 grid | see grid.py | grid: lr {1e-3, 1e-4, 1e-5} x loss {CE, wCE(x3), wCE(x3)+Dice} x weight decay {1e-2, 1e-3, 1e-4} = 27 short runs (2,000 it), ranked on val mF1; winner retrained with early stopping (100 epochs), tested once |

### Early stopping by epochs (our choice of values)
1 epoch = 35 iterations here (279 lesion slices / batch 8), far shorter than typical epochs, and validation (34 lesion
slices) is noisy. A small patience (e.g. 10 epochs = 350 iterations) would stop runs on noise; we use 100 epochs
(~3,500 iterations) and never stop before epoch 100.

### Grid time (estimate vs measurement)
27 combinations were chosen from an ESTIMATE of ~44 min per 2,000-iteration run without AMP (not measured; the only
measured speed was with AMP). Each run records its wall time; `grid.py --summary` prints the measured projection.

## Metrics reported
- **F1 (%)**: new-lesion class, pixels pooled over the whole test set (the paper's metric).
- **Dice (0-1)**: `2*(pred*m).sum() / (pred.sum() + m.sum() + 1e-8)` per slice, averaged over slices.
- Precision, recall, IoU, mAcc (true mean of both class accuracies; the paper's mAcc column equals recall).
- Every test slice saved: `test_slices.csv` (TP/FP/FN/TN, Dice, precision, recall) + `test_figures/<slice>.png`.
- Reported for the paper protocol (lesion-only test slices) and, as an extra, all brain slices.

## v4 additions (Notebook 6) – all options OFF by default, so v3 runs are reproduced exactly
| Flag | Meaning | Type |
|---|---|---|
| `--train_all_slices` | train on all brain slices, lesion or not (already in v3) | deviation |
| `--val_all_slices` | validate / select the checkpoint on all brain val slices | deviation |
| `--patience_iters N --min_iters M` | early stopping given in iterations, converted to whole epochs (`ceil(N / iterations per epoch)`) | our choice |
| `--dice_empty_one` | per-slice Dice = 1 for a slice with no ground-truth lesion and no predicted lesion; Dice over lesion slices only is reported next to it (unaffected) | reporting |
| `--per_patient_dirs` | test figures + a per-slice CSV in `test_figures/<patient>/` | output only |
"All brain slices" = every slice kept by `preprocess.py` (slices without brain are dropped, as in the paper).

## v5 additions (Notebook 7) – our own work, not from the paper or the official code
| Flag | Meaning |
|---|---|
| `--arch changeformer_skip` | ChangeFormerV6 unchanged + a Siamese CNN stem (2 conv blocks at full, 2 at half resolution); the stem features of both time points are differenced (`conv_diff`) and concatenated into the decoder's two x2 upsampling steps (U-Net-style skip connections). ≈ +1.6M parameters. Motivation: ChangeFormer's first stage is at 1/4 resolution, so lesions a few pixels wide can vanish. |
| `--lesion_metrics` | lesion-wise metrics per test patient: 3D connected components (26-connectivity) over the patient's consecutive brain slices; a ground-truth lesion is detected if any predicted voxel overlaps it, a predicted lesion is false if it overlaps no ground truth; lesion recall / precision / F1, pooled over patients. Saved to `test_lesionwise.csv` and `test_summary.json["lesion_wise"]`. |
| `--ckpt PATH` | test another run's checkpoint (used to compute NB6's lesion-wise metrics). |
Default `--arch changeformer` reproduces v4 exactly.

## v6 additions (Notebook 8) - our own work
- `--strong_aug`: on training slices only, after the paper augmentation: rotation +-10 deg (p 0.5), elastic
  deformation alpha 30 / sigma 5 (p 0.3), both identical for T1, T2 and mask (mask nearest-neighbour, fill 255 =
  ignored), plus an independent random gamma 0.7-1.5 per time point (p 0.5). Validation/test unchanged.

## v7 additions (Notebook 9) - our own work
- `--slices25d` (2.5D input): the 3 input channels of each time point are slices z-1, z, z+1 of the same patient
  (instead of slice z copied 3x); prediction and mask are for slice z only. Missing neighbour (volume edge or a dropped
  non-brain slice) -> slice z. Used for train, val and test. Colour jitter is brightness/contrast only in this mode
  (saturation/hue would mix the slices). Same preprocessed data - no re-preprocessing needed.
