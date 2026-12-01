# New MS lesion segmentation with ChangeFormer

VIPP 201 research project (American University of Beirut, Fall 2026) by Karim Chahine.

Automatic segmentation of **new multiple sclerosis lesions** by comparing a baseline and a follow-up FLAIR MRI of the
same patient. Starting point: *Transformer-Driven Segmentation of New Lesions in Multiple Sclerosis Scans*
(Alaoui Belghiti et al., SITA 2023), which uses ChangeFormerV6. The model is re-implemented here and trained from
scratch (no pretrained weights, no outside data).

> **Data are not included.** The MRI scans are private patient data. Patient identifiers in the code have been
> replaced by codes (`P001`, `P002`, ...).

**Contents:** [How this project is organized](#how-this-project-is-organized) · [Results](#main-results-40-test-patients-221-new-lesions) · [What each notebook does](#what-each-notebook-does) · [What each experiment file does](#what-each-experiment-file-does) · [How to run](#how-to-run) · [Glossary](#glossary)

## How this project is organized

The work was done in four stages. Each experiment is numbered **NBxx** (NB = notebook) in the order it was run, and
each changed one thing compared with an earlier one.

| Stage | Experiments | What was done |
|---|---|---|
| 1. Reproduce the paper | NB01-NB03 | Small first dataset (14 patients). **NB01** copies the paper's setup exactly. **Phase 1 (NB02)** keeps that setup but applies a few documented changes needed for our data (lower learning rate, early stopping). **Phase 2 (NB03)** is a grid search over learning rate, loss and weight decay; its winner is used in every later run. |
| 2. Scale to the full dataset | NB04-NB06 | 88 patients. NB04 trains like the paper (only on slices that contain lesions) and fails on complete scans; NB06 trains on all slices and becomes the **baseline**. |
| 3. Improve detection | NB07-NB11 | Architecture and input changes. Only **NB09 (2.5D input)** helped; it finds the most lesions. |
| 4. Shrink the model | NB12-NB16 | Remove parts of the network: 41M to 2M parameters with almost the same detection. The 2M model (NB15) is the **recommended model**. |

**Where each experiment lives:** NB01-NB09 are full notebooks in `notebooks/`. From NB10 on, each experiment is a
single code block in `experiments/` that is pasted into `notebooks/NB09_full_selfcontained.ipynb` (which sets up the
data and code). NB13 was prepared but never trained. NB17 evaluates saved models and trains nothing.

## Main results (40 test patients, 221 new lesions)

The main goal is **finding new lesions** (lesion-wise detection); exact lesion size is secondary.

| Model | Parameters | Lesions found | False lesions | Lesion F1 | Per-patient 3D Dice (median) |
|---|---|---|---|---|---|
| NB6: paper model, trained on all slices (baseline) | 41.0M | 118 | 118 | 53.2 | 0.416 (0.460) |
| NB9: + 2.5D input (slices z-1, z, z+1) | 41.0M | **122** | **71** | **59.4** | **0.469** (0.533) |
| NB12: NB9 without encoder stage 4 | 21.5M | 120 | 72 | 58.7 | 0.452 (0.547) |
| **NB15: small model (recommended)** | **2.0M** | 116 | 81 | 56.1 | 0.444 (0.532) |

- **Best model: NB9.** 2.5D input is the main improvement: NB9 performed best on every measure (most lesions found,
  fewest false lesions, highest lesion F1 and 3D Dice), a significant gain over the paper's input (Wilcoxon signed-rank,
  p = 0.003).
- **Recommended model: NB15**, as the practical choice. Shrinking from 41M to 2M parameters (-95%, -82% training time per epoch) found 6 fewer
  lesions, which is not significant (p = 0.62) and only 1 lesion in the manual check. Model size is not the bottleneck;
  more data is the way forward. NB9 remains the choice when computing resources are not a concern.
- **Run-to-run noise.** Two near-identical training runs (NB15, NB16) differed by 6 lesions (p = 0.02), so small
  differences between models are within noise.
- **Test-time augmentation** (averaging flipped predictions, `experiments/NB07_tta.py`, `NB17_ensemble_tta.py`) cut
  false lesions by 35-40% but lost up to 5 real lesions and does not improve the model itself. It is reported as an
  evaluated idea, not as part of the results above.

All results are without test-time augmentation. **How lesions are counted:** each patient's slices are stacked into a
3D volume and every separate 3D region of the expert mask (26-connectivity) is one lesion, so touching lesions count as
one; this gives 221 lesions in the test set. A lesion counts as found if any predicted voxel overlaps it, and a
predicted region that overlaps no real lesion is a false lesion.

### Manual validation (3 test patients, 51 lesions)

| Patient | Lesions checked | NB6 | NB9 | NB12 | NB15 |
|---|---|---|---|---|---|
| P096 (high lesion load) | 45 | 27 | 28 | 26 | 27 |
| P066 | 3 | 2 | 2 | 2 | 2 |
| P010 | 3 | 1 | 1 | 1 | 1 |
| **Total found** | **51** | 30 | **31** | 29 | 30 |
| False positives | | 7 | **3** | **3** | 5 |
| Precision | | 81.1% | **91.2%** | 90.6% | 85.7% |
| Recall (sensitivity) | | 58.8% | **60.8%** | 56.9% | 58.8% |
| F1 | | 68.2% | **72.9%** | 69.9% | 69.8% |

Found = predicted on at least one slice of the lesion, or on the adjacent slice at the same location (such a prediction
is not a false positive). Missed lesions
were almost all tiny; the newer models removed the baseline's false alarms on the two small patients (3 to 0-1).

### Ideas that did not work

| Run | Idea | 3D Dice | Why it failed |
|---|---|---|---|
| NB7 | Skip-connection decoder | 0.353 | Best checkpoint came too early; overfitting |
| NB8 | Stronger augmentation (rotation, elastic) | - | Training unstable |
| NB9 + post-processing | Remove small predicted blobs | 0.451 | Also removed 20 real small lesions |
| NB10 | Decoder sees only T2 - T1, with GroupNorm | 0.357 | Lost tissue context; recall fell to 36% |
| NB11 | Per-scan instead of per-slice normalization | 0.427 | Brightness differences between scans: +47 false lesions |
| NB17 | Ensembles of trained models | - | Models miss the same lesions |

## Repository layout

```
notebooks/      Colab notebooks NB01-NB09 and the standalone NB14 notebook
experiments/    one-block experiments NB07-NB17, pasted into notebooks/NB09_full_selfcontained.ipynb
history/        the code package versions used by the notebooks (v3-v7)
```

Every file starts with a short comment (notebooks: a first markdown cell) explaining what it does.

## What each notebook does

Notebooks are listed in the order they were run. Open any of them in Google Colab (GPU) and run the cells top to bottom.

| Notebook | What it does | Key result |
|---|---|---|
| [NB01_exact_paper](notebooks/NB01_exact_paper.ipynb) | Exact reproduction of the paper's setup on the first 14 patients: ChangeFormerV6, trained and tested on lesion slices only | Pixel F1 72.6 on lesion slices; only 15.3 on all slices |
| [NB02_phase1_deviations](notebooks/NB02_phase1_deviations.ipynb) | **Phase 1:** the paper setup with a few documented changes (learning rate 1e-4, early stopping) | Starting point for the grid search |
| [NB03_phase2_grid_search](notebooks/NB03_phase2_grid_search.ipynb) | **Phase 2:** grid search over learning rate, loss and weight decay, chosen on validation | Winner: lr 1e-4, weighted CE x3, wd 1e-3 (Dice 0.628) |
| [NB04_large_dataset](notebooks/NB04_large_dataset.ipynb) | Trains the winner on 88 patients (40/8/40), lesion slices only as in the paper | Many false alarms on full scans (precision 16.6%) |
| [NB05_recovered_masks](notebooks/NB05_recovered_masks.ipynb) | Resamples the 12 masks that did not match their scans and checks alignment | Prepared, not run |
| [NB06_all_slices](notebooks/NB06_all_slices.ipynb) | Trains, validates and tests on all brain slices | **Baseline**: 118/221 lesions, 3D Dice 0.416 |
| [NB07_skip_decoder](notebooks/NB07_skip_decoder.ipynb) | Adds a skip-connection decoder (CNN stem, full/half-resolution differences) | Worse: 3D Dice 0.353 |
| [NB08_strong_aug](notebooks/NB08_strong_aug.ipynb) | NB07 + stronger augmentation (rotation, elastic deformation, gamma) | Unstable, stopped |
| [NB09_25d](notebooks/NB09_25d.ipynb) | 2.5D input: slices z-1, z, z+1 as the 3 channels | **Most lesions found**: 122/221, 3D Dice 0.469 |
| [NB09_full_selfcontained](notebooks/NB09_full_selfcontained.ipynb) | Same as NB09 but writes all code files itself; **base notebook for every block in `experiments/`** | - |
| [NB14_nos4_dec128_standalone](notebooks/NB14_nos4_dec128_standalone.ipynb) | Standalone NB14 that can be trained in parts on two Colab accounts | Same model as `experiments/NB14_decoder128.py` |

## What each experiment file does

Each file is one block pasted into a new cell of `notebooks/NB09_full_selfcontained.ipynb` after its setup cells (the cells that mount Drive, copy the data, write the code and preprocess the scans).

| File | What it does | Result |
|---|---|---|
| [NB07_threshold_tuning.py](experiments/NB07_threshold_tuning.py) | Picks the decision threshold (0.05-0.95) on validation for NB07, applies it once to test | NB07 still worse than NB06 |
| [NB07_tta.py](experiments/NB07_tta.py) | Test-time augmentation for NB07 (average of 4 flipped predictions) | Evaluated only |
| [NB09_blob_removal.py](experiments/NB09_blob_removal.py) | Deletes predicted 3D blobs smaller than a size chosen on validation | Removed 20 real small lesions (Dice 0.451) |
| [NB10_signed_diff_groupnorm.py](experiments/NB10_signed_diff_groupnorm.py) | Decoder sees only T2 - T1 features, GroupNorm instead of BatchNorm, new val split | Worse: recall 36%, Dice 0.357 |
| [NB10_paste_cells.py](experiments/NB10_paste_cells.py) | NB10 split into separate cells | Same as above |
| [NB10_select_patient_dice.py](experiments/NB10_select_patient_dice.py) | Checkpoint chosen by per-patient 3D Dice on validation; restarts NB10 | - |
| [NB10_test.py](experiments/NB10_test.py), [NB10_test_after_reset.py](experiments/NB10_test_after_reset.py) | Test the NB10 checkpoint in a fresh or reset runtime | - |
| [NB11_volume_normalization.py](experiments/NB11_volume_normalization.py) | Intensity normalized once per 3D scan instead of per slice | Worse: +47 false lesions (Dice 0.427) |
| [NB11_train.py](experiments/NB11_train.py) | NB11 training block, ready to run after the NB10 test | Same as above |
| [NB11b_histogram_matching.py](experiments/NB11b_histogram_matching.py) | Matches the follow-up scan's intensity histogram to the baseline's | Tested offline only |
| [NB12_no_stage4.py](experiments/NB12_no_stage4.py) | Removes the deepest encoder stage and its decoder level (41M -> 21.5M) | 120/221 lesions, Dice 0.452 |
| [NB13a_diffweight_on_NB9.py](experiments/NB13a_diffweight_on_NB9.py) | Difference Weighting (Rokuss et al., 2024) on NB09 | Prepared, not run |
| [NB13b_diffweight_on_NB12.py](experiments/NB13b_diffweight_on_NB12.py) | Difference Weighting on NB12 | Prepared, not run |
| [NB14_decoder128.py](experiments/NB14_decoder128.py) | NB12 with decoder width 128 instead of 256 (14M) | 113/221 lesions, 53 false |
| [NB14_decoder128_two_accounts.py](experiments/NB14_decoder128_two_accounts.py) | NB14 trained in time-limited parts across two Colab accounts | Abandoned |
| [NB15_small_2M.py](experiments/NB15_small_2M.py) | Small 2M model (widths 32/64/160, depths 2/2/2, decoder 64) | **Recommended**: 116/221 lesions, Dice 0.444 |
| [NB16_lesion_f2_selection.py](experiments/NB16_lesion_f2_selection.py) | NB15 retrained, checkpoint chosen by validation lesion F2 | Within run-to-run noise |
| [NB17_ensemble_tta.py](experiments/NB17_ensemble_tta.py) | Test-time augmentation and ensembles on saved checkpoints (no training) | Ensembles no gain; TTA dropped |

## Code package (`history/`)

Each folder is one version of the code. Every notebook unzips the version it needs, so its results can be reproduced:

| Version | Used by | What it added |
|---|---|---|
| `ms_changeformer_v3` | NB01-NB05 | First complete pipeline: preprocessing, training, grid search, figures |
| `ms_changeformer_v4` | NB06 | Training and testing on all slices; per-patient test results |
| `ms_changeformer_v5` | NB07 | Skip-connection decoder |
| `ms_changeformer_v6` | NB08 | Stronger augmentation |
| `ms_changeformer_v7` | NB09 | 2.5D input |

Each version contains the same modules:

| File | What it does |
|---|---|
| `model.py` | network definitions: ChangeFormerV6 encoder (Siamese transformer), difference modules, decoder, deep-supervision heads |
| `dataset.py` | loads 2D slice pairs (T1, T2) and the lesion mask; training augmentation; 2.5D input (v7) |
| `preprocess.py` | 3D FLAIR scans + ground truth to normalized 2D slices and the train/val/test split (v3+) |
| `train.py` | training, validation every epoch, best-checkpoint saving, test with pixel, per-patient 3D Dice and lesion-wise metrics |
| `figures.py` | per-slice test figures (T1, T2, ground truth, prediction) |
| `grid.py` | hyper-parameter grid search |

The latest code is the one written by `notebooks/NB09_full_selfcontained.ipynb` (its `%%writefile` cells). The
experiment blocks add new architectures (`--arch`) and options to it at run time.

## How to run

Open `notebooks/NB09_full_selfcontained.ipynb` in Google Colab (GPU), point the paths in cell 2 to your own data, and
run the setup cells (everything above the training cell). Then either run the NB09 training cell or paste one of the blocks from `experiments/`.

Requirements: see `requirements.txt` (PyTorch, torchvision, nibabel, scipy, numpy, pandas, Pillow, matplotlib).

Training setup used for all main runs: AdamW, lr 1e-4, weight decay 1e-3, weighted cross-entropy (lesion class x3),
deep supervision, 35-epoch schedule, checkpoint by validation mF1, seed 0, NVIDIA L4 GPU (TF32 off).

## Data split and evaluation

- 88 patients: 40 train, 8 validation, 40 test (12 further patients excluded because their masks did not match their scans).
- Splits were chosen by hand (never random); scans of the same patient are always in the same split.
- Checkpoints are chosen on validation only; the 40 test patients were never used to choose settings.
- Per-patient 3D Dice: (2|P ∩ G| + 1e-8) / (|P| + |G| + 1e-8) per patient, averaged (empty prediction on an empty patient = 1).
- Every deviation from the paper's setup is listed at the top of each run's `log.txt`.

## Future work

More data (repair the 12 excluded patients), several seeds or cross-validation, realistic training augmentation,
Difference Weighting (Rokuss et al., 2024), and distilling the large model into the 2M model.

## Glossary

| Term | Meaning |
|---|---|
| T1, T2 | The two time points: T1 = baseline (earlier) scan, T2 = follow-up (later) scan. Not the MRI sequence types. |
| FLAIR | The MRI sequence used; MS lesions appear bright. |
| New lesion | A lesion visible on T2 but not on T1. Lesions already present at baseline must not be marked. |
| ChangeFormerV6 | Transformer for change detection between two images; the same (Siamese) encoder processes T1 and T2. |
| Encoder stage | One of the encoder's 4 levels; each halves the resolution (1/4 to 1/32 of the slice). |
| 2.5D input | Feeding the slices above and below (z-1, z, z+1) as the 3 input channels instead of one slice copied 3 times. |
| Weighted CE | Cross-entropy loss with the lesion class weighted x3, because lesions are under 1% of pixels. |
| Deep supervision | A loss is computed at several decoder scales, not only at the output. |
| Pixel F1 / mF1 | Overlap of predicted and true lesion pixels; mF1 averages it over the lesion and background classes (used to pick checkpoints). |
| Per-patient 3D Dice | Overlap over a patient's whole scan, one score per patient, averaged over patients. |
| Lesion found / false lesion | Lesions are grouped in 3D (connected components). A real lesion is found if any prediction touches it; a predicted blob touching no real lesion is a false lesion. |
| Lesion F1 / F2 | Combine found and false lesions; F2 weights finding lesions more than avoiding false ones. |
| Wilcoxon signed-rank test | Compares two models patient by patient; p < 0.05 means the difference is unlikely to be chance. |
| TTA | Test-time augmentation: average predictions over flipped copies of each slice. Evaluated, not used. |
