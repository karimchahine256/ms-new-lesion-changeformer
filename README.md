# New MS lesion segmentation with ChangeFormer

VIPP 201 research project (American University of Beirut, Fall 2026) by Karim Chahine.

Automatic segmentation of **new multiple sclerosis lesions** by comparing a baseline and a follow-up FLAIR MRI of the
same patient. Starting point: *Transformer-Driven Segmentation of New Lesions in Multiple Sclerosis Scans*
(Alaoui Belghiti et al., SITA 2023), which uses ChangeFormerV6. The model is re-implemented here and trained from
scratch (no pretrained weights, no outside data).

> **Data are not included.** The MRI scans are private patient data. Patient identifiers in the code have been
> replaced by codes (`P001`, `P002`, ...).

## Main results (40 test patients, 221 new lesions)

| Model | Parameters | Lesions found | False lesions | Lesion F1 | Mean Per-patient 3D Dice (median) |
|---|---|---|---|---|---|
| NB6: paper model, trained on all slices | 41.0M | 118 | 118 | 53.2 | 0.416 (0.460) |
| NB9: + 2.5D input (slices z-1, z, z+1) | 41.0M | 122 | 71 | 59.4 | 0.469 (0.533) |
| NB12: no encoder stage 4 | 21.5M | 120 | 72 | 58.7 | 0.452 (0.547) |
| NB15: small model | 2.0M | 116 | 81 | 56.1 | 0.444 (0.532) |
| **NB12 + test-time augmentation** | 21.5M | **122** | 55 | **62.0** | 0.474 (**0.589**) |
| **NB15 + test-time augmentation** | 2.0M | 114 | 50 | 59.5 | 0.460 (0.554) |

- 2.5D input is a significant improvement over the paper's input (Wilcoxon p = 0.006).
- The model can be shrunk from 41M to 2M parameters (-95%, -82% training time per epoch) with no significant loss.
- Test-time augmentation (averaging over flips) significantly improves 3D Dice and cuts false lesions by about 35-40%.
- Two near-identical training runs differed by 6 lesions (p = 0.02): smaller differences are within run-to-run noise.

Negative results (skip-connection decoder, strong augmentation, blob removal, signed-difference decoder, per-volume
normalization, ensembles) are documented in the notebooks and experiment files.

## Repository layout

```
notebooks/      Colab notebooks NB00-NB09 and the standalone NB14 notebook
experiments/    one-block experiments NB07-NB17, pasted into notebooks/NB09_full_selfcontained.ipynb
history/        the code package versions used along the way (phase1, phase2, v2-v7)
```

Every file starts with a short comment (notebooks: a first markdown cell) explaining what it does.

## Code package (`history/`)

Each version contains the same modules; later versions add features:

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
run the setup cells 1 -> 5b. Then either run the NB09 training cell or paste one of the blocks from `experiments/`.

Requirements: PyTorch, torchvision, nibabel, scipy, numpy, pandas, Pillow, matplotlib.

## Notes

- Splits were chosen by hand (never random); scans of the same patient are always in the same split.
- Checkpoints are chosen on validation only; the 40 test patients were never used to choose settings.
- Every deviation from the paper's setup is listed at the top of each run's `log.txt`.
