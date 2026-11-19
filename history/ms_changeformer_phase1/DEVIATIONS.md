# Phase 1 — paper-faithful baseline: sources and deviations

Rule: follow the paper (Alaoui Belghiti et al., SITA 2023) where it states something, otherwise the official
ChangeFormerV6 code (github.com/wgcban/ChangeFormer, Bandara & Patel 2022).

## Taken from the paper
- ChangeFormer (V6) on baseline/follow-up FLAIR slices, 256x256, 2 classes (stable / new)
- CE loss, AdamW, batch 8, 40k iterations, lr 1e-3 (see deviation 1)
- Augmentation: flips, rescale 0.8-1.2, crop, Gaussian blur, color jitter
- Training on lesion-containing slices only; metrics F1, Precision, Recall, IoU (+ mAcc)

## Taken from the official ChangeFormerV6 code (paper silent)
- Encoder dims 64/128/320/512, depths 3/3/4/3, heads 1/2/4/8, MLP ratio 4, SR ratios 8/4/2/1,
  dropout / attention-dropout / drop-path 0.1, LayerNorm eps 1e-6, qkv bias
- **7x7 overlapping patch embeddings in all four stages** (stride 4/2/2/2, padding 3): the official
  ChangeFormerV6 passes `patch_size=7` to `EncoderTransformer_v3`, which uses it for stages 2-4.
  The previous build used 3x3 there (SegFormer default) -> 32.5M params; with 7x7 the model has
  **41.0M params, matching the 41.03M reported for ChangeFormerV6**. (Stage 2-4 extra params:
  (64·128 + 128·320 + 320·512)·(49-9) = 8.52M.)
- Decoder: per-level MLP, 4 difference modules (Conv3x3-ReLU-BN-Conv3x3-ReLU), deep-supervision heads,
  fuse (1x1 conv + BN), 2x (ConvTranspose 4x4 + residual block), 3x3 classifier; embed dim 256
- Multi-scale deep-supervision loss, weights [0.5, 0.5, 0.5, 0.8, 1.0]; predictions bilinearly upsampled
  to label size; ignore_index 255; inference on the final output only
- AdamW betas (0.9, 0.999), weight decay 0.01, linear LR decay
- normal(0, 0.02) init for Conv/Linear, BatchNorm weight N(1, 0.02)
- Image normalisation mean/std 0.5
- Augmentation implementation = official training `CDDataAugmentation`: hflip (p 0.5), vflip (p 0.5),
  scale + random crop/pad (images bicubic, fill 0; labels nearest, fill 255), Gaussian blur with radius
  U(0,1), ColorJitter(0.3, 0.3, 0.3, 0.3) per image. The official `RandomResizedCrop` branch is NOT used
  in official training, so it was removed (the previous build applied it in addition).

## Deviations from the paper (document in the report)
1. **lr 1e-4 instead of 1e-3.** 1e-3 diverged (NaN at ~2950 it with AMP, also in FP32 / collapse to
   all-background). 1e-4 is the official ChangeFormer default.
2. **Mixed precision (--amp)** for speed. Loss is computed in FP32.
3. Linear LR decay applied per iteration (official code steps it per epoch).
4. Rescale range 0.8-1.2 as stated in the paper (official default is 1.0-1.2).
5. **Early stopping (only if `--patience` is used).** The paper trains a fixed 40k iterations. With
   `--patience 10 --min_iters 10000` training stops once val lesion F1 has not improved for 10 validations
   (10k iterations), never before 10k. The LR schedule still decays over 40k; best.pth is chosen on val exactly
   as in a full run. Report the iteration it stopped at. Run without `--patience` for the strict paper protocol.

## Changes vs. the previous baseline code (why the phase-1 baseline must be retrained)
- 3x3 -> 7x7 patch embeddings in stages 2-4 (architecture now matches official; checkpoints from the
  old 32.5M model cannot be loaded)
- removed the extra RandomResizedCrop augmentation
- default lr 1e-4 (was 1e-3 in code, 1e-4 passed on the command line)
- safety only: refuses to resume from NaN/Inf weights; stops on divergence without overwriting checkpoints

## Not audited here
- `preprocess.py` (unchanged, taken from the original package): rule 11 (med2image-style slicing along the
  raw 3rd axis, per-slice min-max 0-255, brain-slice filtering, resize 256).
