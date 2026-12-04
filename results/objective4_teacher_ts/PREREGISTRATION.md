# Round 9: does the Sentinel-2 time series (and all 10 bands) raise the accuracy of the teacher? (pre-registration)

Written 2026-12-04, before any time-series data were converted and before any run of the code this plan describes (smoke tests on tiny subsets
excepted; their numbers are meaningless and not used). Nothing in this file is edited after a run; results go in `summary.md`, and an appendix at the
end is only appended to.

## Why

Every segmentation number of Objectives 3 and 4 is capped by the Sentinel-2 teacher: on the Sentinel-2 images of the two Round 8 test tiles it reaches only
13.29 ± 0.42 (T31TFM) and 11.59 ± 0.48 mIoU (T32ULU), and the adapted SPOT and SAR students sit at 6 to 9 mIoU. Round 5 searched for a stronger network on the
*same input* (longer training, a wider U-Net, a ResNet-34 U-Net with and without ImageNet weights) and found none that beat the original by the pre-registered margin.
So the suspected limit is the input, not the network: the teacher sees one 2-month median composite of 4 of the 10 Sentinel-2 bands, with no phenology, and crop
types are distinguished mainly by how they change over the season. PASTIS-HD ships the whole Sentinel-2 series (38 to 61 acquisitions per patch depending on the tile, 10 bands).

The question: **does a teacher that sees the growing-season time series and all 10 bands segment Sentinel-2 images of tiles never seen in training better than
the current teacher?** Only the Sentinel-2 teacher is studied. SPOT and SAR students, distillation, the chain and the controls are not touched here; whether a
better teacher lifts the students is a separate question for a separate pre-registration if this one succeeds.

## Data (fixed now)

* The same 2,433 PASTIS-HD patches in the same sorted-ID order as Round 8 (`data/france_dataset_season_full/season.json`), the same tile rule (first digit of the
  patch ID), the same labels (the cached uint8 masks: 19 classes plus void).
* Raw input: `DATA_S2`, 43, 61, 46 and 38 acquisitions per patch on T30UXV, T31TFJ, T31TFM and T32ULU (from the metadata, checked before any run), between 2018-09-17 and 2019-10-27 over all patches, 10 bands (B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12), int16 reflectance
  scaled by 10,000, not cloud-filtered. Every representation below is a per-pixel **median** over the acquisitions of a bin, which suppresses most clouds.
* Representations (the candidates):
  * `r4`: bands R, G, B, NIR (B04, B03, B02, B08), one composite over 2019-05-15 to 2019-07-15. 4 channels. This is the current teacher's input (the reference).
  * `r10`: all 10 bands, the same single composite. 10 channels. (Tests the extra bands alone.)
  * `t8x4`: bands R, G, B, NIR, 8 time bins. 32 channels. (Tests the time series alone.)
  * `t8x10`: all 10 bands, 8 time bins. 80 channels.
  * `t4x10`: all 10 bands, 4 time bins. 40 channels. (A coarser series.)
* Time bins: K equal-duration bins over the 405 days from 2018-09-17 to 2019-10-27, the earliest and latest acquisition of any patch (bin of an acquisition = floor(day offset / (405 / K)), the last bin closed).
  The number of acquisitions per bin therefore differs by tile (the series of T31TFJ has 61 dates, that of T32ULU 38), which the median per bin absorbs. A bin without
  acquisition would be filled with the nearest non-empty bin; the number of acquisitions per bin (minimum, median, maximum) and the number of filled bins are reported.
* Normalisation: per-channel z-score, with mean and standard deviation computed on the images (never the labels) of region A below, for every run. No test-tile image is
  used for anything but scoring.
* Regions, as in Round 8: training tiles T30UXV + T31TFJ (1,154 patches, indices 0 to 1153); **region A** = even indices (577 labeled patches); test tiles T31TFM (723) and
  T32ULU (556), never used for anything but the final scoring. Region B (odd indices) and the test labels are not used in Stage A.

## Model and training (identical for every candidate; only the number of input channels changes)

The original `SatelliteUNet` (base width 32), the loss of the earlier teachers (class-weighted Dice plus cross-entropy, label smoothing 0.01, auxiliary heads 0.3), AdamW
(learning rate 1e-3, weight decay 1e-4), 40 epochs, each one pass over the training patches in batches of 16 (the loop of `train_segmenter`: 28 steps per epoch for the 461
patches of Stage A, 36 for the 577 of Stage B), the warm-up and cosine schedule of `train_segmenter`, random flips and transposition, the final-epoch weights, test-time
augmentation with two flips. The int16 images stay on the SSD (memory-mapped) and each batch is moved to the GPU and z-scored there in float32, because 80 channels of 577 patches
do not fit on a 4 GB GPU; this is the same for every candidate including `r4`, so the comparison is like for like. It differs from Round 8's teacher in normalisation (z-score
instead of [-1, 1] scaling) and in where the data live only, and the reference is re-trained here rather than reused.

## Stage A (development, on source data only)

* Development split inside region A: the validation patches are every 5th patch of region A (116 patches), the other 461 patches train. Labels of the validation patches are used
  for the selection below and for nothing else.
* 5 candidates x 3 seeds (100, 101, 102), score = mIoU on the validation patches.
* **Selection rule, fixed now:** the candidate with the highest mean validation mIoU is `chosen` if it beats `r4` by at least 1.0 mIoU in the mean over the seeds **and** is above
  `r4` in at least 2 of the 3 seeds. Otherwise `chosen` is null and Stage B does not run; the negative result is reported as such.
* The validation patches are interleaved with the training patches, so Stage A measures in-tile accuracy and is optimistic; that is why the final test is on unseen tiles.

## Stage B (final test, only if `chosen` is not null)

`r4` and the chosen candidate are each trained on all 577 patches of region A, seeds 0 to 4, and scored on T31TFM and T32ULU separately (and pooled, descriptively).

* **H1 (primary): the chosen representation beats `r4` on unseen tiles.** `chosen` minus `r4`, seed-paired 90% t-interval (df 4) of the mIoU difference above zero on both tiles:
  holds; on one tile only: "holds on one tile only"; otherwise it does not hold.
* Reported without a rule: mIoU, overall accuracy and per-class IoU of both models on each tile, the number of classes present per tile (the mIoU averages over the classes present in
  the labels or predictions, so tiles are not strictly comparable), and the Sentinel-2 teacher of Round 8 (13.29 ± 0.42 and 11.59 ± 0.48) as context.

**What each outcome will be called, decided now.** H1 holds: the teacher's accuracy on unseen tiles rises by the measured amount and the input, not the network, was the limit; the
next step is a separate pre-registered rerun of the distillation rows with the new teacher (students unchanged). It holds on one tile only: the gain depends on the tile and nothing
general is claimed. It does not hold, or `chosen` is null: under this network the time series does not raise the cross-tile accuracy, and the low ceiling stands.

## What will not count

* Any change of the candidates, the bins, the margin, the seeds, the split or a hyper-parameter after a number exists; choosing a candidate on test tiles; tuning the chosen model;
  using region B or test labels in Stage A; reporting only one tile.
* A rise on the validation patches alone is not evidence of a better teacher on unseen tiles.

## Known limits

* One architecture family: the series is stacked as channels of a U-Net, not processed by a temporal-attention model, so a gain here is a lower bound of what the series can give and a
  null result does not rule out such models.
* 4 or 8 bins lose the timing inside a bin; no cloud mask beyond the median; two test tiles; the seeds vary training randomness only, so the intervals do not cover tile sampling.
* PASTIS-HD labels are crop and land-cover classes: a better teacher says nothing about other label sets, and nothing here involves SPOT or SAR.

## Procedure and cost

1. `python data/convert_pastis_s2_series.py` reads the 2,433 raw series from the hard disk (about 34 GB) and writes int16 arrays (8 bins about 6.4 GB, 4 bins about 3.2 GB, one
   composite about 0.8 GB) to `~/fyp_cache/ts/` on the SSD; about 20 to 30 minutes. It checks that `r4` reproduces the existing composite.
2. `python experiments/objective4_teacher_ts.py` runs Stage A and, if the rule selects a candidate, Stage B; resumable per run; `python experiments/summarize_teacher_ts.py` applies the rules.
3. About 15 runs of about 10 minutes for Stage A and 10 runs for Stage B on the 4 GB GPU, alone, no other CUDA job: roughly 4 to 5 hours. Results in `results/objective4_teacher_ts/`.

## Appendix A: outcome (written 2026-12-04 after both stages finished with exit 0; every number is in `summary.md`, produced by `experiments/summarize_teacher_ts.py`)

* **Stage A** (validation mIoU, 3 seeds): `r4` 29.00 ± 0.19, `r10` 39.17 ± 0.43, `t8x4` 43.04 ± 1.06, `t8x10` 46.45 ± 0.39, `t4x10` 42.05 ± 0.61. Every candidate was above `r4` in 3 of 3 seeds. By the rule fixed above, `chosen` = `t8x10`
  (+17.45 over `r4`).
* **Stage B** (5 seeds, unseen tiles), `t8x10` minus `r4`: T31TFM +9.28 [+8.06, +10.50] mIoU (5 of 5 seeds), T32ULU +2.65 [+0.04, +5.27] (4 of 5 seeds), pooled +6.99 [+4.99, +8.99]. **H1 holds** (both intervals above zero); the lower bound on T32ULU is +0.04, so the
  gain on that tile is marginal; the per-seed differences there are +3.35, +4.88, +4.96, -1.64 and +1.72. Overall pixel accuracy does not rise (-1.45 [-4.22, +1.33] and -2.39 [-6.64, +1.86]); the gain is in class-averaged IoU.
  Wording fixed in advance: the input, not the network, was the limit of the teacher; the next step (not done here) is a separate pre-registered rerun of the distillation rows with the new teacher.
* Context: the current input trained with this function gives 13.48 ± 0.29 (T31TFM) and 11.24 ± 0.46 (T32ULU), against 13.29 ± 0.42 and 11.59 ± 0.48 for the Round 8 teacher.

Corrections made to this file before any run existed (so nothing was changed after a number): the number of Sentinel-2 acquisitions per patch (43, 61, 46 and 38 on the four tiles, not 43 for all), the bin range (2018-09-17 to 2019-10-27, the earliest and latest acquisition of
any patch, not 2018-09-24 to 2019-10-19), and the number of optimiser steps (one pass per epoch as in `train_segmenter`: 28 steps per epoch in Stage A and 36 in Stage B, not 75). The converted arrays reproduce the existing composite (maximum difference 0.0002, the int16
rounding). No candidate, bin, margin, seed, split or hyper-parameter was changed after a number was seen; nothing was selected on the unseen tiles. The Stage B models are saved as `seed{0..4}_{r4,t8x10}.pth` (git-ignored). One crash-free run on the queue, started 2026-12-04 00:29 and ended 03:21.
