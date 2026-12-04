# Round 9: the Sentinel-2 teacher with the time series and all 10 bands

Pre-registered in `PREREGISTRATION.md`. mIoU in %, mean ± sample SD over seeds. Nothing was selected on the unseen tiles.

## Stage A: development (region A; 461 training patches, 116 validation patches, seeds 100, 101, 102)

| Candidate | Input | Validation mIoU | per seed | minus `r4` (mean) | seeds above `r4` |
|---|---|---|---|---|---|
| `r4` | R,G,B,NIR, one May-July composite (the current input; reference) | 29.00 ± 0.19 | 28.96, 28.84, 29.20 | - | - |
| `r10` | 10 bands, one May-July composite | 39.17 ± 0.43 | 38.74, 39.60, 39.18 | +10.17 | 3 of 3 |
| `t8x4` | R,G,B,NIR, 8 time bins | 43.04 ± 1.06 | 41.82, 43.72, 43.59 | +14.04 | 3 of 3 |
| `t8x10` | 10 bands, 8 time bins | 46.45 ± 0.39 | 46.50, 46.81, 46.03 | +17.45 | 3 of 3 |
| `t4x10` | 10 bands, 4 time bins | 42.05 ± 0.61 | 41.39, 42.59, 42.16 | +13.05 | 3 of 3 |

Selection rule (fixed in advance): the best candidate is chosen if it beats `r4` by at least 1.0 mIoU in the mean and is above it in at least 2 of 3 seeds. **Chosen: t8x10.**

## Stage B: unseen tiles (trained on all 577 patches of region A, seeds 0, 1, 2, 3, 4, n = 5)

### T31TFM

| Model | mIoU | overall accuracy | classes present |
|---|---|---|---|
| `r4` | 13.48 ± 0.29 | 61.07 ± 0.81 | 19 |
| `t8x10` | 22.76 ± 1.26 | 59.63 ± 2.96 | 19 |

### T32ULU

| Model | mIoU | overall accuracy | classes present |
|---|---|---|---|
| `r4` | 11.24 ± 0.46 | 52.67 ± 0.72 | 19 |
| `t8x10` | 13.89 ± 2.63 | 50.28 ± 3.97 | 19 |

### pooled (both tiles together, descriptive)

| Model | mIoU | overall accuracy | classes present |
|---|---|---|---|
| `r4` | 12.77 ± 0.18 | 57.40 ± 0.63 | 19 |
| `t8x10` | 19.76 ± 2.15 | 55.54 ± 3.31 | 19 |

Context: the Round 8 teacher (a different normalisation, trained once per seed on the same 577 patches) scored T31TFM 13.29 ± 0.42, T32ULU 11.59 ± 0.48.

### Seed-paired differences

`t8x10` minus `r4`, mean [90% t-interval over the seeds], seeds with a positive difference:

| Tile | mIoU | overall accuracy |
|---|---|---|
| T31TFM | +9.28 [+8.06, +10.50], 5 of 5 | -1.45 [-4.22, +1.33], 2 of 5 |
| T32ULU | +2.65 [+0.04, +5.27], 4 of 5 | -2.39 [-6.64, +1.86], 2 of 5 |
| pooled | +6.99 [+4.99, +8.99], 5 of 5 | -1.86 [-5.19, +1.48], 2 of 5 |

## Pre-registered outcome (applied mechanically)

* H1 (primary): `t8x10` beats `r4` on unseen tiles: **HOLDS (the interval is above zero on both unseen tiles)**.

Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). The intervals vary the training randomness only (the split is fixed) and say nothing about tiles in general: there are two unseen tiles. mIoU averages over the classes present in the labels or predictions of a tile.

## Per-class IoU on the unseen tiles (mean over seeds, class index; void is excluded)

| Class | T31TFM `r4` | T32ULU `r4` | T31TFM `t8x10` | T32ULU `t8x10` |
|---|---|---|---|---|
| 0 | 62.3 | 63.7 | 51.5 | 40.6 |
| 1 | 52.5 | 33.4 | 44.5 | 29.0 |
| 2 | 31.8 | 25.1 | 53.0 | 38.3 |
| 3 | 26.6 | 18.0 | 51.8 | 49.8 |
| 4 | 20.0 | 25.2 | 32.0 | 27.6 |
| 5 | 22.5 | 7.9 | 66.2 | 18.8 |
| 6 | 0.9 | 2.7 | 16.7 | 24.1 |
| 7 | 2.8 | 2.8 | 27.3 | 3.7 |
| 8 | 7.1 | 0.3 | 29.9 | 0.2 |
| 9 | 0.0 | 16.1 | 0.0 | 12.2 |
| 10 | 8.5 | 2.2 | 8.1 | 1.7 |
| 11 | 0.0 | 0.1 | 0.2 | 0.8 |
| 12 | 13.1 | 6.4 | 14.7 | 0.5 |
| 13 | 0.9 | 4.3 | 14.2 | 6.4 |
| 14 | 2.0 | 2.0 | 6.5 | 4.0 |
| 15 | 0.0 | 0.0 | 2.9 | 4.6 |
| 16 | 0.0 | 0.7 | 5.9 | 0.2 |
| 17 | 2.7 | 0.8 | 4.7 | 0.5 |
| 18 | 2.4 | 1.7 | 2.4 | 1.0 |

