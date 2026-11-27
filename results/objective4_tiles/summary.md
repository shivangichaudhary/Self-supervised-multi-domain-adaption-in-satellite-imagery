# Round 8: tile-disjoint evaluation of the paired rounds

Pre-registered in `PREREGISTRATION.md`. Training tiles T30UXV + T31TFJ (1154 patches); test tiles T31TFM and T32ULU, never seen in training; seeds 0, 1, 2, 3, 4 (n = 5); mIoU in %, mean ± sample SD over seeds. Nothing was selected on test scores.

Patches per tile: T30UXV 531, T31TFJ 623, T31TFM 723, T32ULU 556.
Acquisitions inside the 15 May to 15 July 2019 window (minimum / median / maximum): T30UXV S2 8/8/8, S1A 9/9/9; T31TFJ S2 10/10/10, S1A 10/10/10; T31TFM S2 9/9/9, S1A 9/10/10; T32ULU S2 9/9/9, S1A 10/10/10.

Context: mIoU of the Sentinel-2 teacher (region A, no adaptation) on the Sentinel-2 images of each test tile: T31TFM 13.29 ± 0.42, T32ULU 11.59 ± 0.48, pooled 12.87 ± 0.35.

## Rows on T31TFM

| Row | SPOT | SAR |
|---|---|---|
| source_only | 2.40 ± 0.06 | 1.50 ± 1.01 |
| meanstd | 4.96 ± 0.19 | 2.61 ± 0.29 |
| adabn | 6.03 ± 0.48 | 3.44 ± 0.43 |
| unpaired_selftrain | 5.55 ± 0.37 | 3.20 ± 0.48 |
| paired_distill | 8.92 ± 0.31 | 9.47 ± 0.70 |
| shuffled_distill | 2.32 ± 0.05 | 2.35 ± 0.00 |
| direct_B1 | 8.02 ± 0.49 | 10.59 ± 0.18 |
| selftrain_B2 | 5.59 ± 0.42 | 3.17 ± 0.45 |
| chain | 7.03 ± 0.53 | 7.01 ± 0.22 |
| chain_shuffled_hop2 | 2.79 ± 0.32 | 2.69 ± 0.30 |
| translate_L1 | 5.12 ± 0.63 | 4.25 ± 0.59 |
| translate_L1_adabn | 7.69 ± 0.57 | 7.22 ± 0.29 |
| translate_adv | 6.26 ± 0.64 | 5.47 ± 0.34 |
| translate_adv_adabn | 7.06 ± 0.81 | 7.16 ± 0.84 |
| target_supervised_B | 10.35 ± 0.40 | 13.11 ± 0.10 |

## Rows on T32ULU

| Row | SPOT | SAR |
|---|---|---|
| source_only | 2.42 ± 0.20 | 1.42 ± 0.99 |
| meanstd | 3.99 ± 0.16 | 2.75 ± 0.38 |
| adabn | 4.55 ± 0.29 | 2.89 ± 0.39 |
| unpaired_selftrain | 4.41 ± 0.12 | 2.85 ± 0.40 |
| paired_distill | 6.15 ± 0.50 | 7.78 ± 0.50 |
| shuffled_distill | 2.30 ± 0.03 | 2.28 ± 0.03 |
| direct_B1 | 5.52 ± 0.17 | 9.24 ± 0.43 |
| selftrain_B2 | 4.44 ± 0.17 | 2.84 ± 0.39 |
| chain | 4.54 ± 0.27 | 5.64 ± 0.40 |
| chain_shuffled_hop2 | 2.48 ± 0.22 | 2.56 ± 0.22 |
| translate_L1 | 3.89 ± 0.41 | 2.85 ± 0.29 |
| translate_L1_adabn | 5.53 ± 0.32 | 5.05 ± 0.42 |
| translate_adv | 4.74 ± 0.35 | 4.95 ± 0.45 |
| translate_adv_adabn | 5.06 ± 0.07 | 5.38 ± 0.19 |
| target_supervised_B | 6.54 ± 0.14 | 10.98 ± 0.25 |

## Rows on pooled (both test tiles together, descriptive)

| Row | SPOT | SAR |
|---|---|---|
| source_only | 2.35 ± 0.12 | 1.43 ± 0.97 |
| meanstd | 4.60 ± 0.15 | 2.65 ± 0.31 |
| adabn | 5.43 ± 0.35 | 3.23 ± 0.44 |
| unpaired_selftrain | 5.13 ± 0.25 | 3.08 ± 0.43 |
| paired_distill | 7.85 ± 0.33 | 8.88 ± 0.53 |
| shuffled_distill | 2.26 ± 0.01 | 2.25 ± 0.01 |
| direct_B1 | 7.12 ± 0.21 | 10.28 ± 0.22 |
| selftrain_B2 | 5.16 ± 0.28 | 3.05 ± 0.41 |
| chain | 6.01 ± 0.37 | 6.45 ± 0.14 |
| chain_shuffled_hop2 | 2.68 ± 0.16 | 2.60 ± 0.19 |
| translate_L1 | 4.62 ± 0.49 | 3.73 ± 0.44 |
| translate_L1_adabn | 6.69 ± 0.46 | 6.37 ± 0.40 |
| translate_adv | 5.62 ± 0.42 | 5.35 ± 0.35 |
| translate_adv_adabn | 6.14 ± 0.42 | 6.49 ± 0.49 |
| target_supervised_B | 8.85 ± 0.11 | 12.36 ± 0.17 |

Translation quality, PSNR in dB against the real Sentinel-2 image of the test tile (mean ± SD over seeds):

| Translator | spot6 T31TFM | sentinel1_sar T31TFM | spot6 T32ULU | sentinel1_sar T32ULU |
|---|---|---|---|---|
| translate_L1 | 22.26 ± 0.09 | 21.55 ± 0.07 | 21.60 ± 0.10 | 19.84 ± 0.10 |
| translate_adv | 20.25 ± 0.39 | 19.74 ± 0.22 | 17.59 ± 0.58 | 17.70 ± 0.55 |

## Seed-paired differences

Mean [90% t-interval over seeds], number of seeds with a positive difference. Four cells per comparison (sensor × test tile).

| Comparison | SPOT T31TFM | SAR T31TFM | SPOT T32ULU | SAR T32ULU |
|---|---|---|---|---|
| `paired_distill` minus `adabn` | +2.89 [+2.35, +3.43], 5 of 5 | +6.03 [+5.04, +7.02], 5 of 5 | +1.60 [+0.99, +2.22], 5 of 5 | +4.89 [+4.24, +5.54], 5 of 5 |
| `chain` minus `adabn` | +1.00 [+0.22, +1.78], 4 of 5 | +3.57 [+3.12, +4.01], 5 of 5 | -0.01 [-0.32, +0.30], 2 of 5 | +2.75 [+2.40, +3.09], 5 of 5 |
| `paired_distill` minus `shuffled_distill` | +6.60 [+6.29, +6.90], 5 of 5 | +7.12 [+6.45, +7.78], 5 of 5 | +3.85 [+3.37, +4.33], 5 of 5 | +5.50 [+5.04, +5.96], 5 of 5 |
| `chain` minus `chain_shuffled_hop2` | +4.24 [+3.74, +4.73], 5 of 5 | +4.32 [+3.85, +4.79], 5 of 5 | +2.06 [+1.86, +2.26], 5 of 5 | +3.07 [+2.61, +3.54], 5 of 5 |
| `paired_distill` minus `translate_L1` | +3.80 [+3.44, +4.15], 5 of 5 | +5.22 [+4.01, +6.43], 5 of 5 | +2.26 [+1.63, +2.89], 5 of 5 | +4.93 [+4.23, +5.63], 5 of 5 |
| `paired_distill` minus `translate_L1_adabn` | +1.24 [+0.64, +1.83], 5 of 5 | +2.26 [+1.42, +3.09], 5 of 5 | +0.62 [-0.11, +1.35], 4 of 5 | +2.73 [+1.97, +3.50], 5 of 5 |
| `paired_distill` minus `translate_adv` | +2.66 [+2.17, +3.16], 5 of 5 | +4.00 [+3.36, +4.64], 5 of 5 | +1.41 [+1.02, +1.81], 5 of 5 | +2.83 [+2.10, +3.56], 5 of 5 |
| `paired_distill` minus `translate_adv_adabn` | +1.86 [+1.05, +2.68], 5 of 5 | +2.31 [+1.12, +3.50], 5 of 5 | +1.09 [+0.62, +1.56], 5 of 5 | +2.40 [+1.98, +2.83], 5 of 5 |
| `unpaired_selftrain` minus `adabn` | -0.48 [-0.74, -0.21], 0 of 5 | -0.24 [-0.37, -0.12], 0 of 5 | -0.13 [-0.31, +0.04], 1 of 5 | -0.04 [-0.14, +0.06], 2 of 5 |
| `selftrain_B2` minus `adabn` | -0.45 [-0.83, -0.07], 0 of 5 | -0.27 [-0.39, -0.16], 0 of 5 | -0.11 [-0.23, +0.02], 1 of 5 | -0.05 [-0.18, +0.08], 2 of 5 |
| `shuffled_distill` minus `adabn` | -3.71 [-4.17, -3.24], 0 of 5 | -1.09 [-1.49, -0.68], 0 of 5 | -2.24 [-2.55, -1.94], 0 of 5 | -0.61 [-0.99, -0.24], 0 of 5 |
| `chain_shuffled_hop2` minus `adabn` | -3.24 [-3.97, -2.50], 0 of 5 | -0.75 [-1.27, -0.23], 0 of 5 | -2.06 [-2.34, -1.79], 0 of 5 | -0.33 [-0.89, +0.24], 1 of 5 |
| `direct_B1` minus `adabn` | +1.99 [+1.26, +2.72], 5 of 5 | +7.15 [+6.71, +7.60], 5 of 5 | +0.98 [+0.78, +1.18], 5 of 5 | +6.35 [+6.04, +6.66], 5 of 5 |
| `meanstd` minus `adabn` | -1.08 [-1.42, -0.73], 0 of 5 | -0.83 [-1.29, -0.37], 0 of 5 | -0.56 [-0.80, -0.31], 0 of 5 | -0.14 [-0.79, +0.51], 2 of 5 |
| `translate_L1` minus `adabn` | -0.91 [-1.79, -0.03], 0 of 5 | +0.81 [+0.39, +1.23], 5 of 5 | -0.65 [-1.01, -0.30], 0 of 5 | -0.04 [-0.37, +0.28], 2 of 5 |
| `translate_L1_adabn` minus `adabn` | +1.65 [+0.81, +2.50], 5 of 5 | +3.78 [+3.43, +4.12], 5 of 5 | +0.99 [+0.60, +1.37], 5 of 5 | +2.15 [+1.54, +2.77], 5 of 5 |
| `translate_adv` minus `adabn` | +0.22 [-0.52, +0.97], 3 of 5 | +2.03 [+1.60, +2.46], 5 of 5 | +0.19 [-0.15, +0.53], 3 of 5 | +2.06 [+1.38, +2.74], 5 of 5 |
| `translate_adv_adabn` minus `adabn` | +1.03 [-0.00, +2.05], 5 of 5 | +3.72 [+2.96, +4.48], 5 of 5 | +0.51 [+0.19, +0.83], 5 of 5 | +2.49 [+2.16, +2.81], 5 of 5 |

## Pre-registered outcomes (applied mechanically to the intervals above)

* T1 (primary): paired distillation beats AdaBN: **HOLDS (all four cells entirely above zero)**.
* T2 (primary): the chain beats AdaBN: **HOLDS ON ONE TILE ONLY (T31TFM)**.
* T3 (secondary): shuffled pairs remove the gain of paired distillation: **HOLDS (all four cells entirely above zero)**.
* T3b (secondary): shuffled second hop removes the gain of the chain: **HOLDS (all four cells entirely above zero)**.
* T4 (secondary): paired distillation beats all four paired-translation rows: **HOLDS ON ONE TILE ONLY (T31TFM)**.

Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). The comparisons are not corrected for multiplicity; the intervals vary the training randomness only (the split is fixed) and say nothing about tiles in general: there are two test tiles.

## Descriptive: size of the gain against the earlier rounds (300 T31TFM patches, a split that included 46 T31TFM training patches)

| Comparison | Earlier SPOT | Earlier SAR | SPOT T31TFM | SAR T31TFM | SPOT T32ULU | SAR T32ULU |
|---|---|---|---|---|---|---|
| `paired_distill` minus `adabn` | +4.52 | +10.46 | +2.89 | +6.03 | +1.60 | +4.89 |
| `chain` minus `adabn` | +2.70 | +6.82 | +1.00 | +3.57 | -0.01 | +2.75 |

## Descriptive: share of the supervised reference reached (seeds 0, 1, 2; `target_supervised_B` is trained on 577 target labels)

| Row | SPOT T31TFM | SAR T31TFM | SPOT T32ULU | SAR T32ULU |
|---|---|---|---|---|
| adabn | 56% (5.77 of 10.35) | 25% (3.33 of 13.11) | 68% (4.46 of 6.54) | 27% (2.95 of 10.98) |
| paired_distill | 87% (8.97 of 10.35) | 72% (9.50 of 13.11) | 91% (5.97 of 6.54) | 71% (7.75 of 10.98) |
| chain | 71% (7.35 of 10.35) | 54% (7.12 of 13.11) | 71% (4.63 of 6.54) | 50% (5.54 of 10.98) |

