Objective 4 — held-out 300 patches/sensor, seeds ['0', '1', '2'] (mean ± std over seeds)


**Target sensor: SPOT** (all adaptation uses only unlabeled SPOT patches, except the supervised bound)

| Variant | mIoU | Acc | Macro-F1 | mIoU gain vs source-only, mean over seeds | gain in seed 0 [95% CI over patches] |
|---|---|---|---|---|---|
| Reference: predict the most frequent training class everywhere | 2.25 | 40.58 | 3.21 | | |
| Source-only (S2 model, no adaptation) | 2.26 ± 0.00 | 40.58 ± 0.00 | 3.21 ± 0.00 | +0.00 | +0.00 |
| Test-time mean/std matching to S2 | 5.08 ± 0.60 | 30.68 ± 2.92 | 7.98 ± 0.94 | +2.82 | +3.50 [+2.98, +3.93] |
| Test-time histogram matching to S2 | 5.09 ± 0.90 | 33.04 ± 5.75 | 8.13 ± 1.29 | +2.84 | +3.80 [+3.33, +4.20] |
| Test-time generator translation to S2 | 1.07 ± 1.07 | 12.26 ± 14.73 | 1.69 ± 1.50 | -1.19 | -1.40 [-1.61, -1.24] |
| Generator + raw ensemble (old dual-path) | 1.57 ± 0.99 | 22.95 ± 17.93 | 2.36 ± 1.34 | -0.69 | -0.34 [-0.45, -0.23] |
| Train on mean/std-matched S2 -> target | 5.69 ± 0.18 | 32.89 ± 0.38 | 8.97 ± 0.33 | +3.43 | +3.61 [+3.10, +4.12] |
| Train on generator-translated S2 -> target | 1.78 ± 0.14 | 17.09 ± 1.68 | 2.81 ± 0.19 | -0.47 | -0.39 [-0.63, -0.25] |
| Train on S2 + generator translations (all targets) | 3.15 ± 0.10 | 38.55 ± 0.47 | 4.64 ± 0.13 | +0.90 | +0.98 [+0.63, +1.25] |
| DANN + entropy UDA (existing recipe) | 2.45 ± 0.86 | 20.71 ± 15.60 | 4.00 ± 1.04 | +0.19 | +1.18 [+0.82, +1.52] |
| Target-supervised upper bound (target labels) | 15.87 ± 0.24 | 60.80 ± 0.16 | 22.57 ± 0.34 | +13.61 | +13.79 [+12.91, +14.39] |

**Target sensor: SAR** (all adaptation uses only unlabeled SAR patches, except the supervised bound)

| Variant | mIoU | Acc | Macro-F1 | mIoU gain vs source-only, mean over seeds | gain in seed 0 [95% CI over patches] |
|---|---|---|---|---|---|
| Reference: predict the most frequent training class everywhere | 2.25 | 40.58 | 3.21 | | |
| Source-only (S2 model, no adaptation) | 0.74 ± 1.11 | 13.06 ± 19.57 | 1.12 ± 1.60 | +0.00 | +0.00 |
| Test-time mean/std matching to S2 | 3.32 ± 0.47 | 34.95 ± 1.85 | 5.16 ± 0.68 | +2.58 | +3.58 [+3.42, +3.91] |
| Test-time histogram matching to S2 | 3.15 ± 0.26 | 32.50 ± 5.55 | 4.55 ± 0.26 | +2.41 | +2.84 [+2.73, +3.11] |
| Test-time generator translation to S2 | 0.78 ± 1.09 | 13.13 ± 19.17 | 1.20 ± 1.57 | +0.04 | +0.10 [+0.07, +0.15] |
| Generator + raw ensemble (old dual-path) | 0.75 ± 1.13 | 13.31 ± 19.96 | 1.13 ± 1.62 | +0.01 | +0.01 [+0.00, +0.01] |
| Train on mean/std-matched S2 -> target | 2.26 ± 0.28 | 32.62 ± 6.18 | 3.53 ± 0.32 | +1.52 | +2.18 [+2.06, +2.31] |
| Train on generator-translated S2 -> target | 1.45 ± 0.19 | 14.13 ± 1.81 | 2.34 ± 0.27 | +0.71 | +1.10 [+0.97, +1.22] |
| Train on S2 + generator translations (all targets) | 1.82 ± 0.32 | 23.42 ± 5.87 | 2.93 ± 0.47 | +1.09 | +1.89 [+1.65, +2.15] |
| DANN + entropy UDA (existing recipe) | 1.59 ± 0.86 | 18.61 ± 10.79 | 2.48 ± 1.10 | +0.86 | +1.53 [+1.42, +1.73] |
| Target-supervised upper bound (target labels) | 19.87 ± 0.08 | 60.45 ± 0.22 | 28.19 ± 0.07 | +19.13 | +19.73 [+18.72, +20.55] |

**Source sensor S2 (in-domain)**

| Model | mIoU | Acc | Macro-F1 |
|---|---|---|---|
| Source-only (S2 model, no adaptation) | 15.75 ± 0.33 | 62.29 ± 0.54 | 23.34 ± 0.48 |
| Train on S2 + generator translations (all targets) | 11.54 ± 0.25 | 59.74 ± 1.18 | 16.80 ± 0.18 |

**How many classes each model predicts on the target (seed 0, 19 land-cover classes + void)** — a model that predicts one class everywhere scores like the most-frequent-class reference

| Variant | SPOT: classes predicted / top-class share | SAR: classes predicted / top-class share |
|---|---|---|
| Source-only (S2 model, no adaptation) | 2 / 99.8% | 2 / 99.9% |
| Test-time mean/std matching to S2 | 19 / 27.5% | 12 / 68.5% |
| Test-time histogram matching to S2 | 19 / 31.0% | 11 / 44.4% |
| Test-time generator translation to S2 | 7 / 67.2% | 6 / 96.2% |
| Generator + raw ensemble (old dual-path) | 4 / 60.6% | 3 / 99.8% |
| Train on mean/std-matched S2 -> target | 17 / 22.4% | 12 / 91.0% |
| Train on generator-translated S2 -> target | 8 / 54.3% | 6 / 64.1% |
| Train on S2 + generator translations (all targets) | 9 / 76.9% | 13 / 70.7% |
| DANN + entropy UDA (existing recipe) | 6 / 85.6% | 7 / 60.3% |
| Target-supervised upper bound (target labels) | 19 / 39.8% | 19 / 38.9% |

Objective 4 paired differences in mIoU between variants, per seed (seeds ['0', '1', '2']). The 90% interval is over training runs; with 3 seeds it is wide.


**Target sensor: SPOT**

| Comparison | Δ mIoU per seed | mean ± std | 90% interval over runs | seeds with Δ > 0 |
|---|---|---|---|---|
| Mean/std matching at test time − source-only | +3.50, +2.40, +2.56 | 2.82 ± 0.60 | [+1.82, +3.83] | 3/3 |
| Generator at test time − source-only | -1.40, -0.03, -2.13 | -1.19 ± 1.07 | [-2.99, +0.61] | 0/3 |
| Generator at test time − mean/std matching at test time | -4.90, -2.43, -4.69 | -4.01 ± 1.37 | [-6.31, -1.70] | 0/3 |
| Train on generator-translated − train on mean/std-matched | -3.99, -3.89, -3.84 | -3.91 ± 0.08 | [-4.04, -3.77] | 0/3 |
| S2 + generator translations − source-only | +0.98, +0.80, +0.92 | 0.90 ± 0.09 | [+0.74, +1.06] | 3/3 |
| DANN + entropy − source-only | +1.18, -0.26, -0.34 | 0.19 ± 0.85 | [-1.25, +1.63] | 1/3 |
| DANN + entropy − mean/std matching at test time | -2.33, -2.67, -2.89 | -2.63 ± 0.28 | [-3.11, -2.15] | 0/3 |

**Target sensor: SAR**

| Comparison | Δ mIoU per seed | mean ± std | 90% interval over runs | seeds with Δ > 0 |
|---|---|---|---|---|
| Mean/std matching at test time − source-only | +3.58, +0.83, +3.34 | 2.58 ± 1.52 | [+0.02, +5.15] | 3/3 |
| Generator at test time − source-only | +0.10, +0.02, +0.01 | 0.04 ± 0.05 | [-0.05, +0.13] | 3/3 |
| Generator at test time − mean/std matching at test time | -3.48, -0.82, -3.33 | -2.54 ± 1.50 | [-5.07, -0.02] | 0/3 |
| Train on generator-translated − train on mean/std-matched | -1.07, -0.28, -1.08 | -0.81 ± 0.46 | [-1.58, -0.04] | 0/3 |
| S2 + generator translations − source-only | +1.89, -0.09, +1.46 | 1.09 ± 1.04 | [-0.67, +2.84] | 2/3 |
| DANN + entropy − source-only | +1.53, -1.33, +2.37 | 0.86 ± 1.94 | [-2.41, +4.12] | 2/3 |
| DANN + entropy − mean/std matching at test time | -2.05, -2.16, -0.97 | -1.73 ± 0.66 | [-2.84, -0.62] | 0/3 |

**Source sensor S2 (in-domain)**

| Comparison | Δ mIoU per seed | mean ± std | 90% interval over runs | seeds with Δ > 0 |
|---|---|---|---|---|
| S2 + generator translations − source-only | -4.26, -4.38, -4.02 | -4.22 ± 0.18 | [-4.53, -3.91] | 0/3 |

Objective 4, extra baselines (seeds ['0', '1', '2']). Every row of a seed uses the same source-only model of that seed, so the differences below are paired. mIoU in %, mean ± sample std over seeds. Nothing was selected: all settings are shown.


**Target sensor: SPOT**

| Method | mIoU | Δ vs source-only, 90% interval over runs | Δ vs mean/std matching, 90% interval over runs | seeds better than mean/std matching |
|---|---|---|---|---|
| Source-only (retrained, same model as below) | 2.72 ± 0.80 | +0.00 [+0.00, +0.00] | -2.55 [-2.91, -2.19] | 0/3 |
| Mean/std matching, test time | 5.27 ± 1.00 | +2.55 [+2.19, +2.91] | +0.00 [+0.00, +0.00] | 0/3 |
| Histogram matching, test time | 4.99 ± 1.20 | +2.28 [+1.50, +3.05] | -0.27 [-0.97, +0.42] | 1/3 |
| Generator translation, test time | 1.49 ± 1.17 | -1.23 [-2.73, +0.27] | -3.78 [-5.19, -2.37] | 0/3 |
| AdaBN (target BatchNorm statistics) | 6.14 ± 0.52 | +3.42 [+2.03, +4.81] | +0.88 [-0.87, +2.62] | 2/3 |
| Fourier DA, beta 0.01 | 2.48 ± 0.04 | -0.24 [-1.62, +1.14] | -2.79 [-4.50, -1.08] | 0/3 |
| Fourier DA, beta 0.05 | 2.36 ± 0.04 | -0.36 [-1.73, +1.01] | -2.91 [-4.61, -1.21] | 0/3 |
| Fourier DA, beta 0.10 | 2.32 ± 0.06 | -0.40 [-1.80, +1.01] | -2.95 [-4.68, -1.21] | 0/3 |
| CORAL, weight 300 (target passes also update BN statistics) | 3.88 ± 0.74 | +1.17 [-0.77, +3.10] | -1.38 [-3.67, +0.90] | 1/3 |
| DANN + entropy x0.3 (target passes also update BN statistics) | 2.28 ± 1.08 | -0.44 [-3.62, +2.73] | -2.99 [-6.50, +0.52] | 0/3 |
| DANN + entropy x3 (target passes also update BN statistics) | 2.25 ± 1.12 | -0.47 [-1.13, +0.19] | -3.02 [-3.36, -2.68] | 0/3 |
| CORAL, BN statistics protected, weight 300 | 2.27 ± 0.03 | -0.45 [-1.74, +0.85] | -2.99 [-4.63, -1.36] | 0/3 |
| CORAL, BN statistics protected, weight 3000 | 2.27 ± 0.02 | -0.45 [-1.78, +0.87] | -3.00 [-4.66, -1.34] | 0/3 |
| DANN + entropy x1, BN statistics protected | 2.29 ± 0.06 | -0.42 [-1.68, +0.83] | -2.97 [-4.56, -1.38] | 0/3 |
| DANN + entropy x1 (Objective 4 run, a different source-only model; target passes also update BN statistics) | 2.45 ± 0.86 | | | |

**Target sensor: SAR**

| Method | mIoU | Δ vs source-only, 90% interval over runs | Δ vs mean/std matching, 90% interval over runs | seeds better than mean/std matching |
|---|---|---|---|---|
| Source-only (retrained, same model as below) | 0.72 ± 1.00 | +0.00 [+0.00, +0.00] | -1.96 [-4.17, +0.25] | 0/3 |
| Mean/std matching, test time | 2.68 ± 0.54 | +1.96 [-0.25, +4.17] | +0.00 [+0.00, +0.00] | 0/3 |
| Histogram matching, test time | 2.35 ± 1.05 | +1.63 [-1.12, +4.37] | -0.33 [-1.21, +0.55] | 1/3 |
| Generator translation, test time | 0.95 ± 1.00 | +0.23 [-0.21, +0.67] | -1.73 [-4.10, +0.64] | 0/3 |
| AdaBN (target BatchNorm statistics) | 3.25 ± 0.60 | +2.53 [+1.44, +3.61] | +0.57 [-0.62, +1.75] | 2/3 |
| Fourier DA, beta 0.01 | 0.15 ± 0.11 | -0.57 [-2.16, +1.02] | -2.53 [-3.62, -1.44] | 0/3 |
| Fourier DA, beta 0.05 | 0.15 ± 0.10 | -0.57 [-2.16, +1.01] | -2.53 [-3.61, -1.45] | 0/3 |
| Fourier DA, beta 0.10 | 0.15 ± 0.10 | -0.57 [-2.16, +1.01] | -2.53 [-3.61, -1.45] | 0/3 |
| CORAL, weight 300 (target passes also update BN statistics) | 2.22 ± 0.10 | +1.49 [-0.34, +3.33] | -0.46 [-1.38, +0.45] | 1/3 |
| DANN + entropy x0.3 (target passes also update BN statistics) | 1.56 ± 1.30 | +0.83 [-2.60, +4.27] | -1.13 [-2.43, +0.18] | 0/3 |
| DANN + entropy x3 (target passes also update BN statistics) | 0.92 ± 0.36 | +0.20 [-0.97, +1.37] | -1.76 [-2.83, -0.69] | 0/3 |
| CORAL, BN statistics protected, weight 300 | 1.32 ± 0.88 | +0.60 [-2.53, +3.73] | -1.36 [-3.00, +0.27] | 0/3 |
| CORAL, BN statistics protected, weight 3000 | 0.88 ± 1.19 | +0.16 [-3.16, +3.47] | -1.80 [-2.95, -0.66] | 0/3 |
| DANN + entropy x1, BN statistics protected | 1.81 ± 0.88 | +1.09 [-0.02, +2.19] | -0.87 [-3.21, +1.47] | 0/3 |
| DANN + entropy x1 (Objective 4 run, a different source-only model; target passes also update BN statistics) | 1.59 ± 0.86 | | | |

**Source sensor S2 (in-domain), models trained with the extra loss**

| Method | S2 mIoU |
|---|---|
| Source-only (retrained, same model as below) | 15.81 ± 0.60 |
| CORAL, weight 300 (target passes also update BN statistics) | 1.88 ± 1.13 |
| DANN + entropy x0.3 (target passes also update BN statistics) | 1.99 ± 1.97 |
| DANN + entropy x3 (target passes also update BN statistics) | 1.38 ± 0.93 |
| CORAL, BN statistics protected, weight 300 | 15.43 ± 0.20 |
| CORAL, BN statistics protected, weight 3000 | 16.01 ± 0.28 |
| DANN + entropy x1, BN statistics protected | 15.92 ± 0.43 |

Note on the rows marked "target passes also update BN statistics": in those fits the unlabeled target batches go through the network in train mode, which mixes target statistics into the BatchNorm running statistics. Their Sentinel-2 accuracy collapses (table above) and, for CORAL, the loss term is ~0 from epoch 5, so their target scores partly reflect that statistics mixing rather than the CORAL / DANN loss. The "BN statistics protected" rows repeat the fits with the running statistics frozen during the target passes. The original Objective 4 DANN row has the same property.
