Objective 4 — held-out 300 patches/sensor, seeds ['0'] (mean ± std over seeds)


**Target sensor: SPOT** (all adaptation uses only unlabeled SPOT patches, except the supervised bound)

| Variant | mIoU | Acc | Macro-F1 | mIoU gain vs source-only, mean over seeds | gain in seed 0 [95% CI over patches] |
|---|---|---|---|---|---|
| Reference: predict the most frequent training class everywhere | 2.25 | 40.58 | 3.21 | | |
| Source-only (S2 model, no adaptation) | 2.25 | 40.58 | 3.21 | +0.00 | +0.00 |
| Test-time mean/std matching to S2 | 4.60 | 42.49 | 6.78 | +2.34 | +2.34 [+1.84, +2.83] |
| Test-time histogram matching to S2 | 4.81 | 45.35 | 6.95 | +2.56 | +2.56 [+2.20, +2.86] |
| Test-time generator translation to S2 | 0.41 | 2.78 | 0.79 | -1.84 | -1.84 [-2.05, -1.71] |
| Generator + raw ensemble (old dual-path) | 2.25 | 40.58 | 3.21 | +0.00 | +0.00 [+0.00, +0.00] |
| Train on mean/std-matched S2 -> target | 4.79 | 45.18 | 6.82 | +2.53 | +2.53 [+2.27, +2.69] |
| Train on generator-translated S2 -> target | 2.35 | 23.15 | 3.48 | +0.10 | +0.10 [-0.14, +0.22] |
| Train on S2 + generator translations (all targets) | 2.70 | 36.09 | 3.71 | +0.44 | +0.44 [+0.23, +0.52] |
| DANN + entropy UDA (existing recipe) | 3.12 | 38.29 | 4.74 | +0.87 | +0.87 [+0.73, +1.06] |
| Target-supervised upper bound (target labels) | 16.06 | 60.87 | 22.80 | +13.80 | +13.80 [+12.95, +14.48] |

**Target sensor: SAR** (all adaptation uses only unlabeled SAR patches, except the supervised bound)

| Variant | mIoU | Acc | Macro-F1 | mIoU gain vs source-only, mean over seeds | gain in seed 0 [95% CI over patches] |
|---|---|---|---|---|---|
| Reference: predict the most frequent training class everywhere | 2.25 | 40.58 | 3.21 | | |
| Source-only (S2 model, no adaptation) | 1.11 | 10.44 | 1.85 | +0.00 | +0.00 |
| Test-time mean/std matching to S2 | 1.87 | 30.18 | 2.88 | +0.76 | +0.76 [+0.65, +0.93] |
| Test-time histogram matching to S2 | 1.11 | 15.19 | 1.86 | +0.01 | +0.01 [-0.09, +0.13] |
| Test-time generator translation to S2 | 0.21 | 1.45 | 0.40 | -0.90 | -0.90 [-1.01, -0.83] |
| Generator + raw ensemble (old dual-path) | 0.38 | 3.02 | 0.72 | -0.73 | -0.73 [-0.81, -0.65] |
| Train on mean/std-matched S2 -> target | 2.12 | 31.29 | 3.23 | +1.01 | +1.01 [+0.91, +1.20] |
| Train on generator-translated S2 -> target | 2.09 | 36.59 | 3.04 | +0.99 | +0.99 [+0.89, +1.14] |
| Train on S2 + generator translations (all targets) | 2.16 | 32.27 | 3.40 | +1.05 | +1.05 [+0.94, +1.28] |
| DANN + entropy UDA (existing recipe) | 0.40 | 1.03 | 0.78 | -0.71 | -0.71 [-0.82, -0.57] |
| Target-supervised upper bound (target labels) | 15.24 | 61.36 | 22.44 | +14.13 | +14.13 [+13.32, +14.82] |

**Source sensor S2 (in-domain)**

| Model | mIoU | Acc | Macro-F1 |
|---|---|---|---|
| Source-only (S2 model, no adaptation) | 16.62 | 63.13 | 24.48 |
| Train on S2 + generator translations (all targets) | 10.65 | 57.59 | 15.75 |

**How many classes each model predicts on the target (seed 0, 19 land-cover classes + void)** — a model that predicts one class everywhere scores like the most-frequent-class reference

| Variant | SPOT: classes predicted / top-class share | SAR: classes predicted / top-class share |
|---|---|---|
| Source-only (S2 model, no adaptation) | 1 / 100.0% | 3 / 76.6% |
| Test-time mean/std matching to S2 | 19 / 54.4% | 9 / 81.7% |
| Test-time histogram matching to S2 | 19 / 51.2% | 6 / 49.2% |
| Test-time generator translation to S2 | 14 / 82.5% | 10 / 96.8% |
| Generator + raw ensemble (old dual-path) | 1 / 100.0% | 4 / 93.5% |
| Train on mean/std-matched S2 -> target | 19 / 54.8% | 13 / 74.4% |
| Train on generator-translated S2 -> target | 13 / 39.3% | 9 / 90.2% |
| Train on S2 + generator translations (all targets) | 10 / 71.7% | 8 / 80.7% |
| DANN + entropy UDA (existing recipe) | 11 / 76.5% | 10 / 88.3% |
| Target-supervised upper bound (target labels) | 19 / 40.3% | 19 / 38.8% |

Objective 4 paired differences in mIoU between variants, per seed (seeds ['0']). The 90% interval is over training runs; with 3 seeds it is wide.


**Target sensor: SPOT**

| Comparison | Δ mIoU per seed | mean ± std | 90% interval over runs | seeds with Δ > 0 |
|---|---|---|---|---|
| Mean/std matching at test time − source-only | +2.34 | 2.34 |  | 1/1 |
| Generator at test time − source-only | -1.84 | -1.84 |  | 0/1 |
| Generator at test time − mean/std matching at test time | -4.19 | -4.19 |  | 0/1 |
| Train on generator-translated − train on mean/std-matched | -2.43 | -2.43 |  | 0/1 |
| S2 + generator translations − source-only | +0.44 | 0.44 |  | 1/1 |
| DANN + entropy − source-only | +0.87 | 0.87 |  | 1/1 |
| DANN + entropy − mean/std matching at test time | -1.48 | -1.48 |  | 0/1 |

**Target sensor: SAR**

| Comparison | Δ mIoU per seed | mean ± std | 90% interval over runs | seeds with Δ > 0 |
|---|---|---|---|---|
| Mean/std matching at test time − source-only | +0.76 | 0.76 |  | 1/1 |
| Generator at test time − source-only | -0.90 | -0.90 |  | 0/1 |
| Generator at test time − mean/std matching at test time | -1.66 | -1.66 |  | 0/1 |
| Train on generator-translated − train on mean/std-matched | -0.02 | -0.02 |  | 0/1 |
| S2 + generator translations − source-only | +1.05 | 1.05 |  | 1/1 |
| DANN + entropy − source-only | -0.71 | -0.71 |  | 0/1 |
| DANN + entropy − mean/std matching at test time | -1.46 | -1.46 |  | 0/1 |

**Source sensor S2 (in-domain)**

| Comparison | Δ mIoU per seed | mean ± std | 90% interval over runs | seeds with Δ > 0 |
|---|---|---|---|---|
| S2 + generator translations − source-only | -5.97 | -5.97 |  | 0/1 |
