# Objective 4, round 4: label-free adaptation against AdaBN

Pre-registered in `PREREGISTRATION.md`. Growing-season data, 300 held-out patches per sensor, seeds 0, 1, 2, 3, 4 (n = 5), mIoU in %, mean ± sample SD over seeds. Only Sentinel-2 labels and unlabeled target training patches are used; nothing was selected on held-out scores.

| Row | SPOT | SAR |
|---|---|---|
| source_only | 2.54 ± 0.62 | 0.63 ± 0.72 |
| meanstd | 5.29 ± 0.73 | 3.16 ± 0.75 |
| adabn | 6.08 ± 0.40 | 3.25 ± 0.46 |
| aug_adabn | 5.33 ± 0.22 | 3.99 ± 0.20 |
| adabn_im_lr3e-04 | 6.09 ± 0.46 | 3.34 ± 0.57 |
| aug_adabn_im_lr3e-04 | 5.50 ± 0.32 | 3.95 ± 0.24 |
| meanstd_adabn | 6.05 ± 0.19 | 3.17 ± 0.33 |
| aug_meanstd_adabn | 5.05 ± 0.10 | 3.91 ± 0.18 |
| adabn_im_lr1e-03 | 5.58 ± 0.51 | 3.28 ± 0.89 |
| aug_raw | 5.70 ± 0.43 | 2.83 ± 0.33 |
| aug_meanstd | 5.71 ± 0.35 | 2.63 ± 0.13 |

Sentinel-2 in-domain mIoU: source-only model 15.62 ± 0.81, randomisation-trained model 8.29 ± 0.18.

## Seed-paired difference to `adabn` (mean [90% t-interval over seeds], seeds with a positive difference)

| Candidate | SPOT | SAR |
|---|---|---|
| aug_adabn | -0.75 [-1.08, -0.42], 0 of 5 | +0.74 [+0.39, +1.10], 5 of 5 |
| adabn_im_lr3e-04 | +0.01 [-0.13, +0.15], 3 of 5 | +0.09 [-0.20, +0.37], 4 of 5 |
| aug_adabn_im_lr3e-04 | -0.58 [-0.97, -0.18], 0 of 5 | +0.70 [+0.35, +1.04], 5 of 5 |
| meanstd_adabn | -0.03 [-0.45, +0.39], 2 of 5 | -0.08 [-0.31, +0.16], 2 of 5 |
| aug_meanstd_adabn | -1.02 [-1.36, -0.69], 0 of 5 | +0.66 [+0.24, +1.08], 5 of 5 |
| adabn_im_lr1e-03 | -0.50 [-0.81, -0.19], 0 of 5 | +0.04 [-0.48, +0.55], 2 of 5 |
| aug_raw | -0.37 [-1.07, +0.32], 3 of 5 | -0.42 [-0.77, -0.07], 1 of 5 |
| aug_meanstd | -0.37 [-0.93, +0.20], 1 of 5 | -0.62 [-1.01, -0.23], 0 of 5 |

## Seed-paired difference to `meanstd` (mean [90% t-interval over seeds], seeds with a positive difference)

| Candidate | SPOT | SAR |
|---|---|---|
| adabn | +0.79 [+0.03, +1.54], 4 of 5 | +0.09 [-0.71, +0.89], 2 of 5 |
| aug_adabn | +0.04 [-0.63, +0.71], 2 of 5 | +0.83 [+0.01, +1.66], 4 of 5 |
| adabn_im_lr3e-04 | +0.80 [+0.05, +1.54], 5 of 5 | +0.18 [-0.71, +1.07], 3 of 5 |
| aug_adabn_im_lr3e-04 | +0.21 [-0.51, +0.93], 3 of 5 | +0.79 [-0.04, +1.62], 4 of 5 |
| meanstd_adabn | +0.75 [+0.16, +1.35], 4 of 5 | +0.01 [-0.83, +0.86], 2 of 5 |
| aug_meanstd_adabn | -0.24 [-0.92, +0.45], 2 of 5 | +0.75 [-0.03, +1.53], 3 of 5 |
| adabn_im_lr1e-03 | +0.29 [-0.73, +1.31], 3 of 5 | +0.13 [-0.94, +1.20], 2 of 5 |
| aug_raw | +0.41 [-0.53, +1.36], 4 of 5 | -0.33 [-0.96, +0.31], 2 of 5 |
| aug_meanstd | +0.42 [-0.44, +1.28], 4 of 5 | -0.53 [-1.15, +0.09], 2 of 5 |

Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). Five candidates times two sensors are compared with no multiplicity correction, so an interval that only just excludes zero is suggestive, not established.
