# Objective 4, round 6: paired cross-sensor distillation

Pre-registered in `PREREGISTRATION.md`. Growing-season data, 600 labeled Sentinel-2 patches (region A), 600 unlabeled co-registered pairs (region B, labels never used), 300 held-out patches per sensor, seeds 0, 1, 2, 3, 4 (n = 5), mIoU in %, mean ± sample SD over seeds. Nothing was selected on held-out scores.

| Row | SPOT | SAR |
|---|---|---|
| source_only | 2.23 ± 0.05 | 1.48 ± 1.12 |
| meanstd | 5.02 ± 0.42 | 2.38 ± 0.55 |
| adabn | 5.93 ± 0.51 | 3.59 ± 0.71 |
| gen_test_time | 1.77 ± 0.93 | 1.56 ± 0.93 |
| unpaired_selftrain | 5.53 ± 0.46 | 3.49 ± 0.78 |
| paired_distill | 10.45 ± 0.58 | 14.06 ± 0.69 |
| paired_distill_ep60 | 10.66 ± 0.66 | 14.13 ± 0.58 |
| target_supervised_B | 14.81 ± 0.26 | 18.52 ± 0.22 |

Teacher (600 labeled Sentinel-2 patches) Sentinel-2 in-domain mIoU: 14.24 ± 0.52.

## H1 (primary) and H2 (control)

Seed-paired difference, mean [90% t-interval over seeds], seeds with a positive difference. H1 needs the first row's interval entirely above zero on both sensors; H2 the second row's.

| Comparison | SPOT | SAR |
|---|---|---|
| `paired_distill` minus `adabn` | +4.52 [+3.87, +5.17], 5 of 5 | +10.46 [+9.41, +11.52], 5 of 5 |
| `paired_distill` minus `unpaired_selftrain` | +4.92 [+4.26, +5.58], 5 of 5 | +10.57 [+9.42, +11.72], 5 of 5 |

## Descriptive comparisons

Same format; no success rule.

| Comparison | SPOT | SAR |
|---|---|---|
| `paired_distill_ep60` minus `adabn` | +4.73 [+4.02, +5.45], 5 of 5 | +10.54 [+9.51, +11.57], 5 of 5 |
| `paired_distill_ep60` minus `paired_distill` | +0.21 [-0.06, +0.49], 5 of 5 | +0.08 [-0.10, +0.25], 2 of 5 |
| `unpaired_selftrain` minus `adabn` | -0.40 [-0.49, -0.31], 0 of 5 | -0.10 [-0.22, +0.01], 2 of 5 |
| `paired_distill` minus `meanstd` | +5.43 [+4.91, +5.95], 5 of 5 | +11.68 [+11.38, +11.97], 5 of 5 |
| `paired_distill` minus `source_only` | +8.21 [+7.69, +8.74], 5 of 5 | +12.57 [+11.78, +13.37], 5 of 5 |
| `adabn` minus `source_only` | +3.70 [+3.21, +4.19], 5 of 5 | +2.11 [+1.16, +3.05], 5 of 5 |
| `gen_test_time` minus `adabn` | -4.16 [-5.52, -2.81], 0 of 5 | -2.03 [-2.87, -1.19], 0 of 5 |

## Share of the target-supervised reference reached (seeds 0, 1, 2)

`target_supervised_B` trains on the target images and labels of region B (600 labels): the ceiling at this budget.

| Row | SPOT | SAR |
|---|---|---|
| adabn | 5.64 of 14.81 (38%) | 3.65 of 18.52 (20%) |
| paired_distill | 10.60 of 14.81 (72%) | 14.23 of 18.52 (77%) |

For context only (different label budget, 1,200 labeled patches, rounds 1 to 5): AdaBN 6.08 / 3.25 mIoU (SPOT / SAR), 5 seeds.

Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). Two primary and two control comparisons are made with no multiplicity correction, so an interval that only just excludes zero is suggestive, not established. A gain of `paired_distill` is a statement about the semi-paired setting (co-registered unlabeled pairs), which unpaired methods do not use.
