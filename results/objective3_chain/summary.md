# Objective 3, round 7: chained paired distillation to a sensor pair never used together

Pre-registered in `PREREGISTRATION.md`. Growing-season data, round-6 Sentinel-2 teachers (600 labeled patches, region A), two hops of 300 unlabeled co-registered pairs each (regions B1 and B2, labels never used), 300 held-out patches per sensor, seeds 0, 1, 2, 3, 4 (n = 5), mIoU in %, mean ± sample SD over seeds. Nothing was selected on held-out scores.

`chain` never pairs the target with the labeled sensor (Sentinel-2): the target is paired only with the bridge sensor (SPOT for the SAR target, SAR for the SPOT target).

| Row | SPOT (bridge SAR) | SAR (bridge SPOT) |
|---|---|---|
| adabn | 5.93 ± 0.51 | 3.59 ± 0.71 |
| selftrain_B2 | 5.59 ± 0.52 | 3.39 ± 0.67 |
| direct_B1 | 9.42 ± 0.69 | 13.48 ± 0.59 |
| chain | 8.63 ± 0.50 | 10.41 ± 0.73 |

## H1 (primary) and H2 (control)

Seed-paired difference, mean [90% t-interval over seeds], seeds with a positive difference. H1 needs the first row's interval entirely above zero on both targets; H2 the second row's.

| Comparison | SPOT | SAR |
|---|---|---|
| `chain` minus `adabn` | +2.70 [+2.31, +3.10], 5 of 5 | +6.82 [+5.51, +8.14], 5 of 5 |
| `chain` minus `selftrain_B2` | +3.04 [+2.56, +3.53], 5 of 5 | +7.02 [+5.75, +8.29], 5 of 5 |

## Descriptive comparisons

Same format; no success rule.

| Comparison | SPOT | SAR |
|---|---|---|
| `chain` minus `direct_B1` | -0.79 [-1.23, -0.35], 0 of 5 | -3.06 [-3.87, -2.26], 0 of 5 |
| `direct_B1` minus `adabn` | +3.49 [+2.68, +4.31], 5 of 5 | +9.89 [+8.86, +10.91], 5 of 5 |
| `selftrain_B2` minus `adabn` | -0.34 [-0.49, -0.19], 0 of 5 | -0.20 [-0.33, -0.06], 1 of 5 |

For context only (round 6, one hop with 600 pairs of (Sentinel-2, target); same teachers): `paired_distill` 10.45 / 14.06 mIoU (SPOT / SAR); teacher Sentinel-2 in-domain mIoU 14.24 ± 0.52.

Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). Two primary and two control comparisons are made with no multiplicity correction, so an interval that only just excludes zero is suggestive, not established. A gain of `chain` is a statement about label-space transfer through a bridge sensor with unlabeled co-registered pairs; it does not involve the generator.
