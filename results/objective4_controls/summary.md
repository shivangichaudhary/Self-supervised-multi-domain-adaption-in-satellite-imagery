# Rounds 6 and 7, two controls: shuffled pairs and paired image translation

Pre-registered in `PREREGISTRATION.md`. Same data, split and teachers as rounds 6 and 7; seeds 0, 1, 2, 3, 4 (n = 5), mIoU in %, mean ± sample SD over seeds, 300 held-out patches. `adabn`, `gen_test_time`, `paired_distill` (round 6) and `chain` (round 7) are copied from their metrics files. Nothing was selected on held-out scores.

| Row | SPOT | SAR |
|---|---|---|
| adabn | 5.93 ± 0.51 | 3.59 ± 0.71 |
| gen_test_time | 1.77 ± 0.93 | 1.56 ± 0.93 |
| paired_distill | 10.45 ± 0.58 | 14.06 ± 0.69 |
| shuffled_distill | 2.30 ± 0.09 | 2.26 ± 0.01 |
| chain | 8.63 ± 0.50 | 10.41 ± 0.73 |
| chain_shuffled_hop2 | 2.85 ± 0.32 | 2.58 ± 0.28 |
| translate_L1 | 4.99 ± 0.87 | 4.53 ± 0.93 |
| translate_L1_adabn | 8.44 ± 0.65 | 9.14 ± 0.79 |
| translate_adv | 6.81 ± 1.21 | 5.63 ± 1.39 |
| translate_adv_adabn | 7.69 ± 0.60 | 6.98 ± 1.04 |

Translation quality, PSNR in dB against the real held-out Sentinel-2 image (mean ± SD over seeds):

| Translator | SPOT | SAR |
|---|---|---|
| translate_L1 | 22.78 ± 0.05 | 22.18 ± 0.09 |
| translate_adv | 21.35 ± 0.26 | 20.80 ± 0.71 |

## H3 (shuffled pairs, round 6) and H3b (shuffled second hop, round 7)

Seed-paired difference, mean [90% t-interval over seeds], seeds with a positive difference. A rule holds when the interval is entirely above zero on both sensors.

| Comparison | SPOT | SAR |
|---|---|---|
| `paired_distill` minus `shuffled_distill` | +8.15 [+7.58, +8.71], 5 of 5 | +11.80 [+11.12, +12.47], 5 of 5 |
| `chain` minus `chain_shuffled_hop2` | +5.78 [+5.40, +6.16], 5 of 5 | +7.84 [+6.91, +8.77], 5 of 5 |

## H4 (paired distillation against paired image translation)

Same format. H4 requires all four rows to be entirely above zero on both sensors.

| Comparison | SPOT | SAR |
|---|---|---|
| `paired_distill` minus `translate_L1` | +5.46 [+4.15, +6.77], 5 of 5 | +9.53 [+8.49, +10.56], 5 of 5 |
| `paired_distill` minus `translate_L1_adabn` | +2.00 [+0.98, +3.02], 5 of 5 | +4.92 [+4.09, +5.75], 5 of 5 |
| `paired_distill` minus `translate_adv` | +3.64 [+2.16, +5.11], 5 of 5 | +8.43 [+7.34, +9.52], 5 of 5 |
| `paired_distill` minus `translate_adv_adabn` | +2.76 [+1.83, +3.68], 5 of 5 | +7.08 [+5.49, +8.66], 5 of 5 |

## Descriptive comparisons

Same format; no success rule.

| Comparison | SPOT | SAR |
|---|---|---|
| `shuffled_distill` minus `adabn` | -3.63 [-4.15, -3.11], 0 of 5 | -1.33 [-2.00, -0.66], 0 of 5 |
| `chain_shuffled_hop2` minus `adabn` | -3.08 [-3.58, -2.58], 0 of 5 | -1.01 [-1.57, -0.46], 0 of 5 |
| `translate_L1` minus `adabn` | -0.94 [-1.90, +0.01], 1 of 5 | +0.94 [-0.03, +1.90], 4 of 5 |
| `translate_L1_adabn` minus `adabn` | +2.52 [+1.67, +3.36], 5 of 5 | +5.55 [+4.51, +6.59], 5 of 5 |
| `translate_adv` minus `adabn` | +0.88 [-0.50, +2.26], 3 of 5 | +2.04 [+0.64, +3.43], 4 of 5 |
| `translate_adv_adabn` minus `adabn` | +1.76 [+0.86, +2.66], 5 of 5 | +3.39 [+2.41, +4.37], 5 of 5 |
| `translate_L1` minus `gen_test_time` | +3.22 [+2.04, +4.40], 5 of 5 | +2.97 [+1.87, +4.06], 5 of 5 |
| `translate_L1_adabn` minus `gen_test_time` | +6.68 [+5.62, +7.73], 5 of 5 | +7.58 [+6.77, +8.39], 5 of 5 |
| `translate_adv` minus `gen_test_time` | +5.04 [+3.71, +6.38], 5 of 5 | +4.07 [+2.95, +5.19], 5 of 5 |
| `translate_adv_adabn` minus `gen_test_time` | +5.92 [+5.01, +6.84], 5 of 5 | +5.42 [+3.72, +7.12], 5 of 5 |

## Pre-registered outcomes (applied mechanically to the intervals above)

* H3 (`paired_distill` beats `shuffled_distill` on both sensors): **holds**.
* H3b (`chain` beats `chain_shuffled_hop2` on both targets): **holds**.
* H4 (`paired_distill` beats all four translation rows on both sensors): **holds**.

Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). H3, H3b and the four H4 comparisons are not corrected for multiplicity. H4 says that these translators, trained as stated, do not match distillation; it does not rule out a larger or tuned translator.
