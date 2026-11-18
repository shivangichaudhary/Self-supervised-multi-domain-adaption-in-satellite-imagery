SpaceNet 6 building segmentation (seeds ['0', '1', '2']): trained with building labels on optical imagery, tested on held-out SAR tiles. 1819 training / 455 test patches; building pixels in the test set: 12.5% (predicting 'all building' would give IoU 12.5, 'all background' gives 0). Building IoU / F1 / precision / recall in %, mean ± sample std over seeds.

| Variant | IoU | F1 | Precision | Recall | Δ IoU vs mean/std matching, 90% interval over runs | seeds better |
|---|---|---|---|---|---|---|
| optical_in_domain | 70.7 ± 0.3 | 82.9 ± 0.2 | 80.4 ± 0.5 | 85.5 ± 0.3 | +70.62 [+69.99, +71.25] | 3/3 |
| source_only | 0.0 ± 0.0 | 0.0 ± 0.0 | 3.7 ± 6.4 | 0.0 ± 0.0 | -0.12 [-0.44, +0.19] | 0/3 |
| meanstd | 0.1 ± 0.2 | 0.2 ± 0.4 | 2.0 ± 1.7 | 0.1 ± 0.2 |  |  |
| histmatch | 0.0 ± 0.0 | 0.0 ± 0.0 | 13.4 ± 18.0 | 0.0 ± 0.0 | -0.12 [-0.44, +0.20] | 1/3 |
| fda_0.01 | 3.6 ± 1.3 | 6.9 ± 2.5 | 7.3 ± 1.2 | 7.0 ± 3.5 | +3.49 [+0.99, +5.98] | 3/3 |
| fda_0.05 | 1.8 ± 1.1 | 3.5 ± 2.1 | 7.2 ± 1.8 | 2.4 ± 1.6 | +1.68 [-0.46, +3.83] | 3/3 |
| fda_0.10 | 0.7 ± 0.6 | 1.4 ± 1.2 | 7.1 ± 4.4 | 0.8 ± 0.7 | +0.59 [-0.74, +1.91] | 2/3 |
| gen_published_test_time | 0.0 ± 0.0 | 0.0 ± 0.0 | 4.6 ± 7.9 | 0.0 ± 0.0 | -0.12 [-0.44, +0.19] | 0/3 |
| gen_full_seed0_test_time | 0.1 ± 0.1 | 0.2 ± 0.2 | 3.6 ± 1.4 | 0.1 ± 0.1 | -0.02 [-0.39, +0.36] | 2/3 |
| gen_full_seed1_test_time | 0.1 ± 0.0 | 0.1 ± 0.0 | 1.3 ± 0.5 | 0.1 ± 0.0 | -0.07 [-0.38, +0.24] | 2/3 |
| gen_full_seed2_test_time | 0.2 ± 0.2 | 0.4 ± 0.5 | 3.2 ± 0.3 | 0.2 ± 0.3 | +0.06 [-0.03, +0.14] | 3/3 |
| adabn | 12.4 ± 1.0 | 22.1 ± 1.6 | 23.3 ± 2.8 | 21.6 ± 4.1 | +12.28 [+10.49, +14.07] | 3/3 |
| train_stats | 6.3 ± 6.1 | 11.4 ± 10.7 | 25.5 ± 5.6 | 12.0 ± 15.5 | +6.14 [-4.43, +16.72] | 3/3 |
| train_gen_published | 0.4 ± 0.6 | 0.7 ± 1.2 | 33.7 ± 5.5 | 0.4 ± 0.6 | +0.25 [-0.98, +1.48] | 2/3 |
| sar_supervised | 43.9 ± 0.1 | 61.0 ± 0.1 | 54.5 ± 0.3 | 69.2 ± 0.7 | +43.75 [+43.51, +44.00] | 3/3 |

Seed 0: 95% bootstrap interval over test patches of the IoU difference to source-only (patch sampling only):

| Variant | IoU(variant) − IoU(source-only), 95% interval |
|---|---|
| meanstd | [+0.00, +0.07] |
| histmatch | [+0.00, +0.00] |
| fda_0.01 | [+2.48, +4.42] |
| fda_0.05 | [+1.50, +2.59] |
| fda_0.10 | [+0.82, +1.46] |
| gen_published_test_time | [+0.00, +0.00] |
| gen_full_seed0_test_time | [+0.16, +0.29] |
| gen_full_seed1_test_time | [+0.02, +0.07] |
| gen_full_seed2_test_time | [+0.03, +0.11] |
| adabn | [+9.81, +12.89] |
