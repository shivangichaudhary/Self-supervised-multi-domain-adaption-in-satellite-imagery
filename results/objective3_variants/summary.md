Generator variants, seed 0, one run each (so differences below ~1-2 dB PSNR are within run-to-run noise). PSNR in dB against the aligned real target on the 300 held-out PASTIS patches.

| Generator | S2→SPOT | SAR→SPOT | SPOT→S2 | SAR→S2 | SPOT→SAR | S2→SAR |
|---|---|---|---|---|---|---|
| full_12ep | 15.84 | 15.64 | 13.70 | 6.43 | 10.83 | 6.22 |
| long36 | 15.18 | 10.70 | 12.14 | 5.99 | 8.04 | 5.67 |
| no_cycle | 13.26 | 13.13 | 15.93 | 16.49 | 6.16 | 6.03 |
| no_semantic | 16.56 | 14.08 | 9.88 | 7.58 | 11.35 | 6.23 |
| no_edge | 15.52 | 15.43 | 12.86 | 6.62 | 11.93 | 6.45 |

Distribution-level distance (Wasserstein-1, lower is better):

| Generator | S2→SPOT | SAR→SPOT | SPOT→S2 | SAR→S2 | SPOT→SAR | S2→SAR |
|---|---|---|---|---|---|---|
| full_12ep | 0.099 | 0.140 | 0.243 | 0.684 | 0.320 | 0.718 |
| long36 | 0.115 | 0.360 | 0.323 | 0.728 | 0.485 | 0.779 |
| no_cycle | 0.327 | 0.328 | 0.074 | 0.074 | 0.734 | 0.757 |
| no_semantic | 0.088 | 0.224 | 0.468 | 0.621 | 0.295 | 0.739 |
| no_edge | 0.126 | 0.163 | 0.273 | 0.640 | 0.258 | 0.696 |

Downstream mIoU (%, Objective 4 protocol, seed-0 source-only segmenter):

| Generator / reference | SPOT, test-time | SAR, test-time | SPOT, train on translated | SAR, train on translated |
|---|---|---|---|---|
| reference: source_only | 3.65 | 1.86 | | |
| reference: meanstd | 6.42 | 2.51 | | |
| full_12ep | 3.06 | 2.15 | 2.68 | 2.08 |
| long36 | 2.39 | 1.88 | 2.95 | 0.18 |
| no_cycle | 3.60 | 2.86 |  |  |
| no_semantic | 2.21 | 2.13 |  |  |
| no_edge | 2.78 | 2.17 |  |  |
