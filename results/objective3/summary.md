Objective 3 — leave-one-pair-out, seeds ['0', '1', '2'] (mean ± std)


**Fidelity of held-out translations vs the aligned real target** (PSNR dB / SSIM / Sobel edge correlation)

| Held-out pair, direction | Generator | PSNR | SSIM | Edge corr |
|---|---|---|---|---|
| S2→SPOT | seen in training (full) | 15.81 ± 0.37 | 0.43 ± 0.01 | 0.45 ± 0.01 |
| S2→SPOT | **never seen** (held out) | 16.33 ± 0.37 | 0.43 ± 0.00 | 0.47 ± 0.02 |
| S2→SPOT | reference: copy source | 12.78 ± 0.00 | 0.36 ± 0.00 | 0.58 ± 0.00 |
| S2→SPOT | reference: constant target-mean | 16.98 ± 0.00 | 0.43 ± 0.00 | 0.41 ± 0.00 |
| SPOT→S2 | seen in training (full) | 10.70 ± 2.60 | 0.31 ± 0.04 | 0.43 ± 0.05 |
| SPOT→S2 | **never seen** (held out) | 10.73 ± 0.75 | 0.30 ± 0.02 | 0.39 ± 0.03 |
| SPOT→S2 | reference: copy source | 12.78 ± 0.00 | 0.36 ± 0.00 | 0.58 ± 0.00 |
| SPOT→S2 | reference: constant target-mean | 17.09 ± 0.00 | 0.46 ± 0.00 | 0.74 ± 0.00 |
| S2→SAR | seen in training (full) | 6.72 ± 0.43 | 0.10 ± 0.01 | 0.24 ± 0.02 |
| S2→SAR | **never seen** (held out) | 7.05 ± 0.38 | 0.10 ± 0.00 | 0.25 ± 0.01 |
| S2→SAR | reference: copy source | 5.69 ± 0.00 | 0.10 ± 0.00 | 0.32 ± 0.00 |
| S2→SAR | reference: constant target-mean | 20.35 ± 0.00 | 0.41 ± 0.00 | 0.25 ± 0.00 |
| SAR→S2 | seen in training (full) | 7.52 ± 0.95 | 0.12 ± 0.00 | 0.17 ± 0.07 |
| SAR→S2 | **never seen** (held out) | 8.69 ± 0.90 | 0.12 ± 0.00 | 0.15 ± 0.03 |
| SAR→S2 | reference: copy source | 5.69 ± 0.00 | 0.10 ± 0.00 | 0.32 ± 0.00 |
| SAR→S2 | reference: constant target-mean | 17.09 ± 0.00 | 0.46 ± 0.00 | 0.74 ± 0.00 |
| SPOT→SAR | seen in training (full) | 11.52 ± 1.51 | 0.19 ± 0.03 | 0.18 ± 0.01 |
| SPOT→SAR | **never seen** (held out) | 11.32 ± 0.49 | 0.19 ± 0.02 | 0.18 ± 0.01 |
| SPOT→SAR | reference: copy source | 7.31 ± 0.00 | 0.14 ± 0.00 | 0.24 ± 0.00 |
| SPOT→SAR | reference: constant target-mean | 20.35 ± 0.00 | 0.41 ± 0.00 | 0.25 ± 0.00 |
| SAR→SPOT | seen in training (full) | 15.99 ± 0.39 | 0.23 ± 0.02 | 0.31 ± 0.03 |
| SAR→SPOT | **never seen** (held out) | 15.92 ± 0.30 | 0.24 ± 0.01 | 0.30 ± 0.01 |
| SAR→SPOT | reference: copy source | 7.31 ± 0.00 | 0.14 ± 0.00 | 0.24 ± 0.00 |
| SAR→SPOT | reference: constant target-mean | 16.98 ± 0.00 | 0.43 ± 0.00 | 0.41 ± 0.00 |

**Paired difference in PSNR, held-out-pair generator minus full generator (same seed), seeds ['0', '1', '2']**

| Direction | Δ PSNR per seed (dB) | mean ± std | 90% interval over runs | seeds with Δ ≥ 0 |
|---|---|---|---|---|
| S2→SPOT | +0.55, +0.51, +0.50 | 0.52 ± 0.03 | [+0.48, +0.57] | 3/3 |
| SPOT→S2 | -2.68, +1.96, +0.80 | 0.03 ± 2.41 | [-4.04, +4.10] | 2/3 |
| S2→SAR | +1.09, +0.30, -0.39 | 0.33 ± 0.74 | [-0.91, +1.58] | 2/3 |
| SAR→S2 | +3.09, +0.60, -0.18 | 1.17 ± 1.71 | [-1.72, +4.05] | 2/3 |
| SPOT→SAR | +0.62, -1.53, +0.30 | -0.21 ± 1.16 | [-2.16, +1.75] | 2/3 |
| SAR→SPOT | +0.01, -0.06, -0.17 | -0.07 ± 0.09 | [-0.23, +0.08] | 1/3 |

With 3 runs the interval is wide: an interval that contains 0 does not show the two generators are equal, only that this experiment cannot tell them apart.

Distribution-level fidelity: Wasserstein-1 between pixel distributions of the translation and the real target (per-channel quantiles, [-1, 1] units, lower is better). Unpaired, so a constant image is penalised for having no spread. Floor = real target patches against other real target patches of the same sensor (PASTIS: training split against the held-out split; SpaceNet 6: first half against second half of the patches). It is not a strict bound, because the two sets are from different places.


**PASTIS held-out patches (300)**

| Direction | Published | Retrained, full (3 seeds) | Retrained, pair held out (3 seeds) | Held-out minus full, 90% interval over runs | Copy source | Mean/std matching | Histogram matching | Constant target-mean | Floor |
|---|---|---|---|---|---|---|---|---|---|
| S2→SPOT | 0.097 | 0.095 ± 0.004 | 0.098 ± 0.008 | [-0.005, +0.010] | 0.333 | 0.149 | 0.135 | 0.239 | 0.105 |
| S2→SAR | 0.253 | 0.677 ± 0.036 | 0.658 ± 0.035 | [-0.124, +0.085] | 0.770 | 0.089 | 0.070 | 0.129 | 0.030 |
| SPOT→S2 | 0.408 | 0.401 ± 0.137 | 0.401 ± 0.046 | [-0.205, +0.205] | 0.333 | 0.260 | 0.238 | 0.225 | 0.260 |
| SPOT→SAR | 0.053 | 0.282 ± 0.065 | 0.299 ± 0.011 | [-0.082, +0.116] | 0.574 | 0.051 | 0.039 | 0.129 | 0.030 |
| SAR→S2 | 0.450 | 0.608 ± 0.066 | 0.537 ± 0.043 | [-0.245, +0.101] | 0.770 | 0.266 | 0.233 | 0.225 | 0.260 |
| SAR→SPOT | 0.090 | 0.140 ± 0.013 | 0.143 ± 0.013 | [-0.033, +0.039] | 0.574 | 0.119 | 0.124 | 0.239 | 0.105 |

**SpaceNet 6 zero-shot (1137 patches: the second half, from tiles not used for the matching statistics)**

| Direction | Published | Retrained, full (3 seeds) | Retrained, pair held out (3 seeds) | Held-out minus full, 90% interval over runs | Copy source | Mean/std matching | Histogram matching | Constant target-mean | Floor |
|---|---|---|---|---|---|---|---|---|---|
| SPOT→SAR | 0.052 | 0.260 ± 0.063 | n/a | n/a | 0.503 | 0.035 | 0.013 | 0.117 | 0.014 |
| SAR→SPOT | 0.190 | 0.143 ± 0.008 | n/a | n/a | 0.503 | 0.113 | 0.148 | 0.245 | 0.010 |

**Pixel-aligned scores of the classical matching baselines** (PSNR dB / SSIM / edge correlation; PASTIS: one score over the 300 patches, SpaceNet 6: mean of per-patch scores). Compare with the generator rows of the Objective 3 / zero-shot tables.

| Data | Direction | Mean/std matching | Histogram matching |
|---|---|---|---|
| PASTIS | S2→SPOT | 17.40 / 0.489 / 0.565 | 17.01 / 0.509 / 0.592 |
| PASTIS | S2→SAR | 19.47 / 0.382 / 0.290 | 18.56 / 0.360 / 0.291 |
| PASTIS | SPOT→S2 | 11.64 / 0.219 / 0.508 | 11.03 / 0.337 / 0.516 |
| PASTIS | SPOT→SAR | 17.17 / 0.359 / 0.194 | 16.91 / 0.344 / 0.195 |
| PASTIS | SAR→S2 | 11.43 / 0.111 / 0.258 | 10.78 / 0.037 / 0.304 |
| PASTIS | SAR→SPOT | 14.51 / 0.165 / 0.215 | 13.93 / 0.174 / 0.290 |
| SpaceNet 6 | SPOT→SAR | 19.28 / 0.521 / 0.302 | 19.12 / 0.507 / 0.282 |
| SpaceNet 6 | SAR→SPOT | 14.66 / 0.251 / 0.231 | 12.91 / 0.230 / 0.252 |

Zero-shot SpaceNet 6 (n=2274 patches) — generators never saw SN6; PSNR dB, mean [95% bootstrap CI over patches]


**pastis_heldout sentinel1_sar->spot6 [canonical style]**

| Generator | PSNR | SSIM | Edge corr | Δ PSNR vs copy-source | Δ PSNR vs constant target-mean |
|---|---|---|---|---|---|
| published | 16.65 | 0.259 | 0.377 | +9.29 [+9.04, +9.53] | -0.58 [-0.74, -0.43] |
| full_seed0 | 15.79 | 0.203 | 0.271 | +8.42 [+8.29, +8.56] | -1.45 [-1.51, -1.38] |
| full_seed1 | 16.10 | 0.245 | 0.320 | +8.74 [+8.59, +8.88] | -1.13 [-1.19, -1.07] |
| full_seed2 | 16.66 | 0.247 | 0.336 | +9.30 [+9.11, +9.49] | -0.57 [-0.65, -0.49] |
| reference: copy source | 7.36 | 0.144 | 0.238 | | |
| reference: constant target-mean | 17.23 | 0.432 | 0.406 | | |

**pastis_heldout spot6->sentinel1_sar [canonical style]**

| Generator | PSNR | SSIM | Edge corr | Δ PSNR vs copy-source | Δ PSNR vs constant target-mean |
|---|---|---|---|---|---|
| published | 16.29 | 0.340 | 0.183 | +8.93 [+8.78, +9.06] | -4.16 [-4.33, -3.99] |
| full_seed0 | 10.90 | 0.181 | 0.174 | +3.54 [+3.44, +3.63] | -9.55 [-9.69, -9.41] |
| full_seed1 | 13.41 | 0.224 | 0.173 | +6.05 [+5.88, +6.22] | -7.04 [-7.21, -6.87] |
| full_seed2 | 10.59 | 0.168 | 0.184 | +3.23 [+3.10, +3.36] | -9.86 [-10.02, -9.69] |
| reference: copy source | 7.36 | 0.144 | 0.238 | | |
| reference: constant target-mean | 20.45 | 0.413 | 0.255 | | |

**sn6 sentinel1_sar->spot6 [canonical style]**

| Generator | PSNR | SSIM | Edge corr | Δ PSNR vs copy-source | Δ PSNR vs constant target-mean |
|---|---|---|---|---|---|
| published | 15.41 | 0.274 | 0.287 | +6.96 [+6.80, +7.12] | -1.15 [-1.21, -1.07] |
| full_seed0 | 15.71 | 0.252 | 0.243 | +7.26 [+7.14, +7.39] | -0.84 [-0.87, -0.81] |
| full_seed1 | 15.89 | 0.274 | 0.261 | +7.44 [+7.32, +7.56] | -0.66 [-0.69, -0.63] |
| full_seed2 | 15.78 | 0.268 | 0.264 | +7.33 [+7.19, +7.47] | -0.77 [-0.82, -0.73] |
| reference: copy source | 8.45 | 0.252 | 0.262 | | |
| reference: constant target-mean | 16.56 | 0.353 | 0.264 | | |

**sn6 sentinel1_sar->spot6 [exemplar style]**

| Generator | PSNR | SSIM | Edge corr | Δ PSNR vs copy-source | Δ PSNR vs constant target-mean |
|---|---|---|---|---|---|
| published | 11.67 | 0.193 | 0.168 | +3.21 [+3.16, +3.26] | -4.89 [-4.98, -4.80] |
| full_seed0 | 8.57 | 0.202 | 0.187 | +0.12 [+0.10, +0.14] | -7.98 [-8.11, -7.87] |
| full_seed1 | 8.77 | 0.208 | 0.187 | +0.32 [+0.29, +0.34] | -7.79 [-7.90, -7.68] |
| full_seed2 | 9.57 | 0.198 | 0.183 | +1.11 [+1.04, +1.19] | -6.99 [-7.11, -6.86] |
| reference: copy source | 8.45 | 0.252 | 0.262 | | |
| reference: constant target-mean | 16.56 | 0.353 | 0.264 | | |

**sn6 spot6->sentinel1_sar [canonical style]**

| Generator | PSNR | SSIM | Edge corr | Δ PSNR vs copy-source | Δ PSNR vs constant target-mean |
|---|---|---|---|---|---|
| published | 17.67 | 0.474 | 0.277 | +9.22 [+9.12, +9.33] | -4.89 [-5.00, -4.78] |
| full_seed0 | 11.74 | 0.302 | 0.185 | +3.29 [+3.21, +3.38] | -10.82 [-10.97, -10.67] |
| full_seed1 | 14.53 | 0.367 | 0.229 | +6.08 [+5.97, +6.19] | -8.03 [-8.17, -7.89] |
| full_seed2 | 11.45 | 0.281 | 0.208 | +3.00 [+2.91, +3.09] | -11.11 [-11.25, -10.96] |
| reference: copy source | 8.45 | 0.252 | 0.262 | | |
| reference: constant target-mean | 22.56 | 0.666 | 0.557 | | |

**sn6 spot6->sentinel1_sar [exemplar style]**

| Generator | PSNR | SSIM | Edge corr | Δ PSNR vs copy-source | Δ PSNR vs constant target-mean |
|---|---|---|---|---|---|
| published | 15.05 | 0.375 | 0.214 | +6.60 [+6.47, +6.74] | -7.51 [-7.66, -7.36] |
| full_seed0 | 9.10 | 0.267 | 0.207 | +0.65 [+0.57, +0.72] | -13.46 [-13.61, -13.32] |
| full_seed1 | 10.45 | 0.299 | 0.216 | +2.00 [+1.88, +2.13] | -12.11 [-12.28, -11.93] |
| full_seed2 | 9.61 | 0.262 | 0.207 | +1.16 [+1.07, +1.25] | -12.95 [-13.10, -12.79] |
| reference: copy source | 8.45 | 0.252 | 0.262 | | |
| reference: constant target-mean | 22.56 | 0.666 | 0.557 | | |
