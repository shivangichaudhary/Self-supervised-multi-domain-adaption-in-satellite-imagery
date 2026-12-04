# Self-Supervised Multi-Domain Adaptation for Satellite Imagery

Dissertation Phase I project, M.Tech, CHRIST (Deemed to be University), Bangalore.

**Student:** Shivangi (2567113) · **Guide:** Prof. Benedict Tephila M · **Co-guide:** Dr. Naveen J

> **Scope:** This repository covers **Objectives 1 to 4** of the dissertation. Objectives 1 and 2 (encoder and generator) were evaluated first, in a short CPU run. Objectives 3 and 4 were then evaluated on a GPU with fixed seeds (see [Results](#results-300-held-out-patches-per-sensor)). Their findings are mostly negative or mixed, and they are reported as measured. A second round added the baselines a reviewer would ask for (classical matching in the fidelity tables, AdaBN, Fourier-style transfer, CORAL, DANN weight sensitivity), a longer-trained generator with loss ablations, building segmentation on SpaceNet 6, and a second season window. The generator does not beat the simple baselines on the downstream tasks. A third round looked for the cause (diagnostics on the saved generators, a generator that starts as mean/std matching, and a generator trained on the segmenter's own data); the cause is not established, and the data mismatch between generator and segmenter is not it. A fourth, pre-registered round tested two more standard label-free ideas against AdaBN (5 seeds); neither beat it on both sensors.

## Overview

Full write-up: [Dissertation Phase I report (PDF)](docs/Final_Project_Report.pdf).

Satellite AI models are usually trained on one sensor, season, or region and then deployed across many. Performance drops sharply under this *domain shift*, even when the land-cover classes are identical. Standard fixes need labeled target-domain data and a clear domain boundary. Both are expensive, and the boundary is often undefined in blended multi-sensor mosaics.

This project extends **SS(DA)²** (Zhang, Shi & Zhu, 2023), which adapts between two satellites without labels, to **many sensors at once**. It has two parts:

1. **Domain encoder (Objective 1):** learns a continuous, label-free domain embedding directly from unlabeled satellite patches.
2. **Conditional generator (Objective 2):** one AdaIN-based generator translates a patch into the style of any target domain, conditioned on that embedding.

### Research gap

No prior method combines all three of the following for satellite imagery:

- no manual domain labels
- one model for many satellites, not one pair at a time
- a continuous domain code, so any new patch can be embedded rather than only pre-listed domains

## Objectives

| # | Objective | Status |
|---|-----------|--------|
| 1 | Domain encoder that learns continuous domain embeddings from unlabeled multi-sensor patches | Done |
| 2 | Single conditional generator that translates content into the style of an arbitrary target domain | Done |
| 3 | Generalization to sensor pairs never jointly seen in training (leave-one-pair-out, zero-shot) | Done, see Results |
| 4 | Downstream impact: real classification/segmentation accuracy gains | Done, see Results |

## Method

```
Stage 1 (Objective 1): self-supervised domain encoder
  unlabeled patch x -> two augmented views -> domain encoder E -> embeddings z1, z2 -> InfoNCE loss

Stage 2 (Objective 2): one conditional generator (encoder frozen)
  source patch x_src -> content encoder -> content c ---\
                                                         >-> AdaIN residual blocks + decoder G -> translated x^
  target exemplar x_tgt -> domain encoder E -> style z_tgt -/                                          |
                                                                          projection discriminator D + 6-term loss
```

**Stage 1: domain representation learning**
- Accepts multi-spectral, RGB, or SAR input
- Multi-scale features with squeeze-and-excitation (SE) channel attention
- Mean and standard-deviation style statistics
- InfoNCE contrastive loss
- Output is a continuous domain style vector. An optional viewing-angle branch exists but is unused here.

**Stage 2: style-guided translation**
- The content encoder extracts spatial features, and the target style vector drives AdaIN.
- The decoder uses bilinear upsampling. A spectral-norm projection discriminator improves realism.
- Six training losses: adversarial, style, cycle, semantic, edge (Sobel), and identity.
- Loss weights: cycle 10, semantic 2, edge 2, adversarial 1, style 1, identity 1.

## Data

**PASTIS-HD** (used): three co-registered sensors, Sentinel-2 (optical), Sentinel-1 (SAR), and SPOT 6/7 (very-high-resolution optical). It covers 2,433 locations across France, and the first 1,500 patches per sensor were converted.

| Item | Detail |
|------|--------|
| Patch size | 128 × 128 px, 4 channels, scaled to [-1, 1] |
| Channels | S2 = R, G, B, NIR · SPOT = R, G, B + NIR proxy · SAR = VV, VH, ratio, mean |
| Split | By patch ID: 1,200 train / 300 held-out per sensor |

**MSC-France** (Sentinel-2, Landsat-8, SPOT-6 triplets, 4,496 scenes) is supported by the download and conversion scripts but was **not used** in these experiments.

**Growing-season PASTIS-HD (Objective 4 only).** The converter above takes the first Sentinel-2 and Sentinel-1 acquisition of each patch, which is 24 Sep 2018 (after harvest), when crop classes are barely visible: a U-Net trained on it reaches only about 10% mIoU in-domain. For the segmentation experiments, `data/convert_pastis_season.py` rebuilds Sentinel-2 and Sentinel-1A as the per-pixel median of the acquisitions between 15 May and 15 July 2019 (about 8 Sentinel-2 and 9 Sentinel-1A dates). Patch order, split, SPOT images and masks are unchanged, and the original dataset is untouched. The window was fixed before any adaptation result was seen. A second, non-overlapping window (16 Jul to 15 Sep 2019, `data/france_dataset_season2`) was fixed on 17 Nov 2026, before any result with it existed, as a robustness check (see Objective 4).

**SpaceNet 6 (Objective 3 zero-shot and Objective 4 building segmentation).** Rotterdam training tiles with Maxar optical imagery (0.5 m) and Capella X-band SAR. `data/convert_spacenet6.py` cuts them into 2,274 patches of 128 × 128 px with the PASTIS channel conventions (optical R, G, B and an (R+G)/2 NIR proxy; SAR VV, VH, VV−VH and mean in dB). For the segmentation experiment `data/convert_spacenet6_labels.py` rasterises the building footprints of each tile onto the same patches (a pixel is "building" when more than half of it is covered; one mask serves the optical and the SAR patch); building covers 11.4% of a patch on average. The raw data is not part of this repository.

### Known data caveats

- In the rounds up to the controls, all held-out patches come from a single tile (T31TFM), so the test is a different-region test but not a diverse one. It is also not fully tile-disjoint: the split is by patch ID, so 46 of the 1,200 training patches (3.8%) are T31TFM patches too. Round 8 (under Objective 4) repeats the paired rounds and controls with two test tiles that are completely absent from training.
- The modalities are not simultaneous: Sentinel-1 is about 11 days after Sentinel-2, and SPOT is from 2019.
- The SAR difference channel is saturated (about 98% of values at +1).
- The SPOT fourth channel is a NIR proxy, not a real NIR band.
- The generators (Objectives 1 to 3) were trained on the first-acquisition data, while the Objective 4 segmenters use the growing-season composites, whose Sentinel-2 statistics differ a lot. This matters for classical matching but a control with a generator trained on the growing-season data showed it does not explain the generators' weak results (see the data-mismatch note under Objective 4).

## Results (300 held-out patches per sensor)

Objectives 1 and 2 come from a single short CPU training run (Intel i7-9750H, 7.8 GB RAM, PyTorch). Encoder: AdamW, lr 5e-4, temperature 0.07, 10 epochs, batch 8. Generator and discriminator: Adam, lr 3e-4, 12 epochs, width 32, 4 AdaIN blocks.

### Objective 1: domain encoder

| Metric | Result |
|--------|--------|
| Pretext task, held-out loss | 0.24 (chance 2.08) |
| Sensor identity (nearest centroid) | 65.8% (chance 33.3%) |
| Per-sensor recall | S2 63% · SPOT 74% · SAR 60% |
| Sensor separation | Silhouette 0.11, about 4 effective dimensions: the sensors overlap |
| Cross-sensor scene retrieval | At chance: no cross-sensor scene signal |

### Objective 2: conditional generator

- **Structure preserved.** Edge correlation is 0.71 to 0.94, against 0.61 to 0.70 for real sensor pairs. SPOT to SAR and S2 to SPOT are best. Any-to-Sentinel-2 is weakest, a blurred haze.
- **Fidelity.** Translation beats copying the source on PSNR for all six ordered pairs. However, a constant target-mean image scores higher, so **target radiometry is not reproduced**.
- **Continuous style space.** SAR-target pairs respond smoothly and near-linearly (linearity 0.91 and 0.96, monotone for 96 to 100% of patches). S2 to SPOT saturates after the first step (linearity 0.60, monotone for 41%).
- **Speed.** One generator covers every ordered pair, at about 84 ms per patch on CPU.

### Objective 3: generalization to unseen sensor pairs

Objectives 3 and 4 were run on a GTX 1650 (4 GB) with seeds 0 to 2. Full tables and bootstrap intervals: [`results/objective3/summary.md`](results/objective3/summary.md) and [`results/objective4/summary.md`](results/objective4/summary.md).

**Leave-one-pair-out.** For each unordered sensor pair, the generator is retrained with both directions of that pair removed from training (same recipe and seed as a "full" reference generator), then tested on the held-out patches of the removed pair. PSNR in dB against the aligned real target, mean ± sample standard deviation over 3 seeds (every "±" below is that, over training runs):

| Direction | Seen in training (full) | Never seen (held out) | Held-out minus full, mean (seeds ≥ 0) | Copy source | Mean/std matching (no training) | Constant target-mean |
|---|---|---|---|---|---|---|
| S2 → SPOT | 15.81 ± 0.37 | 16.33 ± 0.37 | +0.52 (3/3) | 12.78 | 17.40 | 16.98 |
| SPOT → S2 | 10.70 ± 2.60 | 10.73 ± 0.75 | +0.03 (2/3) | 12.78 | 11.64 | 17.09 |
| S2 → SAR | 6.72 ± 0.43 | 7.05 ± 0.38 | +0.33 (2/3) | 5.69 | 19.47 | 20.35 |
| SAR → S2 | 7.52 ± 0.95 | 8.69 ± 0.90 | +1.17 (2/3) | 5.69 | 11.43 | 17.09 |
| SPOT → SAR | 11.52 ± 1.51 | 11.32 ± 0.49 | −0.21 (2/3) | 7.31 | 17.17 | 20.35 |
| SAR → SPOT | 15.99 ± 0.39 | 15.92 ± 0.30 | −0.07 (1/3) | 7.31 | 14.51 | 16.98 |

- **No sign that an unseen pair is harder, but three runs resolve only two directions.** The 90% interval over runs of held-out minus full is [+0.48, +0.57] dB for S2 → SPOT (held-out better) and [−0.23, +0.08] for SAR → SPOT (equal within about 0.2 dB). For the other four directions the interval is wide (lower ends between −0.9 and −4.0 dB), so this experiment cannot say whether the unseen pair is worse. Both generators score low in PSNR terms, so equal scores near the floor say little on their own.
- **On PSNR and SSIM a constant image beats the translations.** A constant target-mean image scores higher PSNR than every translation in all six directions, and higher SSIM in five of six (S2 → SPOT ties). Translation beats copying the source on PSNR in five of six directions (SPOT → S2 is the exception). These metrics reward an "average" image, so they are not a fair test of a generator on their own; see the next table. **A non-learned baseline also beats the generators:** matching the per-channel mean and standard deviation of the source image to the target sensor's training statistics (unlabeled, no training) scores higher PSNR than the retrained generators, seen or held out, in five of six directions (by about 1 to 13 dB; SAR → SPOT is the exception, 14.51 against 15.99). Histogram matching gives the same five-of-six pattern (see `results/objective3/summary.md`).

**Distribution-level fidelity.** Wasserstein-1 distance between the pixel distribution of the translation and that of the real target sensor (per-channel quantiles, intensity in [−1, 1], lower is better, unpaired, so a constant image is penalised for having no spread). The floor is real target patches against other real target patches of the same sensor; it is not a strict bound, since those sets come from different places. Retrained = mean ± sample std over 3 seeds of the full generator. The two matching columns are non-learned baselines that use only unlabeled target statistics (PASTIS: the training split; SpaceNet 6: the first half of the patches, with every method scored on the second half, 1,137 patches, so nothing is fitted to the patches it is scored on):

| Data | Direction | Published | Retrained, full | Mean/std matching | Histogram matching | Copy source | Constant target-mean | Floor |
|---|---|---|---|---|---|---|---|---|
| PASTIS held-out | S2 → SPOT | 0.097 | 0.095 ± 0.004 | 0.149 | 0.135 | 0.333 | 0.239 | 0.105 |
| PASTIS held-out | SAR → SPOT | 0.090 | 0.140 ± 0.013 | 0.119 | 0.124 | 0.574 | 0.239 | 0.105 |
| PASTIS held-out | SPOT → S2 | 0.408 | 0.401 ± 0.137 | 0.260 | 0.238 | 0.333 | 0.225 | 0.260 |
| PASTIS held-out | SAR → S2 | 0.450 | 0.608 ± 0.066 | 0.266 | 0.233 | 0.770 | 0.225 | 0.260 |
| PASTIS held-out | SPOT → SAR | 0.053 | 0.282 ± 0.065 | 0.051 | 0.039 | 0.574 | 0.129 | 0.030 |
| PASTIS held-out | S2 → SAR | 0.253 | 0.677 ± 0.036 | 0.089 | 0.070 | 0.770 | 0.129 | 0.030 |
| SpaceNet 6 | SAR → optical | 0.190 | 0.143 ± 0.008 | 0.113 | 0.148 | 0.503 | 0.245 | 0.010 |
| SpaceNet 6 | Optical → SAR | 0.052 | 0.260 ± 0.063 | 0.035 | 0.013 | 0.503 | 0.117 | 0.014 |

- **Classical matching is a strong baseline on this metric too.** The generators clearly beat both matching baselines in one direction only, S2 → SPOT (0.095 retrained and 0.097 published, against 0.135 for the better of the two). In SAR → SPOT the published generator wins (0.090 against 0.119) but the retrained ones do not (0.140). In every other direction on PASTIS and SpaceNet 6, matching is as good or much better: into SAR it reaches 0.039 to 0.089 (published generator: 0.053 and 0.253; retrained: 0.28 to 0.68), and on SpaceNet 6 histogram matching reaches the floor for optical → SAR (0.013 against 0.014), while the generators score 0.052 (published) and 0.260 (retrained).
- **Against a constant image:** into SPOT the translations are good and better than a constant image (S2 → SPOT is at the floor, 0.095 against 0.105; SAR → SPOT is clearly below the constant image, and so is SpaceNet 6 SAR → optical). Into Sentinel-2 they are worse than a constant image, and SPOT → S2 is also worse than copying the source; this is the known colour-cast failure (matching lands near the floor, 0.233 to 0.266). Into SAR the result depends on the training run: the published generator beats the constant image for SPOT → SAR (0.053 against 0.129) and for SpaceNet 6 optical → SAR (0.052 against 0.117), the retrained generators do not (0.282 and 0.260), and none does for S2 → SAR.
- **Held-out and full generators are again indistinguishable** (held-out minus full, 90% interval over runs: [−0.005, +0.010] for S2 → SPOT and [−0.033, +0.039] for SAR → SPOT; wide for the other four).

**Zero-shot SpaceNet 6.** The generators never saw this data. PSNR in dB on 2,274 patches, canonical target style (the stored style of the nearest PASTIS sensor), the optical sensor standing in for SPOT:

| Direction | Published generator (Objective 2) | Retrained, 3 seeds | Same retrained generators on PASTIS held-out | Copy source | Constant target-mean |
|---|---|---|---|---|---|
| SAR → optical | 15.41 | 15.80 ± 0.09 | 16.18 ± 0.44 | 8.45 | 16.56 |
| Optical → SAR | 17.67 | 12.58 ± 1.70 | 11.63 ± 1.55 | 8.45 | 22.56 |

- **Zero-shot is about as good as in-distribution.** SpaceNet 6 PSNR is close to the PASTIS held-out PSNR of the same generators, and 3 to 9 dB above copying the source, but below the constant target-mean image. The distribution-level distances above are also close for the retrained generators (SAR → optical 0.143 against 0.140 on PASTIS). The exception is the published generator for SAR → optical, which is worse on SpaceNet 6 (0.190 against 0.090).
- **Style from unlabeled target patches does not help.** Taking the target style from the encoder embedding of unlabeled SpaceNet 6 patches is worse than the canonical style: by 2.6 to 3.7 dB for the published generator and 1.8 to 7.1 dB for the retrained ones. With it, the retrained generators end only 0.1 to 2.0 dB above copying the source.
- **Run-to-run variation is large.** For optical → SAR, four generators give 11.5 to 17.7 dB. The bootstrap intervals in the summary cover test-patch sampling only, not this variation.
- **Caveats.** SpaceNet 6 is 2 m per pixel against 10 m for PASTIS, its SAR is Capella X-band rather than Sentinel-1 C-band, and the SAR was brought onto the PASTIS dB scale with a two-number percentile fit per polarisation. Absolute SAR comparisons are therefore approximate.

**Longer training and loss ablations.** Is the weak generator just under-trained, and does any loss term matter? Seed 0, the Objective 3 recipe, one change per row: 36 epochs (three times the training), or one loss weight set to 0. One run per variant and nothing selected. The "full" generators differ between runs by up to 2.6 dB (sample SD over seeds), so changes below about 1 to 2 dB are within run-to-run variation. PSNR in dB against the aligned target on the 300 held-out patches (distribution distances and downstream scores: [`results/objective3_variants/summary.md`](results/objective3_variants/summary.md)):

| Generator (seed 0) | S2 → SPOT | SAR → SPOT | SPOT → S2 | SAR → S2 | SPOT → SAR | S2 → SAR |
|---|---|---|---|---|---|---|
| Objective 3 recipe, 12 epochs | 15.84 | 15.64 | 13.70 | 6.43 | 10.83 | 6.22 |
| 36 epochs | 15.18 | 10.70 | 12.14 | 5.99 | 8.04 | 5.67 |
| No cycle loss | 13.26 | 13.13 | 15.93 | 16.49 | 6.16 | 6.03 |
| No semantic loss | 16.56 | 14.08 | 9.88 | 7.58 | 11.35 | 6.23 |
| No edge loss | 15.52 | 15.43 | 12.86 | 6.62 | 11.93 | 6.45 |

- **Three times the training does not help.** PSNR is lower in all six directions (by 0.4 to 4.9 dB), the Wasserstein-1 distance is higher in all six (for example SAR → SPOT 0.360 against 0.140), and the downstream scores are no better (test-time SPOT / SAR mIoU 2.39 / 1.88 against 3.06 / 2.15; trained on translated S2 images 2.95 / 0.18 against 2.68 / 2.08). The weak downstream results are therefore not explained by 12 epochs being too short, at least not by a factor of three.
- **The cycle loss decides which directions work.** Without it, translations into Sentinel-2 improve a lot (SAR → S2 6.43 → 16.49 dB and SPOT → S2 13.70 → 15.93; edge correlation 0.25 → 0.66 and 0.49 → 0.66; Wasserstein-1 0.684 → 0.074 and 0.243 → 0.074), while translations into SPOT and SAR get worse (S2 → SPOT 15.84 → 13.26, SAR → SPOT 15.64 → 13.13, SPOT → SAR 10.83 → 6.16; Wasserstein-1 for S2 → SPOT 0.099 → 0.327). SAR → S2 is the only change here far outside the seed-to-seed spread (SD 0.95 dB), and it is still a single run.
- **Semantic and edge losses: no clear effect.** Without the semantic loss PSNR changes by −3.8 to +1.2 dB depending on the direction (SPOT → S2 9.88 against 13.70 is the one change larger than its seed spread). Without the edge loss PSNR stays within ±1.1 dB, and edge correlation drops in five of six directions (by up to 0.09, S2 → SPOT 0.455 → 0.366).
- **No variant closes the gap to simple matching downstream.** Test-time translation by any variant gives SPOT mIoU 2.2 to 3.6 and SAR 1.9 to 2.9 (same seed-0 model: source-only 3.65 / 1.86, mean/std matching 6.42 / 2.51). The no-cycle generator's SAR score of 2.86 is the only one above mean/std matching (by 0.35); it is a single run on a baseline whose seeds range from 0.0 to 1.9, so it is not evidence of a gain. These generators were trained on the first-acquisition data while the segmenter uses the growing-season data; a generator trained on the growing-season data (one seed) scores 2.95 / 2.04 and does not change the picture (see the diagnostics below and the data-mismatch note under Objective 4).

**Why does the generator lose to mean/std matching? Diagnostics.** Checks on the saved generators (no training) and one new run, to see what goes wrong and not only that it does. Nothing was tuned and all results are shown; full tables in [`results/objective3_diagnostics/summary.md`](results/objective3_diagnostics/summary.md). "Retrained" is the mean over the 3 full generators, 300 held-out PASTIS patches.

- **It is not per-patch brightness.** Even the source image predicts the mean brightness of the aligned real target patch only weakly (correlation −0.12 to +0.15 across the six directions). Neither the generators (−0.28 to +0.03, published and retrained) nor mean/std matching (−0.15 to +0.18) follow it better, so this does not separate them.
- **The generators miss the target's basic pixel statistics in most directions.** Into SAR the retrained generators' pixel SD is 5.9 (S2 → SAR) and 5.3 (SPOT → SAR) times the real target's (published: 5.4 and 1.5). Their error in per-patch mean brightness is 11.4 (S2 → SAR), 3.6 (SPOT → SAR), 2.5 (SPOT → S2) and 2.7 (SAR → S2) times that of mean/std matching; into SPOT it is about equal (0.096 against 0.088 and 0.115 against 0.129). The published generator has the same pattern, except that it is at least as good as mean/std matching into SPOT and for SPOT → SAR (0.064 against 0.080).
- **The style code does not reliably select the target sensor.** The same translations with other style vectors: the output depends strongly on the style (mean absolute change 0.13 to 0.58 on the [−1, 1] scale for the retrained mean, 0.17 to 0.63 for the published generator), and into SPOT the canonical style is clearly best (15.81 and 15.99 dB against 7.0 to 13.0 for the other styles). Into Sentinel-2 it is not. Another sensor's style beats the Sentinel-2 style in both directions (SPOT → S2: SPOT's own style 12.98 dB against 10.70; SAR → S2: SPOT's style 12.72 against 7.52; the published generator gives 13.65 against 10.71 and 13.49 against 10.05), and a random unit vector scores 11.26 and 7.41 against 10.70 and 7.52. Into SAR the canonical style is best, except for S2 → SAR with the retrained generators (SPOT's style 7.76 against 6.72). The embedding of the aligned real target patch itself (not available in deployment) is worse than the canonical style in all six directions, for the retrained mean (by 0.5 to 6.0 dB) and for the published generator (2.4 to 3.5 dB), though not for every single retrained generator. A richer style vector therefore would not fix this. The generators were trained with the style of a random target patch and are tested with the canonical (mean) style, which is a different input from the one they saw in training.
- **The discriminator wins in every from-scratch run.** Its least-squares loss (0.25 means it cannot tell real from generated) falls from 0.12 to 0.19 in the first epoch to 0.0002 to 0.022 at epoch 12 in the twelve Objective 3 runs, 0.0006 to 0.085 in the three 12-epoch variants, and 0.0000 in the 36-epoch run. The logs cannot say whether this causes the failure or follows from it (outputs with the wrong global statistics are easy to detect).
- **Started from mean/std matching, the same recipe leaves the output where it started.** A residual generator (output = mean/std-matched source plus the unchanged generator's output, whose last layer starts at zero, so epoch 0 is exactly mean/std matching; same data, losses and schedule, 12 epochs, seed 0) was scored after every epoch. The mean PSNR over the six directions stays at 15.27 dB (range 15.266 to 15.274) and the distribution distance at 0.156, against 11.45 dB and 0.367 for the from-scratch generator of the same seed. Its final per-direction PSNR equals mean/std matching to 0.01 dB, and the learned correction has a mean absolute value of about 0.00005 on the [−1, 1] scale (largest value 0.014; measured on 48 held-out patches in three directions). The training does not move a good starting point away, and it adds nothing to it. The from-scratch failure is therefore consistent with an optimisation problem (training never reaches that region) and not with the losses' optimum lying elsewhere. This is one seed and one recipe; a lower cycle weight or a faster-learning correction head were not tried, and the explanation is not proven: the AdaIN design, the encoder embedding and the amount of data were not varied.
- **Downstream, the residual generator is mean/std matching with the wrong Sentinel-2 constants.** Test-time translation of the target to Sentinel-2 gives 2.94 / 2.43 mIoU (SPOT / SAR) against 6.42 / 2.51 for mean/std matching with growing-season constants (same segmenter); training on its translations gives 4.10 / 0.44. The difference is the data mismatch described under Objective 4, which matters for a pure per-channel operation like this one. It does not explain the learned generators (next bullet).
- **The data mismatch does not explain the generator's loss.** The Objective 3 recipe (seed 0, 12 epochs, same encoder, only the training data changed) was rerun on the growing-season data, the data the segmenters use, and scored on its 300 held-out patches next to mean/std matching computed from the same data. It still loses: mean PSNR over the six directions 10.98 dB against 17.90 for matching, mean Wasserstein-1 0.485 against 0.079. The generator is above matching in one direction on PSNR (SAR → SPOT, 16.21 against 14.68) and in none on Wasserstein-1. Its discriminator loss again falls from 0.13 (epoch 1) to 0.0002 (epoch 12). Downstream, with the seed-0 segmenter, test-time translation gives 2.95 / 2.04 mIoU (SPOT / SAR) against 6.42 / 2.51 for mean/std matching and 3.65 / 1.86 for no adaptation; training on its translations gives 1.78 / 2.01 against 5.97 / 2.31 for training on mean/std-matched images in the same run (the generator trained on the first-acquisition data: 3.06 / 2.15 and 2.68 / 2.08). So giving the generator the segmenter's data does not close the gap. This is one generator and one seed: it shows that the mismatch is not the main cause, not that no seed or recipe can behave differently.

**A label-space version of this objective.** The leave-one-pair-out test above asks whether the image translator generalizes to a pair it never saw (it does not beat matching). The same question for label transfer is whether a target sensor that was never paired with the labeled sensor can still be taught through a bridge sensor. That test (chained paired distillation, pre-registered, 5 seeds) is reported in the round-7 paragraph under Objective 4: the chain beats AdaBN on both sensors, at a clear cost against a directly paired student.

### Objective 4: downstream segmentation

A land-cover U-Net (19 classes plus void) is trained with **Sentinel-2 labels only** on the growing-season data (40 epochs, 3 seeds) and tested on SPOT and SAR patches. Adapted variants use no SPOT or SAR labels. mIoU in %, mean ± std over 3 seeds, 300 held-out patches:

| Variant | SPOT | SAR |
|---|---|---|
| Reference: predict the most frequent training class everywhere | 2.25 | 2.25 |
| Source-only (S2 model, no adaptation) | 2.26 ± 0.00 | 0.74 ± 1.11 |
| Mean/std matching to S2, at test time | 5.08 ± 0.60 | 3.32 ± 0.47 |
| Histogram matching to S2, at test time | 5.09 ± 0.90 | 3.15 ± 0.26 |
| Train on mean/std-matched S2 | 5.69 ± 0.18 | 2.26 ± 0.28 |
| Generator translation to S2, at test time | 1.07 ± 1.07 | 0.78 ± 1.09 |
| Generator translation plus raw input (ensemble) | 1.57 ± 0.99 | 0.75 ± 1.13 |
| Train on generator-translated S2 | 1.78 ± 0.14 | 1.45 ± 0.19 |
| Train on S2 plus generator translations | 3.15 ± 0.10 | 1.82 ± 0.32 |
| DANN + entropy (unlabeled target patches) | 2.45 ± 0.86 | 1.59 ± 0.86 |
| Target-supervised upper bound (target labels) | 15.87 ± 0.24 | 19.87 ± 0.08 |

On Sentinel-2 itself the source-only model reaches 15.75 ± 0.33 mIoU.

- **The generator does not improve segmentation.** Every generator-based variant scores below simple per-channel matching on both sensors. Per seed (90% interval of the mean difference over the 3 runs): generator at test time minus mean/std matching is −4.01 [−6.31, −1.70] mIoU on SPOT and −2.54 [−5.07, −0.02] on SAR, negative in 3 of 3 seeds; training on generator-translated images minus training on mean/std-matched images is −3.91 [−4.04, −3.77] on SPOT and −0.81 [−1.58, −0.04] on SAR. Against doing nothing, the generator at test time is inconclusive (SPOT −1.19 [−2.99, +0.61], SAR +0.04 [−0.05, +0.13]). The one consistent gain over doing nothing is training on S2 plus translations on SPOT (+0.90 [+0.74, +1.06], 3 of 3 seeds), which is still about 2 mIoU below mean/std matching. Mixing translations into training lowers Sentinel-2 mIoU from 15.75 to 11.54 ± 0.25 (−4.22 [−4.53, −3.91], 3 of 3 seeds). A control with a generator trained on the segmenter's own (growing-season) data does not change this (see the data-mismatch note below).
- **The no-adaptation baseline is a constant predictor.** In seed 0 the Sentinel-2 model predicts a single class for 99.8% (SPOT) and 99.9% (SAR) of the target pixels. On SPOT all three seeds score essentially the same as the most-frequent-class reference, so a gain over "source-only" is a gain over a constant prediction.
- **Large gap remains.** The best adapted variant in this table reaches about 5.7 mIoU on SPOT and 3.3 on SAR (the extra baselines below reach at most 6.1 and 3.3), against 15.9 and 19.9 with target labels. DANN + entropy is unstable between seeds (SPOT accuracy 39%, 10% and 14%).
- **Caveats.** One held-out tile and 3 seeds, so the intervals over runs are wide. The bootstrap intervals in [`results/objective4/summary.md`](results/objective4/summary.md) (seed 0) cover test-patch sampling only. Results use the growing-season composite described under Data, not the first-acquisition data. Per-seed paired differences for every variant are in the same file.
- **Data mismatch for the generator rows, and a control.** The generators were trained on the first-acquisition data (Sentinel-2 of 24 Sep 2018, per-channel SD 0.55 to 0.62), but the segmenter and the test patches use the growing-season composites (SD 0.18 to 0.30; the SPOT images are identical). The classical baselines are computed from the growing-season statistics and the generators are not. For a pure per-channel operation this matters a lot: the same mean/std operation with the first-acquisition Sentinel-2 constants (the residual generator above at initialisation) scores 2.94 / 2.43 mIoU (SPOT / SAR) at test time, against 6.42 / 2.51 with growing-season constants (same segmenter). It does not explain the learned generators, though. The same recipe trained on the growing-season data (`experiments/season_generator.py`, seed 0, one run) scores 2.95 / 2.04 at test time and 1.78 / 2.01 when the segmenter is trained on its translations, against 6.42 / 2.51 and 5.97 / 2.31 for mean/std matching in the same run, so the gap remains. The generator rows in the tables of this section still come from the generators trained on the other data and are reported as measured.

**Standard baselines and DANN sensitivity.** The same protocol with the baselines a reviewer would expect. Every method of a seed is paired with the same retrained source-only model (it scores 2.72 on SPOT here instead of 2.26 above, because GPU training is not bit-reproducible, so compare rows within one table). The CORAL weight (300) and the three Fourier betas were fixed before any run and all of them are reported; nothing was selected on held-out scores. mIoU in %, mean ± sample std over 3 seeds ([`results/objective4/summary.md`](results/objective4/summary.md) has the paired intervals):

| Method | SPOT | SAR | S2 in-domain |
|---|---|---|---|
| Source-only (retrained) | 2.72 ± 0.80 | 0.72 ± 1.00 | 15.81 ± 0.60 |
| Mean/std matching, test time | 5.27 ± 1.00 | 2.68 ± 0.54 | |
| Histogram matching, test time | 4.99 ± 1.20 | 2.35 ± 1.05 | |
| **AdaBN** (re-estimate BatchNorm statistics on unlabeled target patches) | **6.14 ± 0.52** | **3.25 ± 0.60** | |
| Fourier-style transfer, beta 0.01 / 0.05 / 0.10 | 2.48 / 2.36 / 2.32 (each ± ≤ 0.06) | 0.15 (all three, ± ≤ 0.11) | |
| Generator translation, test time (published generator) | 1.49 ± 1.17 | 0.95 ± 1.00 | |
| CORAL, weight 300, target passes update BN statistics | 3.88 ± 0.74 | 2.22 ± 0.10 | 1.88 ± 1.13 |
| DANN + entropy ×0.3, target passes update BN statistics | 2.28 ± 1.08 | 1.56 ± 1.30 | 1.99 ± 1.97 |
| DANN + entropy ×3, target passes update BN statistics | 2.25 ± 1.12 | 0.92 ± 0.36 | 1.38 ± 0.93 |
| CORAL, weight 300, BN statistics protected | 2.27 ± 0.03 | 1.32 ± 0.88 | 15.43 ± 0.20 |
| CORAL, weight 3000, BN statistics protected | 2.27 ± 0.02 | 0.88 ± 1.19 | 16.01 ± 0.28 |
| DANN + entropy ×1, BN statistics protected | 2.29 ± 0.06 | 1.81 ± 0.88 | 15.92 ± 0.43 |

- **AdaBN is the best label-free method, and it needs no training.** Paired with the source-only model it gains +3.42 [+2.03, +4.81] mIoU on SPOT and +2.53 [+1.44, +3.61] on SAR (90% interval over the 3 runs). Against mean/std matching it is higher in 2 of 3 seeds on both sensors, but the interval includes zero (+0.88 [−0.87, +2.62] and +0.57 [−0.62, +1.75]), so with 3 runs it is at least as good as simple matching, not clearly better. The generator at test time is 4.7 (SPOT) and 2.3 (SAR) mIoU below AdaBN.
- **Fourier-style transfer gives no gain** at any of the three betas (below source-only on both sensors, intervals include zero).
- **A flaw in the first CORAL and DANN fits, and the repair.** In those fits the unlabeled target batches pass through the network in train mode, which mixes target statistics into the BatchNorm running statistics. Their Sentinel-2 accuracy collapsed from 15.8 to 1.4 to 2.0, and the CORAL term was about zero from epoch 5 on, so their target scores partly reflect that statistics mixing and not the CORAL or DANN loss. The same applies to the DANN + entropy row of the first Objective 4 table (its Sentinel-2 accuracy was not measured). The three "BN statistics protected" rows repeat the fits with the running statistics frozen during the target passes (`protect_bn` in `utils/seg_experiment.py`; added after seeing the collapse, not after seeing which method wins; weights 300 and 3000 are a one-decade pair, both shown). Sentinel-2 accuracy is then intact (15.4 to 16.0), and **none of them improves over source-only** (every 90% interval over runs includes zero, SAR DANN ×1 only just: [−0.02, +2.19]; SPOT stays at the one-class level, 2.27). So the apparent CORAL gain (3.88) came from the statistics mixing, which acts like a partial AdaBN, not from CORAL.

**Can two more standard label-free ideas improve on AdaBN? (pre-registered, 5 seeds).** After the generator results, two cheap ideas were tested against AdaBN, the strongest label-free method above: (1) *radiometric randomisation*, training the Sentinel-2 segmenter with random per-channel gamma, gain and offset, channel mixing and noise (80% of the samples); (2) *test-time adaptation*, tuning only the BatchNorm scale and shift on the unlabeled target training patches (entropy plus a marginal-class term, 150 steps). The settings, the seeds (0 to 4) and the success rule were written down in [`results/objective4_adapt/PREREGISTRATION.md`](results/objective4_adapt/PREREGISTRATION.md) before the first run; only Sentinel-2 labels and unlabeled target training patches are used, nothing was selected on the held-out patches, and every row that was run is shown. mIoU in %, mean ± sample SD over 5 seeds, 300 held-out patches ([`results/objective4_adapt/summary.md`](results/objective4_adapt/summary.md) has all rows and the paired intervals):

| Method | SPOT | SAR |
|---|---|---|
| Source-only | 2.54 ± 0.62 | 0.63 ± 0.72 |
| Mean/std matching, test time | 5.29 ± 0.73 | 3.16 ± 0.75 |
| AdaBN | 6.08 ± 0.40 | 3.25 ± 0.46 |
| AdaBN, then test-time adaptation (lr 3e-4, pre-registered) | 6.09 ± 0.46 | 3.34 ± 0.57 |
| AdaBN, then test-time adaptation (lr 1e-3, sensitivity) | 5.58 ± 0.51 | 3.28 ± 0.89 |
| AdaBN statistics from mean/std-matched patches | 6.05 ± 0.19 | 3.17 ± 0.33 |
| Randomisation-trained model, AdaBN | 5.33 ± 0.22 | 3.99 ± 0.20 |
| Randomisation-trained model, AdaBN, test-time adaptation | 5.50 ± 0.32 | 3.95 ± 0.24 |
| Randomisation-trained model, mean/std-matched input, AdaBN | 5.05 ± 0.10 | 3.91 ± 0.18 |
| Randomisation-trained model, raw input / mean/std-matched input | 5.70 ± 0.43 / 5.71 ± 0.35 | 2.83 ± 0.33 / 2.63 ± 0.13 |

- **No candidate met the pre-registered criterion** (an interval over the 5 seeds that excludes zero in its favour on one sensor, and not clearly worse on the other). Test-time adaptation at the pre-registered learning rate changes nothing: +0.01 [−0.13, +0.15] mIoU on SPOT and +0.09 [−0.20, +0.37] on SAR against AdaBN (90% interval over the 5 seeds), and the larger rate (1e-3) is worse on SPOT (−0.50 [−0.81, −0.19]). AdaBN statistics from mean/std-matched patches also change nothing (−0.03 [−0.45, +0.39] and −0.08 [−0.31, +0.16]).
- **Randomisation trades one sensor for the other.** The randomisation-trained model with AdaBN is better on SAR, +0.74 [+0.39, +1.10] mIoU, in 5 of 5 seeds (3.99 against 3.25), and worse on SPOT, −0.75 [−1.08, −0.42], in 0 of 5 seeds. That fails the criterion's second clause. It also costs the segmenter a lot where it was trained: Sentinel-2 in-domain mIoU falls from 15.62 ± 0.81 to 8.29 ± 0.18. The SAR gain is real in these seeds but small in absolute terms (3.99 against 19.87 with target labels, and the most-frequent-class reference is 2.25), and with five candidates and two sensors compared without correction it is suggestive, not established as a general effect.
- **AdaBN stays the best simple label-free method here.** Over the 5 seeds it is 3.54 (SPOT) and 2.62 (SAR) mIoU above source-only and +0.79 [+0.03, +1.54] (SPOT) and +0.09 [−0.71, +0.89] (SAR) above mean/std matching (a descriptive comparison, not one of the pre-registered candidates). The 3-seed AdaBN numbers of the table above (6.14 and 3.25) are consistent with the 5-seed ones.
- **What this does not show.** The settings were each run once. A different augmentation range or adaptation schedule, or temporal inputs, were not tried, and any such variant chosen after seeing these results would be exploratory. A stronger source segmenter was tried next (below).

**Would a stronger source segmenter change the picture? (pre-registered; no candidate qualified, so the final round was not run).** The original segmenter reaches only 15.6 mIoU on Sentinel-2 itself, which squeezes every label-free method into a few points. Stage A of a pre-registered two-stage study asked whether a stronger segmenter exists, using Sentinel-2 data only: the first 1,020 training patches train, the last 180 validate (seed 100; no held-out patch and no SPOT or SAR image is touched). Six candidates and the selection rule (the best must beat the original U-Net by at least 1.0 mIoU, otherwise nothing further is run) were written down in [`results/objective4_strong/PREREGISTRATION.md`](results/objective4_strong/PREREGISTRATION.md) before the first run; all six are shown ([`results/objective4_strong/summary.md`](results/objective4_strong/summary.md)). The ResNet-34 weights are the standard ImageNet checkpoint (`resnet34-b627a593.pth`), so those two rows use external, label-supervised pretraining. mIoU and accuracy in %, one run each:

| Candidate | Parameters (M) | Validation mIoU | Validation accuracy |
|---|---|---|---|
| **Original U-Net, 40 epochs (reference)** | 5.3 | **21.19** | 66.47 |
| Original U-Net, 100 epochs | 5.3 | 19.47 | 67.00 |
| Original U-Net, twice the width (base 64), 40 epochs | 19.2 | 21.02 | 67.36 |
| ResNet-34 U-Net, random initialisation, 40 epochs | 24.4 | 16.97 | 65.38 |
| ResNet-34 U-Net, ImageNet initialisation, 40 epochs | 24.4 | 18.41 | 65.69 |
| ResNet-34 U-Net, ImageNet initialisation, 100 epochs | 24.4 | 19.45 | 67.27 |

- **No candidate beats the original segmenter.** The best other candidate (the wider U-Net) is 0.2 mIoU below the reference (21.02 against 21.19), so by the pre-registered rule the original segmenter stays and the five-seed final round (AdaBN, test-time adaptation and both generators under the new segmenter) was not run. Every number above in this section is therefore still the one with the original segmenter.
- **Longer training lowers validation mIoU** (19.47 against 21.19 for the same U-Net) while the training loss falls from 1.47 to 0.83 and the accuracy does not drop (67.00 against 66.47), which is consistent with overfitting the frequent classes at the expense of rare ones on 1,020 patches; this was not tested further. A wider network adds nothing, and the ImageNet initialisation helps the ResNet (+1.44 mIoU over random initialisation at 40 epochs) but not enough to catch the original U-Net.
- **How much to read into it.** One seed and 180 validation patches make the ranking noisy (the five-seed spread of Sentinel-2 in-domain mIoU on the 300 held-out patches is ±0.81), so differences of 1 to 2 points between candidates are not established; the 1.0-point margin only guards against choosing on noise. The validation figures (21.19 for the reference) are on other patches than the 15.6 above and are not comparable with it. Untried: pretraining on satellite data (SatMAE, Prithvi), a smaller learning rate or frozen early layers for the pretrained network, stronger regularisation, and temporal inputs (the target sensors give one image, so a multi-date source model would need a different problem setting).

**What if unlabeled co-registered pairs are available? Paired cross-sensor distillation (pre-registered, 5 seeds; the setting changes).** Rounds 1 to 5 used no pairing between sensors and found nothing that beats AdaBN. This round changes the setting on purpose, and a gain below must not be read as "beats AdaBN under the same assumptions". The 1,200 training patches are split into region A (the even-numbered ones: 600 Sentinel-2 images **with** labels) and region B (the odd-numbered ones: 600 co-registered, **unlabeled** pairs of a Sentinel-2 image and a SPOT or SAR image). A Sentinel-2 teacher is trained on region A. A student for the target sensor, initialised from the AdaBN model, is then trained on the target images of region B with soft labels given by the teacher's prediction (3-way flip averaging) on the paired Sentinel-2 image; the labels of region B are never used, and at test time only the target sensor is needed. The control, `unpaired_selftrain`, uses the identical student recipe but takes its soft labels from the AdaBN model's own prediction on the target image, so it tests whether any gain comes from self-training and not from the pairing. The split, the recipe (30 epochs, learning rate 5e-4), the seeds (0 to 4) and two success rules were written down in [`results/objective4_paired/PREREGISTRATION.md`](results/objective4_paired/PREREGISTRATION.md) before the first run; nothing was selected on the held-out patches and every row is shown ([`results/objective4_paired/summary.md`](results/objective4_paired/summary.md)). Every method that needs source labels uses the same 600 labeled patches, so absolute numbers are lower than in the tables above (1,200 labels) and comparisons hold within this table only. The unpaired baselines may use the unlabeled target images of all 1,200 patches, the student only the 600 of region B. mIoU in %, mean ± sample SD over 5 seeds, 300 held-out patches:

| Method | SPOT | SAR |
|---|---|---|
| Source-only | 2.23 ± 0.05 | 1.48 ± 1.12 |
| Mean/std matching, test time | 5.02 ± 0.42 | 2.38 ± 0.55 |
| AdaBN | 5.93 ± 0.51 | 3.59 ± 0.71 |
| Generator translation, test time (published) | 1.77 ± 0.93 | 1.56 ± 0.93 |
| Control: self-training on target images, soft labels from AdaBN | 5.53 ± 0.46 | 3.49 ± 0.78 |
| **Paired distillation (30 epochs, pre-registered)** | **10.45 ± 0.58** | **14.06 ± 0.69** |
| Paired distillation, 60 epochs (sensitivity) | 10.66 ± 0.66 | 14.13 ± 0.58 |
| Trained on the target labels of region B (reference, 3 seeds) | 14.81 ± 0.26 | 18.52 ± 0.22 |

- **Both pre-registered hypotheses hold on both sensors.** H1, paired distillation beats AdaBN: +4.52 [+3.87, +5.17] mIoU on SPOT and +10.46 [+9.41, +11.52] on SAR (90% interval over the 5 seeds, seed-paired), positive in 5 of 5 seeds on each. H2, it beats the control: +4.92 [+4.26, +5.58] and +10.57 [+9.42, +11.72], again 5 of 5. The control itself is not better than AdaBN (−0.40 [−0.49, −0.31] on SPOT, −0.10 [−0.22, +0.01] on SAR), so self-training on the target images does not explain the gain; what the student receives from the paired Sentinel-2 images does. Against mean/std matching the gain is +5.43 and +11.68, against source-only +8.21 and +12.57.
- **It closes much of the gap to target labels.** On the three seeds that have the reference row, AdaBN reaches 38% (SPOT) and 20% (SAR) of what 600 target labels give (5.64 of 14.81 and 3.65 of 18.52), paired distillation 72% and 77% (10.60 and 14.23). The SAR student (14.06) is about as good as its teacher is on Sentinel-2 itself (14.24 ± 0.52), which suggests the teacher is now the limit.
- **The generator is not rescued.** Translation by the Objective 2 generator is still below AdaBN (−4.16 [−5.52, −2.81] on SPOT and −2.03 [−2.87, −1.19] on SAR), and nothing here involves it. The result is about using co-registered unlabeled pairs, which AdaBN and every method of rounds 1 to 5 do not use; teacher-student distillation across modalities is a known technique, so what is shown is that it works on this benchmark and how large the effect is, not a new method.
- **Sensitivity.** Doubling the epochs changes little (+0.21 [−0.06, +0.49] on SPOT, +0.08 [−0.10, +0.25] on SAR against 30 epochs); the 30-epoch row was fixed as the primary one in advance and was not chosen on these numbers.
- **Limits.** One fixed A/B split for all seeds (the seeds vary training randomness only; region B is interleaved with region A, so the teacher has seen the same distribution), one held-out tile, five seeds, and two primary plus two control comparisons without multiplicity correction, though the intervals are far from zero. The setting needs co-registered unlabeled pairs of the two sensors over some region at training time; whether that holds for a new sensor pair is a question about the application, and the method was not tried on SpaceNet 6. The shuffled-pair control and the paired-translation baseline that were missing from this round were run afterwards and are reported in the next two paragraphs.

**Objective 3 in label space: can a sensor never paired with the labeled one be taught through a bridge sensor? (pre-registered, 5 seeds; same semi-paired setting as above).** This round uses the same Sentinel-2 teachers as the paired round (trained on the 600 labeled patches of region A). The other 600 training patches are split into region B1 (index mod 4 = 1, 300 patches) and region B2 (index mod 4 = 3, 300 patches), labels never used. For a target sensor t and a bridge sensor b (SPOT as the bridge for SAR, SAR for SPOT), `chain` first trains a bridge student on the (Sentinel-2, b) pairs of B1 with teacher soft labels, then trains the student for t on the t images of B2 with the bridge student's predictions on the b image of the same patch as soft labels. Sentinel-2 and the target are therefore never paired for supervision; the target is paired only with the bridge. Unlabeled images of all 1,200 patches are still used for BatchNorm re-estimation, so this is not zero-shot in the strict sense (target images are seen, never their pairing with Sentinel-2). `direct_B1` is the same student trained directly on the (Sentinel-2, t) pairs of B1 (a seen pair, the reference for what the chain gives up); `selftrain_B2` is the control with soft labels from the AdaBN model's own prediction. The student recipe is the one of the paired round (the same code), with 60 epochs for the 300-patch sets. The settings and success rules were written down in [`results/objective3_chain/PREREGISTRATION.md`](results/objective3_chain/PREREGISTRATION.md) before the first run, and nothing was selected on the held-out patches ([`results/objective3_chain/summary.md`](results/objective3_chain/summary.md)). mIoU in %, mean ± sample SD over 5 seeds, 300 held-out patches:

| Method | SPOT (bridge SAR) | SAR (bridge SPOT) |
|---|---|---|
| AdaBN | 5.93 ± 0.51 | 3.59 ± 0.71 |
| Control: self-training on target images, soft labels from AdaBN | 5.59 ± 0.52 | 3.39 ± 0.67 |
| Directly paired with Sentinel-2, 300 pairs (reference, a seen pair) | 9.42 ± 0.69 | 13.48 ± 0.59 |
| **Chain through the bridge sensor (pre-registered)** | **8.63 ± 0.50** | **10.41 ± 0.73** |

- **Both pre-registered hypotheses hold on both targets.** H1, the chain beats AdaBN: +2.70 [+2.31, +3.10] mIoU on SPOT and +6.82 [+5.51, +8.14] on SAR (90% interval over the 5 seeds, seed-paired), positive in 5 of 5 seeds on each. H2, it beats the control: +3.04 [+2.56, +3.53] and +7.02 [+5.75, +8.29], 5 of 5 on each. The control is below AdaBN (−0.34 [−0.49, −0.19] and −0.20 [−0.33, −0.06]), so self-training does not explain the gain.
- **The chain gives up part of the direct gain.** Against the directly paired student, the chain is −0.79 [−1.23, −0.35] mIoU on SPOT and −3.06 [−3.87, −2.26] on SAR, lower in 5 of 5 seeds on each. Relative to AdaBN it keeps 77% (SPOT, 2.70 of 3.49) and 69% (SAR, 6.82 of 9.89) of the gain of the directly paired student. The loss is larger for SAR, whose bridge is the weaker sensor (SPOT, 9.42 against 13.48 for SAR).
- **What it shows and what it does not.** Labeled Sentinel-2 knowledge reaches a sensor that was never paired with it, through an intermediate sensor, at about 70 to 80% of the gain of direct pairing. It does not involve the generator and says nothing about pairs without co-registered unlabeled data, and nothing was tried on a new sensor such as the SpaceNet 6 SAR. One fixed region split for all seeds, one held-out tile, five seeds, no multiplicity correction. Halving the pairs of the first hop (300 against the 600 of the paired round) lowers the directly paired student by 1.03 (SPOT) and 0.58 (SAR) mIoU (9.42 against 10.45, 13.48 against 14.06), which mixes the pair count with the different epoch count (60 against 30) and is descriptive only.

**Two controls for the paired rounds: shuffled pairs, and translating the images instead of distilling labels (pre-registered, 5 seeds, run after rounds 6 and 7).** These answer the two questions a reviewer would ask first. Same data, split, teachers and seeds as rounds 6 and 7; the rows `adabn`, `paired_distill` and `chain` below are the ones already reported, not recomputed. Settings, rows and the three success rules (H3, H3b, H4) were written down in [`results/objective4_controls/PREREGISTRATION.md`](results/objective4_controls/PREREGISTRATION.md) before the first run, nothing was selected on the held-out patches, and every row is shown ([`results/objective4_controls/summary.md`](results/objective4_controls/summary.md)). *Shuffled pairs:* the student has the round-6 (or round-7 second hop) recipe and the teacher's soft labels, but each label is attached to the wrong patch, through a random permutation in which no patch keeps its own label (one permutation per seed). *Paired image translation:* a small U-Net learns to turn the target image (SPOT or SAR) into its Sentinel-2 image from the same 600 pairs of region B (3,000 steps, one recipe with an L1 loss only and one pix2pix-style recipe with an adversarial loss plus 100 × L1); the Sentinel-2 teacher then predicts on the translated test images, either as it is or after re-estimating its BatchNorm statistics on translated training images (`_adabn`). That gives four translation rows, and none was picked on held-out scores. mIoU in %, mean ± sample SD over 5 seeds, 300 held-out patches:

| Method | SPOT | SAR |
|---|---|---|
| AdaBN | 5.93 ± 0.51 | 3.59 ± 0.71 |
| **Paired distillation (round 6)** | **10.45 ± 0.58** | **14.06 ± 0.69** |
| Control: same student, shuffled pairs | 2.30 ± 0.09 | 2.26 ± 0.01 |
| Chain through the bridge sensor (round 7) | 8.63 ± 0.50 | 10.41 ± 0.73 |
| Control: chain with a shuffled second hop | 2.85 ± 0.32 | 2.58 ± 0.28 |
| Paired translation, L1, teacher as it is | 4.99 ± 0.87 | 4.53 ± 0.93 |
| Paired translation, L1, teacher with BatchNorm re-estimated | 8.44 ± 0.65 | 9.14 ± 0.79 |
| Paired translation, adversarial, teacher as it is | 6.81 ± 1.21 | 5.63 ± 1.39 |
| Paired translation, adversarial, teacher with BatchNorm re-estimated | 7.69 ± 0.60 | 6.98 ± 1.04 |

- **H3 and H3b hold: the correspondence between the paired images is what carries the gain.** Paired distillation beats the shuffled-pair student by +8.15 [+7.58, +8.71] mIoU on SPOT and +11.80 [+11.12, +12.47] on SAR (90% interval over the 5 seeds, seed-paired), and the chain beats its shuffled second hop by +5.78 [+5.40, +6.16] and +7.84 [+6.91, +8.77]; all four differences are positive in 5 of 5 seeds. The shuffled students are also below AdaBN (−3.63 [−4.15, −3.11] and −1.33 [−2.00, −0.66] with the round-6 recipe), so wrong pairings do harm, not merely nothing. The shuffled students all land at about 2.3 mIoU with almost no spread over seeds (SD 0.01 to 0.09 with the round-6 recipe), so this control shows that the right pairing is necessary; it does not separate the pairing from other properties of the soft labels. The predictions of the shuffled students were not inspected.
- **H4 holds: distillation beats all four translation rows on both sensors.** `paired_distill` minus each translation row is +5.46 [+4.15, +6.77] (L1), +2.00 [+0.98, +3.02] (L1 with BatchNorm re-estimated), +3.64 [+2.16, +5.11] (adversarial) and +2.76 [+1.83, +3.68] (adversarial with BatchNorm re-estimated) on SPOT, and +9.53 [+8.49, +10.56], +4.92 [+4.09, +5.75], +8.43 [+7.34, +9.52], +7.08 [+5.49, +8.66] on SAR, each in 5 of 5 seeds. The tightest margin is SPOT against the L1 translator with BatchNorm re-estimated, about 2 mIoU with a lower bound near 1.
- **Translating with pairs is itself a strong baseline, much better than the published generator.** With BatchNorm re-estimated, the L1 translator is +2.52 [+1.67, +3.36] (SPOT) and +5.55 [+4.51, +6.59] (SAR) mIoU above AdaBN, in 5 of 5 seeds; the adversarial one with re-estimation is +1.76 and +3.39. All four translation rows are above the published generator-based translation at test time (1.77 and 1.56 mIoU) in every seed (mean differences of +3.0 to +7.6 mIoU), but the generator was not trained on pairs, so this is not a like-for-like comparison. The raw translators without re-estimation are not reliably above AdaBN (−0.94 [−1.90, +0.01] and +0.94 [−0.03, +1.90] for L1). These descriptive comparisons carry no pre-registered rule. Translation quality does not predict segmentation: the L1 translator reaches a higher PSNR against the real Sentinel-2 image than the adversarial one (22.78 ± 0.05 against 21.35 ± 0.26 dB on SPOT, 22.18 ± 0.09 against 20.80 ± 0.71 on SAR) yet scores lower on average with the teacher as it is (4.99 against 6.81 on SPOT, 4.53 against 5.63 on SAR).
- **What it shows and what it does not.** In this setting, with the pairs used as supervision, distilling labels beats translating images by about 2 to 9.5 mIoU, and the gain needs the right pairing. It does not show that a larger or tuned translator could not close the gap (these were small, untuned, trained 3,000 steps, and the teacher may penalise blurry output), and the chain was not compared with translators because a translator needs direct Sentinel-2 pairs for the target. One fixed region split for all seeds, one held-out tile, five seeds, one permutation per seed, no multiplicity correction, and the SpaceNet 6 sensors were not tried. The technique (cross-modal distillation) is not new; the contribution is the measured effect, the controls and the baselines on this benchmark.

**Round 8: do the paired rounds hold on tiles never seen in training? (pre-registered, 5 seeds, run last).** Every result above comes from one split of the first 1,500 PASTIS-HD patches, in which all held-out patches are T31TFM and 46 of the 1,200 training patches are T31TFM too (the split is by patch ID). This round uses all 2,433 patches. Training uses two tiles, T30UXV and T31TFJ (1,154 patches: region A = even indices, 577 labeled Sentinel-2 patches; region B = odd indices, 577 unlabeled co-registered pairs; regions B1 and B2 of 289 and 288 patches for the chain), and every row is scored on the two tiles that never appear in training, T31TFM (723 patches) and T32ULU (556), separately. The methods are those of the paired round, the chain round and the two controls with the same recipes (nothing was tuned), and the baselines were recomputed on the new split. Inputs are the same growing-season composites (8 to 10 Sentinel-2 acquisitions per patch inside the window). The settings, the rows and the success rules (T1 to T4) were written down in [`results/objective4_tiles/PREREGISTRATION.md`](results/objective4_tiles/PREREGISTRATION.md) before the remaining patches were converted and before any run; a hypothesis holds only if the 90% seed-paired interval is above zero in all four cells (two sensors × two tiles), and holds on one tile only if it is so for both sensors on exactly one tile. mIoU in %, mean ± sample SD over 5 seeds (3 seeds for the supervised reference), per test tile ([`results/objective4_tiles/summary.md`](results/objective4_tiles/summary.md)):

| Method | SPOT, T31TFM | SAR, T31TFM | SPOT, T32ULU | SAR, T32ULU |
|---|---|---|---|---|
| Source-only | 2.40 ± 0.06 | 1.50 ± 1.01 | 2.42 ± 0.20 | 1.42 ± 0.99 |
| Mean/std matching, test time | 4.96 ± 0.19 | 2.61 ± 0.29 | 3.99 ± 0.16 | 2.75 ± 0.38 |
| AdaBN | 6.03 ± 0.48 | 3.44 ± 0.43 | 4.55 ± 0.29 | 2.89 ± 0.39 |
| Control: self-training on target images, soft labels from AdaBN | 5.55 ± 0.37 | 3.20 ± 0.48 | 4.41 ± 0.12 | 2.85 ± 0.40 |
| **Paired distillation (30 epochs)** | **8.92 ± 0.31** | **9.47 ± 0.70** | **6.15 ± 0.50** | **7.78 ± 0.50** |
| Control: same student, shuffled pairs | 2.32 ± 0.05 | 2.35 ± 0.00 | 2.30 ± 0.03 | 2.28 ± 0.03 |
| Directly paired with Sentinel-2, 289 pairs (reference, a seen pair) | 8.02 ± 0.49 | 10.59 ± 0.18 | 5.52 ± 0.17 | 9.24 ± 0.43 |
| Control: self-training on 288 target images, soft labels from AdaBN | 5.59 ± 0.42 | 3.17 ± 0.45 | 4.44 ± 0.17 | 2.84 ± 0.39 |
| **Chain through the bridge sensor** | **7.03 ± 0.53** | **7.01 ± 0.22** | **4.54 ± 0.27** | **5.64 ± 0.40** |
| Control: chain with a shuffled second hop | 2.79 ± 0.32 | 2.69 ± 0.30 | 2.48 ± 0.22 | 2.56 ± 0.22 |
| Paired translation, L1, teacher as it is | 5.12 ± 0.63 | 4.25 ± 0.59 | 3.89 ± 0.41 | 2.85 ± 0.29 |
| Paired translation, L1, teacher with BatchNorm re-estimated | 7.69 ± 0.57 | 7.22 ± 0.29 | 5.53 ± 0.32 | 5.05 ± 0.42 |
| Paired translation, adversarial, teacher as it is | 6.26 ± 0.64 | 5.47 ± 0.34 | 4.74 ± 0.35 | 4.95 ± 0.45 |
| Paired translation, adversarial, teacher with BatchNorm re-estimated | 7.06 ± 0.81 | 7.16 ± 0.84 | 5.06 ± 0.07 | 5.38 ± 0.19 |
| Trained on the target labels of region B, 577 patches (reference, 3 seeds) | 10.35 ± 0.40 | 13.11 ± 0.10 | 6.54 ± 0.14 | 10.98 ± 0.25 |

- **T1 (primary) holds: paired distillation beats AdaBN on both sensors and both unseen tiles.** The gain is +2.89 [+2.35, +3.43] mIoU on SPOT and +6.03 [+5.04, +7.02] on SAR on T31TFM, and +1.60 [+0.99, +2.22] and +4.89 [+4.24, +5.54] on T32ULU (90% interval over the 5 seeds, seed-paired), positive in 5 of 5 seeds in all four cells. The self-training control is not above AdaBN (−0.48 [−0.74, −0.21] on SPOT and −0.24 [−0.37, −0.12] on SAR for T31TFM, −0.13 [−0.31, +0.04] and −0.04 [−0.14, +0.06] for T32ULU), so as before what the student receives from the paired Sentinel-2 images carries the gain. The gains are smaller than in the earlier rounds: on T31TFM paired distillation adds 64% (SPOT, 2.89 of the earlier 4.52) and 58% (SAR, 6.03 of 10.46) of the earlier gain, and the Sentinel-2 teacher itself scores only 13.29 ± 0.42 on T31TFM and 11.59 ± 0.48 on T32ULU on its own images, so the whole scale is low. On the three seeds with the supervised reference, paired distillation reaches 87% (SPOT) and 72% (SAR) of it on T31TFM and 91% and 71% on T32ULU, AdaBN 56%, 25%, 68% and 27%.
- **T2 (primary) holds on one tile only (T31TFM): the chain's gain does not carry over everywhere.** The chain beats AdaBN by +1.00 [+0.22, +1.78] on SPOT (4 of 5 seeds) and +3.57 [+3.12, +4.01] on SAR on T31TFM, and by +2.75 [+2.40, +3.09] on SAR on T32ULU, but not on SPOT on T32ULU (−0.01 [−0.32, +0.30], 2 of 5 seeds), where even the directly paired student gains only +0.98 [+0.78, +1.18]. The chain keeps 37% (SPOT, 1.00 of the earlier 2.70) and 52% (SAR, 3.57 of 6.82) of the earlier gain on T31TFM. Following the wording fixed in advance, nothing general is claimed for the chain: its benefit depends on the tile and the sensor.
- **T3 and T3b (secondary) hold: the correct pairing is what carries the gain.** Paired distillation beats the shuffled-pair student by +6.60 [+6.29, +6.90] (SPOT) and +7.12 [+6.45, +7.78] (SAR) on T31TFM and by +3.85 [+3.37, +4.33] and +5.50 [+5.04, +5.96] on T32ULU, and the chain beats its shuffled second hop by +4.24 [+3.74, +4.73], +4.32 [+3.85, +4.79], +2.06 [+1.86, +2.26] and +3.07 [+2.61, +3.54] in the same four cells, all 5 of 5 seeds. The shuffled students are below AdaBN in every cell (−3.71 [−4.17, −3.24], −1.09 [−1.49, −0.68], −2.24 [−2.55, −1.94] and −0.61 [−0.99, −0.24] for the round-6 recipe).
- **T4 (secondary) holds on one tile only (T31TFM): distillation does not beat every translation row everywhere.** On T31TFM and for SAR on T32ULU paired distillation beats all four paired-translation rows, the tightest margin in each cell being against a translator with BatchNorm re-estimated: the L1 one for SPOT (+1.24 [+0.64, +1.83] on T31TFM) and for SAR on T31TFM (+2.26 [+1.42, +3.09]), the adversarial one for SAR on T32ULU (+2.40 [+1.98, +2.83]). For SPOT on T32ULU the margin over the L1 translator with BatchNorm re-estimated is +0.62 [−0.11, +1.35] (4 of 5 seeds), which includes zero. The other three translation rows are beaten in all four cells by +1.09 to +5.22 mIoU (every interval above zero). Translating with pairs and then re-estimating BatchNorm is itself above AdaBN in all four cells (L1: +1.65 [+0.81, +2.50], +3.78 [+3.43, +4.12], +0.99 [+0.60, +1.37], +2.15 [+1.54, +2.77]); the raw translators are not reliably above it. The L1 translator reaches a higher PSNR against the real Sentinel-2 image than the adversarial one in all four cells (22.26 ± 0.09 against 20.25 ± 0.39 dB on SPOT, T31TFM) without scoring higher on average.
- **What it shows and what it does not.** The central claim survives the stricter test: with co-registered unlabeled pairs as supervision, distilling Sentinel-2 labels into SPOT and SAR beats the best label-free baseline on two tiles that were not in training, in every seed, and the shuffled-pair controls confirm that the pairing is the cause. It is smaller than the 300-patch rounds suggested (about 60% of the earlier gain on T31TFM), the chain through a bridge sensor holds only for some tile and sensor combinations, and the translation baseline is close on SPOT for T32ULU, so "distillation beats translation" is established only where the intervals say so. Limits: two training tiles (1,154 patches) and two test tiles, so nothing is said about tiles in general; the seeds vary training randomness only (the split is fixed), so the intervals do not cover tile sampling; no multiplicity correction; the mIoU function averages over the classes present in the labels or predictions of a test set, so numbers are not strictly comparable between tiles or with the 300-patch tables, and the comparison with the earlier gains is descriptive only (different training set, 723 and 556 against 300 test patches, and the 46-patch overlap of the earlier split); the May to July window was fixed on earlier data; the generators of Objectives 2 and 3 were not rerun (their negative results do not depend on this split, and the published generator was trained on patches that include T31TFM).
- **How the run went.** It was stopped and resumed several times (a crash from a BatchNorm batch of one image when the number of images leaves one over, memory changes made after the job swapped to a hard disk, a power-off and two deliberate restarts). Every finished row is saved and was never recomputed on another split; the code changes alter no value (checked) and are listed in Appendices A and B of the pre-registration, the outcome in Appendix C. Rows computed in different process runs differ in the second decimal because GPU training is not bit-reproducible.

**Round 9: a stronger Sentinel-2 teacher from the time series and all 10 bands (pre-registered; development on source data, then the unseen tiles of Round 8).** Every number above is capped by the Sentinel-2 teacher, which scores only 13.3 and 11.6 mIoU on the two unseen tiles. Round 5 found no better network on the same input, so the suspected limit is the input: one 2-month median composite of 4 of the 10 Sentinel-2 bands, with no phenology. PASTIS-HD ships the whole series (38 to 61 acquisitions per patch depending on the tile). Five input representations were compared with the same U-Net, loss, optimiser and schedule (only the number of input channels changes): the current input, all 10 bands in the same single composite, R, G, B, NIR in 8 time bins, all 10 bands in 8 time bins and all 10 bands in 4 time bins, where a bin is the per-pixel median over its acquisitions (the series is not cloud-filtered) and the 8 or 4 bins are equal-duration slices of 2018-09-17 to 2019-10-27, stacked as channels. Everything was written down in [`results/objective4_teacher_ts/PREREGISTRATION.md`](results/objective4_teacher_ts/PREREGISTRATION.md) before any converted data or run existed: Stage A trains on 461 patches of region A and scores 116 validation patches of region A (every 5th patch, three seeds, so it measures in-tile accuracy and is optimistic), the best input is chosen if it beats the current one by at least 1.0 mIoU and in at least 2 of 3 seeds, and only then Stage B trains the current input and the chosen input on all 577 patches of region A (5 seeds) and scores them on T31TFM and T32ULU, never used for anything else ([`results/objective4_teacher_ts/summary.md`](results/objective4_teacher_ts/summary.md)). mIoU in %, mean ± sample SD over seeds. Stage A (validation patches in the training tiles):

| Input of the teacher | Validation mIoU (3 seeds) | Difference to the current input |
|---|---|---|
| R, G, B, NIR, one May to July composite (the current input) | 29.00 ± 0.19 | - |
| All 10 bands, one May to July composite | 39.17 ± 0.43 | +10.17 |
| R, G, B, NIR, 8 time bins | 43.04 ± 1.06 | +14.04 |
| **All 10 bands, 8 time bins** | **46.45 ± 0.39** | **+17.45** |
| All 10 bands, 4 time bins | 42.05 ± 0.61 | +13.05 |

All four candidates beat the current input in all 3 seeds, the best one (all 10 bands, 8 time bins) was chosen by the rule, and Stage B (5 seeds, overall pixel accuracy next to mIoU) gave on the unseen tiles:

| Input of the teacher | T31TFM mIoU | T31TFM accuracy | T32ULU mIoU | T32ULU accuracy |
|---|---|---|---|---|
| R, G, B, NIR, one composite (the current input) | 13.48 ± 0.29 | 61.07 ± 0.81 | 11.24 ± 0.46 | 52.67 ± 0.72 |
| **All 10 bands, 8 time bins** | **22.76 ± 1.26** | **59.63 ± 2.96** | **13.89 ± 2.63** | **50.28 ± 3.97** |

- **H1 holds, strongly on T31TFM and only marginally on T32ULU.** The chosen input beats the current one by +9.28 [+8.06, +10.50] mIoU on T31TFM (90% interval over the 5 seeds, seed-paired; positive in 5 of 5 seeds) and +2.65 [+0.04, +5.27] on T32ULU (4 of 5 seeds), +6.99 [+4.99, +8.99] pooled. The pre-registered rule asks for an interval above zero on both tiles, which holds, but the lower bound on T32ULU is +0.04 and the per-seed differences there are +3.35, +4.88, +4.96, −1.64 and +1.72, so the gain on that tile is small and uncertain, while the one on T31TFM is large and consistent (+7.75 to +10.73 in every seed). The current input reproduces the Round 8 teacher (13.48 against 13.29 on T31TFM, 11.24 against 11.59 on T32ULU) although its normalisation and storage differ, so the training function is consistent with the earlier rounds.
- **The gain is in class-averaged IoU, not in overall pixel accuracy.** Overall accuracy does not rise (−1.45 [−4.22, +1.33] on T31TFM and −2.39 [−6.64, +1.86] on T32ULU). On T31TFM the IoU of 15 of the 19 classes rises, for example classes 2, 3 and 5 from 31.8, 26.6 and 22.5 to 53.0, 51.8 and 66.2, while the two most frequent classes, 0 and 1, fall (62.3 to 51.5 and 52.5 to 44.5); on T32ULU 10 of 19 classes rise. The time series helps tell minority crop classes apart and costs some accuracy on the dominant classes.
- **Both the bands and the time help, and they add up.** In Stage A the extra bands alone give +10.17, the time series alone (8 bins, 4 bands) +14.04, both +17.45, and 8 bins beat 4 (+17.45 against +13.05, same bands). These are in-tile numbers on validation patches interleaved with the training patches; the same model loses half of its mIoU on unseen tiles (46.45 in-tile, 22.76 on T31TFM, 13.89 on T32ULU), so the tile shift, not the input, is now the larger problem.
- **What it shows and what it does not.** The input, not the network, was a limit of the teacher: on unseen tiles it rises from 13.5 and 11.2 to 22.8 and 13.9 mIoU, so the earlier "low ceiling" was partly an artefact of using one composite of four bands. It does not show that the students improve (SPOT and SAR students still see single images; whether a better teacher lifts the distillation rows was not tested and needs its own pre-registration), that the gain generalises to other tiles (two unseen tiles, the seeds vary training randomness only, one fixed split), or that a temporal-attention model would not do better (the series was only stacked as channels, so this is a lower bound). No cloud mask beyond the median, and the validation patches of Stage A are not independent of the training tiles.

**Building segmentation on SpaceNet 6 (the unseen sensor pair itself).** A U-Net is trained with building labels on the optical imagery (Maxar) of the training tiles and tested on the held-out Capella SAR tiles (tile-sorted split, 1,819 training and 455 test patches; building is 12.5% of the test pixels). All adaptation uses unlabeled SAR patches or the PASTIS-trained generators; the supervised bound uses SAR labels. **Predicting "building" everywhere would score IoU 12.5 and F1 22.2, "background" everywhere 0.** Building IoU / F1 in %, mean ± sample std over 3 seeds:

| Variant | IoU | F1 |
|---|---|---|
| Optical model on optical test patches (no domain shift) | 70.7 ± 0.3 | 82.9 ± 0.2 |
| Trained with SAR labels (upper bound) | 43.9 ± 0.1 | 61.0 ± 0.1 |
| Source-only (optical model on SAR) | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Mean/std matching / histogram matching, test time | 0.1 ± 0.2 / 0.0 ± 0.0 | 0.2 ± 0.4 / 0.0 ± 0.0 |
| Fourier-style transfer, beta 0.01 / 0.05 / 0.10 | 3.6 ± 1.3 / 1.8 ± 1.1 / 0.7 ± 0.6 | 6.9 ± 2.5 / 3.5 ± 2.1 / 1.4 ± 1.2 |
| Generator translation, test time (published; 3 retrained) | 0.0 ± 0.0; 0.1 to 0.2 | 0.0; 0.1 to 0.4 |
| Train on generator-translated optical (published) | 0.4 ± 0.6 | 0.7 ± 1.2 |
| Train on mean/std-matched optical | 6.3 ± 6.1 (13.1, 1.3, 4.4) | 11.4 ± 10.7 |
| AdaBN | 12.4 ± 1.0 | 22.1 ± 1.6 |

- **The generator gives no benefit.** Every generator-based variant predicts almost no building on SAR (IoU 0.0 to 0.4, mean recall 0.0 to 0.4%). The 95% bootstrap intervals of the seed-0 difference to source-only stay within about 0.3 IoU of zero for all four test-time generators (`results/sn6_segmentation/summary.md`).
- **Nothing transfers to a useful level.** The best label-free variant, AdaBN, scores IoU 12.4 and F1 22.1, which equals what predicting building everywhere would give (12.5 and 22.2). Its precision of 23.3% is about twice the building share, so it carries some signal, but on these metrics it is not a gain over a trivial predictor. Mean/std matching, histogram matching and the generators are all at about zero. The transfer gap is large: 70.7 in-domain, 43.9 with SAR labels.

**Second season window (robustness check, seed 0).** The original variants were rerun on the 16 Jul to 15 Sep 2019 composites (window fixed before any result; one seed, so the bootstrap intervals cover test-patch sampling only and the table is a consistency check, not a second estimate). mIoU in %:

| Variant | SPOT | SAR |
|---|---|---|
| Reference: most frequent class | 2.25 | 2.25 |
| Source-only | 2.25 | 1.11 |
| Mean/std matching / histogram matching, test time | 4.60 / 4.81 | 1.87 / 1.11 |
| Generator translation, test time | 0.41 | 0.21 |
| Train on mean/std-matched S2 | 4.79 | 2.12 |
| Train on generator-translated S2 | 2.35 | 2.09 |
| Train on S2 plus generator translations | 2.70 | 2.16 |
| DANN + entropy | 3.12 | 0.40 |
| Target-supervised upper bound | 16.06 | 15.24 |

On Sentinel-2 the source-only model reaches 16.62 and the S2-plus-translations model 10.65. The picture is the same as in the main window: on SPOT, matching (4.6 to 4.8) is clearly above every generator-based variant (0.4 to 2.7), and the generator at test time is below doing nothing on both sensors. On SAR everything is below the most-frequent-class reference (2.25); the trained generator variants (2.09 and 2.16) are on par with training on mean/std-matched images (2.12), and 0.1 mIoU differences on one seed mean nothing. The conclusions do not depend on the May to July window.

### Outputs

Trained checkpoints and figures from this run are in [`outputs_pastis_fixed/`](outputs_pastis_fixed/):

- `domain_encoder.pth`: Objective 1 encoder
- `generator.pth` and `discriminator.pth`: Objective 2 conditional generator and discriminator
- `visualizations/`: figures below

![Multi-domain translation matrix](outputs_pastis_fixed/visualizations/multi_domain_translation_matrix.png)

![Continuous style interpolation](outputs_pastis_fixed/visualizations/continuous_style_interpolation.png)

### Limitations

- Sensor identity is only moderately captured (65.8%).
- Translations into Sentinel-2 fail, collapsing to a source-independent color cast.
- Held-out data is one tile (two tiles in the last, tile-disjoint round), with non-simultaneous modalities and a saturated SAR channel.
- Objectives 1 and 2 come from a single unseeded CPU run, and no baselines from other methods (SS(DA)², StarGAN v2) were run.
- Objective 3: on PSNR and SSIM a constant target-mean image beats every translation. On a distribution-level metric translations into SPOT beat a constant image, translations into Sentinel-2 do not, and translations into SAR depend on the training run (published and retrained generators differ by up to 5 times in distance). Non-learned mean/std and histogram matching match or beat the generators on both kinds of metric in most directions (the generators win clearly only for S2 → SPOT on the distribution metric and for SAR → SPOT on PSNR). Run-to-run variation (1 to 5 dB PSNR) is larger than most held-out-versus-full differences, and three runs resolve only two of the six directions.
- Objective 4: the generator does not improve segmentation over simple per-channel matching or AdaBN, on PASTIS (two season windows) or on SpaceNet 6 building segmentation, and all adaptation methods stay far below the target-supervised bound. The no-adaptation baseline collapses to a single class, and on SpaceNet 6 the best label-free variant (AdaBN, IoU 12.4) only equals the score of predicting "building" everywhere (12.5). The first DANN row and the first CORAL fits let target batches change the BatchNorm statistics (see Objective 4); the protected repeats show no gain from either. The generators were trained on different data from the one the segmenter uses (see Objective 4); a control with a generator trained on the segmenter's data (one seed) gave the same result, so the mismatch does not explain it, and the comparison of AdaBN, matching, CORAL and DANN with each other is not affected. In a further pre-registered round (5 seeds), radiometric randomisation and test-time adaptation did not improve on AdaBN on both sensors (randomisation: +0.74 mIoU on SAR, −0.75 on SPOT, and Sentinel-2 in-domain mIoU halves), so AdaBN remains the best label-free method. A pre-registered search for a stronger source segmenter (longer training, a wider U-Net, a ResNet-34 U-Net with and without ImageNet weights) found none that beat the original on Sentinel-2 validation patches, so the low in-domain ceiling (15.6 mIoU) was not raised and the downstream numbers stay small. A final pre-registered round changed the setting to unlabeled co-registered pairs: distilling a Sentinel-2 teacher into a target-sensor student on region-B pairs beat AdaBN by +4.52 (SPOT) and +10.46 (SAR) mIoU in 5 of 5 seeds, and beat a self-training control by about the same margin, so the pairing carries the gain. That result is specific to the semi-paired setting (600 labeled Sentinel-2 patches, 600 unlabeled pairs, one fixed split), does not use or rescue the generator, and was not tried on SpaceNet 6. A chained version for a target never paired with Sentinel-2 (taught through a bridge sensor with 300 pairs per hop) still beat AdaBN by +2.70 (SPOT) and +6.82 (SAR) mIoU in 5 of 5 seeds, but gave up 0.79 and 3.06 mIoU against direct pairing. Two controls run afterwards (5 seeds each) support the pairing explanation: students trained with shuffled pairs fall to about 2.3 mIoU (below AdaBN), so the correct pairing is necessary (+8.15 and +11.80 mIoU for paired distillation over shuffled pairs, +5.78 and +7.84 for the chain over a shuffled second hop), and paired distillation beat four paired image-translation baselines (small U-Net translators into Sentinel-2, with an L1 or adversarial loss, with and without BatchNorm re-estimation) by +2.00 to +9.53 mIoU, though a larger or tuned translator was not tried and the best translator with BatchNorm re-estimation is itself above AdaBN. A last pre-registered round (Round 8, 5 seeds) repeated all of this with training on two tiles and testing on two other tiles (T31TFM, T32ULU) that never appear in training: paired distillation still beat AdaBN in every cell (+1.60 to +2.89 mIoU on SPOT, +4.89 to +6.03 on SAR, 5 of 5 seeds), but with about 60% of the earlier gain on T31TFM; the chain beat AdaBN only on T31TFM and on SAR for T32ULU (not on SPOT for T32ULU: −0.01 [−0.32, +0.30]); shuffled pairs again fell to about 2.3 mIoU; and distillation beat all four translation rows on T31TFM and for SAR on T32ULU, but not clearly for SPOT on T32ULU (+0.62 [−0.11, +1.35] against the L1 translator with BatchNorm re-estimated). A further pre-registered study (Round 9) found that the low Sentinel-2 ceiling came largely from the input: a teacher that sees the growing-season time series (8 time bins) and all 10 bands instead of one 4-band composite reaches 22.76 and 13.89 mIoU on the two unseen tiles instead of 13.48 and 11.24 (+9.28 [+8.06, +10.50] and +2.65 [+0.04, +5.27], so the gain on T32ULU is marginal), with overall pixel accuracy not higher; the SPOT and SAR students were not rerun with this teacher.
- Objectives 3 and 4 use 3 seeds and one held-out tile (the paired rounds and their controls were repeated with 5 seeds on two tiles never seen in training, see Round 8). The bootstrap intervals cover test-patch sampling only; the intervals over runs are wide. The zero-shot data differs in resolution and SAR band (see Data). The longer-training run, the loss ablations and the second season window are single-seed (one run per variant), so only large effects can be read from them.
- **Not done.** No comparison with other translation methods (SS(DA)², StarGAN v2, StandardGAN). The cause of the generator's failure is not established: the diagnostics rule out per-patch brightness and the data mismatch as main causes, and the residual run points to optimisation, but the AdaIN design, the encoder embedding, the amount of data, a lower cycle weight and several seeds of the residual and growing-season runs (one seed each) were not tried. The generator is small (width 32, 128 px patches); tripling the training did not help, but larger models and other training recipes were not tried. The loss ablations and the longer run use one seed. The second season window has one seed and only the original Objective 4 variants (no AdaBN, CORAL or DANN sensitivity). SpaceNet 6 labels are optical building footprints drawn at 0.5 m and downsampled to 2 m, and the SAR is a different instrument, so SAR IoU is an approximate yardstick. The growing-season window was chosen after seeing that first-acquisition data gave a poor baseline, though before any adaptation result. No perceptual or human evaluation of the translations.

## Repository layout

```
main.py                     entry point for all pipeline stages
configs/config.py           configuration and per-dataset overrides
data/                       dataset classes, transforms, download/conversion scripts, synthetic generator
models/                     domain_encoder, generator, discriminator, losses, downstream_task, resnet_unet (ResNet-34 U-Net, round 5 candidate)
utils/                      metrics, inference, visualizer
train_domain_encoder.py     Stage 1 training
train_generator.py          Stage 2 training
train_downstream.py         earlier downstream task script (the reported Objective 4 results use experiments/objective4.py)
evaluate_generalization.py  earlier unseen-pair script (the reported Objective 3 results use experiments/objective3.py)
experiments/                Objective 3 and 4 experiments: objective3.py, zero_shot_sn6.py, distribution_metrics.py, objective4.py, obj4_baselines.py, objective4_extra.py (AdaBN, Fourier-style transfer, CORAL, DANN sensitivity), generator_variants.py (longer training, loss ablations), diagnose_generator.py, residual_generator.py, season_generator.py (why the generator loses to matching), objective4_adapt.py (pre-registered test of randomisation and test-time adaptation against AdaBN), sn6_segmentation.py, summarize.py, summarize_diagnostics.py, summarize_adapt.py, objective4_strong_dev.py + objective4_strong.py + summarize_strong.py (pre-registered search for a stronger source segmenter; the final stage did not run because no candidate qualified), objective4_paired.py + summarize_paired.py (pre-registered paired cross-sensor distillation from unlabeled co-registered pairs), objective3_chain.py + summarize_chain.py (pre-registered chain through a bridge sensor to a target never paired with Sentinel-2), objective4_controls.py + summarize_controls.py (pre-registered shuffled-pair controls and paired image-translation baselines for the two paired rounds), objective4_tiles.py + summarize_tiles.py (pre-registered tile-disjoint repeat of the paired rounds and controls, Round 8), objective4_teacher_ts.py + summarize_teacher_ts.py (pre-registered study of the Sentinel-2 teacher with the time series and all 10 bands, Round 9; the arrays come from data/convert_pastis_s2_series.py), run_queue.py + queue_jobs.json
results/                    Objective 3 and 4 metrics, logs and summary tables
demo_app.py                 interactive demo
embed_dashboard.py          builds the self-contained visualizer dashboard
tests/                      pytest suite
docs/                       Dissertation Phase I report (PDF)
```

## Getting started

**Requirements:** Python 3.10+, PyTorch ≥ 2.4. A GPU is optional: the Objective 1 and 2 results were trained on CPU, and the Objective 3 and 4 results on a 4 GB GPU (a generator takes about 40 minutes there, a 36-epoch one about 2 hours, a full Objective 4 seed about 2.5 hours, the extra baselines about 1.4 hours per seed plus about 1 hour per seed for the protected fits, and the SpaceNet 6 segmentation about 1 hour per seed).

```bash
git clone https://github.com/shivangichaudhary/Self-supervised-multi-domain-adaption-in-satellite-imagery.git
cd Self-supervised-multi-domain-adaption-in-satellite-imagery
pip install -r requirements.txt
```

### Data

```bash
# Download PASTIS-HD (use --source zenodo as an alternative to Hugging Face)
python data/download_datasets.py --dataset pastis_hd --source huggingface

# Convert to aligned 128x128 patches
python data/convert_real_datasets.py --max_patches 1500
```

To try the pipeline without real data, use `--dataset synthetic`, which generates a synthetic simulation.

### Run the pipeline

```bash
# Everything: data, encoder, generator, downstream, eval
python main.py --dataset pastis --stage all --device auto

# One stage at a time
python main.py --dataset pastis --stage encoder
python main.py --dataset pastis --stage generator
python main.py --dataset pastis --stage eval
```

`--stage` accepts `all`, `data`, `encoder`, `generator`, `downstream`, or `eval`. `--mode` selects the domain type: `sensor` (default), `angle`, or `both`. `--config path.yaml` applies overrides.

### Objectives 3 and 4

```bash
# Objective 4 data: growing-season composite (needs data/PASTIS-HD and the converted data/france_dataset)
python data/convert_pastis_season.py --pastis data/PASTIS-HD --orig data/france_dataset --out data/france_dataset_season

# Objective 3: leave-one-pair-out, generators and fidelity only, 3 seeds
python experiments/objective3.py --seeds 0 1 2 --no_downstream

# Objective 3: zero-shot SpaceNet 6 (convert the Rotterdam tiles first, then evaluate every generator)
python data/convert_spacenet6.py --src <path to the AOI_11_Rotterdam folder>
python experiments/zero_shot_sn6.py --sn6 data/spacenet6_dataset --gens published=outputs_pastis_fixed/generator.pth full_seed0=results/objective3/ckpt/seed0_full/generator.pth full_seed1=results/objective3/ckpt/seed1_full/generator.pth full_seed2=results/objective3/ckpt/seed2_full/generator.pth

# Objective 3: distribution-level fidelity of every saved generator, with the classical matching baselines (no training, about 10 minutes)
python experiments/distribution_metrics.py

# Objective 4: downstream segmentation, then the reference numbers
python experiments/objective4.py --seeds 0 1 2 --epochs 40 --data_dir data/france_dataset_season
python experiments/obj4_baselines.py --data_dir data/france_dataset_season

# Objective 4: standard baselines (AdaBN, Fourier-style transfer, CORAL, DANN sensitivity), then the BN-protected repeats
python experiments/objective4_extra.py --seeds 0 1 2 --epochs 40 --data_dir data/france_dataset_season
python experiments/objective4_extra.py --seeds 0 1 2 --epochs 40 --data_dir data/france_dataset_season --protected

# Longer-trained generator and loss ablations (need results/objective4_extra/seed0_source_only.pth for the downstream columns)
python experiments/generator_variants.py --variants long36 --train_on_translated full_12ep long36
python experiments/generator_variants.py --variants no_cycle no_semantic no_edge

# Why the generator loses to matching: diagnostics on the saved generators (no training, about 6 minutes), the generator that starts as mean/std matching (about 1 hour), a generator trained on the growing-season data, then the summary
python experiments/diagnose_generator.py
python experiments/residual_generator.py --train_on_translated
python experiments/season_generator.py --train_on_translated
python experiments/summarize_diagnostics.py

# Pre-registered test of radiometric randomisation and test-time adaptation against AdaBN (5 seeds, about 2.2 hours; needs results/objective4_extra/seed{0,1,2}_source_only.pth)
python experiments/objective4_adapt.py
python experiments/summarize_adapt.py

# Pre-registered search for a stronger source segmenter (stage A about 1.5 hours; stage B, 5 seeds, only runs if a candidate qualifies)
# needs the ImageNet ResNet-34 weights: download https://download.pytorch.org/models/resnet34-b627a593.pth into data/pretrained/
python experiments/objective4_strong_dev.py
python experiments/objective4_strong.py
python experiments/summarize_strong.py

# Pre-registered paired cross-sensor distillation from unlabeled co-registered pairs (5 seeds, about 4.5 hours; the setting differs from the rounds above)
python experiments/objective4_paired.py
python experiments/summarize_paired.py

# Pre-registered chain through a bridge sensor (5 seeds, about 2.4 hours; needs the teachers saved by objective4_paired.py in results/objective4_paired/)
python experiments/objective3_chain.py
python experiments/summarize_chain.py

# Pre-registered controls for the two rounds above: shuffled pairs and paired image translation (5 seeds, about 5.2 hours; needs the teachers and first-hop students saved by the two scripts above)
python experiments/objective4_controls.py --only shuffle
python experiments/objective4_controls.py --only translate
python experiments/summarize_controls.py

# Round 8, pre-registered: the paired rounds and controls with training on two tiles and testing on two tiles never seen in training
# (all 2,433 patches: convert them first; 5 seeds, about 11 hours on a 4 GB GPU and 8 GB of RAM; the data are cached once as memory-mapped files in ~/fyp_cache)
python data/convert_real_datasets.py --pastis_dir data/PASTIS-HD --output_dir data/france_dataset_full --max_patches 2433
python data/convert_pastis_season.py --pastis data/PASTIS-HD --orig data/france_dataset_full --out data/france_dataset_season_full --max_patches 2433
python experiments/objective4_tiles.py
python experiments/summarize_tiles.py

# Round 9, pre-registered: a Sentinel-2 teacher that sees the time series and all 10 bands (needs data/france_dataset_season_full and the cached masks of Round 8)
# reads about 34 GB of raw series from data/PASTIS-HD once (about 25 minutes) and writes about 10 GB of int16 arrays to ~/fyp_cache/ts; the study takes about 3 hours
python data/convert_pastis_s2_series.py
python experiments/objective4_teacher_ts.py
python experiments/summarize_teacher_ts.py

# SpaceNet 6 building segmentation (rasterise the footprints first)
python data/convert_spacenet6_labels.py --geojson <AOI_11_Rotterdam>/geojson_buildings --tiles <AOI_11_Rotterdam>/PS-RGB --out data/spacenet6_dataset
python experiments/sn6_segmentation.py --seeds 0 1 2

# Second season window (robustness check)
python data/convert_pastis_season.py --pastis data/PASTIS-HD --orig data/france_dataset --out data/france_dataset_season2 --start 20190716 --end 20190915
python experiments/objective4.py --seeds 0 --epochs 40 --data_dir data/france_dataset_season2 --out results/objective4_window2
python experiments/obj4_baselines.py --data_dir data/france_dataset_season2 --out_dir results/objective4_window2
```

`experiments/run_queue.py` runs the jobs listed in `experiments/queue_jobs.json` one after another and resumes finished seeds, steps and generators after an interruption (a job that fails six times in a row is skipped, so check `results/queue_status.txt`). Do not run a second GPU job at the same time on a 4 GB card. `python experiments/summarize.py` rebuilds the tables (one `summary.md` per results folder) from the metrics files.

### Tests

```bash
pytest
```

## Future work

- **Objectives 3 and 4:** make translations reproduce target radiometry (a constant target-mean image still scores higher on PSNR, and classical matching is hard to beat), and test whether better translations improve segmentation over simple per-channel matching and AdaBN. The diagnostics suggest where to look first (untested): the generator does not reach the mean/std solution on its own and a generator started there does not move, so a different generator design (statistics conditioning without instance normalisation of the content path), a lower cycle weight, and several seeds are the next steps, with mean/std matching as the baseline to beat. The cycle-loss ablation suggests the cycle term trades quality into Sentinel-2 against quality into SPOT and SAR; that trade-off is worth repeating with several seeds.
- **Objective 4 ceiling:** the segmenter's in-domain mIoU (15.6 on a single growing-season composite) did not rise with a longer schedule, a wider network or ImageNet initialisation (round 5, stage A). The untried levers are pretraining on satellite data, regularisation for the rare classes, and multi-date inputs (which need a source model that sees several dates, while the target sensors give one image).
- **Paired distillation:** vary the label budget and the number of pairs, try it (and the chain through a bridge sensor) on SpaceNet 6, try a larger or tuned paired translator and a translation chain through the bridge sensor (the translation baselines of the controls round were small and untuned), check what the shuffled-pair students predict, and combine distillation with a stronger teacher. Paired translation with BatchNorm re-estimation is itself above AdaBN, so a generator trained on the pairs is a candidate on its own.
- Better encoder pretext task: sensor-aware positive pairs, pretraining on MSC-France.
- Fix the data issues: tile-stratified split, matched acquisition dates, non-saturating SAR channel.
- Retrain Objectives 1 and 2 with seeds, repeat the loss ablations over several seeds, and run baselines (SS(DA)², StarGAN v2).
- Later: optical-SAR adaptation, foundation models (SatMAE, Prithvi), change detection.

## References

1. Zhang, F., Shi, Y., & Zhu, X. X. (2023). *Self-supervised Domain-agnostic Domain Adaptation for Satellite Images.* arXiv:2309.11109.
2. Choi, Y., et al. (2018). *StarGAN: Unified Generative Adversarial Networks for Multi-Domain Image-to-Image Translation.* CVPR 2018.
3. Choi, Y., Uh, Y., Yoo, J., & Ha, J.-W. (2020). *StarGAN v2: Diverse Image Synthesis for Multiple Domains.* CVPR 2020.
4. Tasar, O., et al. (2020). *StandardGAN: Multi-source Domain Adaptation for Semantic Segmentation of Very High Resolution Satellite Images by Data Standardization.* arXiv:2004.06402.
5. Vinholi, J. G., et al. (2024). *Multi-Sensor Diffusion-Driven Optical Image Translation for Large-Scale Applications.* arXiv:2404.11243.
6. Kieu, D., et al. (2025). *Universal Multi-Domain Translation via Diffusion Routers.* arXiv:2510.03252.
7. Sainte Fare Garnot, V., & Landrieu, L. (2021). *Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks.* ICCV 2021.
8. Astruc, G., et al. (2024). *OmniSat: Self-Supervised Modality Fusion for Earth Observation.* ECCV 2024.
