# Self-Supervised Multi-Domain Adaptation for Satellite Imagery

Dissertation Phase I project, M.Tech, CHRIST (Deemed to be University), Bangalore.

**Student:** Shivangi (2567113) · **Guide:** Prof. Benedict Tephila M · **Co-guide:** Dr. Naveen J

> **Scope:** This repository covers **Objectives 1 to 4** of the dissertation. Objectives 1 and 2 (encoder and generator) were evaluated first, in a short CPU run. Objectives 3 and 4 were then evaluated on a GPU with fixed seeds (see [Results](#results-300-held-out-patches-per-sensor)). Their findings are mostly negative or mixed, and they are reported as measured. A second round added the baselines a reviewer would ask for (classical matching in the fidelity tables, AdaBN, Fourier-style transfer, CORAL, DANN weight sensitivity), a longer-trained generator with loss ablations, building segmentation on SpaceNet 6, and a second season window. The generator does not beat the simple baselines on the downstream tasks.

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

- All held-out patches come from a single tile (T31TFM), so the test is a different-region test but not a diverse one.
- The modalities are not simultaneous: Sentinel-1 is about 11 days after Sentinel-2, and SPOT is from 2019.
- The SAR difference channel is saturated (about 98% of values at +1).
- The SPOT fourth channel is a NIR proxy, not a real NIR band.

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
- **No variant closes the gap to simple matching downstream.** Test-time translation by any variant gives SPOT mIoU 2.2 to 3.6 and SAR 1.9 to 2.9 (same seed-0 model: source-only 3.65 / 1.86, mean/std matching 6.42 / 2.51). The no-cycle generator's SAR score of 2.86 is the only one above mean/std matching (by 0.35); it is a single run on a baseline whose seeds range from 0.0 to 1.9, so it is not evidence of a gain.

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

- **The generator does not improve segmentation.** Every generator-based variant scores below simple per-channel matching on both sensors. Per seed (90% interval of the mean difference over the 3 runs): generator at test time minus mean/std matching is −4.01 [−6.31, −1.70] mIoU on SPOT and −2.54 [−5.07, −0.02] on SAR, negative in 3 of 3 seeds; training on generator-translated images minus training on mean/std-matched images is −3.91 [−4.04, −3.77] on SPOT and −0.81 [−1.58, −0.04] on SAR. Against doing nothing, the generator at test time is inconclusive (SPOT −1.19 [−2.99, +0.61], SAR +0.04 [−0.05, +0.13]). The one consistent gain over doing nothing is training on S2 plus translations on SPOT (+0.90 [+0.74, +1.06], 3 of 3 seeds), which is still about 2 mIoU below mean/std matching. Mixing translations into training lowers Sentinel-2 mIoU from 15.75 to 11.54 ± 0.25 (−4.22 [−4.53, −3.91], 3 of 3 seeds).
- **The no-adaptation baseline is a constant predictor.** In seed 0 the Sentinel-2 model predicts a single class for 99.8% (SPOT) and 99.9% (SAR) of the target pixels. On SPOT all three seeds score essentially the same as the most-frequent-class reference, so a gain over "source-only" is a gain over a constant prediction.
- **Large gap remains.** The best adapted variant in this table reaches about 5.7 mIoU on SPOT and 3.3 on SAR (the extra baselines below reach at most 6.1 and 3.3), against 15.9 and 19.9 with target labels. DANN + entropy is unstable between seeds (SPOT accuracy 39%, 10% and 14%).
- **Caveats.** One held-out tile and 3 seeds, so the intervals over runs are wide. The bootstrap intervals in [`results/objective4/summary.md`](results/objective4/summary.md) (seed 0) cover test-patch sampling only. Results use the growing-season composite described under Data, not the first-acquisition data. Per-seed paired differences for every variant are in the same file.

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
- Held-out data is one tile, with non-simultaneous modalities and a saturated SAR channel.
- Objectives 1 and 2 come from a single unseeded CPU run, and no baselines from other methods (SS(DA)², StarGAN v2) were run.
- Objective 3: on PSNR and SSIM a constant target-mean image beats every translation. On a distribution-level metric translations into SPOT beat a constant image, translations into Sentinel-2 do not, and translations into SAR depend on the training run (published and retrained generators differ by up to 5 times in distance). Non-learned mean/std and histogram matching match or beat the generators on both kinds of metric in most directions (the generators win clearly only for S2 → SPOT on the distribution metric and for SAR → SPOT on PSNR). Run-to-run variation (1 to 5 dB PSNR) is larger than most held-out-versus-full differences, and three runs resolve only two of the six directions.
- Objective 4: the generator does not improve segmentation over simple per-channel matching or AdaBN, on PASTIS (two season windows) or on SpaceNet 6 building segmentation, and all adaptation methods stay far below the target-supervised bound. The no-adaptation baseline collapses to a single class, and on SpaceNet 6 the best label-free variant (AdaBN, IoU 12.4) only equals the score of predicting "building" everywhere (12.5). The first DANN row and the first CORAL fits let target batches change the BatchNorm statistics (see Objective 4); the protected repeats show no gain from either.
- Objectives 3 and 4 use 3 seeds and one held-out tile. The bootstrap intervals cover test-patch sampling only; the intervals over runs are wide. The zero-shot data differs in resolution and SAR band (see Data). The longer-training run, the loss ablations and the second season window are single-seed (one run per variant), so only large effects can be read from them.
- **Not done.** No comparison with other translation methods (SS(DA)², StarGAN v2, StandardGAN). The generator is small (width 32, 128 px patches); tripling the training did not help, but larger models and other training recipes were not tried. The loss ablations and the longer run use one seed. The second season window has one seed and only the original Objective 4 variants (no AdaBN, CORAL or DANN sensitivity). SpaceNet 6 labels are optical building footprints drawn at 0.5 m and downsampled to 2 m, and the SAR is a different instrument, so SAR IoU is an approximate yardstick. The growing-season window was chosen after seeing that first-acquisition data gave a poor baseline, though before any adaptation result. No perceptual or human evaluation of the translations.

## Repository layout

```
main.py                     entry point for all pipeline stages
configs/config.py           configuration and per-dataset overrides
data/                       dataset classes, transforms, download/conversion scripts, synthetic generator
models/                     domain_encoder, generator, discriminator, losses, downstream_task
utils/                      metrics, inference, visualizer
train_domain_encoder.py     Stage 1 training
train_generator.py          Stage 2 training
train_downstream.py         earlier downstream task script (the reported Objective 4 results use experiments/objective4.py)
evaluate_generalization.py  earlier unseen-pair script (the reported Objective 3 results use experiments/objective3.py)
experiments/                Objective 3 and 4 experiments: objective3.py, zero_shot_sn6.py, distribution_metrics.py, objective4.py, obj4_baselines.py, objective4_extra.py (AdaBN, Fourier-style transfer, CORAL, DANN sensitivity), generator_variants.py (longer training, loss ablations), sn6_segmentation.py, summarize.py, run_queue.py + queue_jobs.json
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

- **Objectives 3 and 4:** make translations reproduce target radiometry (a constant target-mean image still scores higher on PSNR, and classical matching is hard to beat), and test whether better translations improve segmentation over simple per-channel matching and AdaBN. The cycle-loss ablation suggests the cycle term trades quality into Sentinel-2 against quality into SPOT and SAR; that trade-off is worth repeating with several seeds.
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
