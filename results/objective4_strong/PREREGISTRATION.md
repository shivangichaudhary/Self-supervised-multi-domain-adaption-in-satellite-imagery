# Objective 4, round 5: does a stronger source segmenter change the picture? (pre-registration)

Written 2026-11-19, before any run of `experiments/objective4_strong_dev.py` or `experiments/objective4_strong.py` (smoke tests on
64-patch subsets excepted; their numbers are meaningless and not used). Nothing in this file is edited after a run; results go in
`summary.md` and in an appendix at the end that is only appended to.

## Why

In-domain Sentinel-2 mIoU of the original segmenter is 15.6 +- 0.8 % (5 seeds), so every label-free method on SPOT and SAR is
squeezed into a few mIoU points (AdaBN: 6.08 / 3.25). Rounds 1 to 4 found no label-free idea that beat AdaBN on both sensors, and the
published generator (test-time translation) lost to per-channel matching. Two questions remain that a higher ceiling could change:
(1) does a stronger source segmenter raise the label-free numbers, and (2) do the earlier null results (generator translation,
AdaBN + test-time information maximisation) hold when the segmenter is stronger?

Constraints, unchanged: only Sentinel-2 labels and unlabeled target *training* patches are used; no target labels; nothing is chosen
on the 300 held-out patches of any sensor; every row is reported.

## Stage A: choosing the segmenter on source data only (`objective4_strong_dev.py`)

* Data: the 1,200 Sentinel-2 training patches of `data/france_dataset_season` in sorted-ID order. Dev-train = the first 1,020, dev-val =
  the last 180. Seed 100 (not a final seed). No held-out patch and no SPOT / SAR image is used in this stage.
* Training recipe for every candidate: exactly the original one (loss, class weights, dihedral augmentation, deep supervision with
  weights 0.3 / 0.3, AdamW weight decay 1e-4, 1/5 warm-up then cosine, batch 16, final-epoch weights, one epoch = at most one pass over the
  training patches, i.e. 63 steps here). Only the items listed change.
* Candidates (fixed now):

| Name | Network | Init | Epochs | LR |
|---|---|---|---|---|
| `unet32_40ep` (reference) | original SatelliteUNet, base 32 (5.3 M) | random | 40 | 1e-3 |
| `unet32_100ep` | same | random | 100 | 1e-3 |
| `unet64_40ep` | SatelliteUNet, base 64 (19 M) | random | 40 | 1e-3 |
| `resnet34_scratch_40ep` | ResNet-34 U-Net (24 M) | random | 40 | 5e-4 |
| `resnet34_imagenet_40ep` | same | ImageNet | 40 | 5e-4 |
| `resnet34_imagenet_100ep` | same | ImageNet | 100 | 5e-4 |

* Metric: mIoU on dev-val (same function as everywhere else).
* Selection rule: the candidate with the highest dev-val mIoU is chosen, provided it exceeds the reference by at least 1.0 mIoU point.
  If none does, the original segmenter is kept, Stage B is not run, and the README says that no stronger segmenter was found.
* ImageNet weights: `resnet34-b627a593.pth`, downloaded on 2026-11-19 from https://download.pytorch.org/models/ (87,319,819 bytes, sha256
  starts with b627a593 as in the file name). This is external, label-supervised pretraining, so a pretrained winner is not "source data
  only" in the strict sense; the README will say so. `resnet34_scratch_40ep` is in the grid to show how much of any gain is the
  architecture and how much the pretraining (dev only; the final round does not repeat it).

## Stage B: final comparison (`objective4_strong.py`)

* The chosen configuration, trained on all 1,200 training patches (75 steps per epoch), seeds 0, 1, 2, 3, 4 (the seeds of round 4).
* Rows per seed and sensor (SPOT, SAR), 300 held-out patches each, all with the same definitions as in rounds 1 to 4:
  `source_only`, `meanstd`, `adabn`, `adabn_im_lr3e-04` (AdaBN, then 2 epochs of entropy + marginal-class loss on the BatchNorm scale and
  shift, Adam 3e-4), `gen_test_time` (published Objective 2 generator, test-time translation of the held-out patches to the Sentinel-2
  style), `gen_season_test_time` (the generator retrained on the growing-season data, seed 0; the control of the diagnostics round).
  Plus Sentinel-2 in-domain mIoU.
* The original segmenter's numbers (`results/objective4_adapt/metrics.json`, 5 seeds; `results/objective4_extra/metrics.json`, seeds 0 to
  2 for `gen_test_time`) are the comparison.

## Hypotheses and success rules

* **H1 (primary).** The chosen segmenter raises the AdaBN ceiling: the 90 % Welch t-interval of (AdaBN with the chosen segmenter minus
  AdaBN with the original one; 5 seeds each, independent models) lies entirely above zero on SPOT *and* on SAR. If it does on one sensor
  only, H1 is reported as partly supported.
* **H2 (secondary).** With the chosen segmenter, any of `adabn_im_lr3e-04`, `gen_test_time`, `gen_season_test_time` beats `adabn`: the
  seed-paired 90 % t-interval (df 4) of the difference excludes zero in favour on one sensor and the other sensor is not clearly worse
  (interval not entirely below zero). This is the same rule as round 4. The expectation, from rounds 1 to 4, is that it fails.
* Multiplicity: 2 comparisons for H1 and 6 for H2, none corrected; an interval that only just excludes zero is suggestive, not
  established. Differences of about 0.5 mIoU or less are within run-to-run noise.

## What will not count

* Any change to the candidates, the rule, the seeds or the rows after a run has produced a number; adding candidates to Stage A after
  seeing Stage A; reporting only the better sensor or only the better seeds; selecting anything on held-out scores.
* A gain of the chosen segmenter over the original one is a gain of the *segmenter*, not of an adaptation method; it will be described
  that way. It would not turn the generator result positive.

## Known limits

* Stage A uses one seed and 180 validation patches, so it is a noisy selector; the 1.0-point margin is a guard against choosing on noise,
  not a significance test.
* A pretrained winner differs from the original segmenter in architecture, initialisation and (via the 100-epoch option) training length at
  once. Stage A's scratch ResNet and 100-epoch U-Net are the only attribution evidence.
* Source-domain validation cannot tell which candidate transfers best to SPOT or SAR; that is what Stage B measures.

## Appendix (appended 2026-11-19 20:14, after stage A; nothing above was changed)

Stage A ran from 18:22 to 20:14 as pre-registered (`log_dev.txt`, `dev.json`). Validation mIoU: `unet32_40ep` (reference) 21.19,
`resnet34_scratch_40ep` 16.97, `resnet34_imagenet_40ep` 18.41, `resnet34_imagenet_100ep` 19.45, `unet32_100ep` 19.47, `unet64_40ep` 21.02.
The best other candidate is 0.18 below the reference, so the rule gives "no candidate qualifies": the original segmenter is kept and
stage B was not run (`NO_QUALIFIER.txt`). H1 and H2 were therefore not tested; no held-out or target-sensor number was produced in this round.
