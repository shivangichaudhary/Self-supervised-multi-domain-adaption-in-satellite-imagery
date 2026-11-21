# Pre-registration: label-free adaptation that might beat AdaBN (Objective 4)

Written 2026-11-19, before any run of `experiments/objective4_adapt.py`. Everything below is fixed in advance. No setting is
chosen or changed after seeing a held-out score, every row that is run is reported, and a negative outcome is written up as
a negative outcome.

## Why

The Objective 4 results show that the learned generator does not beat per-channel matching or AdaBN downstream, and the
diagnostics (README, "Why does the generator lose to mean/std matching?") find no fix inside the generator. The strongest
label-free baseline is AdaBN (seed-paired: SPOT 6.14, SAR 3.25 mIoU against 2.72 / 0.72 for source-only). This experiment asks
whether two standard, cheap ideas improve on it. They use only Sentinel-2 labels and the unlabeled target *training* patches
(the same patches AdaBN already uses); no target label is used anywhere, and nothing is selected on the 300 held-out patches.

## Data and protocol

- Growing-season data (`data/france_dataset_season`), same split, same 300 held-out patches per sensor, same U-Net, same
  recipe (40 epochs x 75 steps, batch 16, AdamW 1e-3) and TTA (identity, h-flip, v-flip) as `experiments/objective4_extra.py`.
- **5 seeds (0 to 4), fixed now.** Seeds 0 to 2 reuse the source-only models of `results/objective4_extra/`; seeds 3 and 4
  train theirs in this run. All five seeds are reported whatever they show.
- Baselines in the same table: source-only, mean/std matching at test time, AdaBN.

## Candidate methods (hyperparameters fixed here)

1. **`aug_*`: radiometric randomisation during source training.** Each Sentinel-2 training sample (80% of them, the rest
   stay clean) gets, in [0, 1] units after the existing flips/transpose: per-channel gamma exp(U(ln 0.5, ln 2)), per-channel
   gain U(0.6, 1.4) and offset U(-0.2, 0.2), a random channel mixing I + 0.25 N(0, 1) (4 x 4), additive Gaussian noise with
   SD U(0, 0.08), then clamped. No other change to training. The model is then used (a) as is, (b) with mean/std-matched target
   input (`aug_meanstd`), (c) with AdaBN (`aug_adabn`), (d) with mean/std-matched input and AdaBN (`aug_meanstd_adabn`).
2. **`adabn_im`: AdaBN followed by information-maximisation test-time adaptation (SHOT/Tent family).** Starting from the
   AdaBN model, only the BatchNorm scale and shift are updated, by minimising mean prediction entropy plus the marginal-class
   term (sum_k pbar_k log pbar_k, weight 1) on the unlabeled target training patches: Adam, **lr 3e-4 (primary)**, batch 16,
   2 epochs over the 1,200 patches (150 steps), dihedral augmentation; the BN statistics are then re-estimated on all target
   training patches. A sensitivity run at lr 1e-3 is also reported (not a candidate for selection).
3. **`aug_adabn_im`:** (1c) followed by (2) with the primary lr.
4. **`meanstd_adabn`:** the source-only model with AdaBN statistics estimated on mean/std-matched target patches and
   mean/std-matched test input (cheap combination of the two classical baselines).

## What counts as a positive result

A candidate counts as an improvement over the strongest baseline if, on one sensor, its seed-paired difference to
**AdaBN** (the 5 per-seed differences) has a 90% t-interval (4 degrees of freedom) that excludes zero in its favour, and its mean
difference on the other sensor is not negative with an interval that excludes zero. Candidates: `aug_adabn`, `adabn_im`
(lr 3e-4), `aug_adabn_im`, `meanstd_adabn`, `aug_meanstd_adabn`. Five candidates x two sensors, no multiplicity correction, so
a single interval that only just excludes zero is reported as suggestive, not as established. The same is done against mean/std
matching. Differences between rows of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible).

## What would not count

Anything chosen after looking at held-out scores (a different lr, a different augmentation range, a subset of seeds, a
different metric) is exploratory and would be labelled as such, not as the result of this pre-registration.
