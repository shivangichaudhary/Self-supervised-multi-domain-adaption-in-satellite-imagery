# Rounds 6 and 7, two controls: shuffled pairs and paired image translation (pre-registration)

Written 2026-11-21, before any run of `experiments/objective4_controls.py` (smoke tests on 64-patch subsets excepted; their numbers are
meaningless and not used). Nothing in this file is edited after a run; results go in `summary.md`, and an appendix at the end is only appended to.

## Why

Round 6 (paired distillation) and round 7 (the chain through a bridge sensor) beat AdaBN and a self-training control. Two questions remain that a
reviewer will ask, and neither can be answered from the rows already run:

1. **Does the correspondence between the paired images matter**, or does the student merely receive useful class statistics from the teacher? The
   test is to give the student the same soft labels but pair them with the wrong patches.
2. **Is distilling in label space better than translating in image space from the same pairs?** The natural rival is a translator trained on the
   same 600 co-registered pairs (target image to Sentinel-2 image), followed by the same Sentinel-2 teacher. This is the paired counterpart of the
   unpaired generator of Objectives 2 and 3.

## Fixed inputs (nothing is re-run)

* Same data, same split and the same teachers as rounds 6 and 7: `data/france_dataset_season`; region A = even-numbered training patches (600,
  labeled Sentinel-2; the saved `results/objective4_paired/seed{s}_teacher.pth`); region B = odd-numbered patches (600 unlabeled co-registered pairs;
  labels never used); for the chain, B1 (index mod 4 = 1) and B2 (index mod 4 = 3) as in round 7, with the saved first-hop students
  `results/objective3_chain/seed{s}_{sensor}_hop1.pth`. 300 held-out patches per sensor, seeds 0 to 4.
* Comparison rows are read from `results/objective4_paired/metrics.json` (`adabn`, `gen_test_time`, `paired_distill`) and
  `results/objective3_chain/metrics.json` (`chain`) for the same seeds; they are not recomputed. Labels of B, B1 and B2 are never used here (the
  functions receive image tensors only).

## Control 1: shuffled pairs

* `shuffled_distill`: identical to `paired_distill` of round 6 (same student, `train_student` of `experiments/objective4_paired.py`, 30 epochs on the
  600 target images of B, soft labels from the teacher with 3-way flip TTA) except that the soft label of target patch i is the teacher's
  prediction on the Sentinel-2 image of a different patch of B, given by a random derangement of the 600 patches (no patch keeps its own pair; one
  derangement per seed, `numpy` seed 1000 + s).
* `chain_shuffled_hop2`: identical to `chain` of round 7 (same saved bridge student, 60 epochs on the 300 target images of B2), except that the
  soft label of target patch i is the bridge student's prediction on the bridge image of a different patch of B2 (random derangement of the
  300 patches, `numpy` seed 2000 + s). The first hop is not shuffled.

## Control 2: paired image translation

* Translator: a plain U-Net (four 3 x 3 conv + BatchNorm + ReLU blocks per level, three poolings, base width 32, `tanh` output, 4 input and 4 output
  channels), trained on the 600 co-registered pairs of B to map the target image (SPOT or SAR) to the Sentinel-2 image of the same patch. Joint random
  flips / transposition, batch 16, **3,000 steps**, final weights, seed s. Two training recipes, both fixed in advance and not tuned:
  * `L1`: pixel L1 loss only; AdamW, learning rate 1e-3, weight decay 1e-4, 5% linear warm-up then cosine decay.
  * `adv` (pix2pix-style): LSGAN loss against a conditional PatchGAN discriminator (input: target image and Sentinel-2 image, five convolutions,
    BatchNorm) plus 100 x the L1 loss; Adam, learning rate 2e-4, betas (0.5, 0.999) for both networks, same warm-up and cosine schedule.
* Rows (each for `L1` and `adv`): `translate_<recipe>`: the held-out target image is translated and the teacher (no adaptation) predicts on it, flip
  TTA; `translate_<recipe>_adabn`: the same, with the teacher's BatchNorm statistics first re-estimated on the translated target training images
  (all 1,200, unlabeled; the favourable variant for translation). Also reported: PSNR (dB, data range 2) of the translated held-out images against
  the real held-out Sentinel-2 images.

## Hypotheses and success rules

Seed-paired differences, 90 % t-interval (df 4), "entirely above zero" on both sensors.

* **H3 (primary, control 1).** `paired_distill` minus `shuffled_distill` is entirely above zero on SPOT and on SAR. If it holds, the gain of round 6
  depends on the correspondence between the paired images. If it does not, the gain is attributed to the teacher's label statistics, not to the
  pairing, and the paper must say so.
* **H3b (chain).** `chain` minus `chain_shuffled_hop2` is entirely above zero on both targets, same reading for round 7.
* **H4 (primary, control 2).** `paired_distill` minus each of the four translation rows (`translate_L1`, `translate_L1_adabn`, `translate_adv`,
  `translate_adv_adabn`) is entirely above zero on both sensors. All four are required (no row is chosen on held-out scores); if only some hold,
  the claim "label-space distillation beats paired image translation" is restricted to those rows and the others are reported as they are.
* Descriptive, no success rule: every row against `adabn` and against `gen_test_time`; the translation PSNR.
* Multiplicity: H3, H3b and the four H4 comparisons are not corrected; H4 requires all of them, which is conservative for the combined claim.
  Differences of about 0.5 mIoU or less are within run-to-run noise.

## What will not count

* Any change to the shuffling, the translator, its recipes, the steps or the seeds after a run has produced a number; picking the best translation
  row on held-out scores; adding translator variants after seeing results and reporting only the winners; reporting only one sensor.
* A positive H4 does not show that no image translator can match distillation; it shows that these translators, trained as stated, do not.

## Known limits

* One small U-Net translator and one untuned pix2pix recipe on 600 pairs; a larger or tuned translator might do better. One derangement per seed.
* The same fixed region split for all seeds, one held-out tile, five seeds, no multiplicity correction.
* The translator output feeds a teacher that was trained on real Sentinel-2 images; blurry or off-colour output may be penalised by that teacher
  independently of the translation quality, which the AdaBN variant partly addresses.

## Appendix: outcome (appended 2026-11-21 after both runs; nothing above was edited after the first run)

The runs used exactly the settings above (seeds 0 to 4, the round-6 teachers and round-7 first-hop students, 3,000 translator steps) and finished without
error or restart: the shuffle job 17:40 to 19:26 and the translation job 19:26 to 22:53. `summary.md` was produced by `experiments/summarize_controls.py`
from `metrics.json`, which applies the rules above mechanically.

* **H3 holds on both sensors.** `paired_distill` minus `shuffled_distill`: +8.15 [+7.58, +8.71] mIoU on SPOT and +11.80 [+11.12, +12.47] on SAR (90%
  t-interval over 5 seeds), positive in 5 of 5 seeds on each. The shuffled students scored 2.30 and 2.26, below AdaBN (5.93 and 3.59).
* **H3b holds on both targets.** `chain` minus `chain_shuffled_hop2`: +5.78 [+5.40, +6.16] (SPOT) and +7.84 [+6.91, +8.77] (SAR), 5 of 5 on each.
* **H4 holds on both sensors, for all four rows.** `paired_distill` minus `translate_L1`, `translate_L1_adabn`, `translate_adv`, `translate_adv_adabn`:
  SPOT +5.46, +2.00, +3.64, +2.76; SAR +9.53, +4.92, +8.43, +7.08; every interval entirely above zero (the lowest lower bound is +0.98, SPOT against
  `translate_L1_adabn`) and 5 of 5 seeds on each.
* Descriptive, no rule: `translate_L1_adabn` is above AdaBN (+2.52 on SPOT, +5.55 on SAR, 5 of 5), so paired translation with BatchNorm
  re-estimation is itself a strong baseline; all four translation rows are above the published generator translation at test time in every seed.
  The L1 translator has the higher PSNR against the real Sentinel-2 image (22.78 and 22.18 dB against 21.35 and 20.80 for the adversarial one) but the
  lower mIoU with the teacher as it is, so PSNR did not predict segmentation.
* Not covered, as stated above: larger or tuned translators, SpaceNet 6, one fixed region split, one held-out tile, five seeds, one permutation per
  seed, no multiplicity correction. The predictions of the shuffled students were not inspected, so "the right pairing is necessary" is supported but
  "the students collapse to a constant class" is not claimed.
