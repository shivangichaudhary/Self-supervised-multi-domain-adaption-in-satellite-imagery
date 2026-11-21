# Objective 4, round 6: paired cross-sensor distillation (pre-registration)

Written 2026-11-21, before any run of `experiments/objective4_paired.py` (smoke tests on 64-patch subsets excepted; their numbers are
meaningless and not used). Nothing in this file is edited after a run; results go in `summary.md`, and an appendix at the end is only
appended to.

## Why, and what changes

Rounds 1 to 5 tested unpaired adaptation (a learned generator, matching, AdaBN, CORAL, DANN, test-time adaptation, randomisation, a
stronger segmenter). None beat AdaBN on both sensors, and AdaBN reaches 6.08 / 3.25 mIoU (SPOT / SAR) against 15.87 / 19.87 with target
labels. The gap is not about colour statistics, which AdaBN and mean/std matching already capture; a Sentinel-2-trained segmenter relies on
optical cues that SAR does not carry. A method that learns the correspondence between sensors needs co-registered data, and the three PASTIS
sensors are co-registered patch by patch.

**This round therefore changes the setting, and the paper has to say so.** The unpaired methods of rounds 1 to 5 use no pairing. The new
method uses *unlabeled co-registered pairs*: where Sentinel-2 and the target sensor are both available (training time) but no labels exist,
a Sentinel-2 teacher supervises a target-sensor student; at test time only the target sensor is used. A gain here means "co-registered unlabeled
pairs are worth using", not "beats AdaBN under the same assumptions".

## Protocol (leakage control)

* Data: `data/france_dataset_season`, 1,200 training patches per sensor in sorted-ID order, 300 held-out patches (not touched until scoring).
* **Region A** = the even-numbered training patches (0, 2, ..., 1198), 600 patches: Sentinel-2 images *and labels*. **Region B** = the odd-numbered
  training patches, 600 patches: co-registered unlabeled pairs (Sentinel-2 image, target-sensor image). **The labels of region B are never used** by
  the method, the teacher, the baselines or the control; the code of the distillation and of the control receives image tensors only. (The one
  exception is the reference row `target_supervised_B`, which trains on target labels of B to show the ceiling at this budget.)
* Target-sensor images of region A are not used by the paired method (pairing them with the labeled Sentinel-2 images of A would be target
  labels in disguise). The unpaired baselines may use the unlabeled target images of all 1,200 training patches and the unlabeled Sentinel-2
  images of all 1,200 (as in rounds 1 to 5; this favours the baselines).
* Every method that needs source labels uses the same 600 labeled Sentinel-2 patches (region A). Absolute numbers are therefore lower than in
  rounds 1 to 5, which used 1,200 labeled patches; comparisons are within this round only.

## Methods and fixed settings

Per seed s in {0, 1, 2, 3, 4}:

1. **Teacher** `T_s`: the original SatelliteUNet trained on the Sentinel-2 images and labels of region A with the original recipe (40 epochs, one pass
   over the 600 patches per epoch, i.e. 37 steps; AdamW 1e-3; seed s).
2. Rows, scored on the 300 held-out patches of each target sensor (SPOT, SAR):
   * `source_only`: `T_s` on the raw target image. `meanstd`: mean/std matching of the target to Sentinel-2 statistics, then `T_s`.
   * `adabn`: BatchNorm statistics of `T_s` re-estimated on the unlabeled target training images (all 1,200).
   * `gen_test_time`: published Objective 2 generator translates the target patch to the Sentinel-2 style, then `T_s`.
   * `unpaired_selftrain` (control): a student initialised from the `adabn` model is trained on the target images of region B with soft labels
     given by the `adabn` model's own prediction on the same target image (3-way flip TTA). Same recipe as the next row; only the source of the
     soft labels differs.
   * `paired_distill` (**the method**, primary): the same student recipe, with soft labels given by the teacher `T_s`'s prediction (3-way flip TTA)
     on the **co-registered Sentinel-2 image of the same patch** in region B.
   * `paired_distill_ep60` (sensitivity): as `paired_distill` with 60 epochs instead of 30. Reported, not used to choose anything.
   * `target_supervised_B` (reference, seeds 0, 1, 2 only): the original recipe trained on the target images and **labels** of region B (600 labels),
     the ceiling at this budget.
3. Student recipe (identical for the control, the method and the sensitivity row): initialised from the `adabn` model of the same seed and sensor;
   loss = per-pixel soft-label cross-entropy on the logits + 0.3 x the same on each of the two auxiliary heads; the soft label is not thresholded
   or sharpened; AdamW, learning rate 5e-4, weight decay 1e-4, batch 16, 1/5 warm-up then cosine, gradient clipping at 1.0, **30 epochs** of one pass
   over the 600 patches (37 steps per epoch); input and soft label receive the same random flips / transposition; BatchNorm in training mode while
   training, then its running statistics are re-estimated on the 600 target images of region B; final-epoch weights. Seed s.
4. Metrics: mIoU in % (void class ignored), flip TTA, as everywhere else. Sentinel-2 in-domain mIoU of the teacher is reported.

## Hypotheses and success rules

* **H1 (primary).** `paired_distill` beats `adabn`: the seed-paired 90 % t-interval (df 4) of the difference lies entirely above zero on SPOT *and* on
  SAR. If it does on one sensor only, H1 is reported as partly supported.
* **H2 (control).** `paired_distill` beats `unpaired_selftrain` with the same rule. If H1 holds but H2 does not, the gain is attributed to
  self-training on target images, not to the pairing, and the paper must say so.
* Descriptive, no success rule: every other row and difference, the share of `target_supervised_B` reached (seeds 0 to 2), and the gain over
  `source_only`.
* Multiplicity: two primary comparisons (H1 on two sensors) and two control comparisons (H2), none corrected. Differences of about 0.5 mIoU or less are
  within run-to-run noise.

## What will not count

* Any change to the split, the recipe, the epochs, the learning rate, the seeds or the rows after a run has produced a number; choosing between
  `paired_distill` and `paired_distill_ep60` by held-out scores; selecting anything on the 300 held-out patches; reporting only the better sensor.
* A positive H1 is a statement about the semi-paired setting only. It does not make the generator of Objectives 2 and 3 better, and it is not
  evidence that unpaired adaptation can beat AdaBN.

## Known limits

* The teacher only reaches about the in-domain level of the segmenter (about 15 mIoU with 1,200 labels, less with 600), so the student's soft labels
  are noisy, and the student cannot exceed what the teacher knows about the patches of B. If the teacher is too weak, H1 can fail.
* Region B is interleaved with region A (neighbouring IDs), so the teacher meets Sentinel-2 images of the same distribution; held-out patches are a
  different tile. One fixed split for all seeds: the seeds vary training randomness only.
* The held-out patches come from a single tile; five seeds; no multiplicity correction.

## Appendix: outcome (appended 2026-11-21 after the run; nothing above was edited)

The run used exactly the settings above (seeds 0 to 4, 30 epochs, learning rate 5e-4) and finished without error or restart
(2026-11-21 00:46 to 05:20). `summary.md` was produced by `experiments/summarize_paired.py` from `metrics.json`.

* **H1 holds on both sensors.** `paired_distill` minus `adabn`: +4.52 [+3.87, +5.17] mIoU on SPOT and +10.46 [+9.41, +11.52] on SAR (90% t-interval
  over 5 seeds), positive in 5 of 5 seeds on each.
* **H2 holds on both sensors.** `paired_distill` minus `unpaired_selftrain`: +4.92 [+4.26, +5.58] and +10.57 [+9.42, +11.72], 5 of 5 on each. The
  control was not better than AdaBN (-0.40 [-0.49, -0.31] on SPOT, -0.10 [-0.22, +0.01] on SAR), so the gain is not explained by self-training.
* Descriptive: the 60-epoch row differs from the 30-epoch row by +0.21 [-0.06, +0.49] (SPOT) and +0.08 [-0.10, +0.25] (SAR); it was not used to
  choose anything. On seeds 0 to 2 paired distillation reaches 72% (SPOT) and 77% (SAR) of the target-supervised reference, AdaBN 38% and 20%.
  The Objective 2 generator at test time stays below AdaBN (-4.16 and -2.03).
* What this does and does not show is as stated under "What will not count": the result is about the semi-paired setting, one fixed A/B split,
  one held-out tile and five seeds, with no multiplicity correction. No shuffled-pair control (mismatched Sentinel-2 and target patches) was run,
  so the role of the correspondence rests on the self-training control only.
