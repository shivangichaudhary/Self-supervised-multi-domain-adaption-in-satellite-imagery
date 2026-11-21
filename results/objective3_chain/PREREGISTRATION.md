# Objective 3, round 7: zero-shot transfer to a sensor pair never used together (chained paired distillation) (pre-registration)

Written 2026-11-21, before any run of `experiments/objective3_chain.py` (smoke tests on 64-patch subsets excepted; their numbers are
meaningless and not used). Nothing in this file is edited after a run; results go in `summary.md`, and an appendix at the end is only appended to.

## Why, and what question this answers

Objective 3 asks for generalization to sensor pairs never jointly seen in training. The image-space version (the conditional generator,
leave-one-pair-out, zero-shot SpaceNet 6) is already reported and is negative against mean/std matching and AdaBN. Round 6 showed that
distilling a Sentinel-2 teacher into a target-sensor student through unlabeled co-registered pairs beats AdaBN by a wide margin, but it used the
pair (Sentinel-2, target) directly. This round asks the Objective 3 question in label space:

**Can a target sensor that was never paired with the labeled source sensor still be taught through a bridge sensor?**

Case "SAR unseen with Sentinel-2": Sentinel-2 -> SPOT (pairs Sentinel-2/SPOT), then SPOT -> SAR (pairs SPOT/SAR). Sentinel-2 and SAR images of the
same patch are never used together for supervision. Case "SPOT unseen with Sentinel-2": the same through SAR as the bridge. A positive result is
a statement about label-space transfer; it does not make the generator better and it does not change the setting-change caveat of round 6 (unlabeled
co-registered pairs are needed, now between the bridge and the target).

## Protocol (leakage control)

* Data: `data/france_dataset_season`, 1,200 training patches per sensor in sorted-ID order, 300 held-out patches (not touched until scoring).
* **Region A** = even-numbered training patches (600): Sentinel-2 images and labels. It is the region and the **teacher** of round 6 (the saved
  `results/objective4_paired/seed{s}_teacher.pth`, trained on A only, 40 epochs). **Region B1** = patches with index mod 4 = 1 (300) and
  **region B2** = index mod 4 = 3 (300). Labels of B1 and B2 are never used by anything in this round (the code receives image tensors only).
* Pairs used: B1 provides (Sentinel-2, SPOT) and (Sentinel-2, SAR) pairs for the first hop. B2 provides (SPOT, SAR) pairs for the second hop. In the
  chain the Sentinel-2 images of B2 and the target images of B1 are not used for any supervision, so the Sentinel-2 and target images of one patch are
  never paired in the second hop. Unlabeled images of all 1,200 patches may be used for BatchNorm re-estimation (AdaBN initialisation), as in round 6,
  which uses no pairing.
* The teacher sees 600 labeled patches; every row below uses that same teacher. Absolute numbers are comparable with round 6 only in order of
  magnitude (round 6 used 600 pairs for one hop; here each hop has 300).

## Methods and fixed settings

Per seed s in {0, 1, 2, 3, 4} and target sensor t in {SPOT, SAR} ("the unseen one"; the other sensor is the bridge b):

1. `adabn`: the teacher with BatchNorm statistics re-estimated on the unlabeled training images of t (all 1,200). The baseline to beat.
2. `direct_B1` (reference, a seen pair, not zero-shot): student for t trained on the t images of B1 with soft labels = teacher prediction (3-way flip
   TTA) on the Sentinel-2 image of the same patch.
3. `selftrain_B2` (control): student for t trained on the t images of B2 with soft labels = the `adabn` model's own prediction on the same t image.
4. `chain` (**the method**): first the bridge student `direct_B1` for b (as row 2, for b). Then a student for t trained on the t images of B2 with soft
   labels = the bridge student's prediction (3-way flip TTA) on the b image of the same B2 patch.
5. Student recipe, identical for rows 2 to 4 and identical to round 6 (the same code, `train_student` of `experiments/objective4_paired.py`):
   initialised from the `adabn` model of the same sensor and seed; per-pixel soft-label cross-entropy + 0.3 x the same on each auxiliary head;
   AdamW, learning rate 5e-4, weight decay 1e-4, batch 16, 1/5 warm-up then cosine, gradient clipping 1.0; joint flips / transposition; final BatchNorm
   re-estimation on the student's own training images; final-epoch weights. **60 epochs** (300 patches give 18 steps per epoch, about the 1,100
   steps of round 6's 30 epochs on 600 patches). No epoch sensitivity row is run.
6. Metrics: mIoU in % (void ignored), flip TTA, 300 held-out patches, as everywhere else.

## Hypotheses and success rules

* **H1 (primary).** `chain` beats `adabn`: the seed-paired 90 % t-interval (df 4) of the difference lies entirely above zero for SAR *and* for SPOT.
  If only one target, H1 is reported as partly supported.
* **H2 (control).** `chain` beats `selftrain_B2` with the same rule. If H1 holds and H2 does not, the gain is attributed to self-training, not to the
  bridge.
* Descriptive, no success rule: `chain` minus `direct_B1` (what is lost by never pairing the target with the labeled sensor), `direct_B1` minus
  `adabn`, the round-6 600-pair `paired_distill` numbers for context, and the Sentinel-2 in-domain mIoU of the teacher.
* Multiplicity: two primary and two control comparisons, none corrected. Differences of about 0.5 mIoU or less are within run-to-run noise.

## What will not count

* Any change to the split, the recipe, the epochs, the seeds or the rows after a run has produced a number; selecting anything on the 300
  held-out patches; reporting only one target.
* A positive H1 does not show that unpaired adaptation can beat AdaBN, does not rescue the generator, and does not cover sensor pairs that have no
  co-registered unlabeled data at all.

## Known limits

* The bridge student is weak (round 6: about 10 mIoU for SPOT, 14 for SAR with 600 pairs), so errors can compound; the chain cannot be better than its
  bridge in the first place, and it can fail H1.
* One fixed region split for all seeds (seeds vary training randomness only), a single held-out tile, five seeds, no multiplicity correction.
* All three sensors are PASTIS sensors that the dataset provides co-registered patch by patch; no genuinely new sensor is involved. Whether this
  holds for a truly new sensor (for example Capella SAR in SpaceNet 6) is not tested.

## Appendix: outcome (appended 2026-11-21 after the run; nothing above was edited except one sentence clarified before the run)

The run used exactly the settings above (seeds 0 to 4, 60 epochs, the round-6 teachers) and finished without error or restart
(2026-11-21 14:53 to 17:12). `summary.md` was produced by `experiments/summarize_chain.py` from `metrics.json`.

* **H1 holds on both targets.** `chain` minus `adabn`: +2.70 [+2.31, +3.10] mIoU on SPOT and +6.82 [+5.51, +8.14] on SAR (90% t-interval over 5 seeds),
  positive in 5 of 5 seeds on each.
* **H2 holds on both targets.** `chain` minus `selftrain_B2`: +3.04 [+2.56, +3.53] and +7.02 [+5.75, +8.29], 5 of 5 on each. The control was below
  AdaBN (-0.34 and -0.20), so the gain is not explained by self-training.
* Descriptive: `chain` minus `direct_B1` is -0.79 [-1.23, -0.35] (SPOT) and -3.06 [-3.87, -2.26] (SAR), lower in 5 of 5 seeds, so the chain gives up part
  of the gain of a directly paired student (it keeps about 77% and 69% of it relative to AdaBN).
* Not covered, as stated above: no new sensor (SpaceNet 6), one fixed region split, one held-out tile, five seeds, no multiplicity correction.
  Unlabeled images of all 1,200 patches are used for BatchNorm re-estimation, so "never used together" refers to supervision pairing, not to the
  absence of target images.
