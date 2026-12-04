# Round 10: does a better Sentinel-2 teacher lift the SPOT and SAR students? (pre-registration)

Written 2026-12-04, before any run of the code this plan describes (smoke tests on tiny subsets and the two consistency checks listed under "Checks before the run" excepted; their
numbers are not results of the experiment). Nothing in this file is edited after a run; results go in `summary.md`, and an appendix at the end is only appended to.

## Why

Round 9 showed that a Sentinel-2 teacher that sees the growing-season time series and all 10 bands segments Sentinel-2 images of tiles never seen in training better than the
current teacher: +9.28 mIoU on T31TFM and +2.65 on T32ULU (the latter marginal; overall pixel accuracy did not rise). It did not test the question that matters for the
dissertation: **do the SPOT and SAR students, which are what is deployed, get better when their soft labels come from the better teacher?** Round 6 (paired distillation) and Round 7
(the chain) found that the students are limited by their teacher ("The teacher's quality limits every method"); Round 9 says the teacher was limited by its input. Whether the gain
travels to the students is open: the students never see the series, they are tested on tiles they have not seen, and the limit may sit in the target sensor and the tile shift rather
than in the labels.

## What changes and what does not (the one factor)

Only the **source of the soft labels** changes. Everything else is the code and the settings of Round 8 (`experiments/objective4_tiles.py`), imported and not copied:

* Same split: training tiles T30UXV + T31TFJ (1,154 patches); region A = even indices (577, Sentinel-2 images and labels), region B = odd indices (577 unlabeled co-registered
  pairs), B1 = index mod 4 = 1 (289), B2 = index mod 4 = 3 (288); test tiles T31TFM (723) and T32ULU (556), used for scoring only. Same SPOT, SAR and Sentinel-2 composite images,
  same masks, same seeds 0 to 4.
* Same student recipe (`train_student`: 30 epochs for the single-hop rows, 60 for the chain rows, learning rate 5e-4, soft cross-entropy with auxiliary heads 0.3, flips and transposition,
  final BatchNorm re-estimation on the student's own training images) and the same derangements (`derangement(len(iB), 1000 + seed)` and `derangement(len(iB2), 2000 + seed)`).
* **Student initialisation is unchanged**: a copy of the AdaBN-adapted *old* teacher of Round 8 (`results/objective4_tiles/seed{s}_teacher.pth`, trained on region A with four channels
  and one composite). A four-channel student cannot be initialised from the 80-channel Round 9 network, and keeping the initialisation fixed makes the soft labels the only difference
  between a Round 10 row and its Round 8 counterpart.
* **New soft labels**: the Round 9 teacher `t8x10` (10 bands x 8 time bins, 80 channels; `results/objective4_teacher_ts/seed{s}_t8x10.pth`, trained on the 577 patches of region A with
  seed s, the z-score statistics of `stats_t8x10.json`) applied to the **time series of the Sentinel-2 images of the training-region patches** (B, B1; test-tile Sentinel-2 images are not used at all). Prediction as in Round 8: softmax averaged over
  the identity and two flips, stored as float16. The seed of the teacher is the seed of the student rows.
* At test time only the target sensor is used, as before: a SPOT or SAR image, no series, no Sentinel-2.

The selection of `t8x10` was made in Round 9 on source data (Stage A) and is not revisited here.

## Rows (per seed 0 to 4 and per target sensor SPOT, SAR; each scored on T31TFM, T32ULU and pooled)

New rows (the suffix `_ts` marks the Round 9 teacher as the label source):

* `paired_distill_ts`: student on the target images of B with the new teacher's soft labels on the paired Sentinel-2 series of B (30 epochs).
* `direct_B1_ts`: first hop of the chain: student on the target images of B1 with the new soft labels on B1 (60 epochs); also the bridge student of the other sensor's chain.
* `chain_ts`: second hop: student on the target images of B2 with the soft labels of the *bridge student* (`direct_B1_ts` of the other sensor) on the bridge images of B2 (60 epochs).
* `shuffled_distill_ts` (control): as `paired_distill_ts` but the soft labels are permuted by the derangement of Round 8 (a label map of another patch).
* `chain_shuffled_hop2_ts` (control): as `chain_ts` but the bridge student's soft labels are permuted by the derangement of Round 8.

Reference rows, **not rerun, read from `results/objective4_tiles/metrics.json`** (same code, same initialisation checkpoints, same seeds; the earlier rows were computed in other processes, and GPU training is not bit-reproducible, so
they differ from a recomputation in the second decimal, which is below the noise floor stated for every round): `adabn`, `paired_distill`, `direct_B1`, `chain`, `shuffled_distill`,
`chain_shuffled_hop2`, `unpaired_selftrain`, `selftrain_B2`, `target_supervised_B` (seeds 0 to 2), the four translation rows, and the old teacher's own Sentinel-2 scores.

Not rerun, and why: `source_only`, `meanstd`, `adabn` and the translation rows apply the four-channel Sentinel-2 *network* to a SPOT or SAR image (or to a translated image), which the 80-channel
network cannot take; they do not depend on the soft labels. The generators of Objectives 2 and 3 and the oracle row are unchanged. Hypothesis T4 of Round 8 (distillation against translation) is therefore not retested; its Round 8 result stands for
the old teacher only.

Diagnostic, reported without a rule: the mIoU and overall accuracy of the two teachers' labels (the argmax of the soft labels) on the Sentinel-2 images of **region B**, scored against the
region B labels. This is the only place where region B labels are touched: it is computed after every row of that seed is saved, from stored predictions, it feeds nothing, and no
training, choice or rule depends on it. It tells how much better the soft labels are in-tile, which is what the students train on.

## Hypotheses and success rules

Seed-paired differences, 90% t-interval (df 4), as in Round 8. A cell is one sensor on one test tile, so there are four cells per hypothesis. A hypothesis **holds** when its interval is
entirely above zero in all four cells; it **holds on one tile only** when it does so on both sensors for exactly one tile; otherwise it does not hold.

* **V1 (primary): the better teacher lifts paired distillation.** `paired_distill_ts` minus `paired_distill` (Round 8, old teacher).
* **V2 (primary): the better teacher lifts the chain.** `chain_ts` minus `chain` (Round 8, old teacher).
* **V3 (secondary): the pairing still matters with the new teacher.** `paired_distill_ts` minus `shuffled_distill_ts` (V3) and `chain_ts` minus `chain_shuffled_hop2_ts` (V3b).
* Descriptive, no rule: every new row against `adabn`; `direct_B1_ts` against `direct_B1`; the new rows against the Round 8 rows on the pooled tiles; the share of the supervised reference reached (seeds 0 to 2); the teacher-label diagnostic above.
* Multiplicity: not corrected (eight intervals for the two primary hypotheses, all required). Differences of about 0.5 mIoU or less are within run-to-run noise.

**What each outcome will be called, decided now.**
V1 and V2 hold: the quality of the teacher's labels was a limit of the students, and a teacher that uses the time series lifts SPOT and SAR students on two tiles never seen in training; the claim is
limited to these tiles and to students initialised from the weaker teacher, and the teacher must have a series at training time. They hold on one tile only: the benefit depends on the tile; nothing general is claimed.
V1 or V2 do not hold (including a difference that is zero or negative): a better teacher in-tile does not make better students on unseen tiles; the limit of the students is the target
sensor and the tile shift, not the labels, and the README, the report and any slides must say so, with the diagnostic showing how much better the labels were. V3 holds: the gain of the new rows still comes from the
pairing and not from a label prior; if V3 does not hold, the new rows' gain is not attributed to the pairing.

## What will not count

* Any change to the teacher, the split, the tiles, the seeds, the student recipe, the initialisation, the shuffles or the rows after a number exists; dropping a tile, a sensor or a seed; rescaling or sharpening the soft labels; adding
  variants (another bin count, a different teacher seed pairing) and reporting only the favourable ones; reporting one tile or one sensor only.
* A rise on the Sentinel-2 teacher's own scores is not evidence about the students (that is why the students are run).

## Known limits

* One source of soft labels (Round 9 `t8x10`, seeds paired by index with the student seeds, the teacher trained independently of the student's old initialisation); the student starts from the *old* teacher's weights, so the experiment is
  "better labels", not "a student built on a better teacher".
* Reference rows come from a different process (Round 8); the comparison is seed-paired but not bit-matched.
* Two test tiles; seeds vary training randomness only, so the intervals do not cover tile sampling. The new teacher is better in class-averaged IoU and not in pixel accuracy (Round 9), and it gives up some accuracy on the frequent classes; the students may inherit that.
* The Sentinel-2 series is needed at training time on region B (roughly 40 acquisitions per patch); the students themselves use one image of the target sensor.
* Unchanged data caveats (non-simultaneous modalities, SPOT fourth channel a NIR proxy, saturated SAR difference channel) and unchanged method family (cross-modal distillation from co-registered unlabeled pairs).

## Checks before the run (not results of the experiment)

1. The soft-label function, applied to the T31TFM series with the seed-0 `t8x10` teacher, must give the mIoU recorded in Round 9 (`results/objective4_teacher_ts/metrics.json`) for the same tile and seed to within 0.05 (same weights, same statistics, same test-time augmentation).
2. The 64-patch smoke test of the whole runner (`--smoke`, 1 epoch) must pass, and region-B labels must not reach any training function (the training functions receive image tensors and soft labels only).

## Procedure and cost

1. New runner `experiments/objective4_ts_students.py` and summarizer `experiments/summarize_ts_students.py` (rules applied mechanically, as `summarize_tiles.py` does); results in `results/objective4_ts_students/{metrics.json,summary.md,log.txt}`.
2. Cost estimated from the Round 8 log: a student row takes about 290 s including scoring on 1,279 patches; five new rows per sensor and seed, ten rows per seed, five seeds: about 4 to 5 hours on the 4 GB GPU, alone, no other CUDA job in parallel; resumable per row;
   queued with the keep-awake queue.
3. Afterwards: README paragraph, this file's outcome appendix, and the slides only if you ask.
