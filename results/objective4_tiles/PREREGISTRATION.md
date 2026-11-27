# Round 8: do the paired rounds hold on tiles never seen in training? (pre-registration)

Written 2026-11-26, before the remaining PASTIS-HD patches were converted and before any run of the code this plan describes (smoke tests on
64-patch subsets excepted; their numbers are meaningless and not used). Nothing in this file is edited after a run; results go in `summary.md`, and
an appendix at the end is only appended to.

## Why

Every result of rounds 6 and 7 and of the two controls comes from one split of the first 1,500 patches of PASTIS-HD (2,433 patches): 1,200 patches for
training and 300 held-out patches, all from tile T31TFM. That is the weakest point in the limitations. It is also slightly weaker than the README
says: the training patches are the first 1,200 by patch ID, and 46 of them are T31TFM patches (checked on 2026-11-26 from
`data/PASTIS-HD/metadata.geojson`), so the held-out tile is a different region for 96% of the training data, not for all of it. A third of the
dataset has never been used (933 patches: 377 more of T31TFM and all 556 of T32ULU).

The question: **do the gains of paired distillation (round 6) and of the chain through a bridge sensor (round 7) over AdaBN still appear when the
test tiles are completely absent from training, and on two different tiles?** The rounds themselves are not changed; only the data split is.

## Data (fixed now)

* Full PASTIS-HD, 2,433 patches with Sentinel-2, Sentinel-1A, SPOT 6/7 and labels. Tile of a patch = the first digit of its patch ID (1xxxx T30UXV,
  2xxxx T31TFJ, 3xxxx T31TFM, 4xxxx T32ULU), which is also the sorted-ID order the code uses. Counts from the metadata file: **531, 623, 723 and
  556**. If the converter finds other counts, they are written to the log and the split rule below (by tile) stays.
* Same inputs as rounds 4 to 7 (not a new choice): growing-season composites, the per-pixel median of the acquisitions between 15 May and 15 July 2019
  for Sentinel-2 and Sentinel-1A, first-acquisition SPOT, the same channel conventions and normalisation, the same 19 classes plus void. Nothing is
  changed in the existing folders; the new data go to `data/france_dataset_full` (first-acquisition conversion, the source of the SPOT images and masks)
  and `data/france_dataset_season_full` (growing-season composites).
* **Training tiles:** T30UXV + T31TFJ, 1,154 patches in sorted-ID order (indices 0 to 1153). **Test tile 1:** T31TFM, 723 patches (indices
  1154 to 1876). **Test tile 2:** T32ULU, 556 patches (indices 1877 to 2432). No image or label of a test tile is used for anything except scoring:
  not for training, not for BatchNorm statistics, not for choosing anything.
* Regions inside the training tiles, same rule as rounds 6 and 7: region A = even indices (577 patches, Sentinel-2 images **and** labels); region B =
  odd indices (577 co-registered unlabeled pairs; labels never used); for the chain, B1 = index mod 4 = 1 (289 patches) and B2 = index mod 4 = 3
  (288 patches). The functions receive image tensors only for B, B1 and B2.
* The number of acquisitions inside the window is reported per tile (minimum, median, maximum). The window is not changed whatever it shows.

## Methods and rows (identical to the earlier rounds; nothing is tuned)

Per seed (0 to 4) and per target sensor (SPOT, SAR), each scored on **each test tile separately** (T31TFM, T32ULU) and, descriptively, pooled (1,279
patches). The code of `experiments/objective4_paired.py`, `experiments/objective3_chain.py` and `experiments/objective4_controls.py` is reused with
the same recipes (teacher, student 30 epochs, learning rate, flip averaging, chain 60 epochs on B1 and B2, shuffled derangements with the same seed
rule, the two translators with 3,000 steps and their two recipes). The only code changes allowed are the data folder, the split by tile and the output
folder; a change to any epoch count, learning rate, loss or seed is a deviation and must be reported as one. The step counts follow from the number of
patches (577 instead of 600), as they did when the earlier rounds changed the number of pairs.

* Baselines, recomputed on the new split (the earlier rows are not reused, because the data differ): `source_only`, `meanstd`, `adabn` (BatchNorm
  statistics re-estimated on the 1,154 unlabeled target images of the training tiles), `unpaired_selftrain` (the round-6 control).
* `paired_distill` (round 6), `chain` and its controls `selftrain_B2` and `direct_B1` (round 7).
* Controls: `shuffled_distill`, `chain_shuffled_hop2`, and the four translation rows `translate_L1`, `translate_L1_adabn`, `translate_adv`,
  `translate_adv_adabn`.
* Reference only, seeds 0 to 2: `target_supervised_B` (trained with the target labels of region B).
* Not rerun: the generators of Objectives 2 and 3 (their negative results do not depend on this split, and the published generator was trained on
  patches that include T31TFM).
* Context, reported and not tested: the mIoU of the Sentinel-2 teacher on the Sentinel-2 images of each test tile (the tile shift also affects the
  source sensor), the translators' PSNR, and the classes that occur in each test tile (the mIoU function averages over the classes present in the
  labels or the predictions of a test set, so it is not strictly comparable between tiles or with the 300-patch tables).

## Hypotheses and success rules

Seed-paired differences, 90% t-interval (df 4). A cell is one sensor on one test tile, so there are four cells per hypothesis. A hypothesis
**holds** when its interval is entirely above zero in all four cells; it **holds on one tile only** when it does so on both sensors for exactly one
tile; otherwise it does not hold.

* **T1 (primary): paired distillation beats AdaBN.** `paired_distill` minus `adabn`.
* **T2 (primary): the chain beats AdaBN.** `chain` minus `adabn`.
* **T3 (secondary): the pairing matters.** `paired_distill` minus `shuffled_distill` (T3) and `chain` minus `chain_shuffled_hop2` (T3b).
* **T4 (secondary): distillation beats translating.** `paired_distill` minus each of the four translation rows; all four are required, no row is
  chosen on test scores; if only some hold, the claim is restricted to those.
* Descriptive, no rule: every row against `adabn`; the size of each gain against the earlier one (+4.52 SPOT and +10.46 SAR for paired distillation,
  +2.70 and +6.82 for the chain, on 300 T31TFM patches); the share of the supervised gap that each method closes (seeds 0 to 2).
* Multiplicity: not corrected (eight intervals for the two primary hypotheses, all required). Differences of about 0.5 mIoU or less are within
  run-to-run noise.

**What each outcome will be called, decided now.** T1 and T2 hold: the gains carry over to two tiles never seen in training, and the claim is
limited to these tiles. They hold on one tile only: the gains depend on the tile, and nothing general is claimed. They do not hold: the earlier
gains are reported as specific to the earlier split, and the README, the report and the slides must say so. The earlier rounds stay in the README as
they are, with the 46-patch overlap stated.

## What will not count

* Any change to the split, the tiles, the window, the seeds or a recipe after a run has produced a number; dropping a tile, a sensor or a seed;
  adding variants or windows after seeing results and reporting only the favourable ones; reporting only one tile or one sensor.
* A positive result does not show a benefit on tiles in general: there are two test tiles.

## Known limits

* Two training tiles (1,154 patches), so the training region is less diverse than the whole dataset; two test tiles, so no statement about tiles in
  general; seeds vary the training randomness only (the split is fixed), so the intervals do not cover tile sampling.
* Unchanged data caveats: non-simultaneous modalities, SPOT fourth channel a NIR proxy, saturated SAR difference channel. The May to July window was
  fixed on earlier data and may suit one tile less than another.
* The teacher's quality limits every method (round 6); it may be lower on new tiles.
* Same method family as before: cross-modal distillation is a known technique and needs co-registered unlabeled pairs; SpaceNet 6 is not covered.

## Procedure and cost

1. `python data/convert_real_datasets.py --pastis_dir data/PASTIS-HD --output_dir data/france_dataset_full --max_patches 2433`, then
   `python data/convert_pastis_season.py --pastis data/PASTIS-HD --orig data/france_dataset_full --out data/france_dataset_season_full --max_patches 2433`
   (the conversion has not been timed before for this many patches). Check the counts per tile against the numbers above.
2. New runner `experiments/objective4_tiles.py` and summarizer `experiments/summarize_tiles.py` (applies the rules above mechanically, as
   `summarize_controls.py` does); results in `results/objective4_tiles/{metrics.json,summary.md,log.txt}`.
3. About 12 hours of GPU on the 4 GB card, estimated from the earlier rounds (round 6 4.5 h, round 7 2.3 h, controls 1.8 h and 3.5 h) because the
   training size is about the same; the larger test sets add little. Run alone, resumable per row, no other CUDA job in parallel.
4. Afterwards: a README paragraph with every row, the pre-registration appendix, and the slides only if you ask. A separate small README correction
   (the 46 T31TFM training patches) is independent of the outcome.

## Appendix A: deviation 1, a crash fix (written 2026-11-26, before any comparison row had a score)

The first launch (01:49) stopped at 03:37 after six identical crashes (`results/objective4_tiles/log.txt`). Cause: `utils/seg_experiment.adabn` re-estimates
BatchNorm statistics in batches of 32 images, and 577 (region B, and the `unpaired_selftrain` student) leaves one image over, which BatchNorm cannot train
on ("Expected more than 1 value per channel"). The earlier rounds used 600, 300 and 288 images, so it never happened; the 64-patch smoke test used sizes
divisible by 32 and did not show it. The same would have happened for B1 (289 images) in the chain.

Fix: when the last batch would hold a single image, that image is folded into the previous batch (33 images). Nothing else changes: for every other number of
images the batches are identical (checked: the BatchNorm statistics of the old and new function agree exactly for 100, 300, 600 and 1,154 images), so no
earlier result is affected; the old function crashed in the one case that changed, so no earlier result used it. This is a code fix, not a change of split,
window, seeds, recipe or epochs. At the time of the fix only the rows `teacher`, `source_only`, `meanstd` and `adabn` of seed 0 (SPOT) existed (none of
them uses the changed case: AdaBN there uses 1,154 images); no row that enters a hypothesis had been scored. The run was relaunched with the same command.

Restart from scratch (2026-11-26, about 20:10, at the user's request). The run of 14:21 was stopped at 15:17 by a shutdown started from the Start menu (Windows log:
Kernel-Power 109, User32 1074 at 15:16:53; the computer stayed off until 20:04), after about 55 minutes: seed 0 had only the SPOT rows source_only, meanstd, adabn,
unpaired_selftrain, paired_distill and target_supervised_B, and the SAR rows source_only, meanstd, adabn and unpaired_selftrain. Those results and the seed 0 teacher
were moved to `results/objective4_tiles/_aborted_run1/` and are not used; the run starts again with the same code (including the fix above) and the same command.

## Appendix B: deviation 2, memory plumbing (2026-11-26, about 21:00, nothing was selected on a score)

The restarted run (20:11) became very slow after its teacher: the job's private memory reached 13.3 GB on a 7.8 GB computer (Windows reported about 1,200 hard page
faults per second, a disk queue of 3 to 6, 0.7 GB free, and the commit limit almost reached), so scoring one row took 3 to 7 minutes instead of about 1. It was stopped
by hand at about 20:45 after its teacher (`seed0_teacher.pth`) and the three SPOT baseline rows `source_only`, `meanstd` and `adabn` (seed 0) had been saved; those
rows and the teacher are kept and reused. Cause: the test tiles are 2.4 to 4.3 times larger than the 300 patches of the earlier rounds, and `predict_probs` builds the
whole (N, 20, 128, 128) float32 probability tensor (0.95 GB for T31TFM, doubled by `torch.cat`) before `argmax` or `.half()`.

Change (engineering only, no recipe, split, seed, window or epoch changed): `experiments/objective4_tiles.py` now reduces each chunk of 32 images to labels (`predict_labels`) or to
float16 (`predict_probs_half`) before joining the chunks, and stores the label masks as uint8 (class ids 0 to 19; converted with `.long()` where a loss or metric needs it).
Checked on the real data (723 T31TFM SPOT patches, the seed 0 teacher): the labels, the float16 soft labels and the mIoU are identical to the old functions
(same SHA-1 of the bytes, mIoU 2.373309 both ways), and the peak commit of the test fell from 5.3 to 4.0 GB; the 64-patch smoke test of the whole runner passes.

Second part of deviation 2 (about 21:20): the project folder and the Windows pagefile are on a 5400 rpm hard disk (D:) while the computer has only 7.8 GB of RAM, of which
about 2 GB were free when idle, so even after the change above the job's data were swapped to that disk. The cached tensors are now also kept in `~/fyp_cache` on the SSD
(masks as uint8) and memory-mapped, and the runner uses views of them instead of copies. Checked: for all three sensors the images and masks are identical to the D: caches
(`torch.equal`), and the working set after loading fell from 2.2 GB to 0.5 GB. A job stopped by hand at about 21:06 had scored `unpaired_selftrain` (seed 0, SPOT: 5.65 / 4.39 / 5.13)
with the first part of this change; that row is kept (same code path for the values, a differently seeded GPU run is within the stated run-to-run noise). Still no recipe,
split, seed, window or epoch changed.

## Appendix C: outcome (written 2026-11-27, after the run ended at 08:08 with exit 0; every number is in `summary.md`, produced by `experiments/summarize_tiles.py`)

The rules above were applied mechanically to the 90% seed-paired t-intervals (5 seeds, df 4):

* **T1 (primary) holds** (all four cells entirely above zero): `paired_distill` minus `adabn` is +2.89 [+2.35, +3.43] (SPOT, T31TFM), +6.03 [+5.04, +7.02] (SAR, T31TFM), +1.60 [+0.99, +2.22] (SPOT, T32ULU)
  and +4.89 [+4.24, +5.54] (SAR, T32ULU), positive in 5 of 5 seeds in every cell. Wording fixed in advance: the gains carry over to two tiles never seen in training, and the claim is limited to these tiles.
* **T2 (primary) holds on one tile only (T31TFM)**: `chain` minus `adabn` is +1.00 [+0.22, +1.78] (SPOT, T31TFM), +3.57 [+3.12, +4.01] (SAR, T31TFM), +2.75 [+2.40, +3.09] (SAR, T32ULU) and -0.01 [-0.32, +0.30]
  (SPOT, T32ULU, 2 of 5 seeds). Wording fixed in advance: the benefit of the chain depends on the tile (and here on the sensor), and nothing general is claimed.
* **T3 and T3b (secondary) hold**: the shuffled-pair student and the shuffled second hop are below the corresponding correct-pair rows in all four cells (+2.06 to +7.12 mIoU, 5 of 5 seeds) and below AdaBN on average in all four cells (the interval excludes zero in all four cells for the shuffled student and in three of the four for the shuffled second hop; SAR on T32ULU: -0.33 [-0.89, +0.24]).
* **T4 (secondary) holds on one tile only (T31TFM)**: paired distillation is above all four translation rows in every cell except SPOT on T32ULU against `translate_L1_adabn` (+0.62 [-0.11, +1.35], 4 of 5 seeds).
* Descriptive: the gains are about 60% of the earlier ones on T31TFM (paired distillation +2.89 and +6.03 against +4.52 and +10.46, the chain +1.00 and +3.57 against +2.70 and +6.82; the earlier comparison is not like-for-like). The Sentinel-2 teacher scores 13.29 ± 0.42 (T31TFM) and 11.59 ± 0.48 (T32ULU) on its own images.

Not changed after any number was seen: the split, the tiles, the window, the seeds, the epochs, the learning rates, the losses and the rows. Nothing was selected on test scores.

How the run was executed (all deviations are in Appendices A and B; none altered a value): the first launch (2026-11-26 01:49) crashed six times on the BatchNorm batch of one image (fixed, Appendix A); a restart at 13:55 died with an unexpected
Windows power-off at 14:05; a run from 14:21 was stopped by a shutdown from the Start menu at 15:17; the run was restarted from scratch at 20:11 (Appendix A), stopped by hand at 20:45 and 21:06 because the job paged to disk (Appendix B), resumed at 21:14,
and restarted deliberately at 03:55 and 03:57 on 2026-11-27 (the second because a watch script mistook a replayed log line for a seed boundary; no row was lost, the seed 3 teacher was retrained from its own seed). Finished rows were never recomputed. The rows of seed 0 SPOT
`source_only`, `meanstd` and `adabn` come from the 20:11 code version, the SPOT `unpaired_selftrain` row from the 20:52 version and the rest from the final version; the three versions give the same values by construction (checked). Rows computed in different processes
differ in the second decimal, because GPU training is not bit-reproducible.
