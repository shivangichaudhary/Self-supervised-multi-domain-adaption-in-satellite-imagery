"""Objective 4, extra baselines and sensitivity (the "missing standard baselines / untuned DANN" review points).

Same protocol as experiments/objective4.py (U-Net trained with Sentinel-2 labels only, tested on the 300 held-out
SPOT / SAR patches, only unlabeled target patches used for adaptation), but every method here is paired with the
*same* source-only model of the seed, so differences between methods are paired differences:

  * AdaBN              re-estimate the BatchNorm statistics on unlabeled target patches (no weights change)
  * FDA (3 betas)      Fourier-domain adaptation at test time: low-frequency amplitude replaced by the mean S2
                       spectrum; beta in {0.01, 0.05, 0.10} are all reported, none is selected
  * CORAL              Deep CORAL loss between source and unlabeled-target bottleneck features
  * DANN+entropy x0.3 / x3   the existing DANN + entropy recipe with all three extra terms scaled; together with the
                       original x1 (results/objective4) this is a sensitivity study, again nothing is selected
  * reference rows     mean/std matching, histogram matching, test-time generator translation (published generator)

  * protected variants (--protected)  CORAL (weights 300, 3000) and DANN+entropy x1 again, but the target forward passes no longer update
                       the BatchNorm running statistics (the first CORAL / DANN fits did, and their Sentinel-2 accuracy collapsed)

No target labels and no held-out data are used for any choice. Progress is saved after every step, so a killed run
resumes at the step where it stopped.

    python experiments/objective4_extra.py --seeds 0 1 2 --epochs 40 --data_dir data/france_dataset_season
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import load_config, apply_dataset
from utils.seed import set_seed
from utils.seg_experiment import (SENSORS, load_domain, load_models, load_generator, canonical_styles, translate,
                                  meanstd_match, hist_match, train_segmenter, load_segmenter, predict_probs, seg_metrics,
                                  adabn, mean_amplitude, fda_transform)

TARGETS = ["spot6", "sentinel1_sar"]
S2 = "sentinel2"
FDA_BETAS = (0.01, 0.05, 0.10)
UDA_SCALES = (0.3, 3.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=75, help="optimizer steps per epoch (75 = the Objective 4 setting)")
    # Fixed before any real run, with no label or held-out score involved: the CORAL value of a freshly initialised network on the
    # training batches was about 7e-4 against a segmentation loss of about 3 (smoke run), so a weight of 1 would make the term
    # negligible; 300 makes it start at roughly 7% of the segmentation loss. Only this one setting is run.
    ap.add_argument("--coral_weight", type=float, default=300.0)
    ap.add_argument("--ckpt_dir", default="outputs_pastis_fixed")
    ap.add_argument("--data_dir", default="data/france_dataset_season")
    ap.add_argument("--out", default="results/objective4_extra")
    ap.add_argument("--protected", action="store_true",
                    help="also run CORAL (weights 300 and 3000) and DANN+entropy (x1) with the target forward passes NOT updating the "
                         "BatchNorm running statistics (see below)")
    ap.add_argument("--skip_fits", action="store_true", help="only the test-time methods (smoke test)")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets, for checking that the code runs (numbers are meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    cfg = apply_dataset(load_config(None), "pastis")
    root = args.data_dir
    print(f"[*] device={dev} seeds={args.seeds} epochs={args.epochs} steps={args.steps} data={root}", flush=True)
    tr = {d: load_domain(root, d, "train") for d in SENSORS}
    va = {d: load_domain(root, d, "val") for d in SENSORS}
    if args.smoke:
        tr = {d: (X[:64], M[:64]) for d, (X, M) in tr.items()}
        va = {d: (X[:24], M[:24]) for d, (X, M) in va.items()}
    Xtr = {d: tr[d][0] for d in SENSORS}
    enc = load_models(args.ckpt_dir, cfg, dev)
    gen = load_generator(os.path.join(args.ckpt_dir, "generator.pth"), cfg, dev)
    z = canonical_styles(enc, Xtr, dev)
    tgt_unl = torch.cat([Xtr[t] for t in TARGETS])
    amp = mean_amplitude(Xtr[S2])
    test_in = {t: {"meanstd": meanstd_match(va[t][0], Xtr[S2], Xtr[t]), "histmatch": hist_match(va[t][0], Xtr[S2], Xtr[t]),
                   "gen_test_time": translate(gen, va[t][0], z[S2], dev),
                   **{f"fda_{b:.2f}": fda_transform(va[t][0], amp, b) for b in FDA_BETAS}} for t in TARGETS}

    mpath = os.path.join(args.out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    log = lambda s: print(s, flush=True)

    for seed in args.seeds:
        S = R.setdefault(str(seed), {})
        for d in TARGETS + [S2]:
            S.setdefault(d, {})
        save = lambda: json.dump(R, open(mpath, "w"), indent=1)
        print(f"\n===== seed {seed} =====", flush=True)

        # ---- the seed's source-only model (saved, so a restart reuses it)
        ck = os.path.join(args.out, f"seed{seed}_source_only.pth")
        if os.path.exists(ck):
            m0 = load_segmenter(ck, dev)
            log(f"  [reuse] {ck}")
        else:
            t0 = time.time()
            m0 = train_segmenter(Xtr[S2], tr[S2][1], dev, seed, epochs=args.epochs, steps_per_epoch=args.steps, log=log)
            torch.save(m0.state_dict(), ck)
            log(f"  [train] source_only_s2 done in {time.time() - t0:.0f}s")

        # ---- test-time methods with that model
        if "source_only" not in S[S2]:
            S[S2]["source_only"] = seg_metrics(predict_probs(m0, va[S2][0], dev), va[S2][1])
            for t in TARGETS:
                S[t]["source_only"] = seg_metrics(predict_probs(m0, va[t][0], dev), va[t][1])
                for name, X in test_in[t].items():
                    S[t][name] = seg_metrics(predict_probs(m0, X, dev), va[t][1])
                ma = adabn(m0, Xtr[t], dev)
                S[t]["adabn"] = seg_metrics(predict_probs(ma, va[t][0], dev), va[t][1])
                del ma
            save()
            for t in TARGETS:
                log(f"  {t}: " + " | ".join(f"{k} {v['mIoU']:.2f}" for k, v in S[t].items()))
        del m0
        if args.skip_fits:
            continue

        # ---- fits: CORAL and the DANN sensitivity runs
        def fit(name, **kw):
            if name in S[TARGETS[0]]:
                log(f"  [skip] {name} already done")
                return
            t1 = time.time()
            log(f"  [train] {name}")
            m = train_segmenter(Xtr[S2], tr[S2][1], dev, seed, epochs=args.epochs, steps_per_epoch=args.steps, log=log, **kw)
            for t in TARGETS:
                S[t][name] = seg_metrics(predict_probs(m, va[t][0], dev), va[t][1])
            S[S2][name] = seg_metrics(predict_probs(m, va[S2][0], dev), va[S2][1])
            save()
            log(f"  [train] {name} done in {time.time() - t1:.0f}s: " + " | ".join(f"{t} {S[t][name]['mIoU']:.2f}" for t in TARGETS)
                + f" | S2 {S[S2][name]['mIoU']:.2f}")
            del m
            torch.cuda.empty_cache()

        fit("coral", coral={"target_X": tgt_unl, "weight": args.coral_weight})
        for sc in UDA_SCALES:
            fit(f"uda_x{sc:g}", uda={"target_X": tgt_unl, "generator": gen, "z_src": z[S2]}, uda_scale=sc)

        # The fits above push target batches through the network in train mode, which also updates the BatchNorm running statistics;
        # the Sentinel-2 in-domain mIoU of those models fell from ~16 to ~2 and the CORAL term was ~0 from epoch 5 on, i.e. what they
        # measure is largely the statistics mixing, not the loss. The protected fits below keep everything else identical and only
        # freeze the running statistics during the target passes. Added after seeing those two symptoms (S2 collapse, CORAL ~ 0), not
        # after looking at which method wins; the weights are a one-decade sensitivity pair, both reported.
        if args.protected:
            for w in (300.0, 3000.0):
                fit(f"coral_bn_w{w:g}", coral={"target_X": tgt_unl, "weight": w}, protect_bn=True)
            fit("uda_bn_x1", uda={"target_X": tgt_unl, "generator": gen, "z_src": z[S2]}, uda_scale=1.0, protect_bn=True)

    print("\n[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
