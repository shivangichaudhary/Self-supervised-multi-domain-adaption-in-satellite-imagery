"""Control: is the generator's weak downstream result partly a data mismatch?

The generators of Objectives 1-3 are trained on the first-acquisition PASTIS data (Sentinel-2 of 24 Sep 2018, after
harvest), but the Objective 4 segmenters are trained and tested on the growing-season composites
(data/france_dataset_season, May-July median), whose Sentinel-2 statistics differ a lot (per-channel SD 0.18-0.30 against
0.55-0.62; the SPOT images are identical, Sentinel-1 differs less). The classical mean/std baseline is computed from the
growing-season statistics, the generators are not. experiments/residual_generator.py showed how much that can matter: the
same per-channel mean/std operation with the first-acquisition Sentinel-2 constants scored 2.9 mIoU on SPOT, against 6.4 with
the growing-season constants.

This script trains one generator (the Objective 3 "full" recipe, seed 0, 12 epochs, frozen encoder of Objectives 1-2, nothing
else changed) on the growing-season data, and scores it like every other generator:
  * fidelity (PSNR / SSIM / edge correlation) and distribution distance on the 300 held-out growing-season patches, next to
    mean/std matching computed from the same data;
  * downstream: test-time translation of the target images to Sentinel-2 for the seed-0 source-only segmenter of
    experiments/objective4_extra.py, and (with --train_on_translated) a segmenter retrained on Sentinel-2 images translated
    into the target style, next to a segmenter retrained on mean/std-matched Sentinel-2 images in the same run.
One run, nothing tuned; whatever comes out is reported.

    python experiments/season_generator.py --train_on_translated
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import load_config, apply_dataset
from experiments.distribution_metrics import stats, distance
from train_generator import train_generator
from utils.seg_experiment import (SENSORS, load_domain, load_models, load_generator, build_generator, canonical_styles, translate,
                                  meanstd_match, train_segmenter, load_segmenter, predict_probs, seg_metrics, fidelity)

S2 = "sentinel2"
TARGETS = ["spot6", "sentinel1_sar"]
ORDERED = [(a, b) for a in SENSORS for b in SENSORS if a != b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--enc_dir", default="outputs_pastis_fixed")
    ap.add_argument("--season", default="data/france_dataset_season")
    ap.add_argument("--out", default="results/objective3_diagnostics")
    ap.add_argument("--seg_model", default="results/objective4_extra/seed0_source_only.pth")
    ap.add_argument("--train_on_translated", action="store_true")
    ap.add_argument("--seg_epochs", type=int, default=40)
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and 1 epoch, to check that the code runs (numbers are meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = apply_dataset(load_config(None), "pastis")
    cfg["seed"] = args.seed
    cfg["generator"]["epochs"] = 1 if args.smoke else args.epochs
    cfg["generator"]["excluded_pairs"] = []
    cfg["data"]["data_dir"] = args.season                      # the only change to the recipe
    out_dir = os.path.join(args.out, "smoke_season" if args.smoke else f"season_generator_seed{args.seed}")
    cfg["output_dir"] = out_dir
    os.makedirs(out_dir, exist_ok=True)
    enc = load_models(args.enc_dir, cfg, dev)

    gpath = os.path.join(out_dir, "generator.pth")
    if args.smoke and not os.path.exists(gpath):       # untrained generator: only the evaluation code path is checked
        torch.save(build_generator(cfg, dev).state_dict(), gpath)
    if not os.path.exists(gpath):
        t0 = time.time()
        print(f"--- training the generator on {args.season}", flush=True)
        train_generator(cfg, encoder=enc, device=dev)
        print(f"--- done in {time.time() - t0:.0f}s", flush=True)
    else:
        print(f"--- reusing {gpath}", flush=True)
    g = load_generator(gpath, cfg, dev)

    tr = {d: load_domain(args.season, d, "train") for d in SENSORS}
    va = {d: load_domain(args.season, d, "val") for d in SENSORS}
    if args.smoke:
        tr = {d: (X[:64], M[:64]) for d, (X, M) in tr.items()}
        va = {d: (X[:24], M[:24]) for d, (X, M) in va.items()}
    z = canonical_styles(enc, {d: tr[d][0] for d in SENSORS}, dev)
    tgt_mean = {d: tr[d][0].mean(dim=(0, 2, 3)).to(dev) for d in SENSORS}
    real = {d: stats(va[d][0]) for d in SENSORS}

    mpath = os.path.join(out_dir, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    save = lambda: json.dump(R, open(mpath, "w"), indent=1)

    if "fidelity" not in R:
        R["fidelity"], R["distribution"], R["meanstd_fidelity"], R["meanstd_distribution"] = {}, {}, {}, {}
        for s, t in ORDERED:
            k = f"{s}->{t}"
            pred = translate(g, va[s][0], z[t], dev)
            R["fidelity"][k] = fidelity(pred.to(dev), va[t][0].to(dev), va[s][0].to(dev), tgt_mean[t])["translation"]
            R["distribution"][k] = distance(stats(pred), real[t])
            ms = meanstd_match(va[s][0], tr[t][0], tr[s][0])
            R["meanstd_fidelity"][k] = fidelity(ms.to(dev), va[t][0].to(dev), va[s][0].to(dev), tgt_mean[t])["translation"]
            R["meanstd_distribution"][k] = distance(stats(ms), real[t])
        save()
        print("  PSNR generator   " + " | ".join(f"{k} {v['psnr']:.2f}" for k, v in R["fidelity"].items()), flush=True)
        print("  PSNR mean/std    " + " | ".join(f"{k} {v['psnr']:.2f}" for k, v in R["meanstd_fidelity"].items()), flush=True)

    if not os.path.exists(args.seg_model):
        print(f"[!] {args.seg_model} not found: downstream numbers skipped", flush=True)
        return
    m0 = load_segmenter(args.seg_model, dev)
    Xs2, Ms2 = tr[S2]
    if "test_time" not in R:
        R["test_time"] = {t: seg_metrics(predict_probs(m0, translate(g, va[t][0], z[S2], dev), dev), va[t][1]) for t in TARGETS}
        R["test_time_meanstd"] = {t: seg_metrics(predict_probs(m0, meanstd_match(va[t][0], Xs2, tr[t][0]), dev), va[t][1]) for t in TARGETS}
        R["source_only"] = {t: seg_metrics(predict_probs(m0, va[t][0], dev), va[t][1]) for t in TARGETS}
        save()
        print("  test-time translation to S2 (generator): " + ", ".join(f"{t} {v['mIoU']:.2f}" for t, v in R["test_time"].items()), flush=True)
        print("  test-time mean/std matching:             " + ", ".join(f"{t} {v['mIoU']:.2f}" for t, v in R["test_time_meanstd"].items()), flush=True)
    del m0
    if args.train_on_translated:
        for key, make in (("train_on_translated", lambda t: translate(g, Xs2, z[t], dev)),
                          ("train_on_meanstd", lambda t: meanstd_match(Xs2, tr[t][0], Xs2))):
            R.setdefault(key, {})
            for t in TARGETS:
                if t in R[key]:
                    continue
                t1 = time.time()
                m = train_segmenter(make(t), Ms2, dev, args.seed, epochs=1 if args.smoke else args.seg_epochs, log=lambda s: None,
                                    steps_per_epoch=3 if args.smoke else 75)
                R[key][t] = seg_metrics(predict_probs(m, va[t][0], dev), va[t][1])
                print(f"  {key} S2->{t}: {R[key][t]['mIoU']:.2f} mIoU ({time.time() - t1:.0f}s)", flush=True)
                del m
                torch.cuda.empty_cache()
                save()
    print("[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
