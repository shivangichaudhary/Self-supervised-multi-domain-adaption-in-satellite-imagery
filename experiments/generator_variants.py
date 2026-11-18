"""Does a longer-trained generator, or any one of its structure losses, change the Objective 3 / 4 conclusions?

The review asked whether the weak generator results are just under-training, and for loss ablations. All variants use
the Objective 3 recipe (seed 0, all sensor pairs, encoder frozen) except for the single change named below:

  full_12ep    the Objective 3 "full" generator of seed 0 (12 epochs), reused as the reference
  long36       36 epochs (3x the training), everything else unchanged
  no_cycle     lambda_cyc  = 0   (cycle-consistency loss removed)
  no_semantic  lambda_sem  = 0   (semantic / content-preservation loss removed)
  no_edge      lambda_edge = 0   (Sobel edge loss removed)

Each generator is scored on the 300 held-out PASTIS patches with the fidelity metrics of Objective 3 (PSNR / SSIM / edge
correlation), the distribution-level distance of experiments/distribution_metrics.py, and the downstream effect of
translating the target image to the Sentinel-2 style for the seed-0 source-only segmenter that
experiments/objective4_extra.py saved. With --train_on_translated, the segmenter is also retrained on S2 images
translated into the target style (as in Objective 4). Nothing is tuned: all variants are reported.

    python experiments/generator_variants.py --variants long36 no_cycle no_semantic no_edge --train_on_translated full_12ep long36
"""
import argparse
import copy
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import load_config, apply_dataset
from experiments.distribution_metrics import stats, distance
from train_generator import train_generator
from utils.seg_experiment import (SENSORS, load_domain, load_models, load_generator, canonical_styles, translate,
                                  meanstd_match, train_segmenter, load_segmenter, predict_probs, seg_metrics, fidelity)

S2 = "sentinel2"
TARGETS = ["spot6", "sentinel1_sar"]
ORDERED = [(a, b) for a in SENSORS for b in SENSORS if a != b]
VARIANTS = {"long36": {"epochs": 36}, "no_cycle": {"lambda_cyc": 0.0}, "no_semantic": {"lambda_sem": 0.0},
            "no_edge": {"lambda_edge": 0.0}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS),
                    help="generator variants to train and evaluate (none = only the reference, for a smoke test)")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets, for checking that the code runs (numbers are meaningless)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen_epochs", type=int, default=12, help="epochs of the unchanged recipe (Objective 3)")
    ap.add_argument("--train_on_translated", nargs="*", default=[], help="generator names to also evaluate by retraining the segmenter")
    ap.add_argument("--seg_epochs", type=int, default=40)
    ap.add_argument("--enc_dir", default="outputs_pastis_fixed")
    ap.add_argument("--obj3_ckpt", default="results/objective3/ckpt")
    ap.add_argument("--seg_model", default="results/objective4_extra/seed0_source_only.pth")
    ap.add_argument("--out", default="results/objective3_variants")
    ap.add_argument("--train_only", action="store_true", help="train the generators and stop")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg0 = apply_dataset(load_config(None), "pastis")
    cfg0["generator"]["epochs"] = args.gen_epochs
    root = cfg0["data"]["data_dir"]
    os.makedirs(args.out, exist_ok=True)
    enc = load_models(args.enc_dir, cfg0, dev)

    gens = {"full_12ep": os.path.join(args.obj3_ckpt, f"seed{args.seed}_full", "generator.pth")}
    for name in args.variants:
        ck = os.path.join(args.out, f"seed{args.seed}_{name}")
        if not os.path.exists(os.path.join(ck, "generator.pth")):
            cfg = copy.deepcopy(cfg0)
            cfg["seed"] = args.seed
            cfg["output_dir"] = ck
            cfg["generator"]["excluded_pairs"] = []
            cfg["generator"].update(VARIANTS[name])
            t0 = time.time()
            print(f"\n--- training generator variant {name}: {VARIANTS[name]}", flush=True)
            train_generator(cfg, encoder=enc, device=dev)
            print(f"--- done in {time.time() - t0:.0f}s", flush=True)
        else:
            print(f"--- reusing {ck}", flush=True)
        gens[name] = os.path.join(ck, "generator.pth")
    if args.train_only:
        return

    tr = {d: load_domain(root, d, "train") for d in SENSORS}
    va = {d: load_domain(root, d, "val") for d in SENSORS}
    if args.smoke:
        tr = {d: (X[:64], M[:64]) for d, (X, M) in tr.items()}
        va = {d: (X[:24], M[:24]) for d, (X, M) in va.items()}
    z = canonical_styles(enc, {d: tr[d][0] for d in SENSORS}, dev)
    tgt_mean = {d: tr[d][0].mean(dim=(0, 2, 3)).to(dev) for d in SENSORS}
    mpath = os.path.join(args.out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    real = {d: stats(va[d][0]) for d in SENSORS}

    # the segmenter and the target-style data of Objective 4 live in the growing-season dataset
    season = "data/france_dataset_season"
    Xs2, Ms2 = load_domain(season, S2, "train")
    vs = {t: load_domain(season, t, "val") for t in TARGETS}
    ts = {t: load_domain(season, t, "train")[0] for t in TARGETS}
    if args.smoke:
        Xs2, Ms2 = Xs2[:64], Ms2[:64]
        vs = {t: (X[:24], M[:24]) for t, (X, M) in vs.items()}
        ts = {t: X[:64] for t, X in ts.items()}
    m0 = load_segmenter(args.seg_model, dev) if os.path.exists(args.seg_model) else None
    if m0 is None:
        print(f"[!] {args.seg_model} not found: downstream numbers are skipped", flush=True)
    elif "reference" not in R:
        R["reference"] = {"source_only": {t: seg_metrics(predict_probs(m0, vs[t][0], dev), vs[t][1]) for t in TARGETS},
                          "meanstd": {t: seg_metrics(predict_probs(m0, meanstd_match(vs[t][0], Xs2, ts[t]), dev), vs[t][1])
                                      for t in TARGETS}}

    for name, path in gens.items():
        g = load_generator(path, cfg0, dev)
        G = R.setdefault(name, {})
        if "fidelity" not in G:
            G["fidelity"], G["distribution"] = {}, {}
            for s, t in ORDERED:
                pred = translate(g, va[s][0], z[t], dev)
                G["fidelity"][f"{s}->{t}"] = fidelity(pred.to(dev), va[t][0].to(dev), va[s][0].to(dev), tgt_mean[t])["translation"]
                G["distribution"][f"{s}->{t}"] = distance(stats(pred), real[t])
        if m0 is not None and "test_time" not in G:
            G["test_time"] = {t: seg_metrics(predict_probs(m0, translate(g, vs[t][0], z[S2], dev), dev), vs[t][1]) for t in TARGETS}
        json.dump(R, open(mpath, "w"), indent=1)
        if name in args.train_on_translated:
            G.setdefault("train_on_translated", {})
            for t in TARGETS:
                if t in G["train_on_translated"]:
                    continue
                t1 = time.time()
                Xt = translate(g, Xs2, z[t], dev)
                m = train_segmenter(Xt, Ms2, dev, args.seed, epochs=args.seg_epochs, log=lambda s: None)
                G["train_on_translated"][t] = seg_metrics(predict_probs(m, vs[t][0], dev), vs[t][1])
                print(f"  {name}: train on S2->{t} {G['train_on_translated'][t]['mIoU']:.2f} mIoU ({time.time() - t1:.0f}s)", flush=True)
                del m
                torch.cuda.empty_cache()
                json.dump(R, open(mpath, "w"), indent=1)
        print(f"  {name}: PSNR " + " | ".join(f"{k} {v['psnr']:.2f}" for k, v in G["fidelity"].items()), flush=True)
        del g
    print("[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
