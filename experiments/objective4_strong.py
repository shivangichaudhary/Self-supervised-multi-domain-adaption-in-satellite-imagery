"""Objective 4, round 5, stage B: the segmenter chosen in stage A, 5 seeds, the label-free rows of rounds 1 to 4.

Pre-registered in results/objective4_strong/PREREGISTRATION.md (written before any run). Reads the choice from
results/objective4_strong/dev.json (experiments/objective4_strong_dev.py); if no candidate qualified there, nothing is run.
Only Sentinel-2 labels and unlabeled target *training* patches are used; nothing is selected on the 300 held-out patches.

Rows (mIoU on the held-out SPOT and SAR patches), with the chosen segmenter trained on all 1,200 Sentinel-2 training patches:
  source_only, meanstd, adabn, adabn_im_lr3e-04   as in rounds 1 to 4
  gen_test_time                                    published Objective 2 generator, test-time translation to the Sentinel-2 style
  gen_season_test_time                             generator retrained on the growing-season data (diagnostics round, seed 0), same use
and the Sentinel-2 in-domain mIoU.

    python experiments/objective4_strong.py                 # 5 seeds, resumable
    python experiments/objective4_strong.py --smoke         # tiny run to check the code (numbers meaningless)
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import load_config, apply_dataset
from experiments.objective4_adapt import adabn_im, PRIMARY_LR
from utils.seg_experiment import (SENSORS, load_domain, load_models, load_generator, canonical_styles, translate, meanstd_match, adabn,
                                  train_segmenter, load_segmenter, predict_probs, seg_metrics)

S2 = "sentinel2"
TARGETS = ["spot6", "sentinel1_sar"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data_dir", default="data/france_dataset_season")
    ap.add_argument("--ckpt_dir", default="outputs_pastis_fixed", help="published encoder and generator (Objectives 1 and 2)")
    ap.add_argument("--season_gen", default="results/objective3_diagnostics/season_generator_seed0/generator.pth")
    ap.add_argument("--out", default="results/objective4_strong")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and steps, to check that the code runs (numbers meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out, "smoke") if args.smoke else args.out
    os.makedirs(out, exist_ok=True)
    dj = json.load(open(os.path.join(out if args.smoke else args.out, "dev.json")))
    if args.smoke and dj.get("chosen") is None:     # random numbers: force a choice so that the code path is exercised
        b = dj["best_non_reference"]
        dj["chosen"] = {"name": b, "config": dj["candidates"][b]["config"]}
    if dj.get("chosen") is None:
        msg = "stage A found no candidate that beats the reference by the pre-registered margin; stage B is not run"
        print("[*]", msg, flush=True)
        open(os.path.join(out, "NO_QUALIFIER.txt"), "w").write(msg + "\n")
        return
    cname, kw = dj["chosen"]["name"], dict(dj["chosen"]["config"])
    arch, bc, epochs = kw.get("arch", "unet"), kw.get("base_channels", 32), kw["epochs"]
    if args.smoke:
        epochs = 1
    print(f"[*] device={dev} seeds={args.seeds} chosen={cname} {kw} out={out}", flush=True)

    cfg = apply_dataset(load_config(None), "pastis")
    tr = {d: load_domain(args.data_dir, d, "train") for d in SENSORS}
    va = {d: load_domain(args.data_dir, d, "val") for d in SENSORS}
    if args.smoke:
        tr = {d: (X[:64], M[:64]) for d, (X, M) in tr.items()}
        va = {d: (X[:24], M[:24]) for d, (X, M) in va.items()}
    Xtr = {d: tr[d][0] for d in SENSORS}
    enc = load_models(args.ckpt_dir, cfg, dev)
    z = canonical_styles(enc, Xtr, dev)
    test_in = {}
    for t in TARGETS:
        test_in[t] = {"source_only": va[t][0], "meanstd": meanstd_match(va[t][0], Xtr[S2], Xtr[t])}
    for name, gpath in (("gen_test_time", os.path.join(args.ckpt_dir, "generator.pth")), ("gen_season_test_time", args.season_gen)):
        g = load_generator(gpath, cfg, dev)
        for t in TARGETS:
            test_in[t][name] = translate(g, va[t][0], z[S2], dev)
        del g
    torch.cuda.empty_cache()

    mpath = os.path.join(out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    R["chosen"] = {"name": cname, "config": kw}
    log = lambda s: print(s, flush=True)

    for seed in args.seeds:
        S = R.setdefault(str(seed), {})
        for d in TARGETS + [S2]:
            S.setdefault(d, {})
        save = lambda: json.dump(R, open(mpath, "w"), indent=1)
        print(f"\n===== seed {seed} =====", flush=True)
        ck = os.path.join(out, f"seed{seed}_strong.pth")
        if os.path.exists(ck):
            log(f"  [reuse] {ck}")
            m = load_segmenter(ck, dev, arch=arch, base_channels=bc)
        else:
            t0 = time.time()
            m = train_segmenter(Xtr[S2], tr[S2][1], dev, seed, steps_per_epoch=3 if args.smoke else 75, log=log,
                                **{**kw, "epochs": epochs})
            torch.save(m.state_dict(), ck)
            log(f"  [train] {os.path.basename(ck)} done in {time.time() - t0:.0f}s")
        if "source_only" not in S[S2]:
            S[S2]["source_only"] = seg_metrics(predict_probs(m, va[S2][0], dev), va[S2][1])
            save()
        log(f"  Sentinel-2 in-domain mIoU {S[S2]['source_only']['mIoU']:.2f}")

        def row(name, t, make_model=None):
            if name in S[t]:
                return
            t1 = time.time()
            mm = m if make_model is None else make_model(t)
            key = name if name in test_in[t] else "source_only"     # adabn rows score the untouched held-out patches
            S[t][name] = seg_metrics(predict_probs(mm, test_in[t][key], dev), va[t][1])
            if mm is not m:
                del mm
            torch.cuda.empty_cache()
            save()
            log(f"    {t:14s} {name:24s} mIoU {S[t][name]['mIoU']:6.2f}  ({time.time() - t1:.0f}s)")

        for t in TARGETS:
            row("source_only", t)
            row("meanstd", t)
            row("adabn", t, lambda t: adabn(m, Xtr[t], dev))
            row(f"adabn_im_lr{PRIMARY_LR:.0e}", t, lambda t: adabn_im(m, Xtr[t], dev, seed, PRIMARY_LR))
            row("gen_test_time", t)
            row("gen_season_test_time", t)
        del m
        torch.cuda.empty_cache()
        for t in TARGETS:
            log(f"  seed {seed} {t}: " + " | ".join(f"{k} {v['mIoU']:.2f}" for k, v in S[t].items()))
    print("\n[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
