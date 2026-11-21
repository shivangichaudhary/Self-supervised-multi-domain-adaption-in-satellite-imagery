"""Objective 4, round 4: do two standard label-free ideas improve on AdaBN downstream?

Pre-registered in results/objective4_adapt/PREREGISTRATION.md (written before any run of this script; all settings below are
the ones fixed there). Only Sentinel-2 labels and the unlabeled target *training* patches are used, nothing is selected on the
300 held-out patches, 5 seeds, every row is reported.

Per seed, two segmenters are used:
  * the source-only model (seeds 0 to 2: the checkpoints of experiments/objective4_extra.py; seeds 3 and 4 are trained here),
  * the same recipe trained with radiometric randomisation of the Sentinel-2 batches (utils.seg_experiment.radiometric_augment).
Rows (mIoU on the held-out SPOT and SAR patches):
  source_only, meanstd, adabn                         baselines
  meanstd_adabn                                       AdaBN statistics from mean/std-matched target patches, matched test input
  adabn_im_lr3e-04 (primary), adabn_im_lr1e-03        AdaBN, then entropy + marginal-class term on the BatchNorm scale/shift
  aug_raw, aug_meanstd, aug_adabn, aug_meanstd_adabn  the randomisation-trained model with the same test-time treatments
  aug_adabn_im_lr3e-04                                randomisation-trained model, AdaBN, then the same adaptation

    python experiments/objective4_adapt.py                     # 5 seeds, about 3 h on a 4 GB GPU, resumable
    python experiments/objective4_adapt.py --smoke             # tiny run to check the code (numbers meaningless)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.seed import set_seed
from utils.seg_experiment import (SENSORS, load_domain, meanstd_match, adabn, train_segmenter, load_segmenter, predict_probs,
                                  seg_metrics, _augment)

S2 = "sentinel2"
TARGETS = ["spot6", "sentinel1_sar"]
PRIMARY_LR, SENS_LR = 3e-4, 1e-3
IM_EPOCHS, IM_BATCH = 2, 16


def adabn_im(model, X_target, device, seed, lr, epochs=IM_EPOCHS, batch=IM_BATCH):
    """AdaBN, then test-time information maximisation (SHOT / Tent family) on unlabeled target training patches: only the
    BatchNorm scale and shift are updated, loss = mean prediction entropy + sum_k pbar_k log pbar_k (negative marginal entropy,
    weight 1). BatchNorm uses batch statistics while adapting; afterwards the running statistics are re-estimated on all
    target training patches. Returns a model in eval mode; `model` is not modified."""
    m = adabn(model, X_target, device)
    set_seed(seed)
    for p in m.parameters():
        p.requires_grad_(False)
    bns = [mod for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm2d)]
    params = []
    for bn in bns:
        bn.weight.requires_grad_(True)
        bn.bias.requires_grad_(True)
        params += [bn.weight, bn.bias]
    opt = torch.optim.Adam(params, lr=lr)
    Xg = X_target.to(device)
    N = len(Xg)
    dummy = torch.zeros(batch, *Xg.shape[-2:], dtype=torch.long, device=device)
    m.eval()                              # dropout stays off; only the BatchNorm layers use batch statistics
    for bn in bns:
        bn.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N - batch + 1, batch):
            xb, _ = _augment(Xg[perm[i:i + batch]], dummy)
            probs = F.softmax(m(xb), dim=1)
            ent = -(probs * torch.log(probs + 1e-7)).sum(1).mean()
            mp = probs.mean(dim=(0, 2, 3))
            loss = ent + (mp * torch.log(mp + 1e-7)).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    for p in m.parameters():
        p.requires_grad_(False)
    out = adabn(m, X_target, device)
    del m, opt
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=75)
    ap.add_argument("--data_dir", default="data/france_dataset_season")
    ap.add_argument("--extra_dir", default="results/objective4_extra", help="where the source-only checkpoints of seeds 0 to 2 are")
    ap.add_argument("--out", default="results/objective4_adapt")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and few steps, to check that the code runs (numbers meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out, "smoke") if args.smoke else args.out
    os.makedirs(out, exist_ok=True)
    tr = {d: load_domain(args.data_dir, d, "train") for d in SENSORS}
    va = {d: load_domain(args.data_dir, d, "val") for d in SENSORS}
    if args.smoke:
        tr = {d: (X[:64], M[:64]) for d, (X, M) in tr.items()}
        va = {d: (X[:24], M[:24]) for d, (X, M) in va.items()}
    Xtr = {d: tr[d][0] for d in SENSORS}
    epochs, steps = (1, 3) if args.smoke else (args.epochs, args.steps)
    print(f"[*] device={dev} seeds={args.seeds} epochs={epochs} steps={steps} out={out}", flush=True)

    vmatch = {t: meanstd_match(va[t][0], Xtr[S2], Xtr[t]) for t in TARGETS}
    tmatch = {t: meanstd_match(Xtr[t], Xtr[S2], Xtr[t]) for t in TARGETS}
    mpath = os.path.join(out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    log = lambda s: print(s, flush=True)

    def get_model(path, **kw):
        if os.path.exists(path):
            log(f"  [reuse] {path}")
            return load_segmenter(path, dev)
        t0 = time.time()
        m = train_segmenter(Xtr[S2], tr[S2][1], dev, seed, epochs=epochs, steps_per_epoch=steps, log=log, **kw)
        torch.save(m.state_dict(), path)
        log(f"  [train] {os.path.basename(path)} done in {time.time() - t0:.0f}s")
        return m

    for seed in args.seeds:
        S = R.setdefault(str(seed), {})
        for d in TARGETS + [S2]:
            S.setdefault(d, {})
        save = lambda: json.dump(R, open(mpath, "w"), indent=1)
        print(f"\n===== seed {seed} =====", flush=True)

        def score(model, name, t, X, X_adabn=None, im_lr=None):
            """One row; skipped if it exists. X_adabn: patches for the AdaBN statistics (None = no AdaBN), im_lr: adaptation lr."""
            if name in S[t]:
                return
            t1 = time.time()
            if X_adabn is None:
                m = model
            elif im_lr is None:
                m = adabn(model, X_adabn, dev)
            else:
                m = adabn_im(model, X_adabn, dev, seed, im_lr)
            S[t][name] = seg_metrics(predict_probs(m, X, dev), va[t][1])
            if m is not model:
                del m
            torch.cuda.empty_cache()
            save()
            log(f"    {t:14s} {name:24s} mIoU {S[t][name]['mIoU']:6.2f}  ({time.time() - t1:.0f}s)")

        # ---- the seed's source-only model (seeds 0 to 2: the Objective 4 extra checkpoints)
        ck0 = os.path.join(args.extra_dir, f"seed{seed}_source_only.pth")
        if not os.path.exists(ck0):
            ck0 = os.path.join(out, f"seed{seed}_source_only.pth")
        m0 = get_model(ck0)
        if "source_only" not in S[S2]:
            S[S2]["source_only"] = seg_metrics(predict_probs(m0, va[S2][0], dev), va[S2][1])
            save()
        for t in TARGETS:
            score(m0, "source_only", t, va[t][0])
            score(m0, "meanstd", t, vmatch[t])
            score(m0, "adabn", t, va[t][0], X_adabn=Xtr[t])
            score(m0, "meanstd_adabn", t, vmatch[t], X_adabn=tmatch[t])
            score(m0, f"adabn_im_lr{PRIMARY_LR:.0e}", t, va[t][0], X_adabn=Xtr[t], im_lr=PRIMARY_LR)
            score(m0, f"adabn_im_lr{SENS_LR:.0e}", t, va[t][0], X_adabn=Xtr[t], im_lr=SENS_LR)
        del m0
        torch.cuda.empty_cache()

        # ---- the radiometric-randomisation model
        m1 = get_model(os.path.join(out, f"seed{seed}_aug.pth"), radio_aug=True)
        if "aug" not in S[S2]:
            S[S2]["aug"] = seg_metrics(predict_probs(m1, va[S2][0], dev), va[S2][1])
            save()
        for t in TARGETS:
            score(m1, "aug_raw", t, va[t][0])
            score(m1, "aug_meanstd", t, vmatch[t])
            score(m1, "aug_adabn", t, va[t][0], X_adabn=Xtr[t])
            score(m1, "aug_meanstd_adabn", t, vmatch[t], X_adabn=tmatch[t])
            score(m1, f"aug_adabn_im_lr{PRIMARY_LR:.0e}", t, va[t][0], X_adabn=Xtr[t], im_lr=PRIMARY_LR)
        del m1
        torch.cuda.empty_cache()
        for t in TARGETS:
            log(f"  seed {seed} {t}: " + " | ".join(f"{k} {v['mIoU']:.2f}" for k, v in S[t].items()))

    print("\n[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
