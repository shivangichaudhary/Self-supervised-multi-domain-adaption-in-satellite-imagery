"""Objective 3, round 7: zero-shot transfer to a sensor pair never used together, by chained paired distillation.

Pre-registered in results/objective3_chain/PREREGISTRATION.md (written before any run of this script; every setting below is the one fixed there).
The Sentinel-2 teacher of round 6 (results/objective4_paired/seed{s}_teacher.pth, trained on the 600 labeled patches of region A) is reused.
The 1,200 training patches are split by index: A = even (labeled Sentinel-2), B1 = index mod 4 = 1 (300), B2 = index mod 4 = 3 (300).
**Labels of B1 and B2 are never used** (the functions below receive image tensors only).

Per seed and unseen target t in {SPOT, SAR}; the other sensor is the bridge b. Rows on the 300 held-out patches (mIoU):
  adabn          teacher with BatchNorm statistics re-estimated on the unlabeled t images (all 1,200)
  direct_B1      reference (seen pair): student for t on the t images of B1, soft labels = teacher on the Sentinel-2 image of the same patch
  selftrain_B2   control: student for t on the t images of B2, soft labels = the adabn model's own prediction on the same t image
  chain          the method: bridge student (direct_B1 of b) labels the b image of each B2 patch; student for t trains on the t images of B2
The student recipe is `train_student` of experiments/objective4_paired.py (round 6), with 60 epochs for the 300-patch sets.

    python experiments/objective3_chain.py            # 5 seeds, about 2.5 h on a 4 GB GPU, resumable per row
    python experiments/objective3_chain.py --smoke    # tiny run to check the code (numbers meaningless)
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from utils.seg_experiment import SENSORS, load_domain, adabn, load_segmenter, predict_probs, seg_metrics  # noqa: E402
from objective4_paired import train_student, S2, TARGETS  # noqa: E402

CHAIN_EPOCHS = 60
BRIDGE = {"spot6": "sentinel1_sar", "sentinel1_sar": "spot6"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data_dir", default="data/france_dataset_season")
    ap.add_argument("--teacher_dir", default="results/objective4_paired", help="round-6 teachers (trained on region A only)")
    ap.add_argument("--out", default="results/objective3_chain")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and one epoch, to check that the code runs (numbers meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out, "smoke") if args.smoke else args.out
    os.makedirs(out, exist_ok=True)
    tr = {d: load_domain(args.data_dir, d, "train") for d in SENSORS}
    va = {d: load_domain(args.data_dir, d, "val") for d in SENSORS}
    if args.smoke:
        tr = {d: (X[:64], M[:64]) for d, (X, M) in tr.items()}
        va = {d: (X[:24], M[:24]) for d, (X, M) in va.items()}
    Xtr = {d: tr[d][0] for d in SENSORS}               # image tensors only; the label tensors are not touched below
    N = len(Xtr[S2])
    idx = torch.arange(N)
    iB1, iB2 = idx[idx % 4 == 1], idx[idx % 4 == 3]
    ep = 1 if args.smoke else CHAIN_EPOCHS
    print(f"[*] device={dev} seeds={args.seeds} B1 {len(iB1)} / B2 {len(iB2)} patches, student {ep} ep, out={out}", flush=True)

    mpath = os.path.join(out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    log = lambda s: print(s, flush=True)

    for seed in args.seeds:
        S = R.setdefault(str(seed), {})
        for t in TARGETS:
            S.setdefault(t, {})
        save = lambda: json.dump(R, open(mpath, "w"), indent=1)
        print(f"\n===== seed {seed} =====", flush=True)

        ck = os.path.join(args.teacher_dir, f"seed{seed}_teacher.pth")
        assert os.path.exists(ck), f"missing round-6 teacher {ck}"
        T = load_segmenter(ck, dev)
        ad = {t: adabn(T, Xtr[t], dev) for t in TARGETS}
        P_B1 = predict_probs(T, Xtr[S2][iB1], dev).half()      # teacher on the Sentinel-2 images of B1 (images only)
        del T

        def score(t, name, model, t1):
            S[t][name] = seg_metrics(predict_probs(model, va[t][0], dev), va[t][1])
            save()
            log(f"    {t:14s} {name:14s} mIoU {S[t][name]['mIoU']:6.2f}  ({time.time() - t1:.0f}s)")

        for t in TARGETS:
            if "adabn" not in S[t]:
                score(t, "adabn", ad[t], time.time())

        # ---- first hop: students on the pairs (Sentinel-2, t) of B1; these are the `direct_B1` rows and the bridge students of the chain
        hop1 = {}
        for t in TARGETS:
            path = os.path.join(out, f"seed{seed}_{t}_hop1.pth")
            t1 = time.time()
            if os.path.exists(path):
                log(f"  [reuse] {path}")
                hop1[t] = load_segmenter(path, dev)
            else:
                hop1[t] = train_student(ad[t], Xtr[t][iB1], P_B1, dev, seed, ep, log=log)
                torch.save(hop1[t].state_dict(), path)
            if "direct_B1" not in S[t]:
                score(t, "direct_B1", hop1[t], t1)
        del P_B1

        # ---- second hop and control, on the 300 patches of B2
        for t in TARGETS:
            b = BRIDGE[t]
            XtB2 = Xtr[t][iB2]
            if "chain" not in S[t]:
                t1 = time.time()
                P = predict_probs(hop1[b], Xtr[b][iB2], dev).half()   # bridge student on the bridge image of the same patch
                st = train_student(ad[t], XtB2, P, dev, seed, ep, log=log)
                score(t, "chain", st, t1)
                del st, P
                torch.cuda.empty_cache()
            if "selftrain_B2" not in S[t]:
                t1 = time.time()
                P = predict_probs(ad[t], XtB2, dev).half()            # the adabn model's own prediction on the target image
                st = train_student(ad[t], XtB2, P, dev, seed, ep, log=log)
                score(t, "selftrain_B2", st, t1)
                del st, P
                torch.cuda.empty_cache()
            log(f"  seed {seed} {t} (bridge {b}): " + " | ".join(f"{k} {v['mIoU']:.2f}" for k, v in S[t].items()))
        del hop1, ad
        torch.cuda.empty_cache()
    print("\n[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
