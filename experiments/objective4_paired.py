"""Objective 4, round 6: paired cross-sensor distillation from unlabeled co-registered pairs.

Pre-registered in results/objective4_paired/PREREGISTRATION.md (written before any run of this script; every setting below is the one
fixed there). The setting differs from rounds 1 to 5: besides unlabeled target-sensor images, co-registered Sentinel-2 images are available
over a second region at training time, and a Sentinel-2 teacher supervises a target-sensor student. At test time only the target sensor is used.

Split of the 1,200 training patches (sorted-ID order): region A = even indices, 600 patches with Sentinel-2 images AND labels;
region B = odd indices, 600 co-registered unlabeled pairs. **Labels of region B are never used** by the teacher, the control or the method
(the functions below receive image tensors only); the one reference row `target_supervised_B` trains on the target labels of B on purpose.

Per seed and target sensor (SPOT, SAR), rows on the 300 held-out patches (mIoU):
  source_only, meanstd, adabn, gen_test_time      unpaired baselines with the teacher T trained on the 600 labeled patches of A
  unpaired_selftrain                              control: student trained on target images of B with soft labels from the AdaBN model itself
  paired_distill                                  the method: same student, soft labels = T's prediction on the paired Sentinel-2 image of B
  paired_distill_ep60                             sensitivity: 60 instead of 30 epochs
  target_supervised_B                             reference (seeds 0 to 2 only): trained on target images and labels of B

    python experiments/objective4_paired.py                 # 5 seeds, about 4 h on a 4 GB GPU, resumable per row
    python experiments/objective4_paired.py --smoke         # tiny run to check the code (numbers meaningless)
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import load_config, apply_dataset
from utils.seed import set_seed
from utils.seg_experiment import (SENSORS, load_domain, load_models, load_generator, canonical_styles, translate, meanstd_match, adabn,
                                  train_segmenter, load_segmenter, predict_probs, seg_metrics)

S2 = "sentinel2"
TARGETS = ["spot6", "sentinel1_sar"]
TEACHER_EPOCHS = 40
STUDENT_LR, STUDENT_EPOCHS, SENS_EPOCHS, AUX_W = 5e-4, 30, 60, 0.3
ORACLE_SEEDS = (0, 1, 2)


def augment_pair(x, p):
    """Same random flips / transposition for an image batch (B, C, H, W) and its soft label (B, K, H, W)."""
    B = x.size(0)
    for dim in (-1, -2):
        f = (torch.rand(B, device=x.device) < 0.5).view(B, 1, 1, 1)
        x, p = torch.where(f, x.flip(dim), x), torch.where(f, p.flip(dim), p)
    t = (torch.rand(B, device=x.device) < 0.5).view(B, 1, 1, 1)
    return torch.where(t, x.transpose(-1, -2), x), torch.where(t, p.transpose(-1, -2), p)


def soft_ce(logits, p):
    return -(p * F.log_softmax(logits.float(), dim=1)).sum(1).mean()


def train_student(init, X, P, device, seed, epochs, lr=STUDENT_LR, batch=16, log=print):
    """Fine-tunes a copy of `init` on target images X (N, 4, H, W) with soft labels P (N, K, H, W; fp16). Receives no hard labels.
    Returns the model after a final re-estimation of its BatchNorm statistics on X."""
    set_seed(seed)
    m = copy.deepcopy(init).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    warm = max(1, epochs // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / warm if e < warm else max(1e-5 / lr, 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, epochs - warm)))))
    Xg, Pg = X.to(device), P.to(device)
    N = len(Xg)
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(N, device=device)
        tot, nb = 0.0, 0
        for i in range(0, N - batch + 1, batch):
            idx = perm[i:i + batch]
            xb, pb = augment_pair(Xg[idx], Pg[idx].float())
            logits, a1, a2 = m(xb, return_aux=True)
            loss = soft_ce(logits, pb) + AUX_W * soft_ce(a1, pb) + AUX_W * soft_ce(a2, pb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            log(f"      student epoch {ep:02d}/{epochs}  loss {tot / max(nb, 1):.4f}")
    m.eval()
    out = adabn(m, X, device)
    del m, opt, Xg, Pg
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data_dir", default="data/france_dataset_season")
    ap.add_argument("--ckpt_dir", default="outputs_pastis_fixed", help="published encoder and generator (Objectives 1 and 2)")
    ap.add_argument("--out", default="results/objective4_paired")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and epochs, to check that the code runs (numbers meaningless)")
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
    N = len(Xtr[S2])
    iA, iB = torch.arange(0, N, 2), torch.arange(1, N, 2)
    t_ep, s_ep, s_ep2 = (1, 1, 2) if args.smoke else (TEACHER_EPOCHS, STUDENT_EPOCHS, SENS_EPOCHS)
    print(f"[*] device={dev} seeds={args.seeds} region A {len(iA)} (labeled S2) / region B {len(iB)} (unlabeled pairs) "
          f"teacher {t_ep} ep, student {s_ep}/{s_ep2} ep out={out}", flush=True)

    cfg = apply_dataset(load_config(None), "pastis")
    enc = load_models(args.ckpt_dir, cfg, dev)
    z = canonical_styles(enc, Xtr, dev)
    gen = load_generator(os.path.join(args.ckpt_dir, "generator.pth"), cfg, dev)
    test_in = {t: {"source_only": va[t][0], "meanstd": meanstd_match(va[t][0], Xtr[S2], Xtr[t]),
                   "gen_test_time": translate(gen, va[t][0], z[S2], dev)} for t in TARGETS}
    del gen
    torch.cuda.empty_cache()

    mpath = os.path.join(out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    log = lambda s: print(s, flush=True)

    for seed in args.seeds:
        S = R.setdefault(str(seed), {})
        for d in TARGETS + [S2]:
            S.setdefault(d, {})
        save = lambda: json.dump(R, open(mpath, "w"), indent=1)
        print(f"\n===== seed {seed} =====", flush=True)

        # ---- teacher: Sentinel-2 images and labels of region A only
        ck = os.path.join(out, f"seed{seed}_teacher.pth")
        if os.path.exists(ck):
            log(f"  [reuse] {ck}")
            T = load_segmenter(ck, dev)
        else:
            t0 = time.time()
            T = train_segmenter(Xtr[S2][iA], tr[S2][1][iA], dev, seed, epochs=t_ep, steps_per_epoch=75, log=log)
            torch.save(T.state_dict(), ck)
            log(f"  [train] teacher done in {time.time() - t0:.0f}s")
        if "teacher" not in S[S2]:
            S[S2]["teacher"] = seg_metrics(predict_probs(T, va[S2][0], dev), va[S2][1])
            save()
        log(f"  teacher Sentinel-2 in-domain mIoU {S[S2]['teacher']['mIoU']:.2f}")
        P_pair = None     # teacher soft labels on the co-registered Sentinel-2 images of region B (images only)

        for t in TARGETS:
            cache = {}

            def m_adabn():
                if "ad" not in cache:
                    cache["ad"] = adabn(T, Xtr[t], dev)
                return cache["ad"]

            def score(name, model, X):
                S[t][name] = seg_metrics(predict_probs(model, X, dev), va[t][1])
                save()
                log(f"    {t:14s} {name:22s} mIoU {S[t][name]['mIoU']:6.2f}  ({time.time() - t1:.0f}s)")

            for name in ("source_only", "meanstd", "gen_test_time"):
                if name not in S[t]:
                    t1 = time.time()
                    score(name, T, test_in[t][name])
            if "adabn" not in S[t]:
                t1 = time.time()
                score("adabn", m_adabn(), va[t][0])

            XtB = Xtr[t][iB]
            for name, ep, kind in (("unpaired_selftrain", s_ep, "self"), ("paired_distill", s_ep, "pair"), ("paired_distill_ep60", s_ep2, "pair")):
                if name in S[t]:
                    continue
                t1 = time.time()
                if kind == "self":
                    P = predict_probs(m_adabn(), XtB, dev).half()                 # the AdaBN model's own prediction on the target image
                else:
                    if P_pair is None:
                        P_pair = predict_probs(T, Xtr[S2][iB], dev).half()          # teacher on the paired Sentinel-2 image
                    P = P_pair
                st = train_student(m_adabn(), XtB, P, dev, seed, ep, log=log)
                score(name, st, va[t][0])
                del st, P
                torch.cuda.empty_cache()

            if seed in ORACLE_SEEDS and "target_supervised_B" not in S[t]:       # reference only: this row uses the target labels of region B
                t1 = time.time()
                sup = train_segmenter(XtB, tr[t][1][iB], dev, seed, epochs=t_ep, steps_per_epoch=75, log=log)
                score("target_supervised_B", sup, va[t][0])
                del sup
                torch.cuda.empty_cache()
            cache.clear()
            torch.cuda.empty_cache()
            log(f"  seed {seed} {t}: " + " | ".join(f"{k} {v['mIoU']:.2f}" for k, v in S[t].items()))
        del T, P_pair
        torch.cuda.empty_cache()
    print("\n[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
