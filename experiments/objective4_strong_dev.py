"""Objective 4, round 5, stage A: choose a stronger source segmenter on source data only.

Pre-registered in results/objective4_strong/PREREGISTRATION.md (written before any run of this script; the candidate list and the
selection rule below are the ones fixed there). Uses only Sentinel-2 training patches: the first 85% (1,020) train, the last 15% (180)
validate. No held-out patch and no SPOT / SAR image is touched. Seed 100.

Selection rule: the candidate with the highest validation mIoU wins if it beats the reference (`unet32_40ep`) by at least 1.0 point,
otherwise `chosen` is null and stage B does not run. Writes results/objective4_strong/dev.json and the marker DEV_DONE.

    python experiments/objective4_strong_dev.py            # about 1.5 h on a 4 GB GPU, resumable per candidate
    python experiments/objective4_strong_dev.py --smoke    # tiny run to check the code (numbers meaningless)
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.seg_experiment import load_domain, train_segmenter, predict_probs, seg_metrics

PRE = "data/pretrained/resnet34-b627a593.pth"
DEV_SEED = 100
REFERENCE = "unet32_40ep"
MARGIN = 1.0
CANDIDATES = [   # (name, kwargs of train_segmenter); the order is only the run order
    ("unet32_40ep", dict(arch="unet", base_channels=32, epochs=40, lr=1e-3)),
    ("resnet34_scratch_40ep", dict(arch="resnet34", epochs=40, lr=5e-4)),
    ("resnet34_imagenet_40ep", dict(arch="resnet34", pretrained=PRE, epochs=40, lr=5e-4)),
    ("resnet34_imagenet_100ep", dict(arch="resnet34", pretrained=PRE, epochs=100, lr=5e-4)),
    ("unet32_100ep", dict(arch="unet", base_channels=32, epochs=100, lr=1e-3)),
    ("unet64_40ep", dict(arch="unet", base_channels=64, epochs=40, lr=1e-3)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/france_dataset_season")
    ap.add_argument("--out", default="results/objective4_strong")
    ap.add_argument("--smoke", action="store_true", help="64 patches, 1 epoch of 3 steps (numbers meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out, "smoke") if args.smoke else args.out
    os.makedirs(out, exist_ok=True)
    X, M = load_domain(args.data_dir, "sentinel2", "train")
    if args.smoke:
        X, M = X[:64], M[:64]
    cut = int(len(X) * 0.85)
    Xt, Mt, Xv, Mv = X[:cut], M[:cut], X[cut:], M[cut:]
    print(f"[*] device={dev} dev-train {len(Xt)} dev-val {len(Xv)} seed {DEV_SEED}", flush=True)

    path = os.path.join(out, "dev.json")
    R = json.load(open(path)) if os.path.exists(path) else {"seed": DEV_SEED, "n_train": len(Xt), "n_val": len(Xv), "candidates": {}}
    for name, kw in CANDIDATES:
        if name in R["candidates"]:
            print(f"[reuse] {name}: val mIoU {R['candidates'][name]['mIoU']:.2f}", flush=True)
            continue
        kw = dict(kw)
        if args.smoke:
            kw["epochs"] = 1
        last = []
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
        print(f"--- {name}: {kw}", flush=True)
        m = train_segmenter(Xt, Mt, dev, DEV_SEED, steps_per_epoch=3 if args.smoke else 75,
                            log=lambda s: (last.append(s), print(s, flush=True)), **kw)
        sec = time.time() - t0
        res = seg_metrics(predict_probs(m, Xv, dev), Mv)
        res.update(seconds=round(sec), params_M=round(sum(p.numel() for p in m.parameters()) / 1e6, 1), last_log=last[-1].strip(),
                   peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == "cuda" else None, config=kw)
        R["candidates"][name] = res
        json.dump(R, open(path, "w"), indent=1)
        print(f"  {name}: val mIoU {res['mIoU']:.2f} acc {res['acc']:.2f} ({sec:.0f}s)", flush=True)
        del m
        torch.cuda.empty_cache()

    ref = R["candidates"][REFERENCE]["mIoU"]
    best = max((n for n, _ in CANDIDATES if n != REFERENCE), key=lambda n: R["candidates"][n]["mIoU"])
    ok = R["candidates"][best]["mIoU"] >= ref + MARGIN
    R["reference"], R["margin"], R["best_non_reference"] = REFERENCE, MARGIN, best
    R["chosen"] = {"name": best, "config": R["candidates"][best]["config"]} if ok else None
    json.dump(R, open(path, "w"), indent=1)
    print("\n" + "\n".join(f"{n:26s} val mIoU {R['candidates'][n]['mIoU']:6.2f}" for n, _ in CANDIDATES), flush=True)
    print(f"reference {ref:.2f}; best other: {best} {R['candidates'][best]['mIoU']:.2f}; rule (>= reference + {MARGIN}): "
          + (f"chosen = {best}" if ok else "NO candidate qualifies"), flush=True)
    open(os.path.join(out, "DEV_DONE"), "w").write("ok\n")


if __name__ == "__main__":
    main()
