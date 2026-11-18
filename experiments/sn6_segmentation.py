"""Downstream test on the unseen sensor pair itself: building segmentation on SpaceNet 6 (Rotterdam).

The review asked for a downstream test on SpaceNet 6, where building footprints exist. Setting (Objective 4 on a pair that
no model saw in training): a U-Net is trained with building labels on the optical imagery (Maxar) of the training tiles
and applied to the SAR imagery (Capella) of the held-out tiles, which is the label-free target sensor. All adaptation uses
unlabeled SAR patches (or PASTIS-trained models); no SAR label is used except by the supervised upper bound.

Split: tiles sorted by id, first 80% for training, last 20% for testing (all windows of a tile stay together). Variants:
  source_only            optical model applied to the raw SAR patches
  meanstd / histmatch    SAR patches matched to the optical statistics (unlabeled training patches of both sensors)
  adabn                  BatchNorm statistics re-estimated on unlabeled SAR training patches
  fda_<beta>             Fourier-domain adaptation at test time (mean optical amplitude), three betas, none selected
  gen_<name>_test_time   a PASTIS-trained generator (published + the three retrained "full" ones) translates the SAR patch
                         into the optical style (canonical style of the nearest PASTIS sensor, SPOT)
  train_gen_published    optical training patches translated to the SAR style by the published generator, then trained on
  train_stats            same with the classical mean/std transform
  optical_in_domain      optical model on optical test patches (what the model reaches without a domain shift)
  sar_supervised         trained on SAR training patches with their labels (upper bound; uses target labels)
Metrics: building IoU, F1, precision, recall (class 1 against everything else). Seeds only change the segmenter.

    python experiments/sn6_segmentation.py --seeds 0 1 2
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import load_config, apply_dataset
from utils.seg_experiment import (SENSORS, load_domain, load_models, load_generator, canonical_styles, translate, meanstd_match,
                                  hist_match, train_segmenter, predict_probs, adabn, mean_amplitude, fda_transform)

OPT, SAR = "spot6", "sentinel1_sar"
FDA_BETAS = (0.01, 0.05, 0.10)


def load_sn6(root, max_patches=0):
    meta = json.load(open(os.path.join(root, "patches.json")))
    meta = [m for m in meta if os.path.exists(os.path.join(root, "masks", m["patch"]))]
    if max_patches:
        meta = meta[:max_patches]
    tiles = sorted({int(m["tile"]) for m in meta})
    test_tiles = set(tiles[int(len(tiles) * 0.8):])
    load = lambda d, ms: torch.stack([torch.load(os.path.join(root, d, "images", m["patch"]), weights_only=True) for m in ms]).float()
    masks = lambda ms: torch.stack([torch.load(os.path.join(root, "masks", m["patch"]), weights_only=True) for m in ms]).long()
    tr = [m for m in meta if int(m["tile"]) not in test_tiles]
    te = [m for m in meta if int(m["tile"]) in test_tiles]
    return {"train": {OPT: load(OPT, tr), SAR: load(SAR, tr), "mask": masks(tr)},
            "test": {OPT: load(OPT, te), SAR: load(SAR, te), "mask": masks(te)}}


def counts(probs, mask):
    """Per-patch building confusion counts (tp, fp, fn) from probabilities or predictions."""
    p = (probs.argmax(1) if probs.dim() == 4 else probs) == 1
    t = mask == 1
    return torch.stack([(p & t).flatten(1).sum(1), (p & ~t).flatten(1).sum(1), (~p & t).flatten(1).sum(1)], 1).double()


def scores(c):
    tp, fp, fn = c.sum(0).tolist()
    iou = tp / max(1.0, tp + fp + fn)
    prec, rec = tp / max(1.0, tp + fp), tp / max(1.0, tp + fn)
    return {"iou": 100 * iou, "f1": 100 * 2 * prec * rec / max(1e-12, prec + rec), "precision": 100 * prec, "recall": 100 * rec}


def boot_diff(ca, cb, n_boot=1000, seed=0):
    """95% CI of IoU(a) - IoU(b) resampling test patches."""
    rng = np.random.default_rng(seed)
    n = len(ca)
    idx = rng.integers(0, n, size=(n_boot, n))
    iou = lambda c: c[..., 0].sum(-1) / np.maximum(1.0, c.sum(-1).sum(-1))
    a, b = ca.numpy(), cb.numpy()
    d = 100 * (iou(a[idx]) - iou(b[idx]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=75)
    ap.add_argument("--sn6", default="data/spacenet6_dataset")
    ap.add_argument("--enc_dir", default="outputs_pastis_fixed")
    ap.add_argument("--ckpt", default="results/objective3/ckpt")
    ap.add_argument("--out", default="results/sn6_segmentation")
    ap.add_argument("--max_patches", type=int, default=0, help="smoke test only")
    ap.add_argument("--no_gens", action="store_true", help="smoke test only")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    cfg = apply_dataset(load_config(None), "pastis")
    D = load_sn6(args.sn6, args.max_patches)
    tr, te = D["train"], D["test"]
    base_rate = 100 * float((te["mask"] == 1).float().mean())
    print(f"[*] device={dev} train {len(tr['mask'])} / test {len(te['mask'])} patches; building pixels in test: {base_rate:.1f}%", flush=True)

    enc = load_models(args.enc_dir, cfg, dev)
    z = canonical_styles(enc, {d: load_domain(cfg["data"]["data_dir"], d, "train")[0] for d in SENSORS}, dev)
    gens = {}
    if not args.no_gens:
        gens["published"] = load_generator(os.path.join(args.enc_dir, "generator.pth"), cfg, dev)
        for s in (0, 1, 2):
            gens[f"full_seed{s}"] = load_generator(os.path.join(args.ckpt, f"seed{s}_full", "generator.pth"), cfg, dev)

    amp = mean_amplitude(tr[OPT])
    test_in = {"source_only": te[SAR], "meanstd": meanstd_match(te[SAR], tr[OPT], tr[SAR]), "histmatch": hist_match(te[SAR], tr[OPT], tr[SAR]),
               **{f"fda_{b:.2f}": fda_transform(te[SAR], amp, b) for b in FDA_BETAS},
               **{f"gen_{n}_test_time": translate(g, te[SAR], z[OPT], dev) for n, g in gens.items()}}
    train_sets = {"train_stats": meanstd_match(tr[OPT], tr[SAR], tr[OPT])}
    if "published" in gens:
        train_sets["train_gen_published"] = translate(gens["published"], tr[OPT], z[SAR], dev)

    mpath = os.path.join(args.out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    R["_setup"] = {"train_patches": len(tr["mask"]), "test_patches": len(te["mask"]), "building_pixels_test_pct": base_rate,
                   "references": {"predict_all_background_iou": 0.0, "predict_all_building_iou": base_rate}}
    for seed in args.seeds:
        S = R.setdefault(str(seed), {})
        C = {}   # per-patch counts (kept for seed-0 bootstrap intervals)
        save = lambda: json.dump(R, open(mpath, "w"), indent=1)
        print(f"\n===== seed {seed} =====", flush=True)
        if "source_only" not in S:
            t0 = time.time()
            m = train_segmenter(tr[OPT], tr["mask"], dev, seed, epochs=args.epochs, steps_per_epoch=args.steps, log=lambda s: None)
            print(f"  [train] optical model {time.time() - t0:.0f}s", flush=True)
            c = counts(predict_probs(m, te[OPT], dev), te["mask"])
            S["optical_in_domain"] = scores(c)
            for name, X in test_in.items():
                C[name] = counts(predict_probs(m, X, dev), te["mask"])
                S[name] = scores(C[name])
            ma = adabn(m, tr[SAR], dev)
            C["adabn"] = counts(predict_probs(ma, te[SAR], dev), te["mask"])
            S["adabn"] = scores(C["adabn"])
            del m, ma
            torch.cuda.empty_cache()
            if seed == args.seeds[0]:
                S["bootstrap_iou_diff_ci95_vs_source_only"] = {k: boot_diff(v, C["source_only"]) for k, v in C.items() if k != "source_only"}
                S["bootstrap_iou_diff_ci95_vs_meanstd"] = {k: boot_diff(v, C["meanstd"]) for k, v in C.items() if k != "meanstd"}
            save()
            print("  " + " | ".join(f"{k} {v['iou']:.1f}" for k, v in S.items() if isinstance(v, dict) and "iou" in v), flush=True)
        for name, X in train_sets.items():
            if name in S:
                continue
            t0 = time.time()
            m = train_segmenter(X, tr["mask"], dev, seed, epochs=args.epochs, steps_per_epoch=args.steps, log=lambda s: None)
            S[name] = scores(counts(predict_probs(m, te[SAR], dev), te["mask"]))
            print(f"  [train] {name} {time.time() - t0:.0f}s: IoU {S[name]['iou']:.1f}", flush=True)
            del m
            torch.cuda.empty_cache()
            save()
        if "sar_supervised" not in S:
            t0 = time.time()
            m = train_segmenter(tr[SAR], tr["mask"], dev, seed, epochs=args.epochs, steps_per_epoch=args.steps, log=lambda s: None)
            S["sar_supervised"] = scores(counts(predict_probs(m, te[SAR], dev), te["mask"]))
            print(f"  [train] sar_supervised {time.time() - t0:.0f}s: IoU {S['sar_supervised']['iou']:.1f}", flush=True)
            del m
            torch.cuda.empty_cache()
            save()
    print("\n[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
