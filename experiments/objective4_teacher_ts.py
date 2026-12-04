"""Round 9: does the Sentinel-2 time series (and all 10 bands) raise the accuracy of the Sentinel-2 teacher?

Pre-registered in results/objective4_teacher_ts/PREREGISTRATION.md (written before any converted data or run). Candidates, the development split, the selection rule and
the final test are the ones fixed there. Needs the arrays written by data/convert_pastis_s2_series.py (~/fyp_cache/ts/) and the label cache of Round 8.

Stage A (development, region A only): 5 input representations x 3 seeds (100, 101, 102); train on 461 patches, score mIoU on the 116 development-validation patches
(every 5th patch of region A). `chosen` = the candidate with the highest mean validation mIoU if it beats `r4` by >= 1.0 mIoU in the mean and is above `r4` in >= 2 of 3
seeds, otherwise null (Stage B does not run).
Stage B (only if `chosen`): `r4` and `chosen` trained on all 577 patches of region A, seeds 0 to 4, scored on the unseen tiles T31TFM and T32ULU (and pooled).

    python experiments/objective4_teacher_ts.py            # about 4 to 5 hours on a 4 GB GPU, resumable per run
    python experiments/objective4_teacher_ts.py --smoke    # tiny run to check the code (numbers meaningless)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from utils.seg_experiment import SatelliteUNet, SegmentationDiceLoss, _augment, _class_weights, set_seed, NUM_CLASSES, IGNORE_INDEX  # noqa: E402
from utils.metrics import compute_segmentation_metrics, compute_confusion_matrix  # noqa: E402

BAND4 = [2, 1, 0, 6]                       # B04, B03, B02, B08 = R, G, B, NIR
REPS = {                                    # name: (source array, band subset or None, channels)
    "r4": ("season10", BAND4, 4),
    "r10": ("season10", None, 10),
    "t8x4": ("bins8", BAND4, 32),
    "t8x10": ("bins8", None, 80),
    "t4x10": ("bins4", None, 40),
}
CANDIDATES = ["r4", "r10", "t8x4", "t8x10", "t4x10"]
REFERENCE, MARGIN, MIN_SEEDS_ABOVE = "r4", 1.0, 2
DEV_SEEDS = [100, 101, 102]
FINAL_SEEDS = [0, 1, 2, 3, 4]
EPOCHS, STEPS_CAP, BATCH, LR = 40, 75, 16, 1e-3
TRAIN_DIGITS, TEST_TILES = ("1", "2"), [("T31TFM", "3"), ("T32ULU", "4")]


class Series:
    """Memory-mapped int16 arrays; raw(rep, idx) -> (n, C, 128, 128) int16 tensor."""

    def __init__(self, ts_dir):
        self.arr = {k: np.load(os.path.join(ts_dir, k + ".npy"), mmap_mode="r") for k in ("season10", "bins8", "bins4")}

    def raw(self, rep, idx):
        src, bands, _ = REPS[rep]
        idx = np.asarray(idx)
        x = self.arr[src][idx]
        if bands is not None:
            x = x[:, bands] if src == "season10" else x[:, :, bands]
        return torch.from_numpy(np.ascontiguousarray(x.reshape(len(idx), -1, 128, 128)))


def channel_stats(series, rep, idx_a, path):
    """Per-channel mean and std over the images (never labels) of region A, float64 sums; cached."""
    if os.path.exists(path):
        j = json.load(open(path))
        return torch.tensor(j["mean"]), torch.tensor(j["std"])
    s1 = s2 = None
    n = 0
    for i in range(0, len(idx_a), 32):
        x = series.raw(rep, idx_a[i:i + 32]).double()
        a, b = x.sum(dim=(0, 2, 3)), (x * x).sum(dim=(0, 2, 3))
        s1, s2 = (a, b) if s1 is None else (s1 + a, s2 + b)
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s1 / n
    std = (s2 / n - mean ** 2).clamp_min(1e-6).sqrt().clamp_min(1.0)
    json.dump({"mean": mean.tolist(), "std": std.tolist(), "patches": int(len(idx_a))}, open(path, "w"))
    return mean.float(), std.float()


def train_teacher(series, rep, idx_train, M_train, mean, std, seed, dev, log, epochs=EPOCHS, steps_cap=STEPS_CAP):
    """The recipe of utils.seg_experiment.train_segmenter (same loss, optimiser, schedule, augmentation, loop) with the data on the SSD and z-scoring on the GPU."""
    set_seed(seed)
    model = SatelliteUNet(in_channels=REPS[rep][2], num_classes=NUM_CLASSES, base_channels=32, num_domains=2).to(dev)
    crit = SegmentationDiceLoss(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX, label_smoothing=0.01, weight=_class_weights(M_train, dev)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    warm = max(1, epochs // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / warm if e < warm else max(1e-5 / LR, 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, epochs - warm)))))
    mg, sg = mean.to(dev).view(1, -1, 1, 1), std.to(dev).view(1, -1, 1, 1)
    N = len(idx_train)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N).numpy()
        tot, nb = 0.0, 0
        for i in range(0, min(N - BATCH + 1, steps_cap * BATCH), BATCH):
            sel = perm[i:i + BATCH]
            xb = (series.raw(rep, idx_train[sel]).to(dev).float() - mg) / sg
            mb = M_train[sel].to(dev)
            xb, mb = _augment(xb, mb)
            logits, a1, a2 = model(xb, return_aux=True)
            loss = crit(logits, mb) + 0.3 * crit(a1, mb) + 0.3 * crit(a2, mb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            log(f"      epoch {ep:02d}/{epochs}  loss {tot / max(nb, 1):.4f}")
    model.eval()
    return model


@torch.no_grad()
def predict(model, series, rep, idx, mean, std, dev, chunk=16):
    """Argmax labels (uint8) with the TTA of predict_probs (identity, h-flip, v-flip), reduced per chunk."""
    model.eval()
    mg, sg = mean.to(dev).view(1, -1, 1, 1), std.to(dev).view(1, -1, 1, 1)
    out = []
    for i in range(0, len(idx), chunk):
        xb = (series.raw(rep, idx[i:i + chunk]).to(dev).float() - mg) / sg
        p = torch.softmax(model(xb), 1)
        p = (p + torch.softmax(model(xb.flip(-1)), 1).flip(-1) + torch.softmax(model(xb.flip(-2)), 1).flip(-2)) / 3.0
        out.append(p.argmax(1).cpu().to(torch.uint8))
    return torch.cat(out)


def score(preds, M):
    """mIoU, overall accuracy, macro F1 (in %), per-class IoU and the number of classes present, with the functions of Rounds 1 to 8."""
    p, t = preds.long(), M.long()
    m = compute_segmentation_metrics(p, t, NUM_CLASSES, ignore_index=IGNORE_INDEX)
    hist = compute_confusion_matrix(p, t, NUM_CLASSES, ignore_index=IGNORE_INDEX)
    present = ((hist.sum(0) + hist.sum(1)) > 0).clone()
    present[IGNORE_INDEX] = False
    return {"mIoU": 100 * m["mIoU"], "acc": 100 * m["overall_accuracy"], "f1": 100 * m["macro_f1"],
            "per_class_iou": [100 * v for v in m["per_class_iou"]], "n_classes": int(present.sum())}


def select(runs):
    """The pre-registered rule: highest mean validation mIoU, beats the reference by >= MARGIN in the mean and is above it in >= MIN_SEEDS_ABOVE seeds."""
    seeds = [str(s) for s in DEV_SEEDS]
    mean = {c: float(np.mean([runs[c][s]["mIoU"] for s in seeds])) for c in runs if all(s in runs[c] for s in seeds)}
    if REFERENCE not in mean or len(mean) < len(CANDIDATES):
        return None, mean
    best = max(mean, key=mean.get)
    if best == REFERENCE:
        return None, mean
    above = sum(runs[best][s]["mIoU"] > runs[REFERENCE][s]["mIoU"] for s in seeds)
    return (best if mean[best] - mean[REFERENCE] >= MARGIN and above >= MIN_SEEDS_ABOVE else None), mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts_dir", default=os.path.join(os.path.expanduser("~"), "fyp_cache", "ts"))
    ap.add_argument("--season_json", default="data/france_dataset_season_full/season.json")
    ap.add_argument("--labels", default=os.path.join(os.path.expanduser("~"), "fyp_cache", "france_dataset_season_full_sentinel2_u8.pt"))
    ap.add_argument("--out", default="results/objective4_teacher_ts")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and epochs, to check that the code runs (numbers meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out, "smoke") if args.smoke else args.out
    os.makedirs(out, exist_ok=True)
    log = lambda s: print(s, flush=True)
    pids = json.load(open(args.season_json))["pids"]
    digit = np.array([p[0] for p in pids])
    n_train = int(np.isin(digit, TRAIN_DIGITS).sum())
    assert (np.where(np.isin(digit, TRAIN_DIGITS))[0] == np.arange(n_train)).all()
    idx_a = np.arange(0, n_train, 2)                                               # region A: even indices of the training tiles (577)
    tiles = {t: np.where(digit == d)[0] for t, d in TEST_TILES}
    _, M_all = torch.load(args.labels, mmap=True, weights_only=True)               # uint8 masks, sorted-ID order
    series = Series(args.ts_dir)
    epochs, steps_cap = EPOCHS, STEPS_CAP
    if args.smoke:
        idx_a = idx_a[:64]
        tiles = {"T31TFM": np.arange(1, 41, 2), "T32ULU": np.arange(3, 43, 2)}     # tiny pseudo-tiles from the training region, only to exercise the code
        epochs, steps_cap = 1, 3
    dev_val = idx_a[::5]
    dev_train = np.setdiff1d(idx_a, dev_val)
    log(f"[*] device={dev} region A {len(idx_a)}, dev-train {len(dev_train)}, dev-val {len(dev_val)}, test " + ", ".join(f"{k} {len(v)}" for k, v in tiles.items()))
    stats = {r: channel_stats(series, r, idx_a, os.path.join(out, f"stats_{r}.json")) for r in CANDIDATES}

    # ---------------- Stage A
    dpath = os.path.join(out, "dev.json")
    D = json.load(open(dpath)) if os.path.exists(dpath) else {"seeds": DEV_SEEDS, "n_train": int(len(dev_train)), "n_val": int(len(dev_val)), "runs": {}, "chosen": "pending"}
    for rep in CANDIDATES:
        for seed in DEV_SEEDS:
            if str(seed) in D["runs"].get(rep, {}):
                continue
            t0 = time.time()
            log(f"  [A] {rep} seed {seed}")
            model = train_teacher(series, rep, dev_train, M_all[dev_train].long(), *stats[rep], seed, dev, log, epochs, steps_cap)
            res = score(predict(model, series, rep, dev_val, *stats[rep], dev), M_all[dev_val])
            D["runs"].setdefault(rep, {})[str(seed)] = res
            json.dump(D, open(dpath, "w"), indent=1)
            log(f"  [A] {rep:6s} seed {seed}: val mIoU {res['mIoU']:.2f}  acc {res['acc']:.2f}  ({time.time() - t0:.0f}s)")
            del model
            torch.cuda.empty_cache()
    chosen, means = select(D["runs"])
    D["chosen"], D["mean_val_mIoU"] = chosen, means
    json.dump(D, open(dpath, "w"), indent=1)
    log("[*] Stage A means: " + ", ".join(f"{k} {v:.2f}" for k, v in means.items()) + f" -> chosen: {chosen}")
    open(os.path.join(out, "DEV_DONE"), "w").write(str(chosen))
    if chosen is None:
        log("[*] no candidate qualified; Stage B does not run (pre-registered)")
        return

    # ---------------- Stage B
    mpath = os.path.join(out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {"chosen": chosen, "reference": REFERENCE}
    seeds = [0] if args.smoke else FINAL_SEEDS
    for seed in seeds:
        for rep in (REFERENCE, chosen):
            if rep in R.get(str(seed), {}):
                continue
            t0 = time.time()
            log(f"  [B] {rep} seed {seed}")
            model = train_teacher(series, rep, idx_a, M_all[idx_a].long(), *stats[rep], seed, dev, log, epochs, steps_cap)
            preds = {t: predict(model, series, rep, ix, *stats[rep], dev) for t, ix in tiles.items()}
            res = {t: score(p, M_all[tiles[t]]) for t, p in preds.items()}
            res["pooled"] = score(torch.cat(list(preds.values())), torch.cat([M_all[tiles[t]] for t in tiles]))
            R.setdefault(str(seed), {})[rep] = res
            json.dump(R, open(mpath, "w"), indent=1)
            torch.save(model.state_dict(), os.path.join(out, f"seed{seed}_{rep}.pth"))
            log(f"  [B] {rep:6s} seed {seed}: " + " | ".join(f"{k} {v['mIoU']:.2f}" for k, v in res.items()) + f"  ({time.time() - t0:.0f}s)")
            del model
            torch.cuda.empty_cache()
    open(os.path.join(out, "DONE"), "w").write("ok")
    log("[*] saved " + mpath)


if __name__ == "__main__":
    main()
