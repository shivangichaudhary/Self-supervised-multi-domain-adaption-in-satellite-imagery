"""Round 8: do the paired rounds hold on tiles never seen in training? Tile-disjoint evaluation on the full PASTIS-HD.

Pre-registered in results/objective4_tiles/PREREGISTRATION.md (written before any run of this script; every setting below is the one fixed there).
The recipes are those of rounds 6 and 7 and of the two controls and are imported, not copied: `train_student` (experiments/objective4_paired.py),
the chain constants (experiments/objective3_chain.py), `derangement`, the two translators and their steps (experiments/objective4_controls.py).
Only the data split differs.

Data: data/france_dataset_season_full (growing-season composites of all 2,433 patches, same window and conventions as rounds 4 to 7). The tile of a
patch is the first digit of its patch ID (1 T30UXV, 2 T31TFJ, 3 T31TFM, 4 T32ULU), which is the sorted order of the folder.
  training tiles : T30UXV + T31TFJ, 1,154 patches (indices 0 to 1153)
  test tile 1    : T31TFM, 723 patches            test tile 2: T32ULU, 556 patches
No image or label of a test tile is used for anything except scoring (not for training, not for BatchNorm statistics, not for choosing anything).
Inside the training tiles (same rules as rounds 6 and 7): region A = even indices (labeled Sentinel-2), region B = odd indices (unlabeled pairs),
B1 = index mod 4 = 1, B2 = index mod 4 = 3. **Labels of B, B1 and B2 are never used** (the functions below receive image tensors only); the one
reference row `target_supervised_B` (seeds 0 to 2) trains on the target labels of B on purpose.

Per seed and target sensor t (SPOT, SAR; the other sensor is the bridge b of the chain), every row is scored on each test tile and pooled:
  source_only, meanstd, adabn, unpaired_selftrain, paired_distill                       (round 6, without the 60-epoch sensitivity row)
  direct_B1, selftrain_B2, chain                                                         (round 7)
  shuffled_distill, chain_shuffled_hop2, translate_{L1,adv}[_adabn]                      (the two controls)
  target_supervised_B                                                                    (reference, seeds 0 to 2)
Context rows: the Sentinel-2 teacher on the Sentinel-2 images of each test tile (`sentinel2/teacher`).

    python experiments/objective4_tiles.py                 # 5 seeds, resumable per row, about 12 h on a 4 GB GPU
    python experiments/objective4_tiles.py --smoke         # tiny run to check the code (numbers meaningless)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from utils.seg_experiment import SENSORS, adabn, meanstd_match, train_segmenter, load_segmenter, predict_probs, seg_metrics  # noqa: E402
from objective4_paired import train_student, S2, TARGETS, TEACHER_EPOCHS, STUDENT_EPOCHS, ORACLE_SEEDS  # noqa: E402
from objective3_chain import CHAIN_EPOCHS, BRIDGE  # noqa: E402
from objective4_controls import derangement, train_translator, apply_translator, TRANSLATOR_STEPS, RECIPES  # noqa: E402

TILE_OF_DIGIT = {"1": "T30UXV", "2": "T31TFJ", "3": "T31TFM", "4": "T32ULU"}
TRAIN_DIGITS = ("1", "2")
TEST_TILES = [("T31TFM", "3"), ("T32ULU", "4")]
EXPECTED = {"T30UXV": 531, "T31TFJ": 623, "T31TFM": 723, "T32ULU": 556}
WINDOW = (20190515, 20190715)
FAST_CACHE = os.path.join(os.path.expanduser("~"), "fyp_cache")        # on the SSD (C:), see load_all


# Memory plumbing (added 2026-11-26 after the first full run paged to disk: the job's private memory reached 13 GB on a 7.8 GB machine). Both helpers give
# exactly the values of the originals (checked in scratchpad/test_memory_equal.py) but never hold the whole (N, 20, 128, 128) float32 probability tensor
# of a test tile (0.95 GB for T31TFM, doubled by torch.cat) or its float32 copy before .half().
@torch.no_grad()
def predict_labels(model, X, dev, chunk=32):
    """Same as predict_probs(model, X, dev).argmax(1): the TTA softmax of every chunk of 32 is reduced to labels before the chunks are joined."""
    model.eval()
    out = []
    for i in range(0, len(X), chunk):
        xb = X[i:i + chunk].to(dev)
        p = torch.softmax(model(xb), 1)
        p = (p + torch.softmax(model(xb.flip(-1)), 1).flip(-1) + torch.softmax(model(xb.flip(-2)), 1).flip(-2)) / 3.0
        out.append(p.cpu().argmax(1))
    return torch.cat(out)


@torch.no_grad()
def predict_probs_half(model, X, dev, chunk=32):
    """Same as predict_probs(model, X, dev).half(): each chunk is cast to float16 before the chunks are joined."""
    model.eval()
    out = []
    for i in range(0, len(X), chunk):
        xb = X[i:i + chunk].to(dev)
        p = torch.softmax(model(xb), 1)
        p = (p + torch.softmax(model(xb.flip(-1)), 1).flip(-1) + torch.softmax(model(xb.flip(-2)), 1).flip(-2)) / 3.0
        out.append(p.cpu().half())
    return torch.cat(out)


def load_all(root, domain):
    """All patches of one sensor in sorted order: images (N,4,H,W) float32 and masks (N,H,W) int64 (cached)."""
    cache = os.path.join(root, "_cache", f"{domain}_all.pt")
    # Fast copy on the SSD, memory-mapped (added 2026-11-26): the project and the Windows pagefile are on a 5400 rpm hard disk (D:), and the computer has 7.8 GB of
    # RAM, so the data held in ordinary memory were swapped to that disk and every scoring step waited for it. A memory-mapped file on the SSD can be dropped and
    # re-read quickly instead. The tensors are byte-identical to the D: cache (masks as uint8); written to a temporary name first so that a power-off cannot
    # leave a truncated file that is later mapped.
    fast = os.path.join(FAST_CACHE, f"{os.path.basename(os.path.normpath(root))}_{domain}_u8.pt")
    if not os.path.exists(fast):
        X, M = torch.load(cache, weights_only=True) if os.path.exists(cache) else build_cache(root, domain, cache)
        os.makedirs(FAST_CACHE, exist_ok=True)
        torch.save((X, M.to(torch.uint8)), fast + ".tmp")
        os.replace(fast + ".tmp", fast)
        del X, M
    return torch.load(fast, mmap=True, weights_only=True)


def build_cache(root, domain, cache):
    paths = sorted(glob.glob(os.path.join(root, domain, "images", "*.pt")))
    X = torch.stack([torch.load(p, weights_only=True) for p in paths]).float()
    M = torch.stack([torch.load(p.replace("images", "masks"), weights_only=True) for p in paths]).long()
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save((X, M), cache)
    return X, M


def window_counts(meta_path, pids):
    """Number of Sentinel-2 and Sentinel-1A acquisitions inside the window per patch, summarised per tile (minimum, median, maximum)."""
    meta = {str(f["properties"]["ID_PATCH"]): f["properties"] for f in json.load(open(meta_path))["features"]}
    out = {}
    for digit, tile in TILE_OF_DIGIT.items():
        s2, s1 = [], []
        for p in pids:
            if p[0] == digit:
                s2.append(sum(1 for v in meta[p]["dates-S2"].values() if WINDOW[0] <= v <= WINDOW[1]))
                s1.append(sum(1 for v in meta[p]["dates-S1A"].values() if WINDOW[0] <= v <= WINDOW[1]))
        if s2:
            out[tile] = {"patches": len(s2), "s2_dates_min_med_max": [int(min(s2)), int(np.median(s2)), int(max(s2))],
                         "s1a_dates_min_med_max": [int(min(s1)), int(np.median(s1)), int(max(s1))]}
    return out


def evaluate(model, Xs, Ms, dev, extra=None):
    """Scores `model` on the test images of each tile (Xs[tile], Ms[tile]) and pooled over the tiles. extra[tile] is merged into the tile's dict."""
    preds, out = {}, {}
    for tile in Xs:
        preds[tile] = predict_labels(model, Xs[tile], dev)
        out[tile] = seg_metrics(preds[tile], Ms[tile].long())               # masks are stored as uint8 (class ids 0 to 19), converted per use
        if extra and tile in extra:
            out[tile].update(extra[tile])
    out["pooled"] = seg_metrics(torch.cat([preds[k] for k in Xs]), torch.cat([Ms[k].long() for k in Xs]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data_dir", default="data/france_dataset_season_full")
    ap.add_argument("--pastis", default="data/PASTIS-HD")
    ap.add_argument("--out", default="results/objective4_tiles")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and few epochs, to check that the code runs (numbers meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out, "smoke") if args.smoke else args.out
    os.makedirs(out, exist_ok=True)

    pids = json.load(open(os.path.join(args.data_dir, "season.json")))["pids"]
    digit = np.array([p[0] for p in pids])
    counts = {TILE_OF_DIGIT[k]: int((digit == k).sum()) for k in TILE_OF_DIGIT}
    print(f"[*] patches per tile: {counts} (expected {EXPECTED})" + ("" if counts == EXPECTED else "  <-- DIFFERS, written to the log; the split rule (by tile) stays"), flush=True)
    i_train = np.where(np.isin(digit, TRAIN_DIGITS))[0]
    assert (i_train == np.arange(len(i_train))).all(), "training tiles must be the first indices in sorted-ID order"
    n_train = len(i_train)
    i_test = {tile: np.where(digit == dg)[0] for tile, dg in TEST_TILES}
    assert all((i == np.arange(i[0], i[0] + len(i))).all() for i in i_test.values()), "each test tile must be a contiguous index range"

    Xtr, Mtr, Xte, Mte = {}, {}, {}, {}                                  # copies, one sensor at a time, to keep the peak memory low
    for d in SENSORS:
        X, M = load_all(args.data_dir, d)
        assert len(X) == len(pids), f"{d}: {len(X)} patches, season.json lists {len(pids)}"
        assert M.dtype == torch.uint8, f"{d}: masks must be uint8 (class ids 0 to 19; .long() where a loss or metric needs it)"
        # views of the memory-mapped file (the tiles are contiguous index ranges, asserted above), not copies
        Xtr[d], Mtr[d] = X[:n_train], M[:n_train]                       # image tensors only below; training labels are used for region A of Sentinel-2 only
        Xte[d] = {tile: X[i[0]:i[-1] + 1] for tile, i in i_test.items()}
        Mte[d] = {tile: M[i[0]:i[-1] + 1] for tile, i in i_test.items()}
        del X, M
    if args.smoke:
        Xtr = {d: X[:64] for d, X in Xtr.items()}
        Mtr = {d: M[:64] for d, M in Mtr.items()}
        Xte = {d: {k: v[:24] for k, v in x.items()} for d, x in Xte.items()}
        Mte = {d: {k: v[:24] for k, v in m.items()} for d, m in Mte.items()}
    N = len(Xtr[S2])
    idx = torch.arange(N)
    iA, iB, iB1, iB2 = idx[idx % 2 == 0], idx[idx % 2 == 1], idx[idx % 4 == 1], idx[idx % 4 == 3]
    t_ep, s_ep, c_ep, steps = (1, 1, 1, 30) if args.smoke else (TEACHER_EPOCHS, STUDENT_EPOCHS, CHAIN_EPOCHS, TRANSLATOR_STEPS)
    print(f"[*] device={dev} seeds={args.seeds} train {N}, A {len(iA)} / B {len(iB)} / B1 {len(iB1)} / B2 {len(iB2)}; "
          f"test " + ", ".join(f"{k} {len(v)}" for k, v in Xte[S2].items()) + f"; epochs teacher {t_ep} student {s_ep}/{c_ep}, translator steps {steps}; out={out}", flush=True)

    mpath = os.path.join(out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    R["_data"] = {"patches_per_tile": counts, "n_train": int(n_train),
                  "window_acquisitions": window_counts(os.path.join(args.pastis, "metadata.geojson"), pids)}
    log = lambda s: print(s, flush=True)
    save = lambda: json.dump(R, open(mpath, "w"), indent=1)
    save()

    for seed in args.seeds:
        S = R.setdefault(str(seed), {})
        for d in TARGETS + [S2]:
            S.setdefault(d, {})
        print(f"\n===== seed {seed} =====", flush=True)

        # ---- teacher: Sentinel-2 images and labels of region A only
        ck = os.path.join(out, f"seed{seed}_teacher.pth")
        if os.path.exists(ck):
            log(f"  [reuse] {ck}")
            T = load_segmenter(ck, dev)
        else:
            t0 = time.time()
            T = train_segmenter(Xtr[S2][iA], Mtr[S2][iA].long(), dev, seed, epochs=t_ep, steps_per_epoch=75, log=log)
            torch.save(T.state_dict(), ck)
            log(f"  [train] teacher done in {time.time() - t0:.0f}s")
        if "teacher" not in S[S2]:
            S[S2]["teacher"] = evaluate(T, Xte[S2], Mte[S2], dev)
            save()
        log("  teacher Sentinel-2 mIoU per test tile: " + ", ".join(f"{k} {v['mIoU']:.2f}" for k, v in S[S2]["teacher"].items()))

        ad = {t: adabn(T, Xtr[t], dev) for t in TARGETS}                       # BatchNorm statistics from the 1,154 unlabeled training-tile images
        P_B = predict_probs_half(T, Xtr[S2][iB], dev)                          # teacher on the Sentinel-2 images of B (images only)
        P_B1 = predict_probs_half(T, Xtr[S2][iB1], dev)                        # teacher on the Sentinel-2 images of B1

        def score(t, name, model, t1, Xs=None, extra=None):
            S[t][name] = evaluate(model, Xs or Xte[t], Mte[t], dev, extra)
            save()
            log(f"    {t:14s} {name:22s} " + " | ".join(f"{k} {v['mIoU']:6.2f}" for k, v in S[t][name].items()) + f"  ({time.time() - t1:.0f}s)")

        # ---- baselines and round 6
        for t in TARGETS:
            if "source_only" not in S[t]:
                score(t, "source_only", T, time.time())
            if "meanstd" not in S[t]:
                score(t, "meanstd", T, time.time(), {k: meanstd_match(v, Xtr[S2], Xtr[t]) for k, v in Xte[t].items()})
            if "adabn" not in S[t]:
                score(t, "adabn", ad[t], time.time())
            XtB = Xtr[t][iB]
            for name, kind in (("unpaired_selftrain", "self"), ("paired_distill", "pair")):
                if name in S[t]:
                    continue
                t1 = time.time()
                P = predict_probs_half(ad[t], XtB, dev) if kind == "self" else P_B
                st = train_student(ad[t], XtB, P, dev, seed, s_ep, log=log)
                score(t, name, st, t1)
                del st
                torch.cuda.empty_cache()
            if seed in ORACLE_SEEDS and "target_supervised_B" not in S[t]:       # reference only: uses the target labels of region B
                t1 = time.time()
                sup = train_segmenter(XtB, Mtr[t][iB].long(), dev, seed, epochs=t_ep, steps_per_epoch=75, log=log)
                score(t, "target_supervised_B", sup, t1)
                del sup
                torch.cuda.empty_cache()

        # ---- round 7: first hop (the direct_B1 rows and the bridge students), then the second hop and its control
        hop1 = {}
        for t in TARGETS:
            path = os.path.join(out, f"seed{seed}_{t}_hop1.pth")
            t1 = time.time()
            if os.path.exists(path):
                log(f"  [reuse] {path}")
                hop1[t] = load_segmenter(path, dev)
            else:
                hop1[t] = train_student(ad[t], Xtr[t][iB1], P_B1, dev, seed, c_ep, log=log)
                torch.save(hop1[t].state_dict(), path)
            if "direct_B1" not in S[t]:
                score(t, "direct_B1", hop1[t], t1)
        for t in TARGETS:
            b = BRIDGE[t]
            XtB2 = Xtr[t][iB2]
            P_bridge = predict_probs_half(hop1[b], Xtr[b][iB2], dev)            # bridge student on the bridge images of B2
            if "chain" not in S[t]:
                t1 = time.time()
                st = train_student(ad[t], XtB2, P_bridge, dev, seed, c_ep, log=log)
                score(t, "chain", st, t1)
                del st
                torch.cuda.empty_cache()
            if "selftrain_B2" not in S[t]:
                t1 = time.time()
                st = train_student(ad[t], XtB2, predict_probs_half(ad[t], XtB2, dev), dev, seed, c_ep, log=log)
                score(t, "selftrain_B2", st, t1)
                del st
                torch.cuda.empty_cache()
            # ---- control 1: shuffled pairs (round 6 and round 7 second hop)
            if "shuffled_distill" not in S[t]:
                t1 = time.time()
                perm = derangement(len(iB), 1000 + seed)
                assert not (perm == torch.arange(len(iB))).any()
                st = train_student(ad[t], Xtr[t][iB], P_B[perm], dev, seed, s_ep, log=log)
                score(t, "shuffled_distill", st, t1)
                del st
                torch.cuda.empty_cache()
            if "chain_shuffled_hop2" not in S[t]:
                t1 = time.time()
                perm = derangement(len(iB2), 2000 + seed)
                assert not (perm == torch.arange(len(iB2))).any()
                st = train_student(ad[t], XtB2, P_bridge[perm], dev, seed, c_ep, log=log)
                score(t, "chain_shuffled_hop2", st, t1)
                del st
                torch.cuda.empty_cache()
            del P_bridge
            # ---- control 2: paired image translation, then the teacher
            for recipe in RECIPES:
                n1, n2 = f"translate_{recipe}", f"translate_{recipe}_adabn"
                if n1 in S[t] and n2 in S[t]:
                    continue
                t1 = time.time()
                G = train_translator(Xtr[t][iB], Xtr[S2][iB], dev, seed, steps, recipe == "adv", log)
                Xv = {k: apply_translator(G, v, dev) for k, v in Xte[t].items()}
                psnr = {k: float(10 * torch.log10(4.0 / F.mse_loss(Xv[k], Xte[S2][k]))) for k in Xv}
                score(t, n1, T, t1, Xv, {k: {"psnr": v} for k, v in psnr.items()})
                Tm = adabn(T, apply_translator(G, Xtr[t], dev), dev)               # BatchNorm statistics from the translated t training images
                score(t, n2, Tm, t1, Xv, {k: {"psnr": v} for k, v in psnr.items()})
                log(f"    {t:14s} {recipe:4s} translation PSNR " + ", ".join(f"{k} {v:.2f} dB" for k, v in psnr.items()))
                del G, Xv, Tm
                torch.cuda.empty_cache()
            log(f"  seed {seed} {t}: " + " | ".join(f"{k} {v['pooled']['mIoU']:.2f}" for k, v in S[t].items()))
        del T, ad, hop1, P_B, P_B1
        torch.cuda.empty_cache()
    print("\n[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
