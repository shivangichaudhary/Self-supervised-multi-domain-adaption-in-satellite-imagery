"""Round 10: does a better Sentinel-2 teacher lift the SPOT and SAR students? Only the source of the soft labels changes.

Pre-registered in results/objective4_ts_students/PREREGISTRATION.md (written before any run of this script). The recipes are those of Round 8 and are imported, not copied
(`train_student`, the chain constants, `derangement`, `evaluate`, the memory-mapped data loaders). What differs from Round 8:
  * the soft labels come from the Round 9 teacher `t8x10` (10 bands x 8 time bins, 80 channels; results/objective4_teacher_ts/seed{s}_t8x10.pth) applied to the Sentinel-2
    time series of region B (and B1) of the training tiles, with the three-view test-time augmentation of Round 8, stored as float16;
  * the students are still initialised from the AdaBN-adapted old four-channel teacher of Round 8 (results/objective4_tiles/seed{s}_teacher.pth), so that the soft labels are the
    only difference between a row here and its Round 8 counterpart.
Rows per seed and target sensor (each scored on T31TFM, T32ULU and pooled): paired_distill_ts, shuffled_distill_ts, direct_B1_ts, chain_ts, chain_shuffled_hop2_ts. The reference rows
(adabn, paired_distill, chain, ...) are read from Round 8's metrics.json by the summarizer and are not recomputed. Test-tile Sentinel-2 images are not used at all.
Diagnostic (feeds nothing): after every row of a seed is saved, the labels of the old and the new teacher on region B are scored against the region-B labels; this is the only
use of region-B labels, and no training function receives them.

    python experiments/objective4_ts_students.py             # 5 seeds, about 4 to 5 h on a 4 GB GPU, resumable per row
    python experiments/objective4_ts_students.py --smoke     # tiny run to check the code (numbers meaningless)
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
sys.path.insert(0, HERE)
from utils.seg_experiment import SENSORS, SatelliteUNet, NUM_CLASSES, adabn, load_segmenter, seg_metrics  # noqa: E402
from objective4_paired import train_student, S2, TARGETS, STUDENT_EPOCHS  # noqa: E402
from objective3_chain import CHAIN_EPOCHS, BRIDGE  # noqa: E402
from objective4_controls import derangement  # noqa: E402
from objective4_tiles import TILE_OF_DIGIT, TRAIN_DIGITS, TEST_TILES, EXPECTED, load_all, predict_labels, predict_probs_half, evaluate  # noqa: E402
from objective4_teacher_ts import Series, channel_stats, REPS  # noqa: E402

REP = "t8x10"                                    # the representation chosen in Round 9 (fixed there, not revisited)


def load_ts_teacher(path, dev):
    """The Round 9 network: same construction as objective4_teacher_ts.train_teacher."""
    m = SatelliteUNet(in_channels=REPS[REP][2], num_classes=NUM_CLASSES, base_channels=32, num_domains=2).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    m.eval()
    return m


@torch.no_grad()
def predict_probs_ts(model, series, idx, mean, std, dev, chunk=16):
    """Soft labels of the time-series teacher: softmax averaged over identity, h-flip and v-flip (as predict_probs_half of Round 8), float16, per chunk."""
    model.eval()
    mg, sg = mean.to(dev).view(1, -1, 1, 1), std.to(dev).view(1, -1, 1, 1)
    out = []
    for i in range(0, len(idx), chunk):
        xb = (series.raw(REP, idx[i:i + chunk]).to(dev).float() - mg) / sg
        p = torch.softmax(model(xb), 1)
        p = (p + torch.softmax(model(xb.flip(-1)), 1).flip(-1) + torch.softmax(model(xb.flip(-2)), 1).flip(-2)) / 3.0
        out.append(p.cpu().half())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data_dir", default="data/france_dataset_season_full")
    ap.add_argument("--ts_dir", default=os.path.join(os.path.expanduser("~"), "fyp_cache", "ts"))
    ap.add_argument("--old_dir", default="results/objective4_tiles", help="Round 8: the old teachers (student initialisation)")
    ap.add_argument("--teacher_dir", default="results/objective4_teacher_ts", help="Round 9: the time-series teachers and their z-score statistics")
    ap.add_argument("--out", default="results/objective4_ts_students")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and 1 epoch, to check that the code runs (numbers meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out, "smoke") if args.smoke else args.out
    os.makedirs(out, exist_ok=True)
    log = lambda s: print(s, flush=True)

    pids = json.load(open(os.path.join(args.data_dir, "season.json")))["pids"]
    digit = np.array([p[0] for p in pids])
    counts = {TILE_OF_DIGIT[k]: int((digit == k).sum()) for k in TILE_OF_DIGIT}
    print(f"[*] patches per tile: {counts} (expected {EXPECTED})" + ("" if counts == EXPECTED else "  <-- DIFFERS"), flush=True)
    i_train = np.where(np.isin(digit, TRAIN_DIGITS))[0]
    assert (i_train == np.arange(len(i_train))).all(), "training tiles must be the first indices in sorted-ID order"
    n_train = len(i_train)
    i_test = {tile: np.where(digit == dg)[0] for tile, dg in TEST_TILES}
    assert all((i == np.arange(i[0], i[0] + len(i))).all() for i in i_test.values()), "each test tile must be a contiguous index range"

    Xtr, Mtr, Xte, Mte = {}, {}, {}, {}
    for d in SENSORS:
        X, M = load_all(args.data_dir, d)
        assert len(X) == len(pids), f"{d}: {len(X)} patches, season.json lists {len(pids)}"
        assert M.dtype == torch.uint8
        Xtr[d], Mtr[d] = X[:n_train], M[:n_train]
        if d in TARGETS:                                                  # test-tile Sentinel-2 images are not needed (and not used)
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
    iB, iB1, iB2 = idx[idx % 2 == 1], idx[idx % 4 == 1], idx[idx % 4 == 3]
    pos_B1 = (iB1 - 1) // 2                                              # position of each B1 patch inside B (B[k] = 2k + 1)
    assert torch.equal(iB[pos_B1], iB1)
    s_ep, c_ep = (1, 1) if args.smoke else (STUDENT_EPOCHS, CHAIN_EPOCHS)
    print(f"[*] device={dev} seeds={args.seeds} train {N}, B {len(iB)} / B1 {len(iB1)} / B2 {len(iB2)}; test " +
          ", ".join(f"{k} {len(v)}" for k, v in Xte[TARGETS[0]].items()) + f"; epochs student {s_ep}/{c_ep}; out={out}", flush=True)

    series = Series(args.ts_dir)
    idx_a = np.arange(0, n_train, 2)                                    # region A of the full run; the statistics file exists already, so it is read, not recomputed
    mean, std = channel_stats(series, REP, idx_a, os.path.join(args.teacher_dir, f"stats_{REP}.json"))
    assert len(mean) == REPS[REP][2], "statistics file does not match the representation"

    mpath = os.path.join(out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    R["_data"] = {"patches_per_tile": counts, "n_train": int(n_train), "soft_label_source": f"{args.teacher_dir}/seed{{s}}_{REP}.pth", "student_init": f"{args.old_dir}/seed{{s}}_teacher.pth"}
    save = lambda: json.dump(R, open(mpath, "w"), indent=1)
    save()

    for seed in args.seeds:
        S = R.setdefault(str(seed), {})
        for d in TARGETS + [S2]:
            S.setdefault(d, {})
        print(f"\n===== seed {seed} =====", flush=True)

        # ---- student initialisation: the old Sentinel-2 teacher of Round 8 (4 channels), adapted to each target sensor by AdaBN on the unlabeled training-tile images
        T_old = load_segmenter(os.path.join(args.old_dir, f"seed{seed}_teacher.pth"), dev)
        ad = {t: adabn(T_old, Xtr[t], dev) for t in TARGETS}

        # ---- soft labels: the time-series teacher on the Sentinel-2 series of B (images only)
        T_new = load_ts_teacher(os.path.join(args.teacher_dir, f"seed{seed}_{REP}.pth"), dev)
        t0 = time.time()
        P_B = predict_probs_ts(T_new, series, iB.numpy(), mean, std, dev)
        P_B1 = P_B[pos_B1]
        del T_new
        torch.cuda.empty_cache()
        log(f"  soft labels of the time-series teacher on region B: {tuple(P_B.shape)} in {time.time() - t0:.0f}s")

        def score(t, name, model, t1):
            S[t][name] = evaluate(model, Xte[t], Mte[t], dev)
            save()
            log(f"    {t:14s} {name:24s} " + " | ".join(f"{k} {v['mIoU']:6.2f}" for k, v in S[t][name].items()) + f"  ({time.time() - t1:.0f}s)")

        # ---- single hop: paired distillation and its shuffled control
        for t in TARGETS:
            XtB = Xtr[t][iB]
            if "paired_distill_ts" not in S[t]:
                t1 = time.time()
                st = train_student(ad[t], XtB, P_B, dev, seed, s_ep, log=log)
                score(t, "paired_distill_ts", st, t1)
                del st
                torch.cuda.empty_cache()
            if "shuffled_distill_ts" not in S[t]:
                t1 = time.time()
                perm = derangement(len(iB), 1000 + seed)
                assert not (perm == torch.arange(len(iB))).any()
                st = train_student(ad[t], XtB, P_B[perm], dev, seed, s_ep, log=log)
                score(t, "shuffled_distill_ts", st, t1)
                del st
                torch.cuda.empty_cache()

        # ---- chain: first hop (direct_B1_ts and the bridge students), then the second hop and its shuffled control
        hop1 = {}
        for t in TARGETS:
            path = os.path.join(out, f"seed{seed}_{t}_hop1_ts.pth")
            t1 = time.time()
            if os.path.exists(path):
                log(f"  [reuse] {path}")
                hop1[t] = load_segmenter(path, dev)
            else:
                hop1[t] = train_student(ad[t], Xtr[t][iB1], P_B1, dev, seed, c_ep, log=log)
                torch.save(hop1[t].state_dict(), path)
            if "direct_B1_ts" not in S[t]:
                score(t, "direct_B1_ts", hop1[t], t1)
        for t in TARGETS:
            b = BRIDGE[t]
            XtB2 = Xtr[t][iB2]
            P_bridge = predict_probs_half(hop1[b], Xtr[b][iB2], dev)            # bridge student (trained on the new soft labels) on the bridge images of B2
            if "chain_ts" not in S[t]:
                t1 = time.time()
                st = train_student(ad[t], XtB2, P_bridge, dev, seed, c_ep, log=log)
                score(t, "chain_ts", st, t1)
                del st
                torch.cuda.empty_cache()
            if "chain_shuffled_hop2_ts" not in S[t]:
                t1 = time.time()
                perm = derangement(len(iB2), 2000 + seed)
                assert not (perm == torch.arange(len(iB2))).any()
                st = train_student(ad[t], XtB2, P_bridge[perm], dev, seed, c_ep, log=log)
                score(t, "chain_shuffled_hop2_ts", st, t1)
                del st
                torch.cuda.empty_cache()
            del P_bridge
            log(f"  seed {seed} {t}: " + " | ".join(f"{k} {v['pooled']['mIoU']:.2f}" for k, v in S[t].items()))

        # ---- diagnostic only (feeds nothing): how good are the two teachers' labels on region B? The only use of region-B labels; all rows of this seed are saved above.
        if "labels_on_B" not in S[S2]:
            MB = Mtr[S2][iB].long()
            S[S2]["labels_on_B"] = {"old_teacher": seg_metrics(predict_labels(T_old, Xtr[S2][iB], dev), MB),
                                    "ts_teacher": seg_metrics(P_B.argmax(1), MB)}
            save()
        log("  teacher labels on region B (diagnostic): " + ", ".join(f"{k} mIoU {v['mIoU']:.2f} acc {v['acc']:.2f}" for k, v in S[S2]["labels_on_B"].items()))
        del T_old, ad, hop1, P_B, P_B1
        torch.cuda.empty_cache()
    print("\n[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
