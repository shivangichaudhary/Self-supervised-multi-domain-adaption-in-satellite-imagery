"""Sentinel-2 time-series representations of PASTIS-HD for Round 9 (the teacher study), written to the SSD as int16 arrays.

Pre-registered in results/objective4_teacher_ts/PREREGISTRATION.md. For every patch (same 2,433 patches and sorted-ID order as Round 8) the 43 raw
acquisitions (10 bands, int16 reflectance x 10,000, not cloud-filtered) are reduced, per pixel and band, to the **median** over the acquisitions of
  * `season10`: the window 2019-05-15 .. 2019-07-15 (the window of the existing composites), all 10 bands            -> (N, 10, 128, 128)
  * `bins8`:    8 equal-duration time bins over 2018-09-17 .. 2019-10-27 (405 days), all 10 bands                   -> (N, 8, 10, 128, 128)
  * `bins4`:    4 such bins                                                                                      -> (N, 4, 10, 128, 128)
A bin without acquisition is filled with the nearest non-empty bin (counted and reported). Band order: B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12,
so the old 4-channel input (R, G, B, NIR) is bands [2, 1, 0, 6].

    python data/convert_pastis_s2_series.py            # about 20 to 30 minutes (reads about 34 GB from the hard disk), resumable
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

import numpy as np

START = dt.date(2018, 9, 17)
SPAN_DAYS = 405                       # 2018-09-17 .. 2019-10-27: the earliest and latest acquisition over all 2,433 patches (43, 61, 46 and 38 dates per patch on the four tiles)
WINDOW = (20190515, 20190715)


def to_date(v):
    s = str(v)
    return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def bin_of(date_int, k):
    off = (to_date(date_int) - START).days
    return min(max(int(off / (SPAN_DAYS / k)), 0), k - 1)


def medians(x, groups):
    """x: (T, 10, H, W) int16; groups: list of lists of time indices (never empty) -> (len(groups), 10, H, W) int16."""
    out = np.empty((len(groups),) + x.shape[1:], dtype=np.int16)
    for g, idx in enumerate(groups):
        out[g] = np.rint(np.median(x[idx].astype(np.float32), axis=0)).astype(np.int16)
    return out


def groups_for(dates, k):
    """Time indices per bin; an empty bin takes the nearest non-empty one. Returns (groups, number of filled bins, counts per bin)."""
    g = [[] for _ in range(k)]
    for t, d in enumerate(dates):
        g[bin_of(d, k)].append(t)
    counts = [len(v) for v in g]
    filled = 0
    for b in range(k):
        if not g[b]:
            nearest = min((c for c in range(k) if counts[c] > 0), key=lambda c: abs(c - b))
            g[b] = list(g[nearest])
            filled += 1
    return g, filled, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pastis", default="data/PASTIS-HD")
    ap.add_argument("--season_json", default="data/france_dataset_season_full/season.json")
    ap.add_argument("--out", default=os.path.join(os.path.expanduser("~"), "fyp_cache", "ts"))
    args = ap.parse_args()

    pids = json.load(open(args.season_json))["pids"]
    n = len(pids)
    meta = {str(f["properties"]["ID_PATCH"]): f["properties"] for f in json.load(open(os.path.join(args.pastis, "metadata.geojson")))["features"]}
    os.makedirs(args.out, exist_ok=True)
    shapes = {"season10": (n, 10, 128, 128), "bins8": (n, 8, 10, 128, 128), "bins4": (n, 4, 10, 128, 128)}
    prog_path = os.path.join(args.out, "progress.json")
    done = json.load(open(prog_path))["done"] if os.path.exists(prog_path) else 0
    arrs = {}
    for name, shp in shapes.items():
        p = os.path.join(args.out, name + ".npy")
        arrs[name] = np.lib.format.open_memmap(p, mode="r+" if (done > 0 and os.path.exists(p)) else "w+", dtype=np.int16, shape=shp)
    stats = {"bins8_counts": [], "bins4_counts": [], "window_counts": [], "filled8": 0, "filled4": 0}
    print(f"[*] {n} patches, resuming at {done}, writing to {args.out}", flush=True)
    for i in range(done, n):
        pid = pids[i]
        x = np.load(os.path.join(args.pastis, "DATA_S2", f"S2_{pid}.npy"))
        dates = [v for k, v in sorted(meta[pid]["dates-S2"].items(), key=lambda kv: int(kv[0]))]
        assert x.shape[1] == 10 and len(dates) == x.shape[0], (pid, x.shape, len(dates))
        win = [t for t, d in enumerate(dates) if WINDOW[0] <= d <= WINDOW[1]]
        assert win, pid
        arrs["season10"][i] = medians(x, [win])[0]
        g8, f8, c8 = groups_for(dates, 8)
        g4, f4, c4 = groups_for(dates, 4)
        arrs["bins8"][i] = medians(x, g8)
        arrs["bins4"][i] = medians(x, g4)
        stats["bins8_counts"].append(c8); stats["bins4_counts"].append(c4); stats["window_counts"].append(len(win))
        stats["filled8"] += f8; stats["filled4"] += f4
        if (i + 1) % 100 == 0 or i + 1 == n:
            for a in arrs.values():
                a.flush()
            json.dump({"done": i + 1}, open(prog_path, "w"))
            print(f"  {i + 1}/{n}", flush=True)
    if done < n or not os.path.exists(os.path.join(args.out, "ts.json")):
        c8, c4, wc = np.array(stats["bins8_counts"]), np.array(stats["bins4_counts"]), np.array(stats["window_counts"])
        summ = {"patches": n, "span": [str(START), "2019-10-27"], "window": list(WINDOW), "bands": ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
                "bins8_acquisitions_per_bin_min_med_max": [int(c8.min()), int(np.median(c8)), int(c8.max())],
                "bins4_acquisitions_per_bin_min_med_max": [int(c4.min()), int(np.median(c4)), int(c4.max())],
                "window_acquisitions_min_med_max": [int(wc.min()), int(np.median(wc)), int(wc.max())],
                "filled_empty_bins_8": stats["filled8"], "filled_empty_bins_4": stats["filled4"], "note": "counts cover the patches converted in this process"}
        json.dump(summ, open(os.path.join(args.out, "ts.json"), "w"), indent=1)
        print(json.dumps(summ, indent=1), flush=True)
    open(os.path.join(args.out, "READY"), "w").write("ok")
    print("[OK] done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
