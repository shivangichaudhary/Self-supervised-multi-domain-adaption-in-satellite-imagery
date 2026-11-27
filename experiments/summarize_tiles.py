"""Writes results/objective4_tiles/summary.md from results/objective4_tiles/metrics.json (experiments/objective4_tiles.py, pre-registered in
results/objective4_tiles/PREREGISTRATION.md). Every row as mean +- sample SD over the seeds on each test tile and pooled, seed-paired differences
with 90% t-intervals (df = seeds - 1), and the pre-registered rules (T1, T2, T3, T3b, T4) applied mechanically.

A cell is one sensor on one test tile (four cells per comparison). A hypothesis HOLDS when every interval of all its comparisons is entirely above
zero in all four cells; it HOLDS ON ONE TILE ONLY when that is true on both sensors for exactly one tile; otherwise it does not hold.

    python experiments/summarize_tiles.py [--dir results/objective4_tiles]
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

TARGETS = [("spot6", "SPOT"), ("sentinel1_sar", "SAR")]
TILES = ["T31TFM", "T32ULU"]
CELLS = [(t, tile) for tile in TILES for t, _ in TARGETS]
TRANS = ["translate_L1", "translate_L1_adabn", "translate_adv", "translate_adv_adabn"]
ROWS = ["source_only", "meanstd", "adabn", "unpaired_selftrain", "paired_distill", "shuffled_distill", "direct_B1", "selftrain_B2", "chain",
        "chain_shuffled_hop2"] + TRANS + ["target_supervised_B"]
EARLIER = {("paired_distill", "adabn"): {"spot6": 4.52, "sentinel1_sar": 10.46}, ("chain", "adabn"): {"spot6": 2.70, "sentinel1_sar": 6.82}}
HYP = [("T1 (primary): paired distillation beats AdaBN", [("paired_distill", "adabn")]),
       ("T2 (primary): the chain beats AdaBN", [("chain", "adabn")]),
       ("T3 (secondary): shuffled pairs remove the gain of paired distillation", [("paired_distill", "shuffled_distill")]),
       ("T3b (secondary): shuffled second hop removes the gain of the chain", [("chain", "chain_shuffled_hop2")]),
       ("T4 (secondary): paired distillation beats all four paired-translation rows", [("paired_distill", r) for r in TRANS])]


def paired(d, level=0.90):
    n = len(d)
    if n < 2:
        return float(d.mean()), float("nan"), float("nan")
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/objective4_tiles")
    args = ap.parse_args()
    J = json.load(open(os.path.join(args.dir, "metrics.json")))
    data = J.get("_data", {})
    A = {s: v for s, v in J.items() if s.isdigit()}
    seeds = sorted(A, key=int)

    def vals(t, row, where, key="mIoU", ss=None):
        return np.array([A[s][t][row][where][key] for s in (ss or seeds) if row in A[s][t] and where in A[s][t][row] and key in A[s][t][row][where]])

    f = lambda a: f"{a.mean():.2f} ± {a.std(ddof=1):.2f}" if len(a) > 1 else (f"{a.mean():.2f}" if len(a) else "n/a")
    L = ["# Round 8: tile-disjoint evaluation of the paired rounds", "",
         f"Pre-registered in `PREREGISTRATION.md`. Training tiles T30UXV + T31TFJ ({data.get('n_train', '?')} patches); test tiles T31TFM and T32ULU, never seen in "
         f"training; seeds {', '.join(seeds)} (n = {len(seeds)}); mIoU in %, mean ± sample SD over seeds. Nothing was selected on test scores.", ""]
    if data:
        L += ["Patches per tile: " + ", ".join(f"{k} {v}" for k, v in data["patches_per_tile"].items()) + ".",
              "Acquisitions inside the 15 May to 15 July 2019 window (minimum / median / maximum): " +
              "; ".join(f"{k} S2 {'/'.join(map(str, v['s2_dates_min_med_max']))}, S1A {'/'.join(map(str, v['s1a_dates_min_med_max']))}"
                        for k, v in data["window_acquisitions"].items()) + ".", ""]
    tmean = {tile: vals("sentinel2", "teacher", tile) for tile in TILES + ["pooled"]}
    L += ["Context: mIoU of the Sentinel-2 teacher (region A, no adaptation) on the Sentinel-2 images of each test tile: " +
          ", ".join(f"{tile} {f(a)}" for tile, a in tmean.items()) + ".", ""]

    for where in TILES + ["pooled"]:
        L += [f"## Rows on {where}" + (" (both test tiles together, descriptive)" if where == "pooled" else ""), "", "| Row | SPOT | SAR |", "|---|---|---|"]
        for row in ROWS:
            L.append(f"| {row} | " + " | ".join(f(vals(t, row, where)) for t, _ in TARGETS) + " |")
        L.append("")
    L += ["Translation quality, PSNR in dB against the real Sentinel-2 image of the test tile (mean ± SD over seeds):", "",
          "| Translator | " + " | ".join(f"{t} {tile}" for tile in TILES for t, _ in TARGETS) + " |", "|---|" + "---|" * len(CELLS)]
    for row in ("translate_L1", "translate_adv"):
        L.append(f"| {row} | " + " | ".join(f(vals(t, row, tile, "psnr")) for t, tile in CELLS) + " |")
    L.append("")

    results = {}

    def diff(a, b, t, tile):
        sa = [s for s in seeds if a in A[s][t] and b in A[s][t] and tile in A[s][t][a] and tile in A[s][t][b]]
        if not sa:
            return None
        d = vals(t, a, tile, ss=sa) - vals(t, b, tile, ss=sa)
        return paired(d) + (int((d > 0).sum()), len(sa))

    cell_name = lambda t, tile: f"{dict(TARGETS)[t]} {tile}"
    L += ["## Seed-paired differences", "",
          "Mean [90% t-interval over seeds], number of seeds with a positive difference. Four cells per comparison (sensor × test tile).", "",
          "| Comparison | " + " | ".join(cell_name(t, tile) for t, tile in CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    seen = []
    for _, pairs in HYP:
        for a, b in pairs:
            if (a, b) not in seen:
                seen.append((a, b))
    for a, b in seen + [(r, "adabn") for r in ("unpaired_selftrain", "selftrain_B2", "shuffled_distill", "chain_shuffled_hop2", "direct_B1", "meanstd") + tuple(TRANS)]:
        cells = []
        for t, tile in CELLS:
            r = diff(a, b, t, tile)
            results[(a, b, t, tile)] = r
            cells.append("n/a" if r is None else f"{r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}], {r[3]} of {r[4]}")
        L.append(f"| `{a}` minus `{b}` | " + " | ".join(cells) + " |")
    L.append("")

    def outcome(pairs):
        per_tile = {}
        for tile in TILES:
            rs = [results.get((a, b, t, tile)) for a, b in pairs for t, _ in TARGETS]
            if any(r is None or np.isnan(r[1]) for r in rs):
                return "not complete (needs at least two seeds per comparison)"
            per_tile[tile] = all(r[1] > 0 for r in rs)
        ok = [k for k, v in per_tile.items() if v]
        if len(ok) == len(TILES):
            return "HOLDS (all four cells entirely above zero)"
        if len(ok) == 1:
            return f"HOLDS ON ONE TILE ONLY ({ok[0]})"
        return "does not hold"

    L += ["## Pre-registered outcomes (applied mechanically to the intervals above)", ""]
    for title, pairs in HYP:
        L.append(f"* {title}: **{outcome(pairs)}**.")
    L += ["", "Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). The comparisons are not corrected for "
          "multiplicity; the intervals vary the training randomness only (the split is fixed) and say nothing about tiles in general: there are two test tiles.", ""]

    L += ["## Descriptive: size of the gain against the earlier rounds (300 T31TFM patches, a split that included 46 T31TFM training patches)", "",
          "| Comparison | Earlier SPOT | Earlier SAR | " + " | ".join(cell_name(t, tile) for t, tile in CELLS) + " |", "|---|---|---|" + "---|" * len(CELLS)]
    for (a, b), e in EARLIER.items():
        L.append(f"| `{a}` minus `{b}` | {e['spot6']:+.2f} | {e['sentinel1_sar']:+.2f} | " +
                 " | ".join("n/a" if results.get((a, b, t, tile)) is None else f"{results[(a, b, t, tile)][0]:+.2f}" for t, tile in CELLS) + " |")
    L.append("")

    ss = [s for s in seeds if int(s) in (0, 1, 2) and all("target_supervised_B" in A[s][t] for t, _ in TARGETS)]
    if ss:
        L += [f"## Descriptive: share of the supervised reference reached (seeds {', '.join(ss)}; `target_supervised_B` is trained on 577 target labels)", "",
              "| Row | " + " | ".join(cell_name(t, tile) for t, tile in CELLS) + " |", "|---|" + "---|" * len(CELLS)]
        for row in ("adabn", "paired_distill", "chain"):
            cells = []
            for t, tile in CELLS:
                num, den = vals(t, row, tile, ss=ss), vals(t, "target_supervised_B", tile, ss=ss)
                cells.append("n/a" if not len(num) or den.mean() == 0 else f"{100 * num.mean() / den.mean():.0f}% ({num.mean():.2f} of {den.mean():.2f})")
            L.append(f"| {row} | " + " | ".join(cells) + " |")
        L.append("")
    with open(os.path.join(args.dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("[*] wrote", os.path.join(args.dir, "summary.md"))


if __name__ == "__main__":
    main()
