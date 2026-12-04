"""Writes results/objective4_ts_students/summary.md from results/objective4_ts_students/metrics.json (new rows, experiments/objective4_ts_students.py) and
results/objective4_tiles/metrics.json (Round 8 reference rows, read and not recomputed). Pre-registered in results/objective4_ts_students/PREREGISTRATION.md.
Every row as mean +- sample SD over the seeds on each test tile and pooled, seed-paired differences with 90% t-intervals (df = seeds - 1), and the rules V1, V2, V3, V3b applied mechanically.

A cell is one sensor on one test tile (four cells per comparison). A hypothesis HOLDS when every interval of all its comparisons is entirely above zero in all four cells;
it HOLDS ON ONE TILE ONLY when that is true on both sensors for exactly one tile; otherwise it does not hold.

    python experiments/summarize_ts_students.py [--dir results/objective4_ts_students] [--ref results/objective4_tiles]
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

TARGETS = [("spot6", "SPOT"), ("sentinel1_sar", "SAR")]
TILES = ["T31TFM", "T32ULU"]
CELLS = [(t, tile) for tile in TILES for t, _ in TARGETS]
NEW = ["paired_distill_ts", "shuffled_distill_ts", "direct_B1_ts", "chain_ts", "chain_shuffled_hop2_ts"]
REF = ["adabn", "unpaired_selftrain", "paired_distill", "shuffled_distill", "direct_B1", "selftrain_B2", "chain", "chain_shuffled_hop2", "target_supervised_B"]
HYP = [("V1 (primary): the better teacher lifts paired distillation", [("paired_distill_ts", "paired_distill")]),
       ("V2 (primary): the better teacher lifts the chain", [("chain_ts", "chain")]),
       ("V3 (secondary): shuffled pairs remove the gain of the new paired distillation", [("paired_distill_ts", "shuffled_distill_ts")]),
       ("V3b (secondary): shuffled second hop removes the gain of the new chain", [("chain_ts", "chain_shuffled_hop2_ts")])]
DESCRIPTIVE = [("paired_distill_ts", "adabn"), ("chain_ts", "adabn"), ("direct_B1_ts", "adabn"), ("direct_B1_ts", "direct_B1"), ("shuffled_distill_ts", "adabn"),
               ("chain_shuffled_hop2_ts", "adabn")]


def paired(d, level=0.90):
    n = len(d)
    if n < 2:
        return float(d.mean()), float("nan"), float("nan")
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/objective4_ts_students")
    ap.add_argument("--ref", default="results/objective4_tiles")
    args = ap.parse_args()
    N = json.load(open(os.path.join(args.dir, "metrics.json")))
    O = json.load(open(os.path.join(args.ref, "metrics.json")))
    new = {s: v for s, v in N.items() if s.isdigit()}
    old = {s: v for s, v in O.items() if s.isdigit()}
    seeds = sorted(new, key=int)

    def src(row):
        return new if row in NEW else old

    def has(s, t, row, where="pooled"):
        return row in src(row).get(s, {}).get(t, {}) and where in src(row)[s][t][row]

    def vals(t, row, where, key="mIoU", ss=None):
        return np.array([src(row)[s][t][row][where][key] for s in (ss or seeds) if has(s, t, row, where)])

    f = lambda a: f"{a.mean():.2f} ± {a.std(ddof=1):.2f}" if len(a) > 1 else (f"{a.mean():.2f}" if len(a) else "n/a")
    L = ["# Round 10: SPOT and SAR students with soft labels from the time-series teacher", "",
         f"Pre-registered in `PREREGISTRATION.md`. Same split, students, recipes and seeds as Round 8 ({len(seeds)} seeds: {', '.join(seeds)}); only the soft labels change (Round 9 `t8x10` teacher on the "
         "Sentinel-2 series of region B); the student initialisation is still the old four-channel teacher. mIoU in %, mean ± sample SD over seeds. Rows marked `_ts` are new; the other rows are "
         "read from Round 8 (`results/objective4_tiles/metrics.json`, same code and checkpoints, another process). Nothing was selected on test scores.", ""]

    for where in TILES + ["pooled"]:
        L += [f"## Rows on {where}" + (" (both test tiles together, descriptive)" if where == "pooled" else ""), "", "| Row | SPOT | SAR |", "|---|---|---|"]
        for row in REF + NEW:
            tag = "" if row in NEW else " (Round 8)"
            L.append(f"| {'**' + row + '**' if row in NEW else row}{tag} | " + " | ".join(f(vals(t, row, where)) for t, _ in TARGETS) + " |")
        L.append("")

    results = {}

    def diff(a, b, t, tile):
        sa = [s for s in seeds if has(s, t, a, tile) and has(s, t, b, tile)]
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
        for p in pairs:
            if p not in seen:
                seen.append(p)
    for a, b in seen + DESCRIPTIVE:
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
    L += ["", "Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). The comparisons are not corrected for multiplicity; the intervals vary the training "
          "randomness only (the split is fixed) and say nothing about tiles in general: there are two test tiles. If a difference is negative in every cell, the better teacher made the students worse.", ""]

    ss = [s for s in seeds if int(s) in (0, 1, 2) and all("target_supervised_B" in old.get(s, {}).get(t, {}) for t, _ in TARGETS)]
    if ss:
        L += [f"## Descriptive: share of the supervised reference reached (seeds {', '.join(ss)}; `target_supervised_B` of Round 8, 577 target labels)", "",
              "| Row | " + " | ".join(cell_name(t, tile) for t, tile in CELLS) + " |", "|---|" + "---|" * len(CELLS)]
        for row in ("adabn", "paired_distill", "paired_distill_ts", "chain", "chain_ts"):
            cells = []
            for t, tile in CELLS:
                num, den = vals(t, row, tile, ss=[s for s in ss if has(s, t, row, tile)]), vals(t, "target_supervised_B", tile, ss=ss)
                cells.append("n/a" if not len(num) or not len(den) or den.mean() == 0 else f"{100 * num.mean() / den.mean():.0f}% ({num.mean():.2f} of {den.mean():.2f})")
            L.append(f"| {row} | " + " | ".join(cells) + " |")
        L.append("")

    diag = {s: new[s].get("sentinel2", {}).get("labels_on_B") for s in seeds}
    diag = {s: v for s, v in diag.items() if v}
    if diag:
        arr = lambda who, key: np.array([diag[s][who][key] for s in diag])
        L += ["## Diagnostic (feeds nothing): the teachers' labels on the Sentinel-2 images of region B, scored against the region-B labels", "",
              "Region B is interleaved with the labeled region A inside the training tiles, so this is in-tile quality, the quality of what the students train on. Mean ± SD over seeds.", "",
              "| Teacher | mIoU | overall accuracy |", "|---|---|---|",
              f"| old four-channel teacher (Round 8; the student initialisation) | {f(arr('old_teacher', 'mIoU'))} | {f(arr('old_teacher', 'acc'))} |",
              f"| time-series teacher `t8x10` (the new soft labels) | {f(arr('ts_teacher', 'mIoU'))} | {f(arr('ts_teacher', 'acc'))} |", ""]
    with open(os.path.join(args.dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("[*] wrote", os.path.join(args.dir, "summary.md"))


if __name__ == "__main__":
    main()
