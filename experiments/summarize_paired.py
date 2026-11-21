"""Writes results/objective4_paired/summary.md from results/objective4_paired/metrics.json (experiments/objective4_paired.py,
pre-registered in results/objective4_paired/PREREGISTRATION.md): every row as mean +- sample SD over the seeds, and the seed-paired
differences of the pre-registered comparisons (90% t-interval, df = seeds - 1). Nothing is recomputed.

    python experiments/summarize_paired.py [--dir results/objective4_paired]
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

TARGETS = [("spot6", "SPOT"), ("sentinel1_sar", "SAR")]
ROWS = ["source_only", "meanstd", "adabn", "gen_test_time", "unpaired_selftrain", "paired_distill", "paired_distill_ep60", "target_supervised_B"]
ROUND4 = "results/objective4_adapt/metrics.json"


def vals(R, t, row, seeds=None):
    return np.array([R[s][t][row]["mIoU"] for s in (seeds or sorted(R, key=int)) if row in R[s][t]])


def paired(d, level=0.90):
    n = len(d)
    if n < 2:
        return float(d.mean()), float("nan"), float("nan")
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/objective4_paired")
    args = ap.parse_args()
    R = {s: v for s, v in json.load(open(os.path.join(args.dir, "metrics.json"))).items() if s.isdigit()}
    seeds = sorted(R, key=int)
    f = lambda a: f"{a.mean():.2f} ± {a.std(ddof=1):.2f}" if len(a) > 1 else (f"{a.mean():.2f}" if len(a) else "n/a")
    L = ["# Objective 4, round 6: paired cross-sensor distillation", "",
         f"Pre-registered in `PREREGISTRATION.md`. Growing-season data, 600 labeled Sentinel-2 patches (region A), 600 unlabeled co-registered pairs "
         f"(region B, labels never used), 300 held-out patches per sensor, seeds {', '.join(seeds)} (n = {len(seeds)}), mIoU in %, mean ± sample SD "
         "over seeds. Nothing was selected on held-out scores.", "",
         "| Row | SPOT | SAR |", "|---|---|---|"]
    for row in ROWS:
        L.append(f"| {row} | " + " | ".join(f(vals(R, t, row)) for t, _ in TARGETS) + " |")
    teacher = np.array([R[s]["sentinel2"]["teacher"]["mIoU"] for s in seeds if "teacher" in R[s]["sentinel2"]])
    L += ["", f"Teacher (600 labeled Sentinel-2 patches) Sentinel-2 in-domain mIoU: {f(teacher)}.", ""]

    def table(title, note, pairs):
        L.extend([f"## {title}", "", note, "", "| Comparison | SPOT | SAR |", "|---|---|---|"])
        for a, b in pairs:
            cells = []
            for t, _ in TARGETS:
                sa = [s for s in seeds if a in R[s][t] and b in R[s][t]]
                if not sa:
                    cells.append("n/a")
                    continue
                d = vals(R, t, a, sa) - vals(R, t, b, sa)
                m, lo, hi = paired(d)
                cells.append(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}], {int((d > 0).sum())} of {len(sa)}")
            L.append(f"| `{a}` minus `{b}` | " + " | ".join(cells) + " |")
        L.append("")

    table("H1 (primary) and H2 (control)", "Seed-paired difference, mean [90% t-interval over seeds], seeds with a positive difference. "
          "H1 needs the first row's interval entirely above zero on both sensors; H2 the second row's.",
          [("paired_distill", "adabn"), ("paired_distill", "unpaired_selftrain")])
    table("Descriptive comparisons", "Same format; no success rule.",
          [("paired_distill_ep60", "adabn"), ("paired_distill_ep60", "paired_distill"), ("unpaired_selftrain", "adabn"), ("paired_distill", "meanstd"),
           ("paired_distill", "source_only"), ("adabn", "source_only"), ("gen_test_time", "adabn")])
    sup = [s for s in seeds if all("target_supervised_B" in R[s][t] and "paired_distill" in R[s][t] for t, _ in TARGETS)]
    if sup:
        L += [f"## Share of the target-supervised reference reached (seeds {', '.join(sup)})", "",
              "`target_supervised_B` trains on the target images and labels of region B (600 labels): the ceiling at this budget.", "",
              "| Row | SPOT | SAR |", "|---|---|---|"]
        for row in ("adabn", "paired_distill"):
            cells = [f"{vals(R, t, row, sup).mean():.2f} of {vals(R, t, 'target_supervised_B', sup).mean():.2f} "
                     f"({100 * vals(R, t, row, sup).mean() / vals(R, t, 'target_supervised_B', sup).mean():.0f}%)" for t, _ in TARGETS]
            L.append(f"| {row} | " + " | ".join(cells) + " |")
        L.append("")
    if os.path.exists(ROUND4):
        r4 = {s: v for s, v in json.load(open(ROUND4)).items() if s.isdigit()}
        L += ["For context only (different label budget, 1,200 labeled patches, rounds 1 to 5): AdaBN "
              + " / ".join(f"{np.mean([r4[s][t]['adabn']['mIoU'] for s in r4]):.2f}" for t, _ in TARGETS) + " mIoU (SPOT / SAR), 5 seeds.", ""]
    L += ["Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). Two primary and two control "
          "comparisons are made with no multiplicity correction, so an interval that only just excludes zero is suggestive, not established. "
          "A gain of `paired_distill` is a statement about the semi-paired setting (co-registered unlabeled pairs), which unpaired methods do not use."]
    with open(os.path.join(args.dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("[*] wrote", os.path.join(args.dir, "summary.md"))


if __name__ == "__main__":
    main()
