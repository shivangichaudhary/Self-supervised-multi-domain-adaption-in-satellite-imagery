"""Writes results/objective3_chain/summary.md from results/objective3_chain/metrics.json (experiments/objective3_chain.py, pre-registered in
results/objective3_chain/PREREGISTRATION.md): every row as mean +- sample SD over the seeds, and the seed-paired differences of the pre-registered
comparisons (90% t-interval, df = seeds - 1). Nothing is recomputed.

    python experiments/summarize_chain.py [--dir results/objective3_chain]
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

TARGETS = [("spot6", "SPOT"), ("sentinel1_sar", "SAR")]
BRIDGE = {"spot6": "SAR", "sentinel1_sar": "SPOT"}
ROWS = ["adabn", "selftrain_B2", "direct_B1", "chain"]
ROUND6 = "results/objective4_paired/metrics.json"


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
    ap.add_argument("--dir", default="results/objective3_chain")
    args = ap.parse_args()
    R = {s: v for s, v in json.load(open(os.path.join(args.dir, "metrics.json"))).items() if s.isdigit()}
    seeds = sorted(R, key=int)
    f = lambda a: f"{a.mean():.2f} ± {a.std(ddof=1):.2f}" if len(a) > 1 else (f"{a.mean():.2f}" if len(a) else "n/a")
    L = ["# Objective 3, round 7: chained paired distillation to a sensor pair never used together", "",
         f"Pre-registered in `PREREGISTRATION.md`. Growing-season data, round-6 Sentinel-2 teachers (600 labeled patches, region A), two hops of "
         f"300 unlabeled co-registered pairs each (regions B1 and B2, labels never used), 300 held-out patches per sensor, seeds {', '.join(seeds)} "
         f"(n = {len(seeds)}), mIoU in %, mean ± sample SD over seeds. Nothing was selected on held-out scores.", "",
         "`chain` never pairs the target with the labeled sensor (Sentinel-2): the target is paired only with the bridge sensor "
         "(SPOT for the SAR target, SAR for the SPOT target).", "",
         "| Row | SPOT (bridge SAR) | SAR (bridge SPOT) |", "|---|---|---|"]
    for row in ROWS:
        L.append(f"| {row} | " + " | ".join(f(vals(R, t, row)) for t, _ in TARGETS) + " |")
    L.append("")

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
          "H1 needs the first row's interval entirely above zero on both targets; H2 the second row's.",
          [("chain", "adabn"), ("chain", "selftrain_B2")])
    table("Descriptive comparisons", "Same format; no success rule.",
          [("chain", "direct_B1"), ("direct_B1", "adabn"), ("selftrain_B2", "adabn")])
    if os.path.exists(ROUND6):
        r6 = {s: v for s, v in json.load(open(ROUND6)).items() if s.isdigit()}
        teacher = np.array([r6[s]["sentinel2"]["teacher"]["mIoU"] for s in seeds if s in r6])
        L += ["For context only (round 6, one hop with 600 pairs of (Sentinel-2, target); same teachers): `paired_distill` "
              + " / ".join(f"{np.mean([r6[s][t]['paired_distill']['mIoU'] for s in seeds if s in r6]):.2f}" for t, _ in TARGETS)
              + f" mIoU (SPOT / SAR); teacher Sentinel-2 in-domain mIoU {f(teacher)}.", ""]
    L += ["Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). Two primary and two control "
          "comparisons are made with no multiplicity correction, so an interval that only just excludes zero is suggestive, not established. "
          "A gain of `chain` is a statement about label-space transfer through a bridge sensor with unlabeled co-registered pairs; it does not "
          "involve the generator."]
    with open(os.path.join(args.dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("[*] wrote", os.path.join(args.dir, "summary.md"))


if __name__ == "__main__":
    main()
