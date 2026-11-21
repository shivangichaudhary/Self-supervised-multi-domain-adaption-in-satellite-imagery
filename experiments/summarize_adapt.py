"""Writes results/objective4_adapt/summary.md from results/objective4_adapt/metrics.json (experiments/objective4_adapt.py,
pre-registered in results/objective4_adapt/PREREGISTRATION.md): every row as mean +- sample SD over the seeds, and seed-paired
differences of the candidates to AdaBN and to mean/std matching with 90% t-intervals over the seeds. Nothing is recomputed.

    python experiments/summarize_adapt.py
"""
import json
import os

import numpy as np
from scipy import stats

OUT = "results/objective4_adapt"
TARGETS = [("spot6", "SPOT"), ("sentinel1_sar", "SAR")]
BASELINES = ["source_only", "meanstd", "adabn"]
CANDIDATES = ["aug_adabn", "adabn_im_lr3e-04", "aug_adabn_im_lr3e-04", "meanstd_adabn", "aug_meanstd_adabn"]
OTHERS = ["adabn_im_lr1e-03", "aug_raw", "aug_meanstd"]


def load():
    R = json.load(open(os.path.join(OUT, "metrics.json")))
    return {s: v for s, v in R.items() if s.isdigit()}


def vals(R, t, row):
    return np.array([R[s][t][row]["mIoU"] for s in sorted(R, key=int) if row in R[s][t]])


def interval(d, level=0.90):
    n = len(d)
    if n < 2:
        return float(d.mean()), float("nan"), float("nan")
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def main():
    R = load()
    seeds = sorted(R, key=int)
    f = lambda a: f"{a.mean():.2f} ± {a.std(ddof=1):.2f}" if len(a) > 1 else (f"{a.mean():.2f}" if len(a) else "n/a")
    L = ["# Objective 4, round 4: label-free adaptation against AdaBN", "",
         f"Pre-registered in `PREREGISTRATION.md`. Growing-season data, 300 held-out patches per sensor, seeds {', '.join(seeds)} "
         f"(n = {len(seeds)}), mIoU in %, mean ± sample SD over seeds. Only Sentinel-2 labels and unlabeled target training patches "
         "are used; nothing was selected on held-out scores.", "",
         "| Row | SPOT | SAR |", "|---|---|---|"]
    for row in BASELINES + CANDIDATES + OTHERS:
        L.append(f"| {row} | " + " | ".join(f(vals(R, t, row)) for t, _ in TARGETS) + " |")
    s2 = {k: np.array([R[s]["sentinel2"][k]["mIoU"] for s in seeds if k in R[s]["sentinel2"]]) for k in ("source_only", "aug")}
    L += ["", f"Sentinel-2 in-domain mIoU: source-only model {f(s2['source_only'])}, randomisation-trained model {f(s2['aug'])}.", ""]
    for ref in ("adabn", "meanstd"):
        L += [f"## Seed-paired difference to `{ref}` (mean [90% t-interval over seeds], seeds with a positive difference)", "",
              "| Candidate | SPOT | SAR |", "|---|---|---|"]
        for c in (["adabn"] if ref == "meanstd" else []) + CANDIDATES + OTHERS:   # AdaBN itself is listed against mean/std (descriptive)
            cells = []
            for t, _ in TARGETS:
                a, b = vals(R, t, c), vals(R, t, ref)
                n = min(len(a), len(b))
                if n == 0:
                    cells.append("n/a")
                    continue
                d = a[:n] - b[:n]
                m, lo, hi = interval(d)
                cells.append(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}], {int((d > 0).sum())} of {n}")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). "
          "Five candidates times two sensors are compared with no multiplicity correction, so an interval that only just excludes "
          "zero is suggestive, not established."]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("[*] wrote", os.path.join(OUT, "summary.md"))


if __name__ == "__main__":
    main()
