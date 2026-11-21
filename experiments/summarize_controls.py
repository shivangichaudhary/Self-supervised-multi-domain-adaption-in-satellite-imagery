"""Writes results/objective4_controls/summary.md from results/objective4_controls/metrics.json (experiments/objective4_controls.py, pre-registered in
results/objective4_controls/PREREGISTRATION.md). The comparison rows `adabn`, `gen_test_time`, `paired_distill` (round 6) and `chain` (round 7) are read
from their metrics files for the same seeds. Every row as mean +- sample SD over the seeds, seed-paired differences with 90% t-intervals (df = seeds - 1),
and the pre-registered rules (H3, H3b, H4) applied mechanically: an interval counts only if it lies entirely above zero.

    python experiments/summarize_controls.py [--dir results/objective4_controls]
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

TARGETS = [("spot6", "SPOT"), ("sentinel1_sar", "SAR")]
ROUND6 = "results/objective4_paired/metrics.json"
ROUND7 = "results/objective3_chain/metrics.json"
TRANS = ["translate_L1", "translate_L1_adabn", "translate_adv", "translate_adv_adabn"]
ROWS = ["adabn", "gen_test_time", "paired_distill", "shuffled_distill", "chain", "chain_shuffled_hop2"] + TRANS


def load(path):
    return {s: v for s, v in json.load(open(path)).items() if s.isdigit()} if os.path.exists(path) else {}


def paired(d, level=0.90):
    n = len(d)
    if n < 2:
        return float(d.mean()), float("nan"), float("nan")
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/objective4_controls")
    args = ap.parse_args()
    C, R6, R7 = load(os.path.join(args.dir, "metrics.json")), load(ROUND6), load(ROUND7)
    seeds = sorted(C, key=int)
    A = {}                                              # A[seed][target][row] = metrics dict
    for s in seeds:
        A[s] = {t: {} for t, _ in TARGETS}
        for t, _ in TARGETS:
            for row in ("adabn", "gen_test_time", "paired_distill"):
                if s in R6 and row in R6[s][t]:
                    A[s][t][row] = R6[s][t][row]
            if s in R7 and "chain" in R7[s][t]:
                A[s][t]["chain"] = R7[s][t]["chain"]
            A[s][t].update(C[s][t])

    def vals(t, row, key="mIoU", ss=None):
        return np.array([A[s][t][row][key] for s in (ss or seeds) if row in A[s][t] and key in A[s][t][row]])

    f = lambda a: f"{a.mean():.2f} ± {a.std(ddof=1):.2f}" if len(a) > 1 else (f"{a.mean():.2f}" if len(a) else "n/a")
    L = ["# Rounds 6 and 7, two controls: shuffled pairs and paired image translation", "",
         f"Pre-registered in `PREREGISTRATION.md`. Same data, split and teachers as rounds 6 and 7; seeds {', '.join(seeds)} (n = {len(seeds)}), mIoU in %, "
         "mean ± sample SD over seeds, 300 held-out patches. `adabn`, `gen_test_time`, `paired_distill` (round 6) and `chain` (round 7) are copied from "
         "their metrics files. Nothing was selected on held-out scores.", "",
         "| Row | SPOT | SAR |", "|---|---|---|"]
    for row in ROWS:
        L.append(f"| {row} | " + " | ".join(f(vals(t, row)) for t, _ in TARGETS) + " |")
    L += ["", "Translation quality, PSNR in dB against the real held-out Sentinel-2 image (mean ± SD over seeds):", "",
          "| Translator | SPOT | SAR |", "|---|---|---|"]
    for row in ("translate_L1", "translate_adv"):
        L.append(f"| {row} | " + " | ".join(f(vals(t, row, "psnr")) for t, _ in TARGETS) + " |")
    L.append("")

    results = {}

    def diff(a, b, t):
        sa = [s for s in seeds if a in A[s][t] and b in A[s][t]]
        if not sa:
            return None
        d = vals(t, a, ss=sa) - vals(t, b, ss=sa)
        return paired(d) + (int((d > 0).sum()), len(sa))

    def table(title, note, pairs):
        L.extend([f"## {title}", "", note, "", "| Comparison | SPOT | SAR |", "|---|---|---|"])
        for a, b in pairs:
            cells = []
            for t, _ in TARGETS:
                r = diff(a, b, t)
                results[(a, b, t)] = r
                cells.append("n/a" if r is None else f"{r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}], {r[3]} of {r[4]}")
            L.append(f"| `{a}` minus `{b}` | " + " | ".join(cells) + " |")
        L.append("")

    table("H3 (shuffled pairs, round 6) and H3b (shuffled second hop, round 7)",
          "Seed-paired difference, mean [90% t-interval over seeds], seeds with a positive difference. A rule holds when the interval is entirely above zero on both sensors.",
          [("paired_distill", "shuffled_distill"), ("chain", "chain_shuffled_hop2")])
    table("H4 (paired distillation against paired image translation)",
          "Same format. H4 requires all four rows to be entirely above zero on both sensors.",
          [("paired_distill", r) for r in TRANS])
    table("Descriptive comparisons", "Same format; no success rule.",
          [("shuffled_distill", "adabn"), ("chain_shuffled_hop2", "adabn")] + [(r, "adabn") for r in TRANS] + [(r, "gen_test_time") for r in TRANS])

    def holds(pairs):
        los = [results.get((a, b, t)) for a, b in pairs for t, _ in TARGETS]
        if any(r is None or np.isnan(r[1]) for r in los):
            return "not complete (needs at least two seeds per comparison)"
        ok = [r[1] > 0 for r in los]
        return "holds" if all(ok) else ("partly (%d of %d intervals above zero)" % (sum(ok), len(ok)) if any(ok) else "does not hold")

    L += ["## Pre-registered outcomes (applied mechanically to the intervals above)", "",
          f"* H3 (`paired_distill` beats `shuffled_distill` on both sensors): **{holds([('paired_distill', 'shuffled_distill')])}**.",
          f"* H3b (`chain` beats `chain_shuffled_hop2` on both targets): **{holds([('chain', 'chain_shuffled_hop2')])}**.",
          f"* H4 (`paired_distill` beats all four translation rows on both sensors): **{holds([('paired_distill', r) for r in TRANS])}**.", "",
          "Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). H3, H3b and the four H4 comparisons are not "
          "corrected for multiplicity. H4 says that these translators, trained as stated, do not match distillation; it does not rule out a larger or tuned translator."]
    with open(os.path.join(args.dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("[*] wrote", os.path.join(args.dir, "summary.md"))


if __name__ == "__main__":
    main()
