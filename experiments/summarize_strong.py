"""Writes results/objective4_strong/summary.md from dev.json (stage A) and metrics.json (stage B) of round 5
(pre-registered in results/objective4_strong/PREREGISTRATION.md). Nothing is recomputed: every number comes from the saved metrics.

    python experiments/summarize_strong.py
"""
import json
import os

import numpy as np
from scipy import stats

OUT = "results/objective4_strong"
OLD = "results/objective4_adapt/metrics.json"          # original segmenter, 5 seeds
OLD3 = "results/objective4_extra/metrics.json"         # original segmenter, 3 seeds (generator test-time rows)
TARGETS = [("spot6", "SPOT"), ("sentinel1_sar", "SAR")]
ROWS = ["source_only", "meanstd", "adabn", "adabn_im_lr3e-04", "gen_test_time", "gen_season_test_time"]
H2 = ["adabn_im_lr3e-04", "gen_test_time", "gen_season_test_time"]


def ms(a):
    return f"{a.mean():.2f} ± {a.std(ddof=1):.2f}" if len(a) > 1 else (f"{a.mean():.2f}" if len(a) else "n/a")


def paired(d, level=0.90):
    n = len(d)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def welch(a, b, level=0.90):
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(0.5 + level / 2, df) * se
    m = float(a.mean() - b.mean())
    return m, m - float(half), m + float(half), float(df)


def fmt(m, lo, hi):
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    L = ["# Objective 4, round 5: a stronger source segmenter", "",
         "Pre-registered in `PREREGISTRATION.md`. mIoU in %, 300 held-out patches per sensor; nothing was selected on held-out scores.", ""]
    dpath = os.path.join(OUT, "dev.json")
    dj = json.load(open(dpath)) if os.path.exists(dpath) else None
    if dj:
        L += [f"## Stage A: source-only development (seed {dj['seed']}, {dj['n_train']} training / {dj['n_val']} validation Sentinel-2 patches)", "",
              "| Candidate | Parameters (M) | Training time (s) | Validation mIoU | Validation accuracy |", "|---|---|---|---|---|"]
        for n, r in dj["candidates"].items():
            L.append(f"| {n}{' (reference)' if n == dj.get('reference') else ''} | {r['params_M']} | {r['seconds']} | {r['mIoU']:.2f} | {r['acc']:.2f} |")
        if "chosen" in dj:
            L += ["", f"Rule: the best candidate must beat the reference by {dj['margin']} mIoU points. Best other candidate: "
                  f"`{dj['best_non_reference']}`. " + (f"Chosen: `{dj['chosen']['name']}`." if dj["chosen"] else "No candidate qualifies, so stage B is not run."), ""]
    mpath = os.path.join(OUT, "metrics.json")
    if not os.path.exists(mpath):
        open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
        print("[*] wrote summary (stage A only)")
        return
    R = json.load(open(mpath))
    chosen = R.pop("chosen")
    seeds = sorted(s for s in R if s.isdigit())
    old = {s: v for s, v in json.load(open(OLD)).items() if s.isdigit()}
    old3 = {s: v for s, v in json.load(open(OLD3)).items() if s.isdigit()}
    new = lambda t, k: np.array([R[s][t][k]["mIoU"] for s in seeds if k in R[s][t]])
    oldv = lambda t, k: np.array([old[s][t][k]["mIoU"] for s in sorted(old, key=int) if k in old[s][t]]) if k != "gen_test_time" else \
        np.array([old3[s][t][k]["mIoU"] for s in sorted(old3, key=int) if k in old3[s][t]])
    L += [f"## Stage B: `{chosen['name']}` ({len(seeds)} seeds: {', '.join(seeds)})", "",
          "Mean ± sample SD over seeds. 'Original' = the original segmenter of rounds 1 to 4 (5 seeds; the generator row has seeds 0 to 2 only).", "",
          "| Row | SPOT, this segmenter | SPOT, original | SAR, this segmenter | SAR, original |", "|---|---|---|---|---|"]
    for k in ROWS:
        L.append(f"| {k} | " + " | ".join(f"{ms(new(t, k))} | {ms(oldv(t, k)) if k in old[next(iter(old))][t] or k == 'gen_test_time' else 'n/a'}" for t, _ in TARGETS) + " |")
    s2n = np.array([R[s]["sentinel2"]["source_only"]["mIoU"] for s in seeds])
    s2o = np.array([old[s]["sentinel2"]["source_only"]["mIoU"] for s in sorted(old, key=int)])
    L += ["", f"Sentinel-2 in-domain mIoU: this segmenter {ms(s2n)}, original {ms(s2o)}.", ""]

    L += ["## H1 (primary): this segmenter's AdaBN minus the original segmenter's AdaBN", "",
          "90% Welch t-interval over seeds (independent models). H1 needs the interval entirely above zero on both sensors.", "",
          "| Row | SPOT | SAR |", "|---|---|---|"]
    for k in ("adabn", "source_only", "meanstd", "adabn_im_lr3e-04"):
        cells = []
        for t, _ in TARGETS:
            m, lo, hi, df = welch(new(t, k), oldv(t, k))
            cells.append(fmt(m, lo, hi) + f" (df {df:.1f})")
        L.append(f"| {k}{' (H1)' if k == 'adabn' else ' (descriptive)'} | " + " | ".join(cells) + " |")
    L.append("")
    L += ["## H2 (secondary): rows minus this segmenter's `adabn`", "",
          "Seed-paired 90% t-interval (df 4), seeds with a positive difference. Rule: excludes zero in favour on one sensor, the other not clearly worse.", "",
          "| Row | SPOT | SAR |", "|---|---|---|"]
    for k in H2 + ["meanstd", "source_only"]:
        cells = []
        for t, _ in TARGETS:
            d = new(t, k) - new(t, "adabn")
            m, lo, hi = paired(d)
            cells.append(f"{fmt(m, lo, hi)}, {int((d > 0).sum())} of {len(d)}")
        L.append(f"| {k}{' (H2)' if k in H2 else ' (descriptive)'} | " + " | ".join(cells) + " |")
    L += ["", "## Gain of AdaBN over no adaptation (`adabn` minus `source_only`), same model, paired", "",
          "| Segmenter | SPOT | SAR |", "|---|---|---|"]
    for lab, g in (("this segmenter", new), ("original", oldv)):
        cells = []
        for t, _ in TARGETS:
            d = g(t, "adabn") - g(t, "source_only")
            m, lo, hi = paired(d)
            cells.append(fmt(m, lo, hi))
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["", "Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). Two H1 and six H2 "
          "comparisons are made with no multiplicity correction, so an interval that only just excludes zero is suggestive, not established."]
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("[*] wrote", os.path.join(OUT, "summary.md"))


if __name__ == "__main__":
    main()
