"""Writes results/objective4_teacher_ts/summary.md from dev.json and metrics.json (experiments/objective4_teacher_ts.py, pre-registered in
results/objective4_teacher_ts/PREREGISTRATION.md). Stage A: every candidate per seed, the selection rule. Stage B (if it ran): both models on each unseen tile and
pooled, seed-paired difference with a 90% t-interval (df = seeds - 1), the primary hypothesis H1 applied mechanically, per-class IoU.

    python experiments/summarize_teacher_ts.py [--dir results/objective4_teacher_ts]
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

TILES = ["T31TFM", "T32ULU"]
CANDIDATES = ["r4", "r10", "t8x4", "t8x10", "t4x10"]
DESC = {"r4": "R,G,B,NIR, one May-July composite (the current input; reference)", "r10": "10 bands, one May-July composite",
        "t8x4": "R,G,B,NIR, 8 time bins", "t8x10": "10 bands, 8 time bins", "t4x10": "10 bands, 4 time bins"}
ROUND8_TEACHER = {"T31TFM": "13.29 ± 0.42", "T32ULU": "11.59 ± 0.48"}


def paired(d, level=0.90):
    n = len(d)
    if n < 2:
        return float(d.mean()), float("nan"), float("nan")
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def ms(a):
    return f"{np.mean(a):.2f} ± {np.std(a, ddof=1):.2f}" if len(a) > 1 else (f"{np.mean(a):.2f}" if len(a) else "n/a")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/objective4_teacher_ts")
    args = ap.parse_args()
    L = ["# Round 9: the Sentinel-2 teacher with the time series and all 10 bands", "",
         "Pre-registered in `PREREGISTRATION.md`. mIoU in %, mean ± sample SD over seeds. Nothing was selected on the unseen tiles.", ""]
    D = json.load(open(os.path.join(args.dir, "dev.json")))
    seeds = [str(s) for s in D["seeds"]]
    L += [f"## Stage A: development (region A; {D['n_train']} training patches, {D['n_val']} validation patches, seeds {', '.join(seeds)})", "",
          "| Candidate | Input | Validation mIoU | per seed | minus `r4` (mean) | seeds above `r4` |", "|---|---|---|---|---|---|"]
    ref = [D["runs"]["r4"][s]["mIoU"] for s in seeds if s in D["runs"].get("r4", {})]
    for c in CANDIDATES:
        v = [D["runs"][c][s]["mIoU"] for s in seeds if s in D["runs"].get(c, {})]
        if not v:
            L.append(f"| `{c}` | {DESC[c]} | n/a | | | |")
            continue
        diff = f"{np.mean(v) - np.mean(ref):+.2f}" if len(ref) and c != "r4" else "-"
        above = f"{sum(a > b for a, b in zip(v, ref))} of {len(v)}" if len(ref) and c != "r4" else "-"
        L.append(f"| `{c}` | {DESC[c]} | {ms(v)} | {', '.join(f'{x:.2f}' for x in v)} | {diff} | {above} |")
    L += ["", f"Selection rule (fixed in advance): the best candidate is chosen if it beats `r4` by at least 1.0 mIoU in the mean and is above it in at least 2 of 3 seeds. "
              f"**Chosen: {D.get('chosen')}.**", ""]
    if D.get("chosen") in (None, "pending"):
        L += ["Stage B did not run (no candidate qualified, or Stage A is not finished).", ""]
        open(os.path.join(args.dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
        print("[*] wrote summary (Stage A only)")
        return

    chosen = D["chosen"]
    if not os.path.exists(os.path.join(args.dir, "metrics.json")):
        L += ["Stage B has not saved a result yet.", ""]
        open(os.path.join(args.dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
        print("[*] wrote summary (Stage A only; Stage B running)")
        return
    R = json.load(open(os.path.join(args.dir, "metrics.json")))
    S = sorted([s for s in R if s.isdigit() and "r4" in R[s] and chosen in R[s]], key=int)
    L += [f"## Stage B: unseen tiles (trained on all 577 patches of region A, seeds {', '.join(S)}, n = {len(S)})", ""]
    val = lambda m, where, key="mIoU": np.array([R[s][m][where][key] for s in S])
    for where in TILES + ["pooled"]:
        L += [f"### {where}" + (" (both tiles together, descriptive)" if where == "pooled" else ""), "", "| Model | mIoU | overall accuracy | classes present |", "|---|---|---|---|"]
        for m in ("r4", chosen):
            L.append(f"| `{m}` | {ms(val(m, where))} | {ms(val(m, where, 'acc'))} | {val(m, where, 'n_classes').mean():.0f} |")
        L.append("")
    L += ["Context: the Round 8 teacher (a different normalisation, trained once per seed on the same 577 patches) scored " + ", ".join(f"{t} {v}" for t, v in ROUND8_TEACHER.items()) + ".", ""]
    L += ["### Seed-paired differences", "", f"`{chosen}` minus `r4`, mean [90% t-interval over the seeds], seeds with a positive difference:", "", "| Tile | mIoU | overall accuracy |", "|---|---|---|"]
    res = {}
    for where in TILES + ["pooled"]:
        cells = []
        for key in ("mIoU", "acc"):
            d = val(chosen, where, key) - val("r4", where, key)
            mean, lo, hi = paired(d)
            res[(where, key)] = (mean, lo, hi)
            cells.append(f"{mean:+.2f} [{lo:+.2f}, {hi:+.2f}], {int((d > 0).sum())} of {len(d)}")
        L.append(f"| {where} | " + " | ".join(cells) + " |")
    L.append("")
    ok = []
    for t in TILES:
        lo = res[(t, "mIoU")][1]
        if np.isnan(lo):
            ok = None
            break
        if lo > 0:
            ok.append(t)
    if ok is None:
        verdict = "not complete (needs at least two seeds)"
    elif len(ok) == len(TILES):
        verdict = "HOLDS (the interval is above zero on both unseen tiles)"
    elif len(ok) == 1:
        verdict = f"HOLDS ON ONE TILE ONLY ({ok[0]})"
    else:
        verdict = "does not hold"
    L += ["## Pre-registered outcome (applied mechanically)", "", f"* H1 (primary): `{chosen}` beats `r4` on unseen tiles: **{verdict}**.", "",
          "Differences of about 0.5 mIoU or less are within run-to-run noise (GPU training is not bit-reproducible). The intervals vary the training randomness only (the split is fixed) "
          "and say nothing about tiles in general: there are two unseen tiles. mIoU averages over the classes present in the labels or predictions of a tile.", ""]
    L += ["## Per-class IoU on the unseen tiles (mean over seeds, class index; void is excluded)", "", "| Class | " + " | ".join(f"{t} `r4`" for t in TILES) + " | " + " | ".join(f"{t} `{chosen}`" for t in TILES) + " |",
          "|---|" + "---|" * (2 * len(TILES))]
    for c in range(19):
        row = [f"{np.mean([R[s]['r4'][t]['per_class_iou'][c] for s in S]):.1f}" for t in TILES] + [f"{np.mean([R[s][chosen][t]['per_class_iou'][c] for s in S]):.1f}" for t in TILES]
        L.append(f"| {c} | " + " | ".join(row) + " |")
    L.append("")
    open(os.path.join(args.dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("[*] wrote summary; H1:", verdict)


if __name__ == "__main__":
    main()
