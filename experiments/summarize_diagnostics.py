"""Writes results/objective3_diagnostics/summary.md: diagnostics A, B, C (experiments/diagnose_generator.py, from
diagnostics.json) and D, the mean/std-initialised residual generator (experiments/residual_generator.py), next to the
references it is compared with. Nothing is recomputed.

    python experiments/summarize_diagnostics.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.diagnose_generator import write_summary, label, ORDERED

OUT = "results/objective3_diagnostics"
TARGETS = ["spot6", "sentinel1_sar"]


def main():
    R = json.load(open(os.path.join(OUT, "diagnostics.json")))
    write_summary(R, OUT)
    rpath = os.path.join(OUT, "residual_seed0", "metrics.json")
    if not os.path.exists(rpath):
        print("[!] no residual metrics yet; wrote A, B, C only")
        return
    res = json.load(open(rpath))
    dist = json.load(open("results/objective3/distribution_metrics.json"))["pastis"]
    var = json.load(open("results/objective3_variants/metrics.json"))
    obj4 = json.load(open("results/objective4/metrics.json"))["metrics"]["0"]
    f = lambda v, d=2: f"{v:.{d}f}"
    traj = res["trajectory"]
    L = ["", "## D. A generator that starts as mean/std matching (residual generator, seed 0, 12 epochs)", "",
         "`out = clamp(mean/std match(x) + R(x, z))`, with R the unchanged generator whose last layer starts at zero, so epoch 0 is exactly "
         "mean/std matching. Same data, losses and schedule as the Objective 3 \"full\" generator. Scored every epoch on the 300 held-out "
         "patches, canonical style, averaged over the six directions.", "",
         "| Epoch | Mean PSNR (dB) | Mean W1 |", "|---|---|---|"]
    for p in traj:
        L.append(f"| {p['epoch']}{' (= mean/std matching)' if p['epoch'] == 0 else ''} | {f(p['mean_psnr'])} | {f(p['mean_w1'], 3)} |")
    full = var["full_12ep"]
    fp = sum(full["fidelity"][f"{s}->{t}"]["psnr"] for s, t in ORDERED) / 6
    fw = sum(full["distribution"][f"{s}->{t}"]["w1"] for s, t in ORDERED) / 6
    L += ["", f"Reference: the Objective 3 \"full\" generator of seed 0 (trained from scratch, 12 epochs) has mean PSNR {f(fp)} dB and mean W1 {f(fw, 3)}.", "",
          "Per direction (PSNR in dB, W1 distance; lower W1 is better):", "",
          "| Direction | PSNR: mean/std | residual, epoch 12 | from scratch (seed 0) | W1: mean/std | residual, epoch 12 | from scratch (seed 0) |",
          "|---|---|---|---|---|---|---|"]
    for s, t in ORDERED:
        k = f"{s}->{t}"
        L.append("| " + " | ".join([label(s, t), f(dist[k]["mean_std_matching_pixel"]["psnr"]), f(res["final"][k]["fidelity"]["psnr"]),
                                    f(full["fidelity"][k]["psnr"]), f(dist[k]["mean_std_matching"]["w1"], 3),
                                    f(res["final"][k]["distribution"]["w1"], 3), f(full["distribution"][k]["w1"], 3)]) + " |")
    if "test_time" in res:
        ref = var["reference"]
        L += ["", "Downstream (seed-0 source-only segmenter of Objective 4, 300 held-out patches, mIoU % SPOT / SAR):", "",
              "| Method | SPOT | SAR |", "|---|---|---|",
              f"| Source-only, no adaptation | {f(ref['source_only']['spot6']['mIoU'])} | {f(ref['source_only']['sentinel1_sar']['mIoU'])} |",
              f"| Test-time mean/std matching | {f(ref['meanstd']['spot6']['mIoU'])} | {f(ref['meanstd']['sentinel1_sar']['mIoU'])} |",
              f"| Test-time translation, generator from scratch (seed 0) | {f(full['test_time']['spot6']['mIoU'])} | {f(full['test_time']['sentinel1_sar']['mIoU'])} |",
              f"| Test-time translation, residual generator | {f(res['test_time']['spot6']['mIoU'])} | {f(res['test_time']['sentinel1_sar']['mIoU'])} |"]
        if "train_on_translated" in res and len(res["train_on_translated"]) == 2:
            L += [f"| Train on S2 translated by the generator from scratch (seed 0) | {f(full['train_on_translated']['spot6']['mIoU'])} | {f(full['train_on_translated']['sentinel1_sar']['mIoU'])} |",
                  f"| Train on S2 translated by the residual generator | {f(res['train_on_translated']['spot6']['mIoU'])} | {f(res['train_on_translated']['sentinel1_sar']['mIoU'])} |",
                  f"| Train on S2 mean/std-matched to the target (Objective 4 run, seed 0) | {f(obj4['spot6']['train_stats']['mIoU'])} | {f(obj4['sentinel1_sar']['train_stats']['mIoU'])} |"]
        L += ["", "Rows come from different segmenter runs (the \"train on\" rows retrain the segmenter), and the segmenter retrain is not "
              "bit-reproducible on the GPU, so differences of about 0.5 mIoU or less between rows are within run-to-run noise."]
    L += season_section(var, obj4, f)
    with open(os.path.join(OUT, "summary.md"), "a", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("[*] wrote", os.path.join(OUT, "summary.md"))


def season_section(var, obj4, f):
    """E: the control with a generator trained on the growing-season data (experiments/season_generator.py)."""
    spath = os.path.join(OUT, "season_generator_seed0", "metrics.json")
    if not os.path.exists(spath):
        return []
    S = json.load(open(spath))
    full = var["full_12ep"]
    n = len(ORDERED)
    L = ["", "## E. Control: a generator trained on the growing-season data (seed 0, 12 epochs)", "",
         "The generators of Objective 3 are trained on the first-acquisition data, the Objective 4 segmenters use the growing-season "
         "composites. This generator uses the same recipe, encoder and seed as the \"full\" generator; only the training data is the "
         "growing-season set. It is scored on the 300 held-out growing-season patches, canonical style, next to mean/std matching "
         "computed from the same data.", "",
         "| Direction | PSNR: generator | PSNR: mean/std | W1: generator | W1: mean/std |", "|---|---|---|---|---|"]
    for s, t in ORDERED:
        k = f"{s}->{t}"
        L.append("| " + " | ".join([label(s, t), f(S["fidelity"][k]["psnr"]), f(S["meanstd_fidelity"][k]["psnr"]),
                                    f(S["distribution"][k]["w1"], 3), f(S["meanstd_distribution"][k]["w1"], 3)]) + " |")
    gp = sum(S["fidelity"][f"{s}->{t}"]["psnr"] for s, t in ORDERED) / n
    mp = sum(S["meanstd_fidelity"][f"{s}->{t}"]["psnr"] for s, t in ORDERED) / n
    gw = sum(S["distribution"][f"{s}->{t}"]["w1"] for s, t in ORDERED) / n
    mw = sum(S["meanstd_distribution"][f"{s}->{t}"]["w1"] for s, t in ORDERED) / n
    L += [f"| **Mean over the six directions** | {f(gp)} | {f(mp)} | {f(gw, 3)} | {f(mw, 3)} |", "",
          "Downstream (seed-0 source-only segmenter, 300 held-out patches, mIoU % SPOT / SAR). The \"train on\" rows retrain the segmenter "
          "inside this run:", "",
          "| Method | SPOT | SAR |", "|---|---|---|",
          f"| Source-only, no adaptation | {f(S['source_only']['spot6']['mIoU'])} | {f(S['source_only']['sentinel1_sar']['mIoU'])} |",
          f"| Test-time mean/std matching | {f(S['test_time_meanstd']['spot6']['mIoU'])} | {f(S['test_time_meanstd']['sentinel1_sar']['mIoU'])} |",
          f"| Test-time translation, generator trained on the growing-season data | {f(S['test_time']['spot6']['mIoU'])} | {f(S['test_time']['sentinel1_sar']['mIoU'])} |",
          f"| Test-time translation, generator trained on the first-acquisition data (seed 0) | {f(full['test_time']['spot6']['mIoU'])} | {f(full['test_time']['sentinel1_sar']['mIoU'])} |"]
    if all(len(S.get(k, {})) == 2 for k in ("train_on_translated", "train_on_meanstd")):
        L += [f"| Train on S2 translated by the generator trained on the growing-season data | {f(S['train_on_translated']['spot6']['mIoU'])} | {f(S['train_on_translated']['sentinel1_sar']['mIoU'])} |",
              f"| Train on S2 translated by the generator trained on the first-acquisition data (seed 0) | {f(full['train_on_translated']['spot6']['mIoU'])} | {f(full['train_on_translated']['sentinel1_sar']['mIoU'])} |",
              f"| Train on S2 mean/std-matched to the target (this run) | {f(S['train_on_meanstd']['spot6']['mIoU'])} | {f(S['train_on_meanstd']['sentinel1_sar']['mIoU'])} |",
              f"| Train on S2 mean/std-matched to the target (Objective 4 run, seed 0) | {f(obj4['spot6']['train_stats']['mIoU'])} | {f(obj4['sentinel1_sar']['train_stats']['mIoU'])} |"]
    L += ["", "One generator, one seed. Segmenter retraining is not bit-reproducible on the GPU, so differences of about 0.5 mIoU or less "
          "between rows are within run-to-run noise."]
    return L


if __name__ == "__main__":
    main()
