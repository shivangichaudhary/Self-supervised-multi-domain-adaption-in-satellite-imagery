"""Turns results/objective{3,4}/metrics.json into markdown tables.

"± x" is the sample standard deviation (n-1) over seeds / training runs; "90% interval over runs" is a Student-t
interval of the mean over the seeds. Both describe training-run variation, which the patch-level bootstrap
intervals in the zero-shot and Objective 4 tables do not."""
import json
import os
import sys
import numpy as np

# two-sided Student-t critical values by degrees of freedom (n - 1)
T90 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943}

SHORT = {"sentinel2": "S2", "spot6": "SPOT", "sentinel1_sar": "SAR"}
V4 = [("source_only", "Source-only (S2 model, no adaptation)"),
      ("meanstd", "Test-time mean/std matching to S2"),
      ("histmatch", "Test-time histogram matching to S2"),
      ("gen_test_time", "Test-time generator translation to S2"),
      ("gen_raw_ensemble", "Generator + raw ensemble (old dual-path)"),
      ("train_stats", "Train on mean/std-matched S2 -> target"),
      ("train_gen", "Train on generator-translated S2 -> target"),
      ("train_s2_plus_gen_all", "Train on S2 + generator translations (all targets)"),
      ("uda_dann_entropy", "DANN + entropy UDA (existing recipe)"),
      ("target_supervised", "Target-supervised upper bound (target labels)")]


def ms(vals, digits=2):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else f"{v.mean():.{digits}f}"


def tint(vals, digits=2):
    """'[lo, hi]' 90% Student-t interval of the mean over runs."""
    v = np.array(vals, dtype=float)
    if len(v) < 2 or len(v) - 1 not in T90:
        return ""
    h = T90[len(v) - 1] * v.std(ddof=1) / np.sqrt(len(v))
    return f"[{v.mean() - h:+.{digits}f}, {v.mean() + h:+.{digits}f}]"


def obj4(path):
    d = json.load(open(path))
    ci = d.get("bootstrap_gain_vs_source_only_ci95_seed0", {})
    M = d.get("metrics", d)
    seeds = sorted(M)
    bpath = os.path.join(os.path.dirname(path), "baselines.json")
    B = json.load(open(bpath)) if os.path.exists(bpath) else {}
    lines = [f"Objective 4 — held-out 300 patches/sensor, seeds {seeds} (mean ± std over seeds)\n"]
    for t in ["spot6", "sentinel1_sar"]:
        lines.append(f"\n**Target sensor: {SHORT[t]}** (all adaptation uses only unlabeled {SHORT[t]} patches, except the supervised bound)\n")
        lines.append(f"| Variant | mIoU | Acc | Macro-F1 | mIoU gain vs source-only, mean over seeds | gain in seed {seeds[0]} [95% CI over patches] |")
        lines.append("|---|---|---|---|---|---|")
        if t in B.get("majority_predictor", {}):
            r = B["majority_predictor"][t]
            lines.append(f"| Reference: predict the most frequent training class everywhere | {r['mIoU']:.2f} | {r['acc']:.2f} | {r['f1']:.2f} | | |")
        base = np.mean([M[s][t]["source_only"]["mIoU"] for s in seeds])
        for k, label in V4:
            vals = [M[s][t][k] for s in seeds if k in M[s][t]]
            if not vals:
                continue
            gain = np.mean([v["mIoU"] for v in vals]) - base
            g0 = M[seeds[0]][t][k]["mIoU"] - M[seeds[0]][t]["source_only"]["mIoU"]
            c = ci.get(t, {}).get(k)
            cis = f"{g0:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]" if c else f"{g0:+.2f}"
            lines.append(f"| {label} | {ms([v['mIoU'] for v in vals])} | {ms([v['acc'] for v in vals])} | "
                         f"{ms([v['f1'] for v in vals])} | {gain:+.2f} | {cis} |")
    lines.append("\n**Source sensor S2 (in-domain)**\n")
    lines.append("| Model | mIoU | Acc | Macro-F1 |")
    lines.append("|---|---|---|---|")
    for k in ["source_only", "train_s2_plus_gen_all"]:
        vals = [M[s]["sentinel2"][k] for s in seeds if k in M[s]["sentinel2"]]
        if vals:
            lines.append(f"| {dict(V4)[k]} | {ms([v['mIoU'] for v in vals])} | {ms([v['acc'] for v in vals])} | {ms([v['f1'] for v in vals])} |")
    if B.get("collapse_seed0"):
        lines.append(f"\n**How many classes each model predicts on the target (seed {seeds[0]}, 19 land-cover classes + void)** — "
                     f"a model that predicts one class everywhere scores like the most-frequent-class reference\n")
        lines.append("| Variant | SPOT: classes predicted / top-class share | SAR: classes predicted / top-class share |")
        lines.append("|---|---|---|")
        for k, label in V4:
            cells = []
            for t in ["spot6", "sentinel1_sar"]:
                c = B["collapse_seed0"].get(t, {}).get(k)
                cells.append(f"{c['classes_predicted']} / {c['top_class_share_pct']:.1f}%" if c else "")
            if any(cells):
                lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def obj3(path):
    M = json.load(open(path))
    seeds = sorted(M)
    lines = [f"Objective 3 — leave-one-pair-out, seeds {seeds} (mean ± std)\n"]
    pairs = [("sentinel2", "spot6"), ("sentinel2", "sentinel1_sar"), ("spot6", "sentinel1_sar")]
    lines.append("\n**Fidelity of held-out translations vs the aligned real target** (PSNR dB / SSIM / Sobel edge correlation)\n")
    lines.append("| Held-out pair, direction | Generator | PSNR | SSIM | Edge corr |")
    lines.append("|---|---|---|---|---|")
    for a, b in pairs:
        name = f"hold_{a}_{b}"
        for s, t in ((a, b), (b, a)):
            key = f"{s}->{t}"
            for gname, label in (("full", "seen in training (full)"), (name, "**never seen** (held out)")):
                vals = [M[x][gname]["fidelity"][key]["translation"] for x in seeds if gname in M[x]]
                if vals:
                    lines.append(f"| {SHORT[s]}→{SHORT[t]} | {label} | {ms([v['psnr'] for v in vals])} | "
                                 f"{ms([v['ssim'] for v in vals])} | {ms([v['edge_corr'] for v in vals])} |")
            ref = [M[x]["full"]["fidelity"][key] for x in seeds if "full" in M[x]]
            for rk, rl in (("copy_source", "copy source"), ("constant_target_mean", "constant target-mean")):
                lines.append(f"| {SHORT[s]}→{SHORT[t]} | reference: {rl} | {ms([r[rk]['psnr'] for r in ref])} | "
                             f"{ms([r[rk]['ssim'] for r in ref])} | {ms([r[rk]['edge_corr'] for r in ref])} |")
    if any("downstream" in M[s].get("full", {}) for s in seeds):
        lines.append("\n**Downstream mIoU (S2-labeled) when the translation pair is held out**\n")
        lines.append("| Use | Pair | No adaptation / baseline | Full generator | Held-out-pair generator |")
        lines.append("|---|---|---|---|---|")
        for t in ["spot6", "sentinel1_sar"]:
            name = f"hold_sentinel2_{t}"
            base = [M[s]["downstream_source_only"][t]["mIoU"] for s in seeds if "downstream_source_only" in M[s]]
            for use, key in (("test-time target→S2", f"test_time_{t}->s2"), ("train on S2→target", f"train_s2->{t}")):
                f = [M[s]["full"]["downstream"][key]["mIoU"] for s in seeds if key in M[s]["full"].get("downstream", {})]
                h = [M[s][name]["downstream"][key]["mIoU"] for s in seeds if key in M[s].get(name, {}).get("downstream", {})]
                if f and h:
                    lines.append(f"| {use} | S2↔{SHORT[t]} | {ms(base)} | {ms(f)} | {ms(h)} |")
    return "\n".join(lines)


def obj3_paired(path):
    """Per-seed paired difference (held-out-pair generator minus full generator, same seed) in PSNR."""
    M = json.load(open(path))
    seeds = sorted(M)
    lines = [f"\n**Paired difference in PSNR, held-out-pair generator minus full generator (same seed), seeds {seeds}**\n",
             "| Direction | Δ PSNR per seed (dB) | mean ± std | 90% interval over runs | seeds with Δ ≥ 0 |", "|---|---|---|---|---|"]
    for a, b in [("sentinel2", "spot6"), ("sentinel2", "sentinel1_sar"), ("spot6", "sentinel1_sar")]:
        name = f"hold_{a}_{b}"
        for s, t in ((a, b), (b, a)):
            key = f"{s}->{t}"
            d = [M[x][name]["fidelity"][key]["translation"]["psnr"] - M[x]["full"]["fidelity"][key]["translation"]["psnr"]
                 for x in seeds if name in M[x] and "full" in M[x]]
            if d:
                lines.append(f"| {SHORT[s]}→{SHORT[t]} | {', '.join(f'{v:+.2f}' for v in d)} | {ms(d)} | {tint(d)} | {sum(v >= 0 for v in d)}/{len(d)} |")
    lines.append("\nWith 3 runs the interval is wide: an interval that contains 0 does not show the two generators are equal, "
                 "only that this experiment cannot tell them apart.")
    return "\n".join(lines)


def distribution(path):
    """Distribution-level fidelity (Wasserstein-1 between translated and real target pixel distributions; lower is better)."""
    D = json.load(open(path))
    runs = lambda g, names: [g[n]["w1"] for n in names if n in g]
    lines = ["Distribution-level fidelity: Wasserstein-1 between pixel distributions of the translation and the real target "
             "(per-channel quantiles, [-1, 1] units, lower is better). Unpaired, so a constant image is penalised for having no spread. "
             "Floor = real target patches against other real target patches of the same sensor (PASTIS: training split against the held-out split; "
             "SpaceNet 6: first half against second half of the patches). It is not a strict bound, because the two sets are from different places.\n"]
    for ds, title in (("pastis", "PASTIS held-out patches (300)"), ("sn6", f"SpaceNet 6 zero-shot ({D.get('sn6_n_patches')} patches: the second half, from tiles not used for the matching statistics)")):
        lines += [f"\n**{title}**\n",
                  "| Direction | Published | Retrained, full (3 seeds) | Retrained, pair held out (3 seeds) | Held-out minus full, 90% interval over runs | Copy source | Mean/std matching | Histogram matching | Constant target-mean | Floor |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for key, v in D[ds].items():
            s, t = key.split("->")
            g = v["generators"]
            full = runs(g, [f"seed{i}_full" for i in range(3)])
            hold_name = next((f"hold_{a}_{b}" for a, b in [("sentinel2", "spot6"), ("sentinel2", "sentinel1_sar"), ("spot6", "sentinel1_sar")]
                              if {a, b} == {s, t}), None)
            held = runs(g, [f"seed{i}_{hold_name}" for i in range(3)]) if (ds == "pastis" and hold_name) else []
            diff = [h - f for h, f in zip(held, full)]
            lines.append(f"| {SHORT[s]}→{SHORT[t]} | {g['published']['w1']:.3f} | {ms(full, 3)} | "
                         f"{ms(held, 3) if held else 'n/a'} | {tint(diff, 3) if diff else 'n/a'} | {v['copy_source']['w1']:.3f} | "
                         f"{v['mean_std_matching']['w1']:.3f} | {v['histogram_matching']['w1']:.3f} | "
                         f"{v['constant_target_mean']['w1']:.3f} | {v['floor_real_vs_real']['w1']:.3f} |")
    lines += ["\n**Pixel-aligned scores of the classical matching baselines** (PSNR dB / SSIM / edge correlation; PASTIS: one score over the 300 patches, "
              "SpaceNet 6: mean of per-patch scores). Compare with the generator rows of the Objective 3 / zero-shot tables.\n",
              "| Data | Direction | Mean/std matching | Histogram matching |", "|---|---|---|---|"]
    for ds, title in (("pastis", "PASTIS"), ("sn6", "SpaceNet 6")):
        for key, v in D[ds].items():
            s, t = key.split("->")
            cell = lambda r: f"{r['psnr']:.2f} / {r['ssim']:.3f} / {r['edge_corr']:.3f}"
            lines.append(f"| {title} | {SHORT[s]}→{SHORT[t]} | {cell(v['mean_std_matching_pixel'])} | {cell(v['histogram_matching_pixel'])} |")
    return "\n".join(lines)


METHOD_LABEL = {"source_only": "Source-only (retrained, same model as below)", "meanstd": "Mean/std matching, test time",
                "histmatch": "Histogram matching, test time", "gen_test_time": "Generator translation, test time",
                "adabn": "AdaBN (target BatchNorm statistics)", "fda_0.01": "Fourier DA, beta 0.01", "fda_0.05": "Fourier DA, beta 0.05",
                "fda_0.10": "Fourier DA, beta 0.10", "coral": "CORAL, weight 300 (target passes also update BN statistics)",
                "uda_x0.3": "DANN + entropy x0.3 (target passes also update BN statistics)", "uda_x3": "DANN + entropy x3 (target passes also update BN statistics)",
                "coral_bn_w300": "CORAL, BN statistics protected, weight 300", "coral_bn_w3000": "CORAL, BN statistics protected, weight 3000",
                "uda_bn_x1": "DANN + entropy x1, BN statistics protected"}


def obj4_extra(path, main_path):
    """Standard baselines and DANN sensitivity, all paired with the same source-only model of the seed."""
    M = json.load(open(path))
    seeds = sorted(k for k in M if k.isdigit())
    lines = [f"Objective 4, extra baselines (seeds {seeds}). Every row of a seed uses the same source-only model of that seed, so the differences "
             "below are paired. mIoU in %, mean ± sample std over seeds. Nothing was selected: all settings are shown.\n"]
    main = json.load(open(main_path)).get("metrics", {}) if os.path.exists(main_path) else {}
    for t in ("spot6", "sentinel1_sar"):
        lines += [f"\n**Target sensor: {SHORT[t]}**\n", "| Method | mIoU | Δ vs source-only, 90% interval over runs | Δ vs mean/std matching, 90% interval over runs | seeds better than mean/std matching |", "|---|---|---|---|---|"]
        for k, label in METHOD_LABEL.items():
            if not all(k in M[s][t] for s in seeds):
                continue
            v = [M[s][t][k]["mIoU"] for s in seeds]
            d0 = [M[s][t][k]["mIoU"] - M[s][t]["source_only"]["mIoU"] for s in seeds]
            d1 = [M[s][t][k]["mIoU"] - M[s][t]["meanstd"]["mIoU"] for s in seeds]
            lines.append(f"| {label} | {ms(v)} | {np.mean(d0):+.2f} {tint(d0)} | {np.mean(d1):+.2f} {tint(d1)} | {sum(x > 0 for x in d1)}/{len(d1)} |")
        if main and all("uda_dann_entropy" in main[s][t] for s in seeds if s in main):
            v = [main[s][t]["uda_dann_entropy"]["mIoU"] for s in seeds if s in main]
            lines.append(f"| DANN + entropy x1 (Objective 4 run, a different source-only model; target passes also update BN statistics) | {ms(v)} | | | |")
    lines += ["\n**Source sensor S2 (in-domain), models trained with the extra loss**\n", "| Method | S2 mIoU |", "|---|---|"]
    for k in ("source_only", "coral", "uda_x0.3", "uda_x3", "coral_bn_w300", "coral_bn_w3000", "uda_bn_x1"):
        if all(k in M[s]["sentinel2"] for s in seeds):
            lines.append(f"| {METHOD_LABEL[k]} | {ms([M[s]['sentinel2'][k]['mIoU'] for s in seeds])} |")
    lines.append("\nNote on the rows marked \"target passes also update BN statistics\": in those fits the unlabeled target batches go through the "
                 "network in train mode, which mixes target statistics into the BatchNorm running statistics. Their Sentinel-2 accuracy collapses "
                 "(table above) and, for CORAL, the loss term is ~0 from epoch 5, so their target scores partly reflect that statistics mixing "
                 "rather than the CORAL / DANN loss. The \"BN statistics protected\" rows repeat the fits with the running statistics frozen "
                 "during the target passes. The original Objective 4 DANN row has the same property.")
    return "\n".join(lines)


def sn6_seg(path):
    """SpaceNet 6 building segmentation: optical-trained model applied to SAR."""
    M = json.load(open(path))
    seeds = sorted(k for k in M if k.isdigit())
    setup = M.get("_setup", {})
    lines = [f"SpaceNet 6 building segmentation (seeds {seeds}): trained with building labels on optical imagery, tested on held-out SAR tiles. "
             f"{setup.get('train_patches')} training / {setup.get('test_patches')} test patches; building pixels in the test set: "
             f"{setup.get('building_pixels_test_pct', float('nan')):.1f}% (predicting 'all building' would give IoU {setup.get('building_pixels_test_pct', float('nan')):.1f}, "
             "'all background' gives 0). Building IoU / F1 / precision / recall in %, mean ± sample std over seeds.\n",
             "| Variant | IoU | F1 | Precision | Recall | Δ IoU vs mean/std matching, 90% interval over runs | seeds better |", "|---|---|---|---|---|---|---|"]
    names = [k for k in M[seeds[0]] if isinstance(M[seeds[0]][k], dict) and "iou" in M[seeds[0]][k]]
    for k in names:
        if not all(k in M[s] for s in seeds):
            continue
        row = [ms([M[s][k][m] for s in seeds], 1) for m in ("iou", "f1", "precision", "recall")]
        d = [M[s][k]["iou"] - M[s]["meanstd"]["iou"] for s in seeds] if all("meanstd" in M[s] for s in seeds) else []
        show = bool(d) and k != "meanstd"
        delta = f"{np.mean(d):+.2f} {tint(d)}" if show else ""
        better = f"{sum(x > 0 for x in d)}/{len(d)}" if show else ""
        lines.append(f"| {k} | {' | '.join(row)} | {delta} | {better} |")
    b = M[seeds[0]].get("bootstrap_iou_diff_ci95_vs_source_only")
    if b:
        lines += [f"\nSeed {seeds[0]}: 95% bootstrap interval over test patches of the IoU difference to source-only (patch sampling only):\n",
                  "| Variant | IoU(variant) − IoU(source-only), 95% interval |", "|---|---|"]
        lines += [f"| {k} | [{v[0]:+.2f}, {v[1]:+.2f}] |" for k, v in b.items()]
    return "\n".join(lines)


def gen_variants(path):
    """Longer-trained generator and loss ablations (seed 0, single run each)."""
    R = json.load(open(path))
    names = [k for k in R if k != "reference"]
    dirs = [("sentinel2", "spot6"), ("sentinel1_sar", "spot6"), ("spot6", "sentinel2"), ("sentinel1_sar", "sentinel2"), ("spot6", "sentinel1_sar"), ("sentinel2", "sentinel1_sar")]
    lines = ["Generator variants, seed 0, one run each (so differences below ~1-2 dB PSNR are within run-to-run noise). PSNR in dB against the aligned real target on the 300 held-out PASTIS patches.\n",
             "| Generator | " + " | ".join(f"{SHORT[s]}→{SHORT[t]}" for s, t in dirs) + " |", "|---|" + "---|" * len(dirs)]
    for n in names:
        if "fidelity" in R[n]:
            lines.append(f"| {n} | " + " | ".join(f"{R[n]['fidelity'][f'{s}->{t}']['psnr']:.2f}" for s, t in dirs) + " |")
    lines += ["\nDistribution-level distance (Wasserstein-1, lower is better):\n", "| Generator | " + " | ".join(f"{SHORT[s]}→{SHORT[t]}" for s, t in dirs) + " |", "|---|" + "---|" * len(dirs)]
    for n in names:
        if "distribution" in R[n]:
            lines.append(f"| {n} | " + " | ".join(f"{R[n]['distribution'][f'{s}->{t}']['w1']:.3f}" for s, t in dirs) + " |")
    lines += ["\nDownstream mIoU (%, Objective 4 protocol, seed-0 source-only segmenter):\n", "| Generator / reference | SPOT, test-time | SAR, test-time | SPOT, train on translated | SAR, train on translated |", "|---|---|---|---|---|"]
    ref = R.get("reference", {})
    for k in ("source_only", "meanstd"):
        if k in ref:
            lines.append(f"| reference: {k} | {ref[k]['spot6']['mIoU']:.2f} | {ref[k]['sentinel1_sar']['mIoU']:.2f} | | |")
    for n in names:
        g = R[n]
        tt, tg = g.get("test_time", {}), g.get("train_on_translated", {})
        f = lambda d, t: f"{d[t]['mIoU']:.2f}" if t in d else ""
        lines.append(f"| {n} | {f(tt, 'spot6')} | {f(tt, 'sentinel1_sar')} | {f(tg, 'spot6')} | {f(tg, 'sentinel1_sar')} |")
    return "\n".join(lines)


def obj4_runlevel(path):
    """Per-seed paired differences of mIoU between variants (training-run variation, not patch sampling)."""
    d = json.load(open(path))
    M = d.get("metrics", d)
    seeds = sorted(M)
    rows = [("Mean/std matching at test time − source-only", "meanstd", "source_only"),
            ("Generator at test time − source-only", "gen_test_time", "source_only"),
            ("Generator at test time − mean/std matching at test time", "gen_test_time", "meanstd"),
            ("Train on generator-translated − train on mean/std-matched", "train_gen", "train_stats"),
            ("S2 + generator translations − source-only", "train_s2_plus_gen_all", "source_only"),
            ("DANN + entropy − source-only", "uda_dann_entropy", "source_only"),
            ("DANN + entropy − mean/std matching at test time", "uda_dann_entropy", "meanstd")]
    lines = [f"Objective 4 paired differences in mIoU between variants, per seed (seeds {seeds}). "
             "The 90% interval is over training runs; with 3 seeds it is wide.\n"]
    for t in ("spot6", "sentinel1_sar"):
        lines += [f"\n**Target sensor: {SHORT[t]}**\n", "| Comparison | Δ mIoU per seed | mean ± std | 90% interval over runs | seeds with Δ > 0 |", "|---|---|---|---|---|"]
        for label, a, b in rows:
            diff = [M[s][t][a]["mIoU"] - M[s][t][b]["mIoU"] for s in seeds]
            lines.append(f"| {label} | {', '.join(f'{v:+.2f}' for v in diff)} | {ms(diff)} | {tint(diff)} | {sum(v > 0 for v in diff)}/{len(diff)} |")
    diff = [M[s]["sentinel2"]["train_s2_plus_gen_all"]["mIoU"] - M[s]["sentinel2"]["source_only"]["mIoU"] for s in seeds]
    lines += ["\n**Source sensor S2 (in-domain)**\n", "| Comparison | Δ mIoU per seed | mean ± std | 90% interval over runs | seeds with Δ > 0 |", "|---|---|---|---|---|",
              f"| S2 + generator translations − source-only | {', '.join(f'{v:+.2f}' for v in diff)} | {ms(diff)} | {tint(diff)} | {sum(v > 0 for v in diff)}/{len(diff)} |"]
    return "\n".join(lines)


def zero_shot(path):
    """Zero-shot SpaceNet 6 table: every generator, every setting, with 95% bootstrap CIs of the paired differences."""
    R = json.load(open(path))
    gens = [g for g in R if isinstance(R[g], dict)]
    settings = sorted({k for g in gens for k in R[g]})
    fmt = lambda d: (f"{d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
                     if isinstance(d.get("ci95"), list) and len(d["ci95"]) == 2 else f"{d['mean']:+.2f}")
    lines = [f"Zero-shot SpaceNet 6 (n={R.get('n_patches')} patches) — generators never saw SN6; PSNR dB, mean [95% bootstrap CI over patches]\n"]
    for st in settings:
        lines += [f"\n**{st}**\n", "| Generator | PSNR | SSIM | Edge corr | Δ PSNR vs copy-source | Δ PSNR vs constant target-mean |", "|---|---|---|---|---|---|"]
        ref = None
        for g in gens:
            r = R[g].get(st)
            if not r:
                continue
            ref = ref or r
            lines.append(f"| {g} | {r['translation']['psnr']:.2f} | {r['translation']['ssim']:.3f} | {r['translation']['edge_corr']:.3f} | "
                         f"{fmt(r['translation_minus_copy_source']['psnr'])} | {fmt(r['translation_minus_constant_target_mean']['psnr'])} |")
        if ref:
            for rk, rl in (("copy_source", "reference: copy source"), ("constant_target_mean", "reference: constant target-mean")):
                lines.append(f"| {rl} | {ref[rk]['psnr']:.2f} | {ref[rk]['ssim']:.3f} | {ref[rk]['edge_corr']:.3f} | | |")
    return "\n".join(lines)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = []
    p4, p3 = os.path.join(root, "objective4", "metrics.json"), os.path.join(root, "objective3", "metrics.json")
    pz = os.path.join(root, "objective3", "zero_shot_sn6.json")
    pd = os.path.join(root, "objective3", "distribution_metrics.json")
    o3, o4 = [], []
    px, ps, pg, pw = (os.path.join(root, "objective4_extra", "metrics.json"), os.path.join(root, "sn6_segmentation", "metrics.json"),
                      os.path.join(root, "objective3_variants", "metrics.json"), os.path.join(root, "objective4_window2", "metrics.json"))
    if os.path.exists(p4):
        o4 += [obj4(p4), obj4_runlevel(p4)]
    if os.path.exists(px):
        o4.append(obj4_extra(px, p4))
    if os.path.exists(p3):
        o3.append(obj3(p3) + "\n" + obj3_paired(p3))
    if os.path.exists(pd):
        o3.append(distribution(pd))
    if os.path.exists(pz):
        o3.append(zero_shot(pz))
    extra = {"sn6_segmentation": [sn6_seg(ps)] if os.path.exists(ps) else [],
             "objective3_variants": [gen_variants(pg)] if os.path.exists(pg) else [],
             "objective4_window2": [obj4(pw), obj4_runlevel(pw)] if os.path.exists(pw) else []}
    for sub, parts in (("objective3", o3), ("objective4", o4), *extra.items()):
        if parts:   # one summary per experiment folder (these are the files that are committed)
            open(os.path.join(root, sub, "summary.md"), "w", encoding="utf-8").write("\n\n".join(parts) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")   # the tables contain Δ / ± (a Windows console or pipe defaults to cp1252)
    print("\n\n".join(o4 + o3 + sum(extra.values(), [])))
