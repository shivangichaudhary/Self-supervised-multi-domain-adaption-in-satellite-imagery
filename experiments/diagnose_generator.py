"""Why does the AdaIN generator lose to mean/std matching?  Diagnostics on the existing checkpoints (no training).

The Objective 3 / 4 results show that per-channel mean/std matching (a two-number affine map per channel) is as good as
or better than the learned generator. Three hypotheses were put forward; this script tests the first two, and
experiments/residual_generator.py tests the third:

  A  Does the generator reproduce the target sensor's statistics, and does it track the *per-patch* brightness and
     contrast of the aligned real target? The generator's AdaIN layers instance-normalise every feature map, which removes
     per-image mean/std, so it might output the sensor-average look for every patch. A global affine map keeps the
     source patch's own variation.  Measured with, over the 300 held-out patches and per channel: signed dataset-level mean
     and std error, Pearson correlation of per-patch mean (and std) between the output and the aligned real target, and
     the between-patch spread of the output's patch means relative to the real target's.
  B  Is the style code the bottleneck?  Same translations, but with the target style replaced by
        canonical   mean encoder embedding of the target sensor's training patches (what every table so far uses)
        oracle      encoder embedding of the aligned real target patch itself (uses information a real deployment lacks)
        wrong       embedding of the *source* sensor (should give an identity-like output)
        third       embedding of the third sensor
        random      random unit vector (seeded)
     reported as PSNR, Wasserstein-1 distribution distance and the mean absolute change of the output (in [-1,1] units)
     relative to the canonical-style output. If the output barely moves with the style, the style code is not what
     controls the result; if "oracle" is much better than "canonical", the single canonical style is what loses
     information.
  C  Adversarial balance, read from the existing training logs (no computation): the discriminator's loss at the first and
     last epoch of every finished generator run.

    python experiments/diagnose_generator.py
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import load_config, apply_dataset
from experiments.distribution_metrics import stats, distance
from utils.seg_experiment import (SENSORS, load_domain, load_models, load_generator, canonical_styles, translate,
                                  meanstd_match, fidelity)

ORDERED = [(a, b) for a in SENSORS for b in SENSORS if a != b]
NAME = {"sentinel2": "S2", "spot6": "SPOT", "sentinel1_sar": "SAR"}


def label(s, t):
    return f"{NAME[s]} -> {NAME[t]}"


@torch.no_grad()
def translate_z(g, X, Z, dev, chunk=32):
    """Like translate(), but with one style vector per patch (Z: (N, D))."""
    out = []
    for i in range(0, len(X), chunk):
        out.append(g(X[i:i + chunk].to(dev), Z[i:i + chunk].to(dev)).cpu())
    return torch.cat(out)


@torch.no_grad()
def encode(enc, X, dev, chunk=50):
    return torch.cat([enc(X[i:i + chunk].to(dev)).cpu() for i in range(0, len(X), chunk)])


def patch_stats(x):
    """(N,4,H,W) -> per-patch, per-channel mean and std, each (N,4)."""
    x = x.float()
    return x.mean(dim=(2, 3)).numpy(), x.std(dim=(2, 3)).numpy()


def corr(a, b):
    """Mean over channels of the Pearson correlation between two (N, C) arrays, across the N patches."""
    return float(np.mean([np.corrcoef(a[:, c], b[:, c])[0, 1] for c in range(a.shape[1])]))


def tracking(pred, real):
    """How well does `pred` follow the aligned real target patch by patch, and how close are its overall statistics?"""
    pm, ps = patch_stats(pred)
    rm, rs = patch_stats(real)
    return {
        "mean_bias": (pred.float().mean(dim=(0, 2, 3)) - real.float().mean(dim=(0, 2, 3))).numpy().tolist(),   # signed, per channel
        "std_ratio": float(np.mean((pred.float().std(dim=(0, 2, 3)) / real.float().std(dim=(0, 2, 3))).numpy())),
        "patch_mean_corr": corr(pm, rm), "patch_std_corr": corr(ps, rs),
        "patch_mean_mae": float(np.abs(pm - rm).mean()),
        "between_patch_sd_ratio": float(np.mean(pm.std(axis=0) / rm.std(axis=0))),
    }


def parse_training_logs(paths):
    """Finished generator runs in the logs: first/last-epoch discriminator loss (epoch average) and the adversarial
    term of the last batch. A run is a sequence of epochs that restarts at 1; unfinished attempts are skipped."""
    pat = re.compile(r"\[Epoch (\d+)/(\d+)\] D Loss: ([\d.]+) \| G Loss: ([\d.]+) \(Adv: ([\d.]+)")
    runs = []
    for p in paths:
        if not os.path.exists(p):
            continue
        cur = None
        for line in open(p, encoding="utf-8", errors="replace"):
            m = pat.search(line)
            if not m:
                continue
            ep, tot, d, g, adv = int(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5])
            if ep == 1:
                cur = {"log": os.path.basename(os.path.dirname(p)), "epochs": tot, "d_first": d, "d_last": None, "adv_last": None}
                runs.append(cur)
            if cur is not None and ep == tot == cur["epochs"]:
                cur["d_last"], cur["adv_last"] = d, adv
    return [r for r in runs if r["d_last"] is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc_dir", default="outputs_pastis_fixed")
    ap.add_argument("--ckpt", default="results/objective3/ckpt")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/objective3_diagnostics")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = apply_dataset(load_config(None), "pastis")
    root = cfg["data"]["data_dir"]
    enc = load_models(args.enc_dir, cfg, dev)
    tr = {d: load_domain(root, d, "train")[0] for d in SENSORS}
    va = {d: load_domain(root, d, "val")[0] for d in SENSORS}
    z = canonical_styles(enc, tr, dev)
    tgt_mean = {d: tr[d].mean(dim=(0, 2, 3)) for d in SENSORS}
    real = {d: stats(va[d]) for d in SENSORS}
    zval = {d: encode(enc, va[d], dev) for d in SENSORS}          # per-patch embeddings of the held-out patches

    gens = {"published": load_generator(os.path.join(args.enc_dir, "generator.pth"), cfg, dev)}
    for s in args.seeds:
        gens[f"seed{s}_full"] = load_generator(os.path.join(args.ckpt, f"seed{s}_full", "generator.pth"), cfg, dev)

    gen_rng = torch.Generator().manual_seed(0)
    R = {"A_tracking": {}, "B_style": {}, "C_adversarial_logs": None}
    for s, t in ORDERED:
        key = f"{s}->{t}"
        # ---------------- A: statistics and per-patch tracking
        A = {"copy_source": tracking(va[s], va[t]),
             "mean_std_matching": tracking(meanstd_match(va[s], tr[t], tr[s]), va[t]), "generators": {}}
        canon = {}
        for name, g in gens.items():
            canon[name] = translate(g, va[s], z[t], dev)
            A["generators"][name] = tracking(canon[name], va[t])
        R["A_tracking"][key] = A

        # ---------------- B: style conditioning
        third = [d for d in SENSORS if d not in (s, t)][0]
        n = len(va[s])
        styles = {"canonical": z[t].cpu().expand(n, -1), "oracle": zval[t], "wrong": z[s].cpu().expand(n, -1),
                  "third": z[third].cpu().expand(n, -1),
                  "random": F.normalize(torch.randn(n, z[t].shape[1], generator=gen_rng), dim=1)}
        B = {}
        for name, g in gens.items():
            B[name] = {}
            for sty, Z in styles.items():
                out = canon[name] if sty == "canonical" else translate_z(g, va[s], Z, dev)
                B[name][sty] = {
                    "psnr": fidelity(out.to(dev), va[t].to(dev), va[s].to(dev), tgt_mean[t].to(dev))["translation"]["psnr"],
                    "w1": distance(stats(out), real[t])["w1"],
                    "change_vs_canonical": float((out - canon[name]).abs().mean()),
                }
        R["B_style"][key] = B
        print(f"  {key} done", flush=True)

    R["C_adversarial_logs"] = parse_training_logs(["results/objective3/log.txt", "results/objective3_variants/log.txt"])
    os.makedirs(args.out, exist_ok=True)
    json.dump(R, open(os.path.join(args.out, "diagnostics.json"), "w"), indent=1)
    write_summary(R, args.out)
    print("[*] saved", args.out, flush=True)


def write_summary(R, out_dir):
    f = lambda v, d=2: f"{v:.{d}f}"
    retrained = lambda A, k: np.mean([v[k] for n, v in A["generators"].items() if n != "published"])
    L = ["# Why the generator loses to mean/std matching: diagnostics (A, B, C)", "",
         "Generated by `experiments/diagnose_generator.py` from the saved generators (published Objective 2 generator and the three "
         "retrained Objective 3 \"full\" generators; \"retrained\" = mean over the 3 seeds). 300 held-out PASTIS patches.", "",
         "## A. Does the generator follow the aligned real target patch by patch?", "",
         "Pearson correlation, across the 300 patches, of the per-patch channel mean (and std) of the output with that of the "
         "aligned real target (average over 4 channels). \"Copy source\" shows how much the source itself already predicts. "
         "Spread ratio = SD over patches of the output's patch means divided by the same for the real target "
         "(1 = the output varies from patch to patch as much as the real image does; 0 = every patch gets the same brightness).", "",
         "| Direction | Patch-mean corr: copy source | mean/std | published | retrained | Patch-std corr: copy source | mean/std | published | retrained | Spread ratio: mean/std | published | retrained |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, A in R["A_tracking"].items():
        s, t = key.split("->")
        row = [label(s, t),
               f(A["copy_source"]["patch_mean_corr"]), f(A["mean_std_matching"]["patch_mean_corr"]),
               f(A["generators"]["published"]["patch_mean_corr"]), f(retrained(A, "patch_mean_corr")),
               f(A["copy_source"]["patch_std_corr"]), f(A["mean_std_matching"]["patch_std_corr"]),
               f(A["generators"]["published"]["patch_std_corr"]), f(retrained(A, "patch_std_corr")),
               f(A["mean_std_matching"]["between_patch_sd_ratio"]), f(A["generators"]["published"]["between_patch_sd_ratio"]),
               f(retrained(A, "between_patch_sd_ratio"))]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "Dataset-level statistics (all 300 patches pooled), averaged over channels: ratio of the output's pixel SD to the real "
          "target's (1 is perfect), and mean absolute patch-mean error (PSNR-relevant, lower is better).", "",
          "| Direction | SD ratio: mean/std | published | retrained | Patch-mean MAE: copy source | mean/std | published | retrained |",
          "|---|---|---|---|---|---|---|---|"]
    for key, A in R["A_tracking"].items():
        s, t = key.split("->")
        L.append("| " + " | ".join([label(s, t), f(A["mean_std_matching"]["std_ratio"]), f(A["generators"]["published"]["std_ratio"]),
                                    f(retrained(A, "std_ratio")), f(A["copy_source"]["patch_mean_mae"], 3),
                                    f(A["mean_std_matching"]["patch_mean_mae"], 3), f(A["generators"]["published"]["patch_mean_mae"], 3),
                                    f(retrained(A, "patch_mean_mae"), 3)]) + " |")

    L += ["", "## B. Is the style code what controls the output?", "",
          "Retrained generators (mean over 3 seeds). PSNR in dB / Wasserstein-1 pixel-distribution distance (lower is better) / "
          "mean absolute change of the output relative to the canonical-style output ([-1, 1] units). "
          "\"Oracle\" feeds the encoder embedding of the aligned real target patch, which a real deployment would not have.", "",
          "| Direction | Style | PSNR | W1 | Change vs canonical |", "|---|---|---|---|---|"]
    for key, B in R["B_style"].items():
        s, t = key.split("->")
        gens = [n for n in B if n != "published"]
        for sty in ("canonical", "oracle", "wrong", "third", "random"):
            L.append("| " + " | ".join([label(s, t) if sty == "canonical" else "", sty,
                                         f(np.mean([B[n][sty]["psnr"] for n in gens])), f(np.mean([B[n][sty]["w1"] for n in gens]), 3),
                                         f(np.mean([B[n][sty]["change_vs_canonical"] for n in gens]), 3)]) + " |")
    L += ["", "## C. Adversarial balance in the training logs", "",
          "Least-squares GAN: the discriminator's loss is 0.25 when it cannot tell real from generated and tends to 0 when it separates "
          "them perfectly. Epoch-average discriminator loss at the first and last epoch of every finished generator run in the logs.", "",
          "| Run set | Runs | Epochs | D loss, first epoch (range) | D loss, last epoch (range) |", "|---|---|---|---|---|"]
    runs = R["C_adversarial_logs"]
    for log in sorted({r["log"] for r in runs}):
        rs = [r for r in runs if r["log"] == log]
        for ep in sorted({r["epochs"] for r in rs}):
            q = [r for r in rs if r["epochs"] == ep]
            L.append(f"| {log} | {len(q)} | {ep} | {f(min(r['d_first'] for r in q), 3)} to {f(max(r['d_first'] for r in q), 3)} | "
                     f"{f(min(r['d_last'] for r in q), 4)} to {f(max(r['d_last'] for r in q), 4)} |")
    open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
