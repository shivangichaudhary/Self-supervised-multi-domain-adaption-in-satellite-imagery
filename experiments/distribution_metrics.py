"""Distribution-level fidelity of the translations (no training, uses the saved generators).

PSNR/SSIM against the aligned target reward a constant "average" image, which is a degenerate generator. These
metrics compare the *distribution* of translated pixel values with the real target sensor instead, so a constant
image is penalised for having no spread. For every channel, with quantiles at 1..99%:
  w1        mean |quantile(translation) - quantile(real target)|   (Wasserstein-1 between pixel distributions,
                                                                    in [-1, 1] intensity units; lower is better)
  mean_err  |mean(translation) - mean(real target)|
  std_err   |std(translation) - std(real target)|
All three are averaged over the 4 channels. References: copy of the source image, a constant target-mean image, and
a "floor" of real target patches against other real target patches of the same sensor (what a perfect, unpaired
generator could reach given finite samples). Pixel distributions are unpaired, so no alignment is needed.

PASTIS: the 300 held-out patches, canonical style (same as Objective 3); classical matching and the constant image use
the training split. SpaceNet 6: canonical style; the first half of the patches (different tiles) supplies the unlabeled
statistics for the classical matching, the constant image and the floor, and all methods are scored on the second half.

    python experiments/distribution_metrics.py
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import load_config, apply_dataset
from experiments.zero_shot_sn6 import load_patches, OPT, SAR
from utils.seg_experiment import (SENSORS, load_domain, load_models, load_generator, canonical_styles, translate,
                                  meanstd_match, hist_match, fidelity)

Q = np.linspace(0.01, 0.99, 99)
PAIRS = [("sentinel2", "spot6"), ("sentinel2", "sentinel1_sar"), ("spot6", "sentinel1_sar")]
ORDERED = [(a, b) for a in SENSORS for b in SENSORS if a != b]


def stats(x, stride=7):
    """x: (N, C, H, W) tensor -> per-channel quantiles / mean / std (sub-sampled pixels for speed)."""
    x = x.float()
    return {"q": np.stack([np.quantile(x[:, c].numpy().ravel()[::stride], Q) for c in range(x.shape[1])]),
            "mean": x.mean(dim=(0, 2, 3)).numpy(), "std": x.std(dim=(0, 2, 3)).numpy()}


def const_stats(mean):
    mean = np.asarray(mean, dtype=np.float64)
    return {"q": np.repeat(mean[:, None], len(Q), axis=1), "mean": mean, "std": np.zeros_like(mean)}


def distance(a, b):
    return {"w1": float(np.abs(a["q"] - b["q"]).mean()), "mean_err": float(np.abs(a["mean"] - b["mean"]).mean()),
            "std_err": float(np.abs(a["std"] - b["std"]).mean())}


def pixel_scores(pred, real, src, tgt_mean, dev, label):
    """PSNR / SSIM / edge correlation of `pred` against the aligned real target, with the same convention as the
    table the numbers are compared with: one batch score over the 300 PASTIS patches, mean of per-patch scores
    on SpaceNet 6."""
    if label == "pastis":
        return fidelity(pred.to(dev), real.to(dev), src.to(dev), torch.as_tensor(tgt_mean, dtype=torch.float32, device=dev))["translation"]
    rows = [fidelity(pred[i:i + 1].to(dev), real[i:i + 1].to(dev), src[i:i + 1].to(dev),
                     torch.as_tensor(tgt_mean, dtype=torch.float32, device=dev))["translation"] for i in range(len(real))]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def evaluate(generators, src_data, tgt_data, z, tgt_mean, floor_pair, dev, label, match_ref):
    """src_data/tgt_data: {sensor: tensor}. floor_pair: (stats_a, stats_b) of the same real target sensor.
    match_ref: {sensor: unlabeled images} whose statistics drive the classical mean/std and histogram matching
    (PASTIS: the training split; SpaceNet 6: all patches of that sensor, no labels or pairing used)."""
    out = {}
    for s, t in ORDERED if label == "pastis" else [(OPT, SAR), (SAR, OPT)]:
        key = f"{s}->{t}"
        real = stats(tgt_data[t])
        out[key] = {"copy_source": distance(stats(src_data[s]), real),
                    "constant_target_mean": distance(const_stats(tgt_mean[t]), real),
                    "floor_real_vs_real": distance(*floor_pair[t]), "generators": {}}
        # classical, non-learned translations of the source image into the target sensor's statistics
        for name, fn in (("mean_std_matching", meanstd_match), ("histogram_matching", hist_match)):
            matched = fn(src_data[s], match_ref[t], match_ref[s])
            out[key][name] = distance(stats(matched), real)
            out[key][name + "_pixel"] = pixel_scores(matched, tgt_data[t], src_data[s], tgt_mean[t], dev, label)
        for name, g in generators.items():
            out[key]["generators"][name] = distance(stats(translate(g, src_data[s], z[t], dev)), real)
        print(f"  [{label}] {key} done", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc_dir", default="outputs_pastis_fixed")
    ap.add_argument("--ckpt", default="results/objective3/ckpt")
    ap.add_argument("--sn6", default="data/spacenet6_dataset")
    ap.add_argument("--out", default="results/objective3/distribution_metrics.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = apply_dataset(load_config(None), "pastis")
    root = cfg["data"]["data_dir"]
    enc = load_models(args.enc_dir, cfg, dev)
    tr = {d: load_domain(root, d, "train")[0] for d in SENSORS}
    va = {d: load_domain(root, d, "val")[0] for d in SENSORS}
    z = canonical_styles(enc, tr, dev)

    gens = {"published": load_generator(os.path.join(args.enc_dir, "generator.pth"), cfg, dev)}
    for seed in args.seeds:
        for name in ["full"] + [f"hold_{a}_{b}" for a, b in PAIRS]:
            gens[f"seed{seed}_{name}"] = load_generator(os.path.join(args.ckpt, f"seed{seed}_{name}", "generator.pth"), cfg, dev)
    print(f"[*] {len(gens)} generators, device={dev}", flush=True)

    results = {"quantiles": "1..99% (99 levels)", "pastis": None, "sn6": None}
    floor = {d: (stats(tr[d]), stats(va[d])) for d in SENSORS}
    results["pastis"] = evaluate(gens, va, va, z, {d: tr[d].mean(dim=(0, 2, 3)).numpy() for d in SENSORS}, floor, dev, "pastis", tr)

    # SpaceNet 6: patches are ordered by tile, so the first half and the second half come from different tiles. The unlabeled
    # statistics that the classical matching and the constant image use (and the floor's reference) come from the first
    # half only; every method is scored on the second half, so nothing is fitted to the patches it is scored on.
    sn6 = {OPT: load_patches(args.sn6, OPT), SAR: load_patches(args.sn6, SAR)}
    half = len(sn6[OPT]) // 2
    ref, test = {d: sn6[d][:half] for d in sn6}, {d: sn6[d][half:] for d in sn6}
    floor6 = {d: (stats(ref[d]), stats(test[d])) for d in sn6}
    results["sn6"] = evaluate(gens, test, test, z, {d: ref[d].mean(dim=(0, 2, 3)).numpy() for d in sn6}, floor6, dev, "sn6", ref)
    results["sn6_n_patches"] = len(test[OPT])
    results["sn6_note"] = "scored on the second half of the patches; matching statistics and the constant image from the first half"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    print("[*] saved", args.out, flush=True)


if __name__ == "__main__":
    main()
