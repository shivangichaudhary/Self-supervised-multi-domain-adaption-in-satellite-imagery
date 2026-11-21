"""Does the training objective degrade a good starting point?  A generator that starts as mean/std matching.

experiments/diagnose_generator.py found that the AdaIN generator misses the target sensor's basic pixel statistics in most
directions (into SAR its output has about 5x the real pixel SD; into Sentinel-2 its patch-mean error is 2-3x that of
mean/std matching), and that a random style vector is as good as the correct one for those targets. This script asks
whether the same training recipe, started from the classical solution instead of from scratch, keeps or loses it.

Residual generator:   out = clamp( affine(x; source -> target) + R(x, z), -1, 1 )
  affine   the per-channel mean/std match of experiments' baseline (statistics of the training split of the source and the
           target sensor, fixed constants); the identity when source == target
  R        the unchanged UnifiedSatelliteGenerator, with its last convolution initialised to zero, so that before training the
           output is exactly the mean/std-matched image (checked below against utils.seg_experiment.meanstd_match)
Everything else is the Objective 3 recipe of train_generator.py: same data, losses and weights (adv/sty/cyc/sem/id/edge =
1/1/10/2/1/2), optimiser, schedule, 12 epochs, seed 0, frozen encoder. The geometric loss is omitted because it is zero when
no angle domain is used. After every epoch the generator is scored on the 300 held-out patches in all six directions, so the
trajectory shows whether training moves the output away from, or towards, the target statistics.

Nothing is tuned: one run, whatever happens is reported.

    python experiments/residual_generator.py --train_on_translated
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import load_config, apply_dataset
from data.dataset import MultiSensorSatelliteDataset
from experiments.distribution_metrics import stats, distance
from models.discriminator import MultiDomainProjectionDiscriminator
from models.generator import UnifiedSatelliteGenerator
from models.losses import MultiDomainLosses
from utils.seed import set_seed
from utils.seg_experiment import (SENSORS, load_domain, load_models, canonical_styles, meanstd_match, train_segmenter,
                                  load_segmenter, predict_probs, seg_metrics, fidelity)

S2 = "sentinel2"
TARGETS = ["spot6", "sentinel1_sar"]
ORDERED = [(a, b) for a in SENSORS for b in SENSORS if a != b]


class ResidualGenerator(nn.Module):
    def __init__(self, base, train_data):
        """base: UnifiedSatelliteGenerator; train_data: {sensor: (N,4,H,W) training images} for the affine constants."""
        super().__init__()
        self.base = base
        nn.init.zeros_(base.out_conv[1].weight)       # R(x, z) = tanh(0) = 0 at the start
        nn.init.zeros_(base.out_conv[1].bias)
        self.idx = {d: i for i, d in enumerate(SENSORS)}
        self.register_buffer("mu", torch.stack([train_data[d].mean(dim=(0, 2, 3)) for d in SENSORS]))
        self.register_buffer("sd", torch.stack([train_data[d].std(dim=(0, 2, 3)) + 1e-6 for d in SENSORS]))

    def affine(self, x, src, tgt):
        n = len(x)
        src = [src] * n if isinstance(src, str) else src
        tgt = [tgt] * n if isinstance(tgt, str) else tgt
        i = torch.tensor([self.idx[s] for s in src], device=x.device)
        j = torch.tensor([self.idx[t] for t in tgt], device=x.device)
        v = lambda a, k: a[k].view(n, -1, 1, 1)
        return (x - v(self.mu, i)) / v(self.sd, i) * v(self.sd, j) + v(self.mu, j)

    def forward(self, x, z, src, tgt):
        return (self.affine(x, src, tgt) + self.base(x, z)).clamp(-1, 1)

    def extract_content(self, x):
        return self.base.extract_content(x)


@torch.no_grad()
def translate_pair(g, X, z, src, tgt, dev, chunk=32):
    out = []
    for i in range(0, len(X), chunk):
        xb = X[i:i + chunk].to(dev)
        out.append(g(xb, z.expand(len(xb), -1), src, tgt).cpu())
    return torch.cat(out)


def evaluate(g, va, z, real, tgt_mean, dev):
    was_training = g.training
    g.eval()
    res = {}
    for s, t in ORDERED:
        pred = translate_pair(g, va[s], z[t], s, t, dev)
        res[f"{s}->{t}"] = {"fidelity": fidelity(pred.to(dev), va[t].to(dev), va[s].to(dev), tgt_mean[t])["translation"],
                            "distribution": distance(stats(pred), real[t])}
    g.train(was_training)
    return res


def point(epoch, res):
    return {"epoch": epoch, "mean_psnr": sum(v["fidelity"]["psnr"] for v in res.values()) / len(res),
            "mean_w1": sum(v["distribution"]["w1"] for v in res.values()) / len(res),
            "psnr": {k: v["fidelity"]["psnr"] for k, v in res.items()}, "w1": {k: v["distribution"]["w1"] for k, v in res.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--enc_dir", default="outputs_pastis_fixed")
    ap.add_argument("--out", default="results/objective3_diagnostics")
    ap.add_argument("--seg_model", default="results/objective4_extra/seed0_source_only.pth")
    ap.add_argument("--season", default="data/france_dataset_season")
    ap.add_argument("--train_on_translated", action="store_true", help="also retrain the segmenter on S2 images translated into the target style")
    ap.add_argument("--seg_epochs", type=int, default=40)
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and 1 epoch, to check that the code runs (numbers are meaningless)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = apply_dataset(load_config(None), "pastis")
    cfg["seed"] = args.seed
    cfg["generator"]["epochs"] = 1 if args.smoke else args.epochs
    cfg["generator"]["excluded_pairs"] = []
    gc, dc = cfg["generator"], cfg["data"]
    root = dc["data_dir"]
    out_dir = os.path.join(args.out, "smoke" if args.smoke else f"residual_seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    enc = load_models(args.enc_dir, cfg, dev)
    tr = {d: load_domain(root, d, "train")[0] for d in SENSORS}
    va = {d: load_domain(root, d, "val")[0] for d in SENSORS}
    if args.smoke:
        va = {d: X[:24] for d, X in va.items()}
    z = canonical_styles(enc, tr, dev)
    real = {d: stats(va[d]) for d in SENSORS}
    tgt_mean = {d: tr[d].mean(dim=(0, 2, 3)).to(dev) for d in SENSORS}

    set_seed(args.seed)
    G = ResidualGenerator(UnifiedSatelliteGenerator(gc["in_channels"], gc["out_channels"], gc["latent_dim"], gc["dim"],
                                                    gc["num_resblocks"]), tr).to(dev)
    D = MultiDomainProjectionDiscriminator(gc["in_channels"], gc["latent_dim"], gc["dim"]).to(dev)
    L = MultiDomainLosses(lambda_adv=gc["lambda_adv"], lambda_sty=gc["lambda_sty"], lambda_cyc=gc["lambda_cyc"], lambda_sem=gc["lambda_sem"],
                          lambda_id=gc["lambda_id"], lambda_geo=gc["lambda_geo"], lambda_edge=gc.get("lambda_edge", 2.0)).to(dev)
    opt_g = optim.Adam(G.parameters(), lr=gc["lr_g"], betas=(gc["beta1"], gc["beta2"]))
    opt_d = optim.Adam(D.parameters(), lr=gc["lr_d"], betas=(gc["beta1"], gc["beta2"]))
    sch_g = optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=gc["epochs"], eta_min=1e-5)
    sch_d = optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=gc["epochs"], eta_min=1e-5)

    state_path = os.path.join(out_dir, "state.pt")
    traj, epoch0 = [], 0
    if os.path.exists(state_path):                  # resume after a kill (sampling order after the resume differs from an uninterrupted run)
        st = torch.load(state_path, map_location=dev, weights_only=False)
        G.load_state_dict(st["G"]); D.load_state_dict(st["D"]); opt_g.load_state_dict(st["opt_g"]); opt_d.load_state_dict(st["opt_d"])
        sch_g.load_state_dict(st["sch_g"]); sch_d.load_state_dict(st["sch_d"])
        traj, epoch0 = st["traj"], st["epoch"]
        print(f"--- resuming after epoch {epoch0}", flush=True)
    else:
        r0 = evaluate(G, va, z, real, tgt_mean, dev)
        traj.append(point(0, r0))
        # sanity: before training the generator IS the mean/std baseline
        worst = 0.0
        for s, t in ORDERED:
            ref = meanstd_match(va[s], tr[t], tr[s])
            f = fidelity(ref.to(dev), va[t].to(dev), va[s].to(dev), tgt_mean[t])["translation"]["psnr"]
            worst = max(worst, abs(f - r0[f"{s}->{t}"]["fidelity"]["psnr"]))
        print(f"epoch 0 (= mean/std matching): mean PSNR {traj[0]['mean_psnr']:.2f} dB, W1 {traj[0]['mean_w1']:.3f}; "
              f"max |PSNR - meanstd_match PSNR| = {worst:.4f} dB", flush=True)
        assert worst < 0.05, "residual generator at initialisation does not reproduce mean/std matching"

    ds = MultiSensorSatelliteDataset(root_dir=root, domains=dc["domains"], split="train", excluded_pairs=[], preload=True)
    if args.smoke:
        ds.all_samples = ds.all_samples[:64]
    loader = DataLoader(ds, batch_size=dc["batch_size"], shuffle=True, drop_last=True)

    for epoch in range(epoch0 + 1, gc["epochs"] + 1):
        G.train()
        t0 = time.time()
        tot_d = tot_g = 0.0
        for b in loader:
            xs, xt = b["src_img"].to(dev), b["tgt_img"].to(dev)
            a_s, a_t = b["src_angle_deg"].to(dev), b["tgt_angle_deg"].to(dev)
            src, tgt = b["src_domain"], b["tgt_domain"]
            with torch.no_grad():
                z_s, z_t = enc(xs, angle_deg=a_s), enc(xt, angle_deg=a_t)
            opt_d.zero_grad()
            x_fake = G(xs, z_t, src, tgt)
            loss_d = L.d_loss(D(xt, z_t), D(x_fake.detach(), z_t))
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
            opt_d.step()
            tot_d += loss_d.item()

            opt_g.zero_grad()
            loss_adv = L.g_adv_loss(D(x_fake, z_t)) * gc["lambda_adv"]
            loss_sty = L.style_recon_loss(enc(x_fake, angle_deg=a_t), z_t) * gc["lambda_sty"]
            loss_cyc = L.cycle_consistency_loss(G(x_fake, z_s, tgt, src), xs) * gc["lambda_cyc"]
            loss_sem = L.semantic_preservation_loss(G.extract_content(x_fake), G.extract_content(xs).detach()) * gc["lambda_sem"]
            loss_id = L.identity_loss(G(xs, z_s, src, src), xs) * gc["lambda_id"]
            loss_edge = L.edge_preservation_loss(x_fake, xs) * gc.get("lambda_edge", 2.0)
            loss_g = loss_adv + loss_sty + loss_cyc + loss_sem + loss_id + loss_edge
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
            opt_g.step()
            tot_g += loss_g.item()
        sch_g.step()
        sch_d.step()
        res = evaluate(G, va, z, real, tgt_mean, dev)
        traj.append(point(epoch, res))
        print(f"  [Epoch {epoch:02d}/{gc['epochs']:02d}] D Loss: {tot_d / len(loader):.4f} | G Loss: {tot_g / len(loader):.4f} "
              f"(Adv: {loss_adv.item():.2f}, Cyc: {loss_cyc.item():.2f}, Edge: {loss_edge.item():.2f}) | held-out mean PSNR "
              f"{traj[-1]['mean_psnr']:.2f} dB, W1 {traj[-1]['mean_w1']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                    "sch_g": sch_g.state_dict(), "sch_d": sch_d.state_dict(), "traj": traj, "epoch": epoch}, state_path)
    torch.save(G.state_dict(), os.path.join(out_dir, "generator.pth"))

    G.eval()
    final = evaluate(G, va, z, real, tgt_mean, dev)
    R = {"epochs": gc["epochs"], "seed": args.seed, "trajectory": traj, "final": final}
    mpath = os.path.join(out_dir, "metrics.json")
    json.dump(R, open(mpath, "w"), indent=1)
    print("  final PSNR " + " | ".join(f"{k} {v['fidelity']['psnr']:.2f}" for k, v in final.items()), flush=True)

    # downstream effect, same protocol as experiments/generator_variants.py
    if os.path.exists(args.seg_model):
        vs = {t: load_domain(args.season, t, "val") for t in TARGETS}
        Xs2, Ms2 = load_domain(args.season, S2, "train")
        if args.smoke:
            vs = {t: (X[:24], M[:24]) for t, (X, M) in vs.items()}
            Xs2, Ms2 = Xs2[:64], Ms2[:64]
        m0 = load_segmenter(args.seg_model, dev)
        R["test_time"] = {t: seg_metrics(predict_probs(m0, translate_pair(G, vs[t][0], z[S2], t, S2, dev), dev), vs[t][1]) for t in TARGETS}
        print("  test-time translation to S2: " + ", ".join(f"{t} {v['mIoU']:.2f}" for t, v in R["test_time"].items()), flush=True)
        json.dump(R, open(mpath, "w"), indent=1)
        if args.train_on_translated:
            R["train_on_translated"] = {}
            for t in TARGETS:
                t1 = time.time()
                m = train_segmenter(translate_pair(G, Xs2, z[t], S2, t, dev), Ms2, dev, args.seed, epochs=1 if args.smoke else args.seg_epochs, log=lambda s: None)
                R["train_on_translated"][t] = seg_metrics(predict_probs(m, vs[t][0], dev), vs[t][1])
                print(f"  train on S2->{t}: {R['train_on_translated'][t]['mIoU']:.2f} mIoU ({time.time() - t1:.0f}s)", flush=True)
                del m
                torch.cuda.empty_cache()
                json.dump(R, open(mpath, "w"), indent=1)
    else:
        print(f"[!] {args.seg_model} not found: downstream numbers skipped", flush=True)
    print("[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
