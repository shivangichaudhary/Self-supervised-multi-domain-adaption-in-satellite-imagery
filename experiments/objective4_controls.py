"""Rounds 6 and 7, two controls: shuffled pairs and paired image translation.

Pre-registered in results/objective4_controls/PREREGISTRATION.md (written before any run of this script; every setting below is the one fixed
there). Same data, split, round-6 teachers and round-7 first-hop students as before; the comparison rows (paired_distill, chain, adabn,
gen_test_time) are read from the earlier metrics files by experiments/summarize_controls.py. **Labels of regions B, B1, B2 are never used**
(`Xtr` holds image tensors only; the label tensors of the training split are not touched below).

Per seed and target sensor t (SPOT, SAR; the other sensor is the bridge b of the chain), rows on the 300 held-out patches:
  shuffled_distill       round-6 student recipe (30 ep, 600 pairs of B) with soft labels taken from a different patch of B (random derangement)
  chain_shuffled_hop2    round-7 second hop (60 ep, 300 pairs of B2) with the bridge student's soft labels taken from a different B2 patch
  translate_L1           a U-Net trained on the 600 pairs of B to map the t image to the Sentinel-2 image (L1 loss), then the teacher on the output
  translate_L1_adabn     the same, with the teacher's BatchNorm statistics re-estimated on the translated t training images
  translate_adv(_adabn)  the same with a pix2pix-style loss (LSGAN + 100 x L1)
The translation rows also store the PSNR (dB, range 2) of the translated held-out images against the real held-out Sentinel-2 images.

    python experiments/objective4_controls.py            # 5 seeds, resumable per row
    python experiments/objective4_controls.py --smoke    # tiny run to check the code (numbers meaningless)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from utils.seed import set_seed  # noqa: E402
from utils.seg_experiment import SENSORS, load_domain, adabn, load_segmenter, predict_probs, seg_metrics  # noqa: E402
from objective4_paired import train_student, augment_pair, S2, TARGETS, STUDENT_EPOCHS  # noqa: E402
from objective3_chain import CHAIN_EPOCHS, BRIDGE  # noqa: E402

TRANSLATOR_STEPS = 3000
RECIPES = ("L1", "adv")


def derangement(n, seed):
    """A random permutation of 0..n-1 without fixed points (no patch keeps its own pair)."""
    rng = np.random.RandomState(seed)
    ar = np.arange(n)
    while True:
        p = rng.permutation(n)
        if not (p == ar).any():
            return torch.from_numpy(p)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class Translator(nn.Module):
    """Plain U-Net, 4 -> 4 channels, tanh output (images live in [-1, 1])."""

    def __init__(self, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.e1, self.e2, self.e3, self.b = block(4, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])
        self.pool = nn.MaxPool2d(2)
        self.u3, self.d3 = nn.ConvTranspose2d(c[3], c[2], 2, 2), block(c[2] * 2, c[2])
        self.u2, self.d2 = nn.ConvTranspose2d(c[2], c[1], 2, 2), block(c[1] * 2, c[1])
        self.u1, self.d1 = nn.ConvTranspose2d(c[1], c[0], 2, 2), block(c[0] * 2, c[0])
        self.out = nn.Conv2d(c[0], 4, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        b = self.b(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return torch.tanh(self.out(d1))


class PatchD(nn.Module):
    """Conditional PatchGAN: input = target image and (real or translated) Sentinel-2 image, 8 channels; five convolutions."""

    def __init__(self):
        super().__init__()

        def cb(i, o, s, bn=True):
            return [nn.Conv2d(i, o, 4, s, 1, bias=not bn)] + ([nn.BatchNorm2d(o)] if bn else []) + [nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*cb(8, 64, 2, False), *cb(64, 128, 2), *cb(128, 256, 2), *cb(256, 512, 1), nn.Conv2d(512, 1, 4, 1, 1))

    def forward(self, x):
        return self.net(x)


def train_translator(Xt, Xs, device, seed, steps, adv, log, batch=16):
    """Maps Xt (N,4,H,W) to Xs (N,4,H,W), the co-registered Sentinel-2 images of the same patches. Final weights are returned."""
    set_seed(seed)
    G = Translator().to(device)
    if adv:
        optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        D = PatchD().to(device)
        optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    else:
        optG = torch.optim.AdamW(G.parameters(), lr=1e-3, weight_decay=1e-4)
    lr0 = optG.param_groups[0]["lr"]
    warm = max(1, int(0.05 * steps))
    lr_at = lambda s: (s + 1) / warm if s < warm else max(1e-2, 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    Xg, Yg = Xt.to(device), Xs.to(device)
    N = len(Xg)
    perm, pos = torch.randperm(N, device=device), 0
    t0 = time.time()
    G.train()
    for s in range(steps):
        if pos + batch > N:
            perm, pos = torch.randperm(N, device=device), 0
        idx = perm[pos:pos + batch]
        pos += batch
        x, y = augment_pair(Xg[idx], Yg[idx])
        f = lr_at(s)
        for g in optG.param_groups:
            g["lr"] = lr0 * f
        fake = G(x)
        l1 = F.l1_loss(fake, y)
        if adv:
            for g in optD.param_groups:
                g["lr"] = lr0 * f
            dr, dfk = D(torch.cat([x, y], 1)), D(torch.cat([x, fake.detach()], 1))
            lossD = 0.5 * (F.mse_loss(dr, torch.ones_like(dr)) + F.mse_loss(dfk, torch.zeros_like(dfk)))
            optD.zero_grad()
            lossD.backward()
            optD.step()
            dg = D(torch.cat([x, fake], 1))
            lossG = F.mse_loss(dg, torch.ones_like(dg)) + 100.0 * l1
        else:
            lossG = l1
        optG.zero_grad()
        lossG.backward()
        optG.step()
        if s == 0 or (s + 1) % 500 == 0 or s + 1 == steps:
            log(f"      translator {'adv' if adv else 'L1'} step {s + 1:04d}/{steps}  L1 {l1.item():.4f}  ({(time.time() - t0) / (s + 1):.3f} s/step)")
    G.eval()
    del Xg, Yg, optG
    torch.cuda.empty_cache()
    return G


@torch.no_grad()
def apply_translator(G, X, device, chunk=32):
    return torch.cat([G(X[i:i + chunk].to(device)).cpu() for i in range(0, len(X), chunk)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data_dir", default="data/france_dataset_season")
    ap.add_argument("--teacher_dir", default="results/objective4_paired", help="round-6 teachers (trained on region A only)")
    ap.add_argument("--hop1_dir", default="results/objective3_chain", help="round-7 first-hop students")
    ap.add_argument("--out", default="results/objective4_controls")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets and few steps, to check that the code runs (numbers meaningless)")
    ap.add_argument("--only", choices=["all", "shuffle", "translate"], default="all",
                    help="which control to run (execution order only; the settings are the pre-registered ones)")
    args = ap.parse_args()
    do_shuffle, do_translate = args.only in ("all", "shuffle"), args.only in ("all", "translate")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out, "smoke") if args.smoke else args.out
    os.makedirs(out, exist_ok=True)
    tr = {d: load_domain(args.data_dir, d, "train") for d in SENSORS}
    va = {d: load_domain(args.data_dir, d, "val") for d in SENSORS}
    if args.smoke:
        tr = {d: (X[:64], M[:64]) for d, (X, M) in tr.items()}
        va = {d: (X[:24], M[:24]) for d, (X, M) in va.items()}
    Xtr = {d: tr[d][0] for d in SENSORS}               # image tensors only; the training label tensors are not used below
    N = len(Xtr[S2])
    idx = torch.arange(N)
    iB, iB2 = idx[idx % 2 == 1], idx[idx % 4 == 3]
    s_ep, c_ep, steps = (1, 1, 30) if args.smoke else (STUDENT_EPOCHS, CHAIN_EPOCHS, TRANSLATOR_STEPS)
    print(f"[*] device={dev} seeds={args.seeds} B {len(iB)} / B2 {len(iB2)} patches, students {s_ep}/{c_ep} ep, translators {steps} steps, out={out}",
          flush=True)

    mpath = os.path.join(out, "metrics.json")
    R = json.load(open(mpath)) if os.path.exists(mpath) else {}
    log = lambda s: print(s, flush=True)

    for seed in args.seeds:
        S = R.setdefault(str(seed), {})
        for t in TARGETS:
            S.setdefault(t, {})
        save = lambda: json.dump(R, open(mpath, "w"), indent=1)
        print(f"\n===== seed {seed} =====", flush=True)

        ck = os.path.join(args.teacher_dir, f"seed{seed}_teacher.pth")
        assert os.path.exists(ck), f"missing round-6 teacher {ck}"
        T = load_segmenter(ck, dev)
        ad = {t: adabn(T, Xtr[t], dev) for t in TARGETS}
        P_B = None

        def score(t, name, model, X, t1, extra=None):
            S[t][name] = seg_metrics(predict_probs(model, X, dev), va[t][1])
            if extra:
                S[t][name].update(extra)
            save()
            log(f"    {t:14s} {name:22s} mIoU {S[t][name]['mIoU']:6.2f}  ({time.time() - t1:.0f}s)")

        for t in TARGETS:
            b = BRIDGE[t]
            # ---- control 1a: shuffled pairs in the round-6 setting
            if do_shuffle and "shuffled_distill" not in S[t]:
                t1 = time.time()
                if P_B is None:
                    P_B = predict_probs(T, Xtr[S2][iB], dev).half()            # teacher on the Sentinel-2 images of B
                perm = derangement(len(iB), 1000 + seed)
                assert not (perm == torch.arange(len(iB))).any()
                st = train_student(ad[t], Xtr[t][iB], P_B[perm], dev, seed, s_ep, log=log)
                score(t, "shuffled_distill", st, va[t][0], t1)
                del st
                torch.cuda.empty_cache()
            # ---- control 1b: shuffled second hop of the chain
            if do_shuffle and "chain_shuffled_hop2" not in S[t]:
                t1 = time.time()
                hop1b = load_segmenter(os.path.join(args.hop1_dir, f"seed{seed}_{b}_hop1.pth"), dev)
                P = predict_probs(hop1b, Xtr[b][iB2], dev).half()              # bridge student on the bridge images of B2
                perm = derangement(len(iB2), 2000 + seed)
                assert not (perm == torch.arange(len(iB2))).any()
                st = train_student(ad[t], Xtr[t][iB2], P[perm], dev, seed, c_ep, log=log)
                score(t, "chain_shuffled_hop2", st, va[t][0], t1)
                del st, hop1b, P
                torch.cuda.empty_cache()
            # ---- control 2: paired image translation, then the teacher
            for recipe in (RECIPES if do_translate else ()):
                n1, n2 = f"translate_{recipe}", f"translate_{recipe}_adabn"
                if n1 in S[t] and n2 in S[t]:
                    continue
                t1 = time.time()
                G = train_translator(Xtr[t][iB], Xtr[S2][iB], dev, seed, steps, recipe == "adv", log)
                Xv = apply_translator(G, va[t][0], dev)
                psnr = float(10 * torch.log10(4.0 / F.mse_loss(Xv, va[S2][0])))
                score(t, n1, T, Xv, t1, {"psnr": psnr})
                Tm = adabn(T, apply_translator(G, Xtr[t], dev), dev)             # BatchNorm statistics from the translated t training images
                score(t, n2, Tm, Xv, t1, {"psnr": psnr})
                log(f"    {t:14s} {recipe:4s} translation PSNR {psnr:.2f} dB")
                del G, Xv, Tm
                torch.cuda.empty_cache()
            log(f"  seed {seed} {t}: " + " | ".join(f"{k} {v['mIoU']:.2f}" for k, v in S[t].items()))
        del T, ad, P_B
        torch.cuda.empty_cache()
    print("\n[*] saved", mpath, flush=True)


if __name__ == "__main__":
    main()
