"""POST HOC: key measures with corrected groups under no noise, mean input only, and full training noise.
One spectral rule for "rhythm kept" in all three (see DESIGN.md). Seven cues. Usage: check_full_noise.py [device] [seeds...]"""
import argparse
import math
import sys
import time

import numpy as np
import torch

import run as R
from check_mean_input import mean_input
from zaext import e1

CU = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


@torch.no_grad()
def sim(net, cue, x, lab, share, n, out_from, noisy, seed):
    c = net.cfg
    a, dv, dt = c.alpha, net.device, net.dtype
    cue = torch.tensor(cue, dtype=dt, device=dv)
    gen = torch.Generator(device=dv).manual_seed(seed)
    base = a * net.brec
    clean = base + a * cue[:, None] * net.Wcue
    s_in, s_rec = math.sqrt(2 * c.tau / c.dt) * c.sigma_in, math.sqrt(2 * a) * c.sigma_rec
    WT, free, B = a * net.W.T, (lab == 0).to(dt), int(lab.max()) + 1
    o = torch.empty(n - out_from, len(cue), dtype=dt, device=dv)
    x = x.clone()
    r = x.clamp_min(0)
    for t in range(n):
        tot = torch.zeros(len(cue), B, dtype=dt, device=dv).scatter_add_(1, lab, r)
        drv = clean
        if noisy:
            u = torch.randn(len(cue), 2, generator=gen, device=dv, dtype=dt) * s_in
            u[:, 0] += cue
            u.clamp_(min=0)
            drv = base + a * (u[:, :1] * net.Wcue + u[:, 1:] * net.Wstim) + s_rec * torch.randn(x.shape, generator=gen, device=dv, dtype=dt)
        x = torch.addmm(drv, r * free + share * tot.gather(1, lab) * (1 - free), WT).add_(x, alpha=1 - a)
        r = x.clamp_min(0)
        if t >= out_from:
            o[t - out_from] = r @ net.Wout + net.bout
    return o.cpu().numpy().astype(float)


def spectrum(y):
    """SD, period of the spectral peak (1.2-20 Hz), share of 0.5-50 Hz power within 15% of the peak."""
    if not np.isfinite(y).all() or np.abs(y).max() > 1e3:
        return np.nan, np.nan, 0.0
    n = 2**16
    P, f = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y)), n))**2, np.fft.rfftfreq(n, 1e-3)
    k = (f > 1.2) & (f < 20)
    f0 = f[k][P[k].argmax()]
    return y.std(), 1000 / f0, P[np.abs(f / f0 - 1) < 0.15].sum() / max(P[(f > 0.5) & (f < 50)].sum(), 1e-30)


if __name__ == "__main__":
    dev, seeds = (sys.argv[1:2] or ["cuda"])[0], [int(s) for s in sys.argv[2:]]
    torch.set_num_threads(2)
    j = R.Job(argparse.Namespace(stage="noise", smoke=False, device=dev, out="results", ref="E", thr=None, stop_at=9e9,
                                 ckpt=str(R.zaext.REPRO / "results/rnn/train_adam/checkpoint.pt")))
    for k, s in enumerate(j.seeds):
        if seeds and s not in seeds:
            continue
        t0, res = time.time(), {}
        for mode in ("clean", "mean", "full"):
            n = j.net(k)
            m0 = n.to(n.dtype)                          # network that sets groups, shares and start states
            if mode != "clean":
                m0.brec = m0.brec + mean_input(n.cfg) * n.Wstim
            g, rng = j.groups(m0), np.random.default_rng(4000 + s)
            b = e1.intact(m0, g, CU)
            Z, Y = g["IntI"], g["TapI"]
            I, q0 = np.concatenate([Y, Z]), (g["phase"] + 0.25) % 1.0
            cond = {"none": [], "IntI": [Z], "TapI": [Y], "allI_1": [I]}
            cond.update({f"sub_{d}": [rng.choice(Y, len(Z), replace=False)] for d in range(8)})
            for K in (4, 8):
                cond[f"phase{K}"] = e1.split_phase(I, q0, K)
                cond.update({f"rand{K}_{d}": np.array_split(rng.permutation(I), K) for d in range(4)})
            rows = [(c, i) for c in cond for i in range(len(CU)) if np.isfinite(b["P"][i])]
            lab, sh = np.zeros((len(rows), n.N), int), np.zeros((len(rows), n.N))
            for q, (c, i) in enumerate(rows):
                for h, u in enumerate(cond[c]):
                    w = b["mean_rate"][i][u]
                    if w.sum() > 0:
                        lab[q, u], sh[q, u] = h + 1, w / w.sum()
            net = n if mode == "full" else m0           # full noise brings its own mean
            o = sim(net, [CU[i] for _, i in rows], b["x"][[i for _, i in rows]], torch.tensor(lab, device=dev),
                    torch.tensor(sh, dtype=n.dtype, device=dev), 13000, 3000, mode == "full", 100 + s)
            sp = {(c, i): spectrum(o[:, q]) for q, (c, i) in enumerate(rows)}
            rec = {}
            for (c, i), (sd, P, sharp) in sp.items():
                a0, P0, s0 = sp["none", i]
                kept = np.isfinite(sd) and sd >= 0.1 * a0 and sharp >= 0.5 * s0
                rec.setdefault(c, []).append({"cue": CU[i], "kept": bool(kept), "ratio": P / P0, "sharp": sharp, "sd_ratio": sd / a0})
            res[mode] = {"n_IntI": len(Z), "n_TapI": len(Y), "intact_clean_period": b["P"], "intact_period": [sp["none", i][1] for i in range(len(CU)) if ("none", i) in sp],
                         "intact_sharpness": [sp["none", i][2] for i in range(len(CU)) if ("none", i) in sp], "records": rec}
        R.save(R.ROOT / f"results_noise_check/full_noise/seed{s}.json", res)
        print(s, f"{time.time() - t0:.0f}s", flush=True)
