"""EXPLORATORY, designed after seeing E1a (CPU). Two questions the planned controls left open.
1. Size: planned "size-matched" Tap-I subsets were not matched, because Int-I (62-79 units) is larger than Tap-I (18-37).
   Here random Int-I subsets are cut down to Tap-I's size and collapsed.
2. Resolution: how finely must order be kept? Collapse Int-I only WITHIN K phase-ordered bins, against K random bins of equal size.
Usage: explore_order.py [output|E] [device]. 'E' = post hoc regrouping (phase from the excitatory peak).
"allI_*" conditions do the same to the whole active inhibitory population, so no tap/inter-tap cut-off is involved.
Seven cues, 0.2 to 0.8. Same rhythm rule and same statistic as E1a."""
import argparse
import sys
import time

import numpy as np
import torch

import run as R
from zaext import core as C, e1

torch.set_num_threads(2)
CU = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


@torch.no_grad()
def binned(net, cue, x, lab, share, n, out_from):
    """Each unit with lab > 0 sends its average share of its bin's summed rate. lab = 0: the unit sends its own rate."""
    a = net.cfg.alpha
    cue = torch.tensor(cue, dtype=net.dtype, device=net.device)
    drv, WT = a * (net.brec + cue[:, None] * net.Wcue), a * net.W.T
    free, B = (lab == 0).to(net.dtype), int(lab.max()) + 1
    o = torch.empty(n - out_from, len(cue), dtype=net.dtype, device=net.device)
    x = x.clone()
    r = x.clamp_min(0)
    for t in range(n):
        tot = torch.zeros(len(cue), B, dtype=net.dtype, device=net.device).scatter_add_(1, lab, r)
        x = torch.addmm(drv, r * free + share * tot.gather(1, lab) * (1 - free), WT).add_(x, alpha=1 - a)
        r = x.clamp_min(0)
        if t >= out_from:
            o[t - out_from] = r @ net.Wout + net.bout
    return o.cpu().numpy()


if __name__ == "__main__":
    REF, DEV = (sys.argv[1:] + ["output", "cpu"][len(sys.argv) - 1:])[:2]
    j = R.Job(argparse.Namespace(stage="explore", smoke=False, device=DEV, out="results", ref=REF, thr=None, stop_at=9e9,
                                 ckpt=str(R.zaext.REPRO / "results/rnn/train_adam/checkpoint.pt")))
    res = {}
    for k, s in enumerate(j.seeds):
        t0 = time.time()
        n = j.net(k)
        g, rng = j.groups(n), np.random.default_rng(3000 + s)
        if g is None:
            print(s, "too few units")
            continue
        b = e1.intact(n, g, CU)
        Z, m = g["IntI"], min(len(g["IntI"]), len(g["TapI"]))
        cond = {"all": [Z], "TapI": [g["TapI"]]}
        cond.update({f"sub_{d}": [rng.choice(Z, m, replace=False)] for d in range(8)})
        for K in (2, 4, 8):
            cond[f"phase{K}"] = e1.split_phase(Z, g["phase"], K)
            cond.update({f"rand{K}_{d}": np.array_split(rng.permutation(Z), K) for d in range(4)})
        I = np.concatenate([g["TapI"], g["IntI"]])
        q0 = (g["phase"] + 0.25) % 1.0                 # cut the cycle far from the inhibitory cluster
        cond["allI_1"] = [I]
        for K in (2, 4, 8):
            cond[f"allI_phase{K}"] = e1.split_phase(I, q0, K)
            cond.update({f"allI_rand{K}_{d}": np.array_split(rng.permutation(I), K) for d in range(4)})
        rows = [(c, i) for c in cond for i in range(len(CU)) if np.isfinite(b["P"][i])]
        lab, sh = np.zeros((len(rows), n.N), int), np.zeros((len(rows), n.N))
        for q, (c, i) in enumerate(rows):
            for h, u in enumerate(cond[c]):
                w = b["mean_rate"][i][u]
                if w.sum() > 0:
                    lab[q, u], sh[q, u] = h + 1, w / w.sum()
        o = binned(n, [CU[i] for _, i in rows], b["x"][[i for _, i in rows]], torch.tensor(lab, device=DEV), torch.tensor(sh, dtype=n.dtype, device=DEV), 7500, 3000)
        rec = {}
        for q, (c, i) in enumerate(rows):
            h = C.rhythm(o[:, q], b["out_amp"][i])
            rec.setdefault(c, []).append(h["period"] / b["P"][i] if h["label"] == "oscillating" else 0.0)
        fam = lambda p: [v for c, v in rec.items() if c == p or c.startswith(p.rstrip("_") + "_")]
        res[s] = {"n_IntI": len(Z), "n_TapI": m, "records": rec, "frac_osc": {p: float(np.mean(np.array(fam(p)) > 0))
                  for p in ("all", "TapI", "sub_", "phase2", "rand2", "phase4", "rand4", "phase8", "rand8", "allI_1", "allI_phase2", "allI_rand2", "allI_phase4", "allI_rand4", "allI_phase8", "allI_rand8")}}
        R.save(R.ROOT / f"results/explore_order_{REF}.json", res)
        print(s, {p: round(v, 2) for p, v in res[s]["frac_osc"].items()}, f"{time.time() - t0:.0f}s", flush=True)
