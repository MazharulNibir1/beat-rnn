"""Post-hoc (exploratory): repeat silencing, group weights and the Fig 5 plane with phase measured from the mean
excitatory peak instead of the output peak, same 0.2 cut-off. Changes no verdict."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beatrnn import analysis as A                       # noqa: E402
from beatrnn.experiments import clean                   # noqa: E402
from beatrnn.train import load_networks                 # noqa: E402

p, info = load_networks(ROOT / "results/rnn/train_adam/checkpoint.pt", "matched")
cues, out = np.round(np.arange(0.2, 1.001, 0.04), 2), []
for k, seed in enumerate(info["seeds"]):
    net = A.Net(p, k)
    ph, _, x, t = A.peak_phase(net, 0.5)
    m = np.maximum(x[t[0]:t[1], :net.ne], 0).mean(1).argmax() / (t[1] - t[0])
    q, silent, exc = (ph - m) % 1, np.isnan(ph), np.arange(net.N) < net.ne
    tap = (q <= 0.2) | (q >= 0.8)
    M = {"TapE": exc & tap & ~silent, "IntE": exc & ~tap & ~silent, "TapI": ~exc & tap & ~silent, "IntI": ~exc & ~tap & ~silent}
    r = {"seed": seed, "n": {g: int(v.sum()) for g, v in M.items()}, "weights": A.group_weights(net, M)[0], "silencing": {}}
    base = A.tempo_sweep(net, cues, 6000, 8000)[0]
    r["period_span_intact"] = np.ptp(base[np.isfinite(base)])
    for g, v in M.items():
        P, _ = A.tempo_sweep(net, cues, 6000, 8000, silence=v)
        f = np.isfinite(P)
        r["silencing"][g] = {"frac_osc": f.mean(), "period_span": np.ptp(P[f]) if f.any() else None}
    # Fig 5 plane: variance captured when each unit is scaled by its maximum, or not scaled
    gen = torch.Generator(device="cuda").manual_seed(seed)
    c = torch.rand(100, generator=gen, device="cuda").cpu().numpy() * 1.2 - 1
    _, X, _ = A.simulate(net, c, 500, x_init=A.balance_inits(net, A.groups(net)["masks"], 100, gen), keep="x", keep_from=0)
    F = X.reshape(-1, net.N).double()
    for n, G in (("raw", F), ("max", F / F.abs().amax(0)), ("rates", F.clamp_min(0))):
        G = G - G.mean(0)
        e = torch.linalg.eigvalsh(G.T @ G).flip(0)
        r["plane_" + n] = [float(e[:2].sum() / e.sum()), float(e[:3].sum() / e.sum())]
    out.append(clean(r))
json.dump(out, open(ROOT / "checks/regrouped.json", "w"), indent=1)
