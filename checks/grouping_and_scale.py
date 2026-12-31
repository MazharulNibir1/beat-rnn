"""Post-hoc diagnosis of the unmet RNN criteria (written after seeing the results; exploratory, changes no verdict).

1. Where do unit peaks fall relative to the 0.2 / 0.8 boundary, and is the tap reference itself computed correctly?
2. How do group shares move with the boundary, or if phase is measured from the mean excitatory peak?
3. Silencing the peri-tap excitatory units that lie beyond 0.2 vs a truly separate late group.
4. Rate PCA and Fig 5 plane under other plausible normalisations. 5. Weights recomputed with plain loops.
"""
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
out = []
for k, seed in enumerate(info["seeds"]):
    net = A.Net(p, k)
    ne, r = net.ne, {"seed": seed}
    o, X, _ = A.simulate(net, [0.5], 6000, keep="x", keep_from=3000)
    o, x = o[3000:, 0].astype(float), X[:, 0].cpu().numpy().astype(float)
    # independent tap times: raw argmax of the unsmoothed noise-free output between successive troughs
    taps = A.tap_times(o)
    P = float(np.diff(taps).mean())
    raw = [t - 20 + int(np.argmax(o[t - 20:t + 21])) for t in taps[1:-1]]
    r["tap_check_max_diff_ms"] = int(np.abs(np.array(raw) - taps[1:-1]).max())
    # output rebuilt from the kept states: same time index as the taps?
    rates = np.maximum(x, 0)
    ob = rates @ net.Wout.cpu().numpy().astype(float) + float(net.bout)
    r["output_rebuild_err"] = float(np.abs(ob - o).max())
    c0, c1 = taps[1], taps[2]
    mE, mI = rates[:, :ne].mean(1), rates[:, ne:].mean(1)
    lag = lambda m: float(((np.argmax(m[c0:c1]) / (c1 - c0) + 0.5) % 1) - 0.5)
    r["period"], r["mean_E_peak_phase"], r["mean_I_peak_phase"] = P, lag(mE), lag(mI)
    ph = rates[c0:c1].argmax(0) / (c1 - c0)
    silent = rates[c0:c1].max(0) <= 1e-6
    def shares(ph, w):
        tap = (ph <= w) | (ph >= 1 - w)
        E, I = ~silent[:ne], ~silent[ne:]
        return [float(tap[:ne][E].mean()), float(tap[ne:][I].mean())]
    r["tap_share_EI_from_output_peak"] = {str(w): shares(ph, w) for w in (0.15, 0.2, 0.25, 0.3)}
    phE = (ph - r["mean_E_peak_phase"]) % 1
    r["tap_share_EI_from_E_peak"] = {str(w): shares(phE, w) for w in (0.1, 0.15, 0.2, 0.25)}
    # silencing: the "Int-E" units split into the edge of the main cluster (0.2-0.35) and the rest
    lateE = (np.arange(net.N) < ne) & ~silent & (ph > 0.2) & (ph < 0.8)
    edge = lateE & (ph < 0.35)
    r["n_IntE"], r["n_IntE_in_0.2_0.35"] = int(lateE.sum()), int(edge.sum())
    W = net.W.cpu().numpy().astype(float)
    r["total_E_input_to_E"], r["total_I_input_to_E"] = float(W[:ne, :ne].sum(1).mean()), float(W[:ne, ne:].sum(1).mean())
    tapE, tapI = (ph <= 0.2) | (ph >= 0.8), (ph <= 0.2) | (ph >= 0.8)
    tE = [i for i in range(ne) if tapE[i] and not silent[i]]
    tI = [j for j in range(ne, net.N) if tapI[j] and not silent[j]]
    r["W_xx_loop"] = float(np.mean([sum(W[i, j] for j in tE) for i in tE[:40]]))      # first 40 rows are enough to compare
    r["W_xx_block_same_rows"] = float(W[np.ix_(tE[:40], tE)].sum(1).mean())
    # noise vs signal, and PCA under per-unit normalisation
    _, Xn, _ = A.simulate(net, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], 12000, noise=True, keep="x", keep_from=2000)
    R = Xn[::5].clamp_min(0).reshape(-1, net.N).double()
    def top3(F):
        F = F - F.mean(0)
        e = torch.linalg.eigvalsh(F.T @ F).flip(0)
        return float(e[:3].sum() / e.sum())
    r["pc3_raw"], r["pc3_zscore"] = top3(R), top3(R / R.std(0).clamp_min(1e-9))
    r["mean_rate_sd_per_unit"] = float(R.std(0).mean())
    # rank-order preservation between neighbouring tempi, on noisy single cycles, as in Fig S1
    rng = np.random.default_rng(seed)
    order = {"E": [], "I": []}
    on, Xo, _ = A.simulate(net, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], 12000, noise=True, seed=1, keep="x", keep_from=2000)
    pos = {}
    for c in range(7):
        t = A.tap_times(on[2000:, c])
        q = Xo[:, c].clamp_min(0).cpu().numpy()
        cyc = [q[a:b].argmax(0) for a, b in zip(t[1:9], t[2:10])]
        pos[c] = {n: [np.argsort(np.argsort(z[s] + 1e-3 * rng.random(len(z[s])))) / len(z[s]) for z in cyc]
                  for n, s in (("E", slice(0, ne)), ("I", slice(ne, None)))}
    for n in order:
        d = [np.abs(a - b).mean() for c in range(6) for a, b in zip(pos[c][n], pos[c + 1][n])]
        order[n] = float(np.mean(d))
    r["mean_rank_shift"] = order          # share of population size; random order gives 1/3
    out.append(clean(r))
json.dump(out, open(ROOT / "checks/grouping_and_scale.json", "w"), indent=1)
