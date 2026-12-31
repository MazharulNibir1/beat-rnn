"""Second condition for the noise-free analyses: add the mean that rectified input noise gives the pulse channel.

In training the pulse input is max(0, I + s*N(0,1)) with s = sqrt(2 tau/dt) * sigma_in, so a silent channel still has mean
s / sqrt(2 pi) = 0.0178. Noise-free runs (sigma = 0) lack it. Because it is constant it equals a bias shift of
mean * W_stim, which is how it is added here; the analysis code itself is unchanged and imported.

  python checks/pulse_mean.py run 0 1 2 ...     # analyse these seeds (parts can run side by side)
  python checks/pulse_mean.py report            # compare with the original condition
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT, ORIG = ROOT / "checks/pulse_mean", ROOT / "results/rnn/train_adam_matched"
NOISY_KEYS = ("trained_iti", "trained_iti_sd", "median_iti_error", "iti_monotone", "traj_noisy")
MEAN = math.sqrt(2 * 10.0 / 1.0) * 0.01 / math.sqrt(2 * math.pi)


def shifted(p):
    q = {k: v.clone() for k, v in p.items()}
    q["brec"] += MEAN * q["Win"][:, :, 1].clamp_min(0)
    return q


def regroup(net):
    """Post-hoc groups: phase from the mean excitatory peak, same 0.2 cut-off (as in checks/regrouped.py)."""
    from beatrnn import analysis as A
    ph, _, x, t = A.peak_phase(net, 0.5)
    m = np.maximum(x[t[0]:t[1], :net.ne], 0).mean(1).argmax() / (t[1] - t[0])
    q, silent, exc = (ph - m) % 1, np.isnan(ph), np.arange(net.N) < net.ne
    tap = (q <= 0.2) | (q >= 0.8)
    M = {"TapE": exc & tap & ~silent, "IntE": exc & ~tap & ~silent, "TapI": ~exc & tap & ~silent, "IntI": ~exc & ~tap & ~silent}
    cues, r = np.round(np.arange(0.2, 1.001, 0.04), 2), {"E_peak_phase": m, "n": {g: int(v.sum()) for g, v in M.items()}}
    for g, v in M.items():
        P = A.tempo_sweep(net, cues, 6000, 8000, silence=v)[0]
        r[g] = {"frac_osc": np.isfinite(P).mean(), "period_span": np.ptp(P[np.isfinite(P)]) if np.isfinite(P).any() else None}
    return r


def run(seeds):
    from beatrnn import analysis as A
    from beatrnn import experiments as X
    from beatrnn.train import load_networks
    cfg = json.loads((ROOT / "configs/analysis.json").read_text())["full"]
    cfg.update(noisy_T=3000, noisy_step=0.5, traj_T=10000)      # noisy parts already contain the mean: not used here
    p, _ = load_networks(ROOT / "results/rnn/train_adam/checkpoint.pt", "matched", seeds)
    ini, _ = load_networks(ROOT / "results/rnn/train_adam/checkpoint.pt", "init", seeds)
    q, qi = shifted(p), shifted(ini)
    for k, s in enumerate(seeds):
        X.analyse_seed(q, k, s, cfg, OUT, "x")
        extra = {"regrouped": regroup(A.Net(q, k)),
                 "clean_iti": {n: A.tempo_sweep(A.Net(w, k), X.TRAINED, 6000, 8000)[0] for n, w in (("zero", p), ("mean", q))},
                 "untrained_frac_osc": np.isfinite(A.tempo_sweep(A.Net(qi, k), X.TRAINED, 6000, 8000)[0]).mean()}
        X.save(OUT / f"extra{s}.json", extra)
        print("seed", s, "done", flush=True)


def report():
    from beatrnn import verdict
    o = [json.loads((ORIG / f"seed{s}.json").read_text()) for s in range(12)]
    n = [json.loads((OUT / f"rnn/x/seed{s}.json").read_text()) for s in range(12)]
    for a, b in zip(o, n):
        for k in NOISY_KEYS:            # these come from noisy simulations and are the same in both conditions
            b[k] = a[k]
    best = json.loads((ROOT / "results/rnn/train_adam/train_log.json").read_text())["best_rmse"]
    ro, rn = verdict.rnn_rows(o, best, 12), verdict.rnn_rows(n, best, 12)
    verdict.write(rn, OUT, "verdict_pulse_mean")
    for a, b in zip(ro, rn):
        print(a["id"], a["status"], "->", b["status"], "|", a["ours"], "->", b["ours"], "|", a["note"][:6], "->", b["note"][:6])


if __name__ == "__main__":
    run([int(s) for s in sys.argv[2:]]) if sys.argv[1] == "run" else report()
