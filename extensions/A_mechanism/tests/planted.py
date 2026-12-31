"""Small ReLU networks built (not trained) from the published reduced model with tau_z = 10 ms, so answers are known.

A spread of thresholds inside each group makes the group's mean rate exactly the model's soft-plus."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zaext  # noqa
import beatrnn.analysis
from beatrnn.model import ModelConfig
from beatrnn.reduced import Params

# The exact match needs self-connections, which the real networks exclude, so tests replace the mask by ones.
beatrnn.analysis.connectivity_mask = lambda cfg, device='cpu': torch.ones(cfg.N, cfg.N, device=device)

NE, NR, NY, NZ = 80, 10, 10, 10            # Tap-E, relay (excitatory), Tap-I, and early and late Int-I (NZ each)
N = NE + NR + NY + 2 * NZ
MODEL = {"N": N, "frac_exc": (NE + NR) / N}


def planted(seq=0.0, seed=0, jitter=0.0):
    """Late Int-I units get the same drive as early ones, but through a relay, so they fire later.

    seq = 0: early and late units have equal output weights. They fire in sequence, yet no unit is sensitive to who fires
    when, so collapsing the order must change nothing. seq > 0: late units carry more (1 + seq) and early ones less
    (1 - seq) of the inhibition onto the Tap groups, so the order matters."""
    p, rng = Params(), np.random.default_rng(seed)
    x, e, y, z1, z2 = np.split(np.arange(N), np.cumsum([NE, NR, NY, NZ]))
    W, b, w = np.zeros((N, N)), np.zeros(N), np.zeros(N)
    gain = p.c * p.a
    for k, ix in ((0, x), (1, y), (2, z1), (2, z2)):
        q = (np.arange(len(ix)) + 0.5) / len(ix)
        b[ix] = p.bias[k] + (np.log(q / (1 - q)) - p.b[k]) / p.a[k]
        w[ix] = p.Win[k]
        W[np.ix_(ix, x)], W[np.ix_(ix, y)] = p.W[k, 0] * gain[0] / NE, p.W[k, 1] * gain[1] / NY
        zz = p.W[k, 2] * gain[2] / (2 * NZ)
        s = seq if k < 2 else 0.0
        W[np.ix_(ix, z1)], W[np.ix_(ix, z2)] = zz * (1 - s), zz * (1 + s)
    W[np.ix_(e, x)], W[np.ix_(e, y)], b[e], w[e] = p.W[2, 0] * gain[0] / NE, p.W[2, 1] * gain[1] / NY, 0.3, p.Win[2]
    W[z2] = np.where(np.isin(np.arange(N), np.r_[x, y]), 0, W[z2])
    W[np.ix_(z2, e)], w[z2] = 1.0 / NR, 0.0
    b[z2] -= 0.3
    W *= 1 + jitter * rng.standard_normal(W.shape)
    raw = torch.tensor(np.abs(W), dtype=torch.float32)
    out = np.zeros(N)
    out[:NE] = 5.0 / NE
    T = lambda q: torch.tensor(q, dtype=torch.float32)
    return {"Win": T(np.stack([w, 0 * w], 1)), "Wrec": raw, "Wout": T(out), "brec": T(b), "bout": T(0.0),
            "x0": torch.full((N,), 0.1)}


def checkpoint(path, seqs, reached=None):
    ps = [planted(q, seed=i, jitter=0.02) for i, q in enumerate(seqs)]
    st = {k: torch.stack([p[k] for p in ps]) for k in ps[0]}
    at = torch.tensor([10 if (reached is None or reached[i]) else -1 for i in range(len(ps))])
    torch.save({"cfg": {"seeds": list(range(len(ps))), "model": MODEL, "target_rmse": 0.13}, "init": st, "best": st,
                "matched": st, "last": st, "matched_at": at, "best_rmse": torch.full((len(ps),), 0.1)}, path)


def net(seq=0.0, seed=0, jitter=0.0, dtype=torch.float64):
    from beatrnn.analysis import Net
    return Net({k: v[None] for k, v in planted(seq, seed, jitter).items()}, 0, cfg=ModelConfig(**MODEL), device="cpu", dtype=dtype)
