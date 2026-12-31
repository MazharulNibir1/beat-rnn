"""EXPLORATORY (CPU): the exact planned grid of E2's per-network fit, counting every rhythm, including those whose period is wrong
by more than a factor of 2 (these score the same capped error as no rhythm, so the fit cannot tell them apart)."""
import argparse, sys
import numpy as np, torch
import run as R
from zaext import e1, e2, rmodel as M
torch.set_num_threads(2)
if __name__ == "__main__":
    j = R.Job(argparse.Namespace(stage="grid", smoke=False, device="cpu", out="results", thr=None, stop_at=9e9,
                                 ckpt=str(R.zaext.REPRO / "results/rnn/train_adam/checkpoint.pt")))
    c, out = R.FULL, {}
    for s in map(int, sys.argv[1:]):
        n = j.net(j.seeds.index(s))
        g = j.groups(n)
        b = e1.intact(n, g, R.CUES)
        ix = [R.CUES.index(q) for q in e2.TRAINED]
        X = e1.orbit_activity(n, b["x"][ix[3]:ix[3] + 1], b["P"][ix[3]])
        avg = M.average(n, [g[q] for q in e2.GROUPS], X)
        G = [(p, q, t) for p in np.linspace(0.2, 1.2, c["grid"]) for q in np.linspace(0.2, 1.2, c["grid"]) for t in c["taus"]]
        P = np.concatenate([e1.periods([e1.scaled(avg, 2, 1, *q) for q in G[a:a + 1500]], np.array(e2.TRAINED), b["tap_amp"][ix], "cpu", 4300)
                            for a in range(0, len(G), 1500)])
        k = np.isfinite(P)
        ra = (P / b["P"][ix])[k]
        out[s] = {"settings": len(G), "with_rhythm_at_any_cue": int(k.any(1).sum()), "at_all_7_cues": int(k.all(1).sum()), "max_cues": int(k.sum(1).max()),
                  "period_ratio_range": [float(ra.min()), float(ra.max())] if ra.size else None, "within_factor_2": int((np.abs(np.log(ra)) < np.log(2)).sum())}
        print(s, out[s], flush=True)
        R.save(R.ROOT / "results/check_planned_grid.json", out)
