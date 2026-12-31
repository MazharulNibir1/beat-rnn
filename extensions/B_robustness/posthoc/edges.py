"""POST HOC. What happens on the two sides of the 'onset' cue that the planned analysis reported?

part long : from the beat (standard trial at cue 0.5) and from rest (initial state), 200 s at fixed cues.
            Reports the planned label's ingredients at 20-30 s (what the 0.01 sweep saw), and the state at the end.
part edge : 100 s at onset -0.02 ... +0.02 started from the beat at the lowest beating cue, then, above the onset, from the
            silent state found just below it (does rest survive next to the beat?).
    python posthoc/edges.py long HORN | python posthoc/edges.py edge HORN-v
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import numpy as np
import torch

from hornbeat import trainer
from hornbeat.analyse import CUES, clean, sync
from hornbeat.sim import Sim, _cycles, rhythm


def describe(o):
    n, p, _, cv = _cycles(o.astype(float)) if np.ptp(o) >= .02 else (0, np.nan, np.nan, np.nan)
    h = len(o) // 2
    return dict(swing=float(np.ptp(o)), period=p, cv=cv, late_over_early=float(np.ptp(o[h:]) / max(np.ptp(o[:h]), 1e-12)), osc=rhythm(o)["osc"])


def beat_state(arm, p, F):
    s = Sim(arm, p, F, len(CUES))
    sync(s, CUES)
    s.run(2000)
    return s.x[:, 3].clone(), s.y[:, 3].clone()


part, arm = sys.argv[1:3]
p, F, _, seeds = trainer.load(HERE / f"results/final/{arm}/checkpoint.pt", "matched")
on = [r["onset"]["onset"] for r in json.loads((HERE / f"results/analysis/{arm}_matched.json").read_text())["networks"]]
bx, by = beat_state(arm, p, F)
S, out = len(seeds), {}
if part == "long":
    cues = np.round(np.r_[-.5, -.2, 0, .1, .2, .25, .3, .35, .4, .45, .5, .6, .7, .8], 3)
    s = Sim(arm, p, F, len(cues))
    s.set_cue(cues)
    s.x.copy_(bx[:, None].expand_as(s.x)), s.y.copy_(by[:, None].expand_as(s.y))
    a = s.run(30000, keep_from=20000)
    b = s.run(170000, keep_from=160000)
    out = dict(cues=cues, seeds=seeds, at20_30s=[[describe(a[:, i, c]) for c in range(len(cues))] for i in range(S)],
               at190_200s=[[describe(b[:, i, c]) for c in range(len(cues))] for i in range(S)])
    q = lambda d: "silent" if d["swing"] < .02 else (f"{d['period']:.0f}" if d["period"] == d["period"] else "?") + ("" if d["osc"] else "*")
    print(arm, "200 s, cues", cues.tolist(), "(* = not called a beat)")
    for i in range(S):
        print(seeds[i], "20-30 s:", " ".join(q(d) for d in out["at20_30s"][i]), "| end:", " ".join(q(d) for d in out["at190_200s"][i]))
else:
    off = np.array([-.02, -.01, -.003, -.001, .001, .003, .01, .02])
    z = np.load(HERE / f"results/analysis/{arm}_matched_curve.npz")
    start = np.array([z["cues"][np.searchsorted(z["cues"], c - 1e-9)] for c in on])     # lowest beating cue of the sweep
    s = Sim(arm, p, F, 1)
    s.set_cue(start[:, None])
    s.x[:, 0], s.y[:, 0] = bx, by
    s.run(30000)
    x0, y0 = s.x.clone(), s.y.clone()
    s = Sim(arm, p, F, len(off))
    s.set_cue(np.array(on)[:, None] + off)
    s.x.copy_(x0.expand_as(s.x)), s.y.copy_(y0.expand_as(s.y))
    a = s.run(100000, keep_from=80000)
    rx, ry = s.x[:, 2:3].clone(), s.y[:, 2:3].clone()                                    # state left at onset - 0.003
    s.x.copy_(rx.expand_as(s.x)), s.y.copy_(ry.expand_as(s.y))
    b = s.run(100000, keep_from=80000)
    out = dict(offsets=off, onset=on, seeds=seeds, from_beat=[[describe(a[:, i, c]) for c in range(len(off))] for i in range(S)],
               from_below=[[describe(b[:, i, c]) for c in range(len(off))] for i in range(S)])
    q = lambda d: "silent" if d["swing"] < .02 else f"{d['period']:.0f}/{d['swing']:.2f}" + ("" if d["osc"] else "*")
    print(arm, "edge, offsets", off.tolist(), "period/swing, * = not called a beat")
    for i in range(S):
        print(seeds[i], f"{on[i]:.4f}", "from beat:", " ".join(q(d) for d in out["from_beat"][i]), "| from state below:", " ".join(q(d) for d in out["from_below"][i][4:]))
(HERE / f"results/posthoc/edges_{part}_{arm}.json").write_text(json.dumps(clean(out)))
