"""POST HOC. Recheck of the EI-RNN onset (the reference for H1b).

The planned search took its lower bracket from the 0.01 sweep, whose 10 s record misses periods above about 3 s. Here the bracket
starts at cue 0.10. The resting state is found by simulation at each cue below the onset (not only by Newton continuation),
and its saddle partner is searched for along the leading eigenvector.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import numpy as np
import torch

from hornbeat import analyse as A
from hornbeat import trainer
from hornbeat.sim import Sim, rhythm

p, F, _, seeds = trainer.load(HERE / "results/final/EI-RNN/checkpoint.pt", "matched")
S = len(seeds)
s = Sim("EI-RNN", p, F, 7)
A.sync(s, A.CUES)
s.run(2000)
x5 = s.x[:, 3:4].clone()
start = .23                                                       # every seed beats here in the sweep
s = Sim("EI-RNN", p, F, 1)
s.set_cue([start])
s.x.copy_(x5)
s.run(20000)
X = torch.cat([s.x, s.x, s.x], 1)
cues, per = np.array([.10, start, .5]), np.tile([np.nan, 1., 1.], (S, 1))[:, None]
A.rest_state = lambda *a: dict(rest="see below", track=[])          # done by simulation below instead
cache = Path("/tmp/ei_onset_stage1.json")
stage = sys.argv[1]
r = json.loads(cache.read_text()) if stage == "2" else A.onsets("EI-RNN", p, F, (cues, per, None, X, torch.zeros_like(X)), dict(A.FULL, rounds=5), lambda m: None)
if stage == "1":
    cache.write_text(json.dumps(A.clean(r)))
    sys.exit()
off = np.array([-1e-2, -3e-3, -1e-3, -3e-4, -1e-4, -3e-5, 3e-5, 1e-4, 1e-3, 1e-2])
m = Sim("EI-RNN", p, F, len(off))
on = np.array([q["onset"] for q in r])
m.set_cue(on[:, None] + off)
m.x.copy_(X[:, :1].expand_as(m.x))
o = m.run(100000, keep_from=70000)
out = []
for i in range(S):
    rows = []
    for k, d in enumerate(off):
        e = dict(offset=float(d), swing=float(np.ptp(o[:, i, k])))
        x = m.newton(i, on[i] + d, m.x[i, k]) if e["swing"] < .02 else None
        if x is not None:
            v = m.multipliers(i, on[i] + d, x)
            j = np.argmax(abs(v))
            J = m.a * m.W[i] * m.dact(x) + (1 - m.a) * torch.eye(m.N, device=m.dev, dtype=m.x.dtype)
            w, V = torch.linalg.eig(J)
            u = V[:, torch.argmax(w.abs())].real
            u = u / u.norm()
            sad = None
            for t in np.r_[np.logspace(-3, .5, 8), -np.logspace(-3, .5, 8)] if k in (0, 2, 4, 5) else []:
                y = m.newton(i, on[i] + d, x + float(t) * u, iters=20)
                if y is not None and float((y - x).norm()) > 1e-8:
                    mu = m.multipliers(i, on[i] + d, y)
                    n = int((abs(mu) > 1).sum())
                    if n >= 1 and (sad is None or float((y - x).norm()) < sad["distance"]):
                        sad = dict(distance=float((y - x).norm()), n_unstable=n, lead=float(abs(mu).max()))
            e.update(radius=float(abs(v[j])), freq_hz=float(abs(np.angle(v[j])) * 1000 / 2 / np.pi), saddle=sad)
        rows.append(e)
    q = r[i]
    out.append(dict(seed=seeds[i], onset=q["onset"], law=q["law"], resid=q["resid"], d=q["d"], period=q["period"], rest=rows))
    f = lambda e: "beat" if e["swing"] >= .02 else (f"1-{1 - e['radius']:.0e}/{e['freq_hz']:.0f}Hz/" + (f"{e['saddle']['distance']:.2g}({e['saddle']['n_unstable']})" if e["saddle"] else "-") if "radius" in e else "silent, no fixed point")
    print(seeds[i], f"{q['onset']:.5f}", q["law"], "T", [round(float(t)) for t in q["period"][::5]], "|", " ".join(f(e) for e in rows[1:7]))
(HERE / "results/posthoc/ei_onset.json").write_text(json.dumps(A.clean(out)))
