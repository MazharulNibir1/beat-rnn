"""POST HOC. The onset check repeated with the input level the networks were trained on.

In training, noise on the silent pulse channel is clipped at 0, which leaves a constant mean input s / sqrt(2 pi), s = sqrt(2 tau / dt) 0.01,
about 0.018. The planned noise-free analysis removes it. Here it is added back as a constant (equivalent to a shift of the bias), and
the search avoids the flaws logged in DESIGN.md: long records, and a check that the network is silent below the onset.
    python posthoc/onset_mean_input.py EI-RNN        (or HORN-v; add "clean" to run the same code without the mean input)
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import numpy as np
import torch

from hornbeat import analyse as A
from hornbeat import trainer
from hornbeat.sim import Sim, rhythm

MEAN = math.sqrt(2 * 10.0) * 0.01 / math.sqrt(2 * math.pi)


def with_mean_input(arm, p):
    k = "brec" if arm == "EI-RNN" else "b"
    w = p["Win"][..., 1]
    return {**p, k: p[k] + MEAN * (w.clamp_min(0) if arm == "EI-RNN" else w)}


def main(arm, clean=False):
    p, F, _, seeds = trainer.load(HERE / f"results/final/{arm}/checkpoint.pt", "matched")
    if not clean:
        p = with_mean_input(arm, p)
    S = len(seeds)
    s = Sim(arm, p, F, 7)
    A.sync(s, A.CUES)
    s.run(2000)
    bx, by = s.x[:, 3:4].clone(), s.y[:, 3:4].clone()
    cues = np.round(np.arange(-.10, .601, .01), 6)
    s = Sim(arm, p, F, len(cues))
    s.set_cue(cues)
    s.x.copy_(bx.expand_as(s.x)), s.y.copy_(by.expand_as(s.y))
    o = s.run(90000, keep_from=50000)
    per = np.array([[[rhythm(o[:, i, c])["period"] for c in range(len(cues))]] for i in range(S)])
    X, Y = s.x.clone(), s.y.clone()
    del s, o
    A.rest_state = lambda *a: dict(rest="see rows", track=[])
    r = A.onsets(arm, p, F, (cues, per, None, X, Y), A.FULL, lambda m: None)
    on = np.array([q.get("onset", np.nan) for q in r])
    start = np.array([int(np.searchsorted(cues, c + 1e-6)) if np.isfinite(c) else 0 for c in on])
    off = np.array([-1e-2, -3e-3, -1e-3, -3e-4, -1e-4, -3e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    m = Sim(arm, p, F, len(off))
    m.set_cue(np.nan_to_num(on)[:, None] + off)
    ix = torch.arange(S, device=m.dev), torch.as_tensor(start, device=m.dev)
    m.x.copy_(X[ix][:, None].expand_as(m.x)), m.y.copy_(Y[ix][:, None].expand_as(m.y))
    a = m.run(100000, keep_from=70000)
    x1, y1 = m.x.clone(), m.y.clone()
    m.x.copy_(x1[:, 4:5].expand_as(m.x)), m.y.copy_(y1[:, 4:5].expand_as(m.y))          # state left at onset - 1e-4
    b = m.run(100000, keep_from=70000)
    out = []
    for i in range(S):
        if not np.isfinite(on[i]):
            out.append(dict(seed=seeds[i], status=r[i]["status"]))
            print(seeds[i], r[i]["status"])
            continue
        rows = []
        for k, d in enumerate(off):
            e = dict(offset=float(d), swing=float(np.ptp(a[:, i, k])), swing_from_below=float(np.ptp(b[:, i, k])))
            if e["swing"] < .02 and d < 0:
                x = m.newton(i, on[i] + d, x1[i, k])
                if x is not None:
                    v = m.multipliers(i, on[i] + d, x)
                    j = np.argmax(abs(v))
                    e.update(radius=float(abs(v[j])), freq_hz=float(abs(np.angle(v[j])) * 1000 / 2 / np.pi))
            rows.append(e)
        q = r[i]
        silent_below = all(e["swing"] < .02 for e in rows[1:4])
        rest_stays = [e["swing_from_below"] < .02 for e in rows[7:]]                    # +1e-4 ... +1e-2
        T0 = [P for P in per[i, 0][np.isin(cues, [.2, .3])]]
        out.append(dict(seed=seeds[i], onset=on[i], law=q["law"], resid=q["resid"], d=q["d"], period=q["period"], silent_below=silent_below,
                        rest_stays=rest_stays, period_at_02_03=T0, rows=rows))
        f = lambda e: "act" if e["swing"] >= .02 else (f"{1 - e['radius']:.0e}@{e['freq_hz']:.0f}Hz" if "radius" in e else "noFP")
        print(seeds[i], f"{on[i]:.5f}", q["law"], {k: f"{v:.0e}" for k, v in q["resid"].items()}, "T", [None if t != t else round(float(t)) for t in q["period"][::5]],
              "| below:", " ".join(f(e) for e in rows[1:6]), "| rest stays above:", "".join("Y" if z else "n" for z in rest_stays), "| T(.2,.3)", [None if t != t else round(float(t)) for t in T0], flush=True)
    d = HERE / "results/posthoc"
    (d / f"onset_{'clean' if clean else 'mean'}_{arm}.json").write_text(json.dumps(A.clean(out)))


if __name__ == "__main__":
    main(sys.argv[1], "clean" in sys.argv[2:])
