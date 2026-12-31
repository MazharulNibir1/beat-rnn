"""E1 analysis of one trained arm: is it a beat or ringing (Test 1), and how does the beat begin (Test 2)? See DESIGN.md."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from beatrnn.task import TaskConfig, make_batch

from .models import HORN_ARMS
from .sim import Sim, rhythm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onset_law import classify  # noqa: E402

FULL = dict(cont_ms=50000, extend_ms=200000, cue_lo=-0.5, cue_hi=2.0, cue_step=0.01, settle=20000, measure=10000,
            sect=33, rounds=4, long_ms=100000, bank_ms=4000)
SMOKE = dict(cont_ms=4000, extend_ms=8000, cue_lo=0.0, cue_hi=1.0, cue_step=0.1, settle=2000, measure=3000,
             sect=8, rounds=2, long_ms=6000, bank_ms=1000)
CUES = np.arange(2, 9) / 10
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
D = np.logspace(-5, -2, 16)
OFFSETS = np.r_[-3e-3, -1e-3, -3e-4, -1e-4, -3e-5, -1e-5, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3]


def sync(sim, cues):
    """The training trial with onset 0: cue plus one second of pulses, noise-free. Leaves the state at the end of the pulses."""
    u, _, _ = make_batch(TaskConfig(onset_max=0.0), torch.as_tensor(cues * 10, dtype=torch.float32), torch.zeros(len(cues)))
    sim.reset()
    sim.set_cue(cues)
    sim.run(1000, stim=u[:1000, :, 1].numpy())


def test1(arm, p, F, cfg):
    """Per network and trained cue: self-sustained, ringing or undecided. Also returns the state 2 s into continuation."""
    s1 = Sim(arm, p, F, len(CUES), stats=True)
    sync(s1, CUES)
    s1.run(1000)                                             # 0-1 s of continuation
    s1.m1.zero_()
    ref = np.ptp(s1.run(1000), axis=0)                       # 1-2 s
    mean, x2, y2 = (s1.m1 / 1000).clone(), s1.x.clone(), s1.y.clone()
    S, nC, k = s1.S, len(CUES), len(SCALES)
    sc = torch.tensor(SCALES, device=x2.device, dtype=x2.dtype).view(1, 1, k, 1)
    m = Sim(arm, p, F, nC * k)
    m.set_cue(np.repeat(CUES, k))
    m.x.copy_((mean[:, :, None] + sc * (x2 - mean)[:, :, None]).reshape(S, nC * k, -1))
    m.y.copy_((sc * y2[:, :, None]).reshape(S, nC * k, -1))
    sd0 = np.log(np.array(SCALES)).std()
    res = [[None] * nC for _ in range(S)]

    def judge(o):
        amp = np.ptp(o[-2000:], axis=0).reshape(S, nC, k)
        for s in range(S):
            for c in range(nC):
                if res[s][c] and res[s][c]["label"] != "undecided":
                    continue
                a = amp[s, c]
                r = rhythm(o[-min(10000, len(o)):, s, c * k + 2])
                alive = a >= 0.1 * a.max()
                spread = float(np.log(np.maximum(a, 1e-9)).std() / sd0)
                spread_alive = float(np.log(np.maximum(a[alive], 1e-9)).std() / sd0) if alive.sum() > 1 else np.nan
                pers = float(a[2] / max(ref[s, c], 1e-12))
                if pers < 0.1 or a.max() < 0.02:
                    lab = "ringing"
                elif r["osc"] and spread <= 0.1:
                    lab = "self-sustained"
                elif r["osc"] and alive.sum() >= 2 and not alive.all() and spread_alive <= 0.1:
                    lab = "self-sustained, bistable"
                elif spread >= 0.8:
                    lab = "ringing"
                else:
                    lab = "undecided"
                res[s][c] = dict(cue=float(CUES[c]), label=lab, persistence=pers, spread=spread, amp=[float(q) for q in a],
                                 period=r["period"], cv=r["cv"])
    judge(m.run(cfg["cont_ms"], keep_from=max(0, cfg["cont_ms"] - 10000)))
    if any(q["label"] == "undecided" for r in res for q in r):
        more = cfg["extend_ms"] - cfg["cont_ms"]
        judge(m.run(more, keep_from=max(0, more - 10000)))
    # zero-recurrence control: same trained network with W = 0 (and v = 0)
    z = Sim(arm, p, F, nC, no_recurrence=True)
    sync(z, CUES)
    z.run(1000)
    a1 = np.ptp(z.run(1000), axis=0)
    o = z.run(cfg["cont_ms"], keep_from=max(0, cfg["cont_ms"] - 10000))
    for s in range(S):
        for c in range(nC):
            r = rhythm(o[:, s, c])
            res[s][c]["W0"] = dict(osc=r["osc"], period=r["period"], amp_1_2s=float(a1[s, c]), amp_end=r["amp"])
            if arm in ("HORN", "HORN-1freq", "HORN-norec"):   # the single resting state, exactly
                x = s1.c["alpha"][s, 0] * torch.tanh(s1._drive(s, CUES[c])) / s1.c["w2"][s, 0]
                res[s][c]["rest_radius"] = float(np.abs(s1.multipliers(s, CUES[c], x)).max())
    return res, (x2, y2)


def cue_curve(arm, p, F, beat, cfg):
    """Period and amplitude against cue, started from the beat (state at cue 0.5) and from the initial state."""
    cues = np.round(np.arange(cfg["cue_lo"], cfg["cue_hi"] + 1e-9, cfg["cue_step"]), 6)
    n = len(cues)
    sim = Sim(arm, p, F, 2 * n)
    sim.set_cue(np.tile(cues, 2))
    sim.x[:, :n], sim.y[:, :n] = beat[0][:, 3:4], beat[1][:, 3:4]
    o = sim.run(cfg["settle"] + cfg["measure"], keep_from=cfg["settle"])
    R = [[rhythm(o[:, s, i]) for i in range(2 * n)] for s in range(sim.S)]
    g = lambda k: np.array([[q[k] for q in r] for r in R], float).reshape(sim.S, 2, n)
    return cues, g("period"), g("amp"), sim.x[:, :n].clone(), sim.y[:, :n].clone()


def onsets(arm, p, F, curve, cfg, log):
    """Lowest cue of the beat that contains the training range, by repeated sectioning; then the period law and fixed points."""
    cues, per, _, X, Y = curve
    S, n = per.shape[0], cfg["sect"]
    out, lo, hi, idx = [dict(status="ok") for _ in range(S)], np.zeros(S), np.zeros(S), np.zeros(S, int)
    for s in range(S):
        osc = ~np.isnan(per[s, 0])
        inside = np.where(osc & (cues >= 0.2 - 1e-9) & (cues <= 0.8 + 1e-9))[0]
        if len(inside) == 0:
            out[s], lo[s], hi[s] = dict(status="no beat"), 0, 1
            continue
        i = inside[np.argmin(abs(cues[inside] - 0.5))]
        while i > 0 and osc[i - 1]:
            i -= 1
        idx[s] = i
        if i == 0:
            out[s], lo[s], hi[s] = dict(status="no onset in range"), cues[0] - 1, cues[0]
            continue
        lo[s], hi[s] = cues[i - 1], cues[i]
    sim = Sim(arm, p, F, n)
    pick, ix = torch.arange(S, device=sim.dev), torch.as_tensor(idx, device=sim.dev)
    x0, y0 = X[pick, ix][:, None].clone(), Y[pick, ix][:, None].clone()
    for r in range(cfg["rounds"]):
        g = lo[:, None] + (hi - lo)[:, None] * np.arange(1, n + 1) / (n + 1)
        sim.set_cue(g)
        sim.x.copy_(x0.expand_as(sim.x)), sim.y.copy_(y0.expand_as(sim.y))
        o = sim.run(cfg["long_ms"], keep_from=cfg["long_ms"] // 5)
        for s in range(S):
            ok = np.array([rhythm(o[:, s, i])["osc"] for i in range(n)])
            j = np.where(~ok)[0].max() if (~ok).any() else -1          # highest silent cue
            e = np.r_[lo[s], g[s], hi[s]]
            lo[s], hi[s] = e[j + 1], e[j + 2]
        log(f"{arm}: onset round {r + 1}, widest bracket {np.max(hi - lo):.1e}")
    del sim
    sim = Sim(arm, p, F, len(D))
    sim.set_cue(hi[:, None] + D)
    sim.x.copy_(x0.expand_as(sim.x)), sim.y.copy_(y0.expand_as(sim.y))
    o = sim.run(cfg["long_ms"] + cfg["long_ms"] // 5, keep_from=cfg["long_ms"] // 5)
    probe = Sim(arm, p, F, 1)
    for s in range(S):
        if out[s]["status"] != "ok":
            continue
        R = [rhythm(o[:, s, i]) for i in range(len(D))]
        T, T2 = np.array([r["period"] for r in R]), np.array([r["period2"] for r in R])
        good = np.isfinite(T) & (abs(T / T2 - 1) < 3e-3)
        law, resid = classify(D[good], T[good]) if good.sum() >= 10 else ("undetermined", {})
        out[s].update(onset=float(hi[s]), bracket=float(hi[s] - lo[s]), d=D, period=T, period2=T2, n_good=int(good.sum()),
                      law=law, resid=resid, **rest_state(probe, s, hi[s], x0[s, 0], y0[s, 0], cfg))
        out[s]["verdict"] = verdict(arm, law, out[s]["rest"])
    return out


@torch.no_grad()
def settle(probe, s, cue, x, y, ms):
    probe.set_cue([cue])
    probe.x[s, 0], probe.y[s, 0] = x, y
    o = probe.run(ms, keep_from=ms // 5)
    return probe.x[s, 0].clone(), rhythm(o[:, s, 0])


def rest_state(probe, s, c0, x_beat, y_beat, cfg):
    """Follow the resting state from just below the onset cue c0 to above it.

    merge: it disappears within 1e-3 of the onset, and the network started from its last position begins to beat.
    hopf: it loses stability through a complex pair within 1e-2. survives: neither. no rest: silent side is not a fixed point.
    """
    x, r = settle(probe, s, c0 + OFFSETS[0], x_beat, y_beat, cfg["long_ms"])
    x = None if r["osc"] else probe.newton(s, c0 + OFFSETS[0], x)
    track = []
    if x is None:
        return dict(rest="no rest", track=track)
    rest, scale, zero = "survives", float((x_beat - x).norm()), torch.zeros_like(x)
    for off in OFFSETS:
        new = probe.newton(s, c0 + off, x)
        if new is None or float((new - x).norm()) > 0.2 * scale:
            _, r = settle(probe, s, c0 + max(off, 1e-3), x, zero, cfg["long_ms"])
            track.append(dict(offset=float(off), gone=True, beats_from_there=r["osc"]))
            if rest == "survives":
                rest = "merge" if abs(off) <= 1e-3 and r["osc"] else "lost elsewhere"
            break
        x = new
        e = probe.multipliers(s, c0 + off, x)
        e = e[np.argmax(np.abs(e))]
        track.append(dict(offset=float(off), radius=float(abs(e)), freq_hz=float(abs(np.angle(e)) * 1000 / 2 / math.pi)))
        if abs(e) > 1 and rest == "survives" and off <= 1e-2:
            rest = "hopf" if abs(e.imag) > 1e-9 else "unstable, real"
    return dict(rest=rest, track=track)


def verdict(arm, law, rest):
    """Table in DESIGN.md. In a ReLU network a merger is non-smooth, which makes the period grow logarithmically."""
    if rest == "merge" and (law == "sqrt" or (law == "log" and arm == "EI-RNN")):
        return "SNIC"
    if law == "log" and rest == "survives":
        return "homoclinic"
    if law == "finite":
        return {"hopf": "Hopf", "survives": "other finite", "merge": "other finite", "lost elsewhere": "other finite"}.get(rest, "unresolved")
    return "unresolved"


def bank_index(arm, p, F, curve, cfg):
    """Slope of activity-weighted mean log2 omega against log2 output frequency over cues 0.2-0.8 (1 = bank, 0 = tuned)."""
    cues, per = curve[0], curve[1]
    ix = np.unique([np.argmin(abs(cues - c)) for c in np.arange(0.2, 0.801, 0.05)])
    sim = Sim(arm, p, F, len(ix), stats=True)
    sim.set_cue(cues[ix])
    sim.x.copy_(curve[3][:, ix]), sim.y.copy_(curve[4][:, ix])
    n = cfg["bank_ms"]
    sim.run(n)
    var = (sim.m2 / n - (sim.m1 / n)**2).clamp_min(0) * sim.c["qs"]**2
    f = torch.log2(sim.c["w"] * 1000 / 2 / math.pi)
    cen = ((var * f).sum(-1) / var.sum(-1)).cpu().numpy()
    res = []
    for s in range(sim.S):
        fo = np.log2(1000 / per[s, 0, ix])
        ok = np.isfinite(fo)
        res.append(dict(slope=float(np.polyfit(fo[ok], cen[s][ok], 1)[0]) if ok.sum() >= 5 else None, centre_log2hz=cen[s], out_log2hz=fo))
    return res


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [clean(v) for v in o]
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, (float, np.floating)): return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer): return int(o)
    return o


@torch.no_grad()
def analyse(arm, p, F, seeds, out, cfg, log=print):
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t1, beat = test1(arm, p, F, cfg)
    log(f"{arm}: test 1 done")
    curve = cue_curve(arm, p, F, beat, cfg)
    cues, per, amp = curve[:3]
    np.savez_compressed(str(out) + "_curve.npz", cues=cues, period=per, amp=amp, seeds=seeds)
    log(f"{arm}: cue curve done")
    on = onsets(arm, p, F, curve, cfg, log)
    bank = bank_index(arm, p, F, curve, cfg) if arm in HORN_ARMS and arm != "HORN-1freq" else [None] * len(seeds)
    trained = np.isin(np.round(cues, 6), np.round(CUES, 6))
    inr = (cues >= 0.2 - 1e-9) & (cues <= 0.8 + 1e-9)
    res = []
    for s, seed in enumerate(seeds):
        err = np.abs(per[s, 0] / (100 / np.where(cues > 0, cues, np.nan)) - 1)
        med = lambda m: float(np.median(np.where(np.isfinite(err[m]), err[m], np.inf))) if m.any() else np.nan   # no beat = miss
        res.append(dict(seed=int(seed), test1=t1[s], onset=on[s], bank=bank[s], err_trained=med(trained), err_untrained=med(inr & ~trained),
                        frac_beating=float(np.isfinite(per[s, 0][inr]).mean()), vt=p["vt"][s].tolist() if "vt" in p else None))
    Path(str(out) + ".json").write_text(json.dumps(clean(dict(arm=arm, networks=res))))
    return res
