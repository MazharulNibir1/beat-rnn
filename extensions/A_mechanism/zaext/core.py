"""Streaming simulator for the full RNN with interventions, and rhythm measurements.

Unlike beatrnn's BatchedRNN, no state history is stored unless asked for, and what is stored stays on the GPU.
One row = one (cue, intervention) pair. Time step 1 ms, noise-free, no stimulus pulses.
"""
import numpy as np
import torch

from beatrnn import analysis as A

DEV_CUE = 0.5
EVAL_CUES = [round(0.2 + 0.05 * i, 2) for i in range(13) if i != 6]
LOG2 = float(np.log(2))


@torch.no_grad()
def run(net, cue, x0, n, collapse=None, perm=None, kick=None, rec=None, keep=None, out_from=0):
    """Forward Euler for n steps. Interventions change only the rates sent through W; the readout sees true rates.

    collapse: (member [R,N] 0/1, share [R,N], lam [R]):  r -> (1-lam) r + lam * share * sum_members(r)
    perm:     (index [R,N], scale [R,N]):               r_j -> r_index(j) * scale_j
    kick:     (step [R], vec [R,N]): vec is added to the state just before that step
    rec:      [N,q], records (rates sent) @ rec.   keep: unit index array, or 'all', whose activity x is recorded.
    Returns dict: o [n-out_from, R], final state x, optional rec and X (same time base as o).
    """
    a, dt, dv = net.cfg.alpha, net.dtype, net.device
    cue = torch.as_tensor(np.asarray(cue, float), dtype=dt, device=dv)
    R = len(cue)
    x = (x0.expand(R, -1) if x0.dim() == 1 or len(x0) == 1 else x0).to(dt).clone()
    WT, drv = a * net.W.T, a * (net.brec + cue[:, None] * net.Wcue)
    m = n - out_from
    o = torch.empty(m, R, dtype=dt, device=dv)
    rc = torch.empty(m, R, rec.shape[1], dtype=dt, device=dv) if rec is not None else None
    sel = slice(None) if isinstance(keep, str) else keep
    X = torch.empty((m, R, net.N if isinstance(keep, str) else len(keep)), dtype=dt, device=dv) if keep is not None else None
    if collapse is not None:
        mem, share, lam = collapse
        keep_r, put = 1 - lam[:, None] * mem, lam[:, None] * share
    kicks = {}
    if kick is not None:
        st = np.asarray(kick[0])
        kicks = {int(s): torch.as_tensor(np.where(st == s)[0], device=dv) for s in np.unique(st)}
    r = x.clamp_min(0)
    for t in range(n):
        if t in kicks:
            i = kicks[t]
            x[i] += kick[1][i]
            r = x.clamp_min(0)
        s = r
        if perm is not None:
            s = r.gather(1, perm[0]) * perm[1]
        if collapse is not None:
            s = s * keep_r + put * (s * mem).sum(1, keepdim=True)
        x = torch.addmm(drv, s, WT).add_(x, alpha=1 - a)
        r = x.clamp_min(0)
        k = t - out_from
        if k >= 0:
            o[k] = r @ net.Wout + net.bout
            if rc is not None:
                rc[k] = s @ rec
            if X is not None:
                X[k] = x[:, sel]
    return {"o": o, "x": x, "rec": rc, "X": X}


def upcross(y):
    """Interpolated times at which y rises through its mid level, with hysteresis (40% / 60% of the range)."""
    lo, hi = y.min(), y.max()
    mid, d = (lo + hi) / 2, hi - lo
    lab = np.where(y > lo + 0.6 * d, 1, np.where(y < lo + 0.4 * d, -1, 0))
    k = np.where(lab != 0)[0]
    up = np.where((lab[k][:-1] == -1) & (lab[k][1:] == 1))[0]
    t = []
    for i in up:
        a, b = k[i], k[i + 1]
        j = a + np.argmax(y[a:b + 1] >= mid)
        t.append(j - (y[j] - mid) / (y[j] - y[j - 1]))
    return np.array(t)


def rhythm(y, ref_amp=None, min_cycles=5):
    """Label one trace: oscillating / steady / irregular / diverging, with period (ms) and amplitude."""
    y = np.asarray(y, float)
    if not np.isfinite(y).all() or np.abs(y).max() > 1e3:
        return {"label": "diverging", "period": np.nan, "amp": np.nan}
    h = len(y) // 2
    amp, early = np.ptp(y[h:]), np.ptp(y[:h])
    floor = 0.1 * ref_amp if ref_amp else 0.02
    if amp < floor or amp < 0.8 * early:
        return {"label": "steady", "period": np.nan, "amp": float(amp)}
    d = np.diff(upcross(y))
    if len(d) < min_cycles or d.std() / d.mean() >= 0.05:
        return {"label": "irregular", "period": np.nan, "amp": float(amp)}
    return {"label": "oscillating", "period": float(d.mean()), "amp": float(amp)}


def capped_err(period, ref):
    """|log period ratio|, capped at log 2; a case without a rhythm scores log 2."""
    e = np.abs(np.log(np.asarray(period, float) / np.asarray(ref, float)))
    return np.where(np.isfinite(e), np.minimum(e, LOG2), LOG2)


def harmonic(y, P, cycles=None):
    """Complex first harmonic of y [T, ...] at period P, Hann-weighted over the last whole number of cycles."""
    T = y.shape[0]
    m = int(T // P) if cycles is None else cycles
    n = int(round(m * P))
    t = torch.arange(T - n, T, device=y.device, dtype=torch.float64)
    w = torch.hann_window(n, periodic=True, device=y.device, dtype=torch.float64)
    e = torch.exp(-2j * np.pi * t / P) * w / w.sum()
    return torch.tensordot(e, y[-n:].to(torch.complex128), dims=([0], [0]))


def lag(s, ref, P, cycles=None):
    """Delay of s behind ref in cycles, in [0, 1), from first harmonics."""
    d = torch.angle(harmonic(ref, P, cycles) / harmonic(s, P, cycles)) / (2 * np.pi)
    return torch.remainder(d, 1.0)


def circ(d):
    """Signed circular difference in cycles, in [-0.5, 0.5)."""
    return (d + 0.5) % 1.0 - 0.5


def orbit(net, cues, x_init=None, settle=6000, T=4000):
    """On-cycle states at each cue, started from the rhythm at the development cue, plus rhythm labels."""
    if x_init is None:
        x_init = run(net, [DEV_CUE], net.x0, settle, out_from=settle)["x"]
    s = run(net, cues, x_init, settle + T, out_from=settle)
    o = s["o"].cpu().numpy()
    lab = [rhythm(o[:, i]) for i in range(len(cues))]
    # long periods: extend until five cycles fit
    for i, q in enumerate(lab):
        if q["label"] == "irregular":
            z = run(net, [cues[i]], s["x"][i:i + 1], 4 * T)
            lab[i] = rhythm(z["o"][:, 0].cpu().numpy())
            s["x"][i] = z["x"][0]
    return s["x"], lab


def unit_groups(net, thr=0.2, ref="output"):
    """Four groups from peak phase at cue 0.5. thr is the tap window half-width in cycles.

    ref: 'output' = phase from the output peak, as in the paper (planned tests); 'E' = from the peak of the mean
    excitatory rate (post hoc; same definition as the reproduction's checks/regrouped.py)."""
    g = A.groups(net, DEV_CUE)
    if g is None:
        return None
    ph, exc = g["phase"], np.arange(net.N) < net.ne
    if ref == "E":
        t = g["taps"]
        ph = (ph - np.maximum(g["x"][t[0]:t[1], :net.ne], 0).mean(1).argmax() / (t[1] - t[0])) % 1.0
    ok, tap = ~np.isnan(ph), (ph <= thr) | (ph >= 1 - thr)
    return {"TapE": np.where(exc & tap)[0], "IntE": np.where(exc & ok & ~tap)[0],
            "TapI": np.where(~exc & tap)[0], "IntI": np.where(~exc & ok & ~tap)[0], "phase": ph,
            "silent": int((~ok).sum())}
