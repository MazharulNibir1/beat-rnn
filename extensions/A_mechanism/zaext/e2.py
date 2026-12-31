"""E2: phase response curves. Predictions from group-averaged models are frozen on disk before any RNN is kicked."""
import numpy as np
import torch

from . import core as C, rmodel as M
from .e1 import orbit_activity, periods, scaled

GROUPS = ("TapE", "TapI", "IntI")
POS = {"0.1": 0.1, "0.3": 0.3, "0.5": 0.5, "0.7": 0.7, "0.9": 0.9}
PRIMARY = ("0.3", "0.5", "0.7")
SIZES = (0.05, 0.025, 0.0125, 0.25)            # fraction of the group's peak-to-trough mean activity
TRAINED = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
AMP_REF = 0.05                                 # rhythms down to 0.005 peak-to-trough count here (small near the Hopf end)


def stretch(cues, ok):
    """Contiguous oscillating cues around the development cue: (onset, offset)."""
    k = int(np.argmin(np.abs(np.asarray(cues) - C.DEV_CUE)))
    if not ok[k]:
        return None
    lo = hi = k
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(ok) - 1 and ok[hi + 1]:
        hi += 1
    return float(cues[lo]), float(cues[hi])


def rnn_range(net, cfg):
    cues = np.round(np.arange(-0.3, 2.5001, cfg["range_step"]), 4)
    x = C.run(net, [C.DEV_CUE], net.x0, 6000, out_from=6000)["x"]
    o = C.run(net, cues, x, 12000, out_from=6000)["o"].cpu().numpy()
    lab = [C.rhythm(o[:, i])["label"] for i in range(len(cues))]
    return stretch(cues, [q in ("oscillating", "irregular") for q in lab])   # irregular = too slow for five cycles


def model_range(m, amp, device, cfg):
    cues = np.round(np.arange(-0.3, 3.0001, cfg["range_step"]), 4)
    p = periods([m], cues, np.full(len(cues), amp), device, 8000)[0]
    return stretch(cues, np.isfinite(p))


def fit_model(net, g, base, cues, cfg):
    """Averaged weights with tau_z, W_zy, W_zz fitted to the periods at the seven trained cues only."""
    cu = np.array(cues)
    ix = [int(np.argmin(np.abs(cu - c))) for c in TRAINED]
    if not np.isfinite(base["P"][ix]).all():
        return None, {"gate_pass": False, "reason": "RNN has no rhythm at every trained cue"}
    i5 = ix[TRAINED.index(0.5)]
    X = orbit_activity(net, base["x"][i5:i5 + 1], base["P"][i5])
    avg = M.average(net, [g[k] for k in GROUPS], X)
    T = int(max(4000, 7 * base["P"][ix].max()))

    def best(c):
        e = []
        for a in range(0, len(c), 5000):
            p = periods([scaled(avg, 2, 1, *q) for q in c[a:a + 5000]], cu[ix], base["tap_amp"][ix], net.device, T, cfg["rchunk"])
            e.append(C.capped_err(p, base["P"][ix]).mean(1))
        return c[int(np.concatenate(e).argmin())]

    n = cfg["grid"]
    q = best([(a, b, t) for a in np.linspace(0.2, 1.2, n) for b in np.linspace(0.2, 1.2, n) for t in cfg["taus"]])
    d, f = 1.0 / (n - 1), (cfg["taus"][1] / cfg["taus"][0])
    q = best([(max(q[0] + d * i, 0), max(q[1] + d * j, 0), float(np.clip(q[2] * f**k, 10, 200)))
              for i in cfg["local"] for j in cfg["local"] for k in cfg["local"]])
    m = scaled(avg, 2, 1, *q)
    p = periods([m], cu[ix], base["tap_amp"][ix], net.device, T)[0]
    e = np.abs(np.log(p / base["P"][ix]))
    ok = bool(np.isfinite(p).all() and np.median(e) <= np.log(1.25))
    return m, {"gate_pass": ok, "mult": list(map(float, q[:2])), "tau_z": float(q[2]), "periods": p.tolist(),
               "rnn_periods": base["P"][ix].tolist(), "median_abs_log_err": float(np.median(e))}


def design(P, t_peak, n_ph):
    """Kick steps for n_ph phases in the second cycle, for each group, size and sign. Last row is unkicked.
    t_peak is an index into states recorded after each step, so the state before step s is record s - 1."""
    ph, t0 = np.arange(n_ph) / n_ph, t_peak + 1
    st = np.round(P + t0 + ph * P).astype(int)
    rows = [(g, s, sg, k) for g in range(3) for s in range(len(SIZES)) for sg in (1, -1) for k in range(n_ph)]
    return np.array([st[k] for *_, k in rows] + [-1]), rows, ((st - t0) / P) % 1.0


def curves(y, P, rows, n_ph, actual, cycles=10):
    """Phase shift in cycles (positive = later beats come earlier) from a late window, as [group, size, sign, phase]."""
    h = C.harmonic(y, P, cycles)
    q = (h[:-1] / h[-1]).cpu().numpy()
    d = np.angle(q) / (2 * np.pi)
    d[(np.abs(q) < 0.5) | (np.abs(q) > 2)] = np.nan       # the kick ended or changed the rhythm
    D = np.empty((3, len(SIZES), 2, n_ph))
    for v, (g, s, sg, k) in zip(d, rows):
        D[g, s, 0 if sg > 0 else 1, k] = v
    # put the integer-millisecond kick times back on the nominal phase grid
    nom, o = np.arange(n_ph) / n_ph, np.argsort(actual)
    for ix in np.ndindex(D.shape[:3]):
        D[ix] = np.interp(nom, actual[o], D[ix][o], period=1.0)
    return D


def peak_time(y, P):
    """Interpolated index of the first Tap-E peak."""
    y = np.asarray(y)[:int(2 * P)]
    k = int(y[:int(np.ceil(P))].argmax())
    if 0 < k < len(y) - 1:
        a, b, c = y[k - 1:k + 2]
        k = k + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c != 0 else 0)
    return float(k)


@torch.no_grad()
def model_prc(m, cue, device, cfg):
    b = M.tens(M.stack([m]), device)
    cu = torch.tensor([cue], dtype=torch.float64, device=device)
    X = M.simulate(b, cu, torch.tensor([[0.1, 0.11, 0.0]], dtype=torch.float64, device=device), 16000, 12000)[:, 0]
    q = C.rhythm(X[:, 0].cpu().numpy(), AMP_REF, min_cycles=2)
    if q["label"] != "oscillating":
        return None
    P = q["period"]
    k3 = int(3 * P)
    two, start = X[-k3:].cpu().numpy(), X[-k3 - 1]    # `two` follows from the state `start`
    st, rows, actual = design(P, peak_time(two[:, 0], P), cfg["phases"])
    amp = np.ptp(two, axis=0)
    vec = torch.zeros(len(st), 3, dtype=torch.float64, device=device)
    for r, (g, s, sg, _) in enumerate(rows):
        vec[r, g] = sg * SIZES[s] * amp[g]
    B = {k: v.expand(len(st), *v.shape[1:]) for k, v in b.items()}
    n = int(np.ceil(24 * P))
    y = M.simulate(B, cu.expand(len(st)), start.expand(len(st), -1), n, n - int(np.ceil(10 * P)) - 2, (st, vec))[:, :, 0]
    return {"cue": cue, "period": P, "D": curves(y, P, rows, cfg["phases"], actual)}


@torch.no_grad()
def rnn_prc(net64, g, cue, x_on, cfg, adjoint=False):
    """Kick each group of the full RNN (float64). x_on: a state on the cycle at the development cue."""
    s = C.run(net64, [cue], x_on, 14000, out_from=8000)
    q = C.rhythm(s["o"][:, 0].cpu().numpy(), AMP_REF, min_cycles=2)
    if q["label"] != "oscillating":
        return None
    P, x0 = q["period"], s["x"]
    two = C.run(net64, [cue], x0, int(3 * P), keep="all")["X"][:, 0]
    act = np.stack([two[:, g[k]].mean(1).cpu().numpy() for k in GROUPS], 1)
    st, rows, actual = design(P, peak_time(act[:, 0], P), cfg["phases"])
    amp = np.ptp(act, axis=0)
    vec = torch.zeros(len(st), net64.N, dtype=net64.dtype, device=net64.device)
    for r, (k, sz, sg, _) in enumerate(rows):
        vec[r, g[GROUPS[k]]] = sg * SIZES[sz] * amp[k]
    n = int(np.ceil(24 * P))
    y = C.run(net64, np.full(len(st), cue), x0, n, kick=(st, vec), out_from=n - int(np.ceil(10 * P)) - 2)["o"]
    out = {"cue": cue, "period": P, "amp": amp.tolist(), "D": curves(y, P, rows, cfg["phases"], actual)}
    if adjoint:
        out["Z"] = adjoint_prc(net64, g, cue, x0, P, st[:cfg["phases"]], actual)
    return out


@torch.no_grad()
def adjoint_prc(net, g, cue, x0, P, steps, actual, back=20):
    """Linear prediction of the same shifts: transposed Jacobian propagated backward along the cycle.
    Returns shift per unit kick [group, phase]."""
    n = int(steps.max() + back * P) + 2
    X = torch.cat([x0, C.run(net, [cue], x0, n, keep="all")["X"][:, 0]])
    a, W = net.cfg.alpha, net.W
    z = X[-1] - X[-2]
    want = {int(s): i for i, s in enumerate(steps)}
    Z = np.empty((3, len(steps)))
    for t in range(n - 1, -1, -1):
        z = (1 - a) * z + a * (z @ W) * (X[t] > 0)
        z = z / z.norm()
        if t in want:
            zz = z / (z @ (X[t + 1] - X[t])) / P          # one step along the cycle advances phase by 1/P
            Z[:, want[t]] = [zz[g[k]].sum().item() for k in GROUPS]
    nom, o = np.arange(len(steps)) / len(steps), np.argsort(actual)
    return np.stack([np.interp(nom, actual[o], q[o], period=1.0) for q in Z])


def slope(D, size):
    """Odd part of the response, per unit of relative kick size: [group, phase]."""
    return (D[:, size, 0] - D[:, size, 1]) / (2 * SIZES[size])


def cos(a, b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 and np.isfinite(d) else np.nan


def pick_size(D):
    """Largest kick that is still linear at the development cue: compare with half its size, tolerance 10%."""
    for s in (0, 1):
        a, b = slope(D, s), slope(D, s + 1)
        if np.linalg.norm(a - b) <= 0.1 * np.linalg.norm(b):
            return s, True
    return 2, False


def score(rnn, pred, size):
    """Cosine similarities for the primary cases, with every baseline. rnn, pred: {position: {'D': ...}}."""
    rows = []
    for p in PRIMARY:
        if not rnn.get(p) or not pred.get(p):
            continue
        R, Q = slope(np.asarray(rnn[p]["D"]), size), slope(np.asarray(pred[p]["D"]), size)
        n = R.shape[1]
        th = 2 * np.pi * np.arange(n) / n
        B = np.stack([np.cos(th), np.sin(th)], 1)
        for k in range(3):
            if not (np.isfinite(R[k]).all() and np.isfinite(Q).all()):
                continue
            sh = [cos(R[k], np.roll(Q[k], j)) for j in range(n)]
            rows.append({"pos": p, "group": GROUPS[k], "cos": sh[0],
                         "wrong_group": float(np.mean([cos(R[k], Q[j]) for j in range(3) if j != k])),
                         "shift_median": float(np.median(sh)), "shift_rank": float(np.mean(np.array(sh) <= sh[0])),
                         "sinusoid": cos(R[k], B @ np.linalg.lstsq(B, R[k], rcond=None)[0]),
                         "gain_ratio": float(np.linalg.norm(Q[k]) / max(np.linalg.norm(R[k]), 1e-12)),
                         "neg_fraction": float(-np.minimum(R[k], 0).sum() / max(np.abs(R[k]).sum(), 1e-12))})
    if not rows:
        return {"cases": [], "n_cases": 0, "verdict": "uninformative (no comparable cases)"}
    med = {k: float(np.nanmedian([r[k] for r in rows])) for k in ("cos", "wrong_group", "shift_median", "sinusoid", "gain_ratio")}
    beat = med["cos"] > med["wrong_group"] and med["cos"] > med["shift_median"]
    v = "support" if med["cos"] >= 0.8 and beat else "refuted" if med["cos"] < 0.5 or med["cos"] <= med["wrong_group"] else "partial"
    return {"cases": rows, "n_cases": len(rows), "median": med, "verdict": v if len(rows) == 9 else f"incomplete cases: {v}"}
