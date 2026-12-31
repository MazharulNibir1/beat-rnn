"""Dissection of a trained RNN: tempo sweeps, unit groups, silencing, fixed points, flow fields.

Each function takes one `Net` (one trained seed). Full precision throughout.
"""
import math

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .model import ModelConfig, connectivity_mask, effective, ei_signs


class Net:
    """Effective weights of one seed, in float64 for fixed points or float32 for long simulations."""

    def __init__(self, params, k, cfg=None, device="cuda", dtype=torch.float32):
        self.cfg = cfg or ModelConfig()
        w = effective({q: v[k:k + 1].to(device) for q, v in params.items()},
                      connectivity_mask(self.cfg, device), ei_signs(self.cfg, device))
        w = {q: v[0].to(dtype) for q, v in w.items()}
        self.W, self.Wout, self.brec, self.bout, self.x0 = w["W"], w["Wout"], w["brec"], w["bout"], w["x0"]
        self.Wcue, self.Wstim = w["Win"][:, 0], w["Win"][:, 1]
        self.device, self.dtype, self.N, self.ne = device, dtype, self.cfg.N, self.cfg.n_exc

    def to(self, dtype):
        n = object.__new__(Net)
        n.__dict__ = {k: v.to(dtype) if torch.is_tensor(v) else v for k, v in self.__dict__.items()}
        n.dtype = dtype
        return n


@torch.no_grad()
def simulate(net, cues, T, x_init=None, noise=False, seed=0, silence=None, keep_from=None, keep="o"):
    """Continuation-phase simulation (cue only, no stimulus pulses), forward Euler with the training dt.

    cues: list of I_cc, one trial each. silence: boolean unit mask whose rates are held at zero.
    Returns o [T, C]; with keep='x' also the unit activity x [T - keep_from, C, N].
    Negative cues are not rectified here: the paper analyses I_cc = -0.5, which its input clip would erase.
    """
    a, cfg = net.cfg.alpha, net.cfg
    cue = torch.as_tensor(np.asarray(cues, float), device=net.device, dtype=net.dtype)
    C = len(cue)
    x = (net.x0.expand(C, -1) if x_init is None else x_init).clone().to(net.dtype)
    alive = torch.ones(net.N, device=net.device, dtype=net.dtype)
    if silence is not None:
        alive[torch.as_tensor(silence, device=net.device)] = 0
    WT, base = a * net.W.T, a * net.brec
    n = int(round(T / cfg.dt))
    keep_from = n if keep_from is None else int(round(keep_from / cfg.dt))
    o = torch.empty(n, C, device=net.device, dtype=net.dtype)
    X = torch.empty(n - keep_from, C, net.N, device=net.device, dtype=net.dtype) if keep == "x" else None
    g = torch.Generator(device=net.device).manual_seed(seed)
    fixed = base + a * cue[:, None] * net.Wcue
    s_in, s_rec = math.sqrt(2 / a) * cfg.sigma_in, math.sqrt(2 * a) * cfg.sigma_rec
    r = x.clamp_min(0) * alive
    for t in range(n):
        if noise:
            # noise enters both input channels as in training, rectified at zero
            u = torch.randn(C, 2, generator=g, device=net.device, dtype=net.dtype) * s_in
            u[:, 0] += cue
            u.clamp_(min=0)
            drv = base + a * (u[:, :1] * net.Wcue + u[:, 1:] * net.Wstim)
            drv = drv + s_rec * torch.randn(x.shape, generator=g, device=net.device, dtype=net.dtype)
        else:
            drv = fixed
        x = torch.addmm(drv, r, WT).add_(x, alpha=1 - a)
        r = x.clamp_min(0) * alive
        o[t] = r @ net.Wout + net.bout
        if X is not None and t >= keep_from:
            X[t - keep_from] = x
    return (o.cpu().numpy(), X, x) if keep == "x" else (o.cpu().numpy(), None, x)


def tap_times(o, dt=1.0, min_prom=0.02):
    """Model taps = output peaks. Light smoothing (sigma 5 ms) stops noise from splitting a peak."""
    s = gaussian_filter1d(np.asarray(o, float), 5.0 / dt)
    prom = max(0.25 * np.ptp(np.percentile(s, [5, 95])), min_prom)
    return find_peaks(s, prominence=prom)[0]


def rhythm(o, dt=1.0, min_amp=0.02):
    """Summary of one noise-free output trace after transients: period (NaN if steady) and amplitude."""
    h = len(o) // 2
    early, late = np.ptp(o[:h]), np.ptp(o[h:])
    if not np.isfinite(late) or late < min_amp or late < 0.8 * early:
        return np.nan, float(late)
    k = tap_times(o, dt)
    if len(k) < 3:
        return np.nan, float(late)
    d = np.diff(k) * dt
    return (float(d.mean()) if d.std() / d.mean() < 0.1 else np.nan), float(late)


def tempo_sweep(net, cues, settle=6000, T=8000, x_init=None, silence=None):
    """Noise-free period and amplitude at each cue."""
    o, _, _ = simulate(net, cues, settle + T, x_init=x_init, silence=silence)
    res = [rhythm(o[int(settle / net.cfg.dt):, i], net.cfg.dt) for i in range(len(cues))]
    return np.array([q[0] for q in res]), np.array([q[1] for q in res])


def noisy_iti(net, cues, T=50000, settle=2000, seed=0, silence=None):
    """Mean and SD of inter-tap intervals with noise (Fig 1f, S2). NaN when fewer than 3 taps."""
    dt = net.cfg.dt
    o, _, _ = simulate(net, cues, settle + T, noise=True, seed=seed, silence=silence)
    m, s = [], []
    for i in range(len(cues)):
        d = np.diff(tap_times(o[int(settle / dt):, i], dt)) * dt
        m.append(d.mean() if len(d) > 1 else np.nan)
        s.append(d.std() if len(d) > 1 else np.nan)
    return np.array(m), np.array(s)


# -- unit groups (Fig 2) --------------------------------------------------------------------------
def peak_phase(net, cue, settle=3000, T=3000):
    """Phase (0-1) of each unit's peak rate within one inter-tap interval, noise-free.

    Returns phase [N] (NaN for units that never fire), the ITI, and the activity record.
    """
    o, X, _ = simulate(net, [cue], settle + T, keep="x", keep_from=settle)
    dt = net.cfg.dt
    k = tap_times(o[int(settle / dt):, 0], dt)
    x = X[:, 0].cpu().numpy()
    if len(k) < 3:
        return None, np.nan, x, k
    r = np.maximum(x[k[0]:k[1]], 0)
    ph = r.argmax(0) / (k[1] - k[0])
    ph = np.where(r.max(0) > 1e-6, ph, np.nan)
    return ph, float(np.diff(k).mean() * dt), x, k


def groups(net, cue=0.5):
    """Tap (|phase| <= 0.2) and inter-tap units, separately for E and I. None if no rhythm at this cue."""
    ph, iti, x, taps = peak_phase(net, cue)
    if ph is None:
        return None
    tap = (ph <= 0.2) | (ph >= 0.8)
    silent = np.isnan(ph)
    exc = np.arange(net.N) < net.ne
    g = {"TapE": exc & tap, "IntE": exc & ~tap & ~silent, "TapI": ~exc & tap, "IntI": ~exc & ~tap & ~silent,
         "silentE": exc & silent, "silentI": ~exc & silent}
    return {"masks": g, "phase": ph, "iti": iti, "x": x, "taps": taps}


def group_weights(net, masks):
    """Population weights for the reduced model: W_kj = mean over units i in k of sum over j-units of W_ij."""
    W = net.W.cpu().numpy()
    names = ["TapE", "TapI", "IntI"]
    out = [[float(W[np.ix_(masks[a], masks[b])].sum(1).mean()) if masks[a].any() else np.nan for b in names]
           for a in names]
    win = [float(net.Wcue.cpu().numpy()[masks[a]].mean()) if masks[a].any() else np.nan for a in names]
    return out, win


def circ_corr(p, q):
    """Circular correlation (Jammalamadaka-SenGupta) of two phase vectors in cycles."""
    ok = ~(np.isnan(p) | np.isnan(q))
    if ok.sum() < 5:
        return np.nan
    a, b = 2 * np.pi * p[ok], 2 * np.pi * q[ok]
    m = lambda t: np.angle(np.exp(1j * t).mean())
    sa, sb = np.sin(a - m(a)), np.sin(b - m(b))
    d = math.sqrt((sa**2).sum() * (sb**2).sum())
    return float((sa * sb).sum() / d) if d > 0 else np.nan


# -- population trajectories (Fig 1d, e) ------------------------------------------------------------
def trajectories(net, cues, T=50000, settle=2000, noise=True, seed=0):
    """Circumference per cycle (arclength of r(t) in R^N between taps) and PCA of the rates."""
    o, X, _ = simulate(net, cues, settle + T, noise=noise, seed=seed, keep="x", keep_from=settle)
    dt, C = net.cfg.dt, len(cues)
    R = X.clamp_min(0)
    n0 = int(settle / dt)
    mean, sd, iti = [], [], []
    for i in range(C):
        k = tap_times(o[n0:, i], dt)
        step = (R[1:, i] - R[:-1, i]).norm(dim=1).cumsum(0).cpu().numpy()
        c = np.diff(step[np.clip(k, 0, len(step) - 1)])
        mean.append(c.mean() if len(c) else np.nan)
        sd.append(c.std() if len(c) else np.nan)
        iti.append(np.diff(k).mean() * dt if len(k) > 1 else np.nan)
    flat = R[::5].reshape(-1, net.N).double()
    mu = flat.mean(0)
    cov = (flat - mu).T @ (flat - mu) / len(flat)
    ev, V = torch.linalg.eigh(cov)
    ev, V = ev.flip(0), V.flip(1)
    proj = ((R[:2000].double() - mu) @ V[:, :3]).cpu().numpy()
    return {"circ_mean": np.array(mean), "circ_sd": np.array(sd), "iti": np.array(iti),
            "var_top3": float(ev[:3].sum() / ev.sum()), "proj": proj,
            "taps": [tap_times(o[n0:n0 + 2000, i], dt) for i in range(C)]}


# -- fixed points of the full RNN -------------------------------------------------------------------
@torch.no_grad()
def fixed_points(net, cue, starts, max_iter=80):
    """Exact fixed points of the N-dimensional network.

    With ReLU units the dynamics are linear for a given set D of active units, and a fixed point solves
        (I - W D) x = b + Wcue * cue   with D = {i : x_i > 0}.
    Iterating on D is Newton's method and stops at an exact solution. (The paper inferred fixed points
    from two-dimensional flow maps instead.) Returns a list of dicts sorted by leading eigenvalue.
    """
    net = net.to(torch.float64)
    h = net.brec + net.Wcue * cue
    x = starts.to(torch.float64)
    I = torch.eye(net.N, device=net.device, dtype=torch.float64)
    done = []
    D = x > 0
    for _ in range(max_iter):
        A = I - net.W * D[:, None, :]
        x, info = torch.linalg.solve_ex(A, h.expand(len(D), -1).unsqueeze(-1))
        x = x.squeeze(-1)
        ok = (info == 0) & torch.isfinite(x).all(1)
        x, D = x[ok], D[ok]
        new = x > 0
        fin = (new == D).all(1)
        if fin.any():
            done.append(x[fin])
        x, D = x[~fin], new[~fin]
        if len(D) == 0:
            break
        D = torch.unique(D, dim=0)
    if not done:
        return []
    sols, uniq = torch.cat(done), []
    for s in sols:
        if all((s - q).norm() > 1e-7 * (1 + s.norm()) for q in uniq):
            uniq.append(s)
    out = []
    for s in uniq:
        res = (-s + net.W @ s.clamp_min(0) + h).abs().max().item()
        if res > 1e-8:
            continue
        J = (net.W * (s > 0) - I) / net.cfg.tau
        e = torch.linalg.eigvals(J).cpu().numpy()
        e = e[np.argsort(-e.real)]
        out.append({"x": s, "n_unstable": int((e.real > 0).sum()), "lead_re": float(e[0].real),
                    "lead_im": float(abs(e[0].imag)), "out": float(s.clamp_min(0) @ net.Wout + net.bout)})
    return sorted(out, key=lambda q: q["lead_re"])


def balance_inits(net, masks, n, gen):
    """Initial states used by the paper to find its projection plane (Methods): all tap units share one
    random value from U(0,1); every other unit is U(-1,1)."""
    x = 2 * torch.rand(n, net.N, generator=gen, device=net.device) - 1
    tap = torch.as_tensor(masks["TapE"] | masks["TapI"], device=net.device)
    x[:, tap] = torch.rand(n, 1, generator=gen, device=net.device)
    return x


def fp_starts(net, cue, masks, gen, n=24):
    """Newton starts: states visited by trajectories at this cue plus balance-manifold and random states."""
    b = balance_inits(net, masks, n, gen)
    _, X, _ = simulate(net, [cue] * min(6, n), 1500, x_init=b[:6], keep="x", keep_from=0)
    idx = torch.linspace(0, X.shape[0] - 1, 12).long()
    small = 0.2 * (2 * torch.rand(n, net.N, generator=gen, device=net.device) - 1)
    return torch.cat([b, small, X[idx].reshape(-1, net.N)])


# -- projection plane and flow field (Fig 5) ---------------------------------------------------------
@torch.no_grad()
def projection_plane(net, masks, seed=0, n=100, T=500):
    gen = torch.Generator(device=net.device).manual_seed(seed)
    cues = torch.rand(n, generator=gen, device=net.device).cpu().numpy() * 1.2 - 1.0   # U(-1, 0.2)
    _, X, _ = simulate(net, cues, T, x_init=balance_inits(net, masks, n, gen), keep="x", keep_from=0)
    F = X.reshape(-1, net.N).double()
    mu, sd = F.mean(0), F.std(0).clamp_min(1e-9)     # "normalized for each unit": taken as z-scoring
    Z = (F - mu) / sd
    ev, V = torch.linalg.eigh(Z.T @ Z / len(Z))
    ev, V = ev.flip(0), V.flip(1)
    f = (ev / ev.sum()).cpu().numpy()
    return {"mu": mu, "sd": sd, "V": V, "var2": float(f[:2].sum()), "var3": float(f[:3].sum())}


@torch.no_grad()
def flow_field(net, plane, x_ref, cue, extent, n=40):
    """Vector field in the plane at the instant when the network is in state x_ref (paper Methods).

    Grid points replace the first two PC coordinates of x_ref, the other N-2 are held at x_ref's values.
    Returns grid axes, in-plane displacement for one 1-ms step, and the full-space speed |dx/dt|.
    """
    d = net.to(torch.float64)
    mu, sd, V = plane["mu"], plane["sd"], plane["V"]
    c = ((x_ref.double() - mu) / sd) @ V
    g1 = torch.linspace(*extent[0], n, device=net.device, dtype=torch.float64)
    g2 = torch.linspace(*extent[1], n, device=net.device, dtype=torch.float64)
    G2, G1 = torch.meshgrid(g2, g1, indexing="ij")
    Cc = c.expand(n * n, -1).clone()
    Cc[:, 0], Cc[:, 1] = G1.reshape(-1), G2.reshape(-1)
    x = (Cc @ V.T) * sd + mu
    dx = (-x + x.clamp_min(0) @ d.W.T + d.brec + cue * d.Wcue) / d.cfg.tau
    v = (dx / sd) @ V[:, :2]
    return (g1.cpu().numpy(), g2.cpu().numpy(), v[:, 0].reshape(n, n).cpu().numpy(),
            v[:, 1].reshape(n, n).cpu().numpy(), dx.norm(dim=1).reshape(n, n).cpu().numpy())


def project(plane, X):
    return (((X.double() - plane["mu"]) / plane["sd"]) @ plane["V"][:, :2]).cpu().numpy()
