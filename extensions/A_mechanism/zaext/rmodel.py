"""Batched group-averaged models: thousands of parameter sets side by side (forward Euler, 1 ms, float64).

    tau_k u_k' = -u_k + sum_g W_kg F_g(u_g) + win_k cue + bias_k,     F(u) = c log(1 + exp(a u - b))
All arrays carry a leading row axis R.
"""
import numpy as np
import torch
from scipy.optimize import least_squares

from beatrnn.reduced import Params


def F(u, abc):
    return abc[..., 2] * torch.nn.functional.softplus(abc[..., 0] * u - abc[..., 1])


def tens(m, device):
    return {k: torch.as_tensor(np.asarray(v, float), dtype=torch.float64, device=device) for k, v in m.items()}


def published(tau_z=50.0):
    p = Params()
    return {"W": p.W, "win": p.Win, "bias": p.bias, "tau": np.array([10.0, 10.0, tau_z]),
            "abc": np.stack([p.a, p.b, p.c], -1)}


def stack(models, G=None):
    """List of dict models -> one batch, padded with inert groups up to G."""
    G = G or max(len(m["bias"]) for m in models)
    R = len(models)
    out = {"W": np.zeros((R, G, G)), "win": np.zeros((R, G)), "bias": np.zeros((R, G)),
           "tau": np.full((R, G), 10.0), "abc": np.tile([1.0, 0.0, 0.0], (R, G, 1))}
    for i, m in enumerate(models):
        g = len(m["bias"])
        out["W"][i, :g, :g] = m["W"]
        for k in ("win", "bias", "tau", "abc"):
            out[k][i, :g] = m[k]
    return out


def deriv(m, u, cue):
    s = F(u, m["abc"])
    return (-u + torch.einsum("rkg,rg->rk", m["W"], s) + m["win"] * cue[:, None] + m["bias"]) / m["tau"]


@torch.no_grad()
def simulate(m, cue, u0, n, keep_from=0, kick=None):
    """Full trace [n-keep_from, R, G] of u after each step. kick: (step [R], vec [R,G])."""
    u = u0.clone()
    X = torch.empty(n - keep_from, *u.shape, dtype=u.dtype, device=u.device)
    ks = torch.as_tensor(kick[0], device=u.device) if kick else None
    for t in range(n):
        if kick:
            u = u + (ks == t)[:, None] * kick[1]
        u = u + deriv(m, u, cue)
        if t >= keep_from:
            X[t - keep_from] = u
    return X


@torch.no_grad()
def period(m, cue, ref_amp, settle=4000, probe=1500, T=4000):
    """Online rhythm test on group 0 (Tap-E); stores no traces. Same rule as core.rhythm: five cycles, CV < 5%,
    amplitude at least 10% of ref_amp [R], not decaying. Returns period [R] (NaN if no rhythm) as a numpy array."""
    u = torch.full_like(m["bias"], 0.0)
    u[:, 0] = 0.1
    if m["bias"].shape[1] > 1:
        u[:, 1] = 0.11
    for _ in range(settle):
        u = u + deriv(m, u, cue)
    lo, hi = u[:, 0].clone(), u[:, 0].clone()
    for _ in range(probe):
        u = u + deriv(m, u, cue)
        lo, hi = torch.minimum(lo, u[:, 0]), torch.maximum(hi, u[:, 0])
    d, mid = hi - lo, (hi + lo) / 2
    armed = torch.zeros_like(lo, dtype=torch.bool)
    cnt, first, last, sq, cross = (torch.zeros_like(lo) for _ in range(5))
    prev = u[:, 0]
    lo2, hi2 = prev.clone(), prev.clone()
    for t in range(T):
        u = u + deriv(m, u, cue)
        y = u[:, 0]
        if t >= T - probe:
            lo2, hi2 = (y.clone(), y.clone()) if t == T - probe else (torch.minimum(lo2, y), torch.maximum(hi2, y))
        c = (prev < mid) & (y >= mid)
        cross = torch.where(c, t - (y - mid) / (y - prev), cross)
        armed = armed | (y < lo + 0.4 * d)
        up = armed & (y > lo + 0.6 * d)
        gap = torch.where(up & (cnt > 0), cross - last, torch.zeros_like(cross))
        sq += gap**2
        first = torch.where(up & (cnt == 0), cross, first)
        last = torch.where(up, cross, last)
        cnt += up
        armed = armed & ~up
        prev = y
    k = cnt - 1
    P = (last - first) / k
    cv = torch.sqrt((sq / k - P**2).clamp_min(0)) / P
    ok = (k >= 5) & (cv < 0.05) & (hi2 - lo2 >= 0.1 * ref_amp) & (hi2 - lo2 >= 0.8 * d) & torch.isfinite(u).all(1)
    return torch.where(ok, P, torch.full_like(P, float("nan"))).cpu().numpy()


def fit_softplus(u, r):
    """Group transfer function: mean rate r against mean activity u, along one orbit.

    Parameters (a, slope s = c a, b). The slope is bounded by 1.2: a mean of ReLUs cannot exceed 1, and the paper's
    own fits reach 1.05."""
    k = np.linspace(0, len(u) - 1, 200).astype(int)
    u, r = u[k], r[k]
    sc = max(np.ptp(u), 1e-6)
    best = None
    for a0 in (5, 30, 150):
        f = lambda q: (q[1] / np.exp(q[0]) * np.logaddexp(0, np.exp(q[0]) * (u - q[2]))) - r
        s = least_squares(f, [np.log(a0 / sc), 0.8, np.median(u)], bounds=([np.log(0.1 / sc), 0.02, u.min() - 3 * sc],
                          [np.log(1e4 / sc), 1.2, u.max() + 3 * sc]), x_scale=[1, 0.3, sc])
        if best is None or s.cost < best.cost:
            best = s
    a, sl, th = np.exp(best.x[0]), best.x[1], best.x[2]
    return np.array([a, a * th, sl / a])


def average(net, groups, X):
    """Group-averaged model of a trained RNN: weights are sum over senders, mean over receivers.

    groups: list of unit-index arrays; X [T,N]: activity on the orbit at the development cue."""
    W, b, w = (q.double().cpu().numpy() for q in (net.W, net.brec, net.Wcue))
    M = np.array([[W[np.ix_(i, j)].sum(1).mean() for j in groups] for i in groups])
    abc = np.stack([fit_softplus(X[:, i].mean(1), np.maximum(X[:, i], 0).mean(1)) for i in groups])
    return {"W": M, "win": np.array([w[i].mean() for i in groups]), "bias": np.array([b[i].mean() for i in groups]),
            "tau": np.full(len(groups), 10.0), "abc": abc}


@torch.no_grad()
def driven(m, Ws, senders, cue, n_units):
    """Int-I groups driven by recorded sender rates.

    m: batch [R,...] of the K Int-I groups; Ws [R,K,S]; senders [T,C,S]; cue [C]; n_units [R,K].
    Returns the summed output of the Int-I group [T,R,C]."""
    R, K = m["bias"].shape
    C = len(cue)
    u = torch.zeros(R, C, K, dtype=torch.float64, device=senders.device)
    const = m["win"][:, None] * cue[None, :, None] + m["bias"][:, None]
    abc, tau = m["abc"][:, None], m["tau"][:, None]
    out = torch.empty(len(senders), R, C, dtype=torch.float64, device=senders.device)
    for t in range(len(senders)):
        ext = torch.einsum("rks,cs->rck", Ws, senders[t])
        u = u + (-u + torch.einsum("rkg,rcg->rck", m["W"], F(u, abc)) + ext + const) / tau
        out[t] = torch.einsum("rck,rk->rc", F(u, abc), n_units)
    return out
