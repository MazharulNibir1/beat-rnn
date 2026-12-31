"""E1: does the ordered firing of Int-I supply the slow timing?
e1a: remove only the order in the full RNN (primary). e1b: rebuild the period from fast groups with equal tuning."""
import numpy as np
import torch

from . import core as C, rmodel as M


def intact(net, g, cues):
    """Orbit state, period, output amplitude, unit mean rates and Tap-E activity amplitude at each cue."""
    x, lab = C.orbit(net, cues)
    P = np.array([q["period"] for q in lab])
    n = int(np.ceil(2 * np.nanmax(P))) if np.isfinite(P).any() else 1000
    X = C.run(net, cues, x, n, keep="all")["X"]
    m = np.zeros((len(cues), net.N))
    amp = np.full(len(cues), np.nan)
    for i, p in enumerate(P):
        if np.isfinite(p):
            w = X[:int(round(2 * p)), i]
            m[i] = w.clamp_min(0).mean(0).cpu().numpy()
            amp[i] = np.ptp(w[:, g["TapE"]].mean(1).cpu().numpy())
    return {"x": x, "P": P, "out_amp": np.array([q["amp"] for q in lab]), "mean_rate": m, "tap_amp": amp}


def e1a(net, g, base, cues, cfg, seed, others=None):
    """Collapse the firing order. Returns one record per (condition, cue). Rows run in chunks; only labels are kept."""
    rng = np.random.default_rng(1000 + seed)
    inh = np.arange(net.ne, net.N)
    active = inh[~np.isnan(g["phase"][inh])]
    conds = [("none", None, 0.0, None)]
    conds += [(f"IntI_{l}", g["IntI"], l, None) for l in cfg["lams"]] + [(f"TapI_{l}", g["TapI"], l, None) for l in cfg["lams"]]
    k = min(len(g["IntI"]), len(g["TapI"]))
    conds += [(f"TapIsub_{d}", rng.choice(g["TapI"], k, replace=False), 1.0, None) for d in range(cfg["draws"])]
    # random I sets mix Tap-I with Int-I, so they scramble MORE timing than the target does: reported, not in the verdict
    conds += [(f"randI_{d}", rng.choice(active, len(g["IntI"]), replace=False), 1.0, None) for d in range(cfg["draws"])]
    conds += [(f"perm_{d}", None, 0.0, 77 + d) for d in range(cfg["draws"])]
    conds += [(f"IntI_1.0_thr{t}", q["IntI"], 1.0, None) for t, q in (others or {}).items() if len(q["IntI"]) > 1]
    ok = [i for i in range(len(cues)) if np.isfinite(base["P"][i])]
    if not ok:
        return []
    rows = [(c, i) for c in conds for i in ok]
    t_keep = int(max(4000, 7 * max(base["P"][i] for i in ok)))
    # Int-I current arriving at an average Tap-E unit
    w = torch.zeros(net.N, 1, dtype=net.dtype, device=net.device)
    j = torch.as_tensor(g["IntI"], device=net.device)
    w[j, 0] = -net.W[torch.as_tensor(g["TapE"], device=net.device)][:, j].mean(0)
    out = []
    for a in range(0, len(rows), cfg["chunk"]):
        part = rows[a:a + cfg["chunk"]]
        R = len(part)
        mem, share, idx, sc = np.zeros((R, net.N)), np.zeros((R, net.N)), np.tile(np.arange(net.N), (R, 1)), np.ones((R, net.N))
        for k, ((name, set_, lam, perm), i) in enumerate(part):
            m = base["mean_rate"][i]
            if set_ is not None and m[set_].sum() > 0:
                mem[k, set_], share[k, set_] = 1, m[set_] / m[set_].sum()
            if perm is not None:                      # swap time courses among units that fire at this cue
                u = g["IntI"][m[g["IntI"]] > 0.05 * m[g["IntI"]].mean()]
                p = np.random.default_rng(perm).permutation(u)
                idx[k, u], sc[k, u] = p, m[u] / m[p]
        T = lambda q: torch.as_tensor(q, dtype=net.dtype, device=net.device)
        s = C.run(net, [cues[i] for _, i in part], base["x"][[i for _, i in part]], cfg["settle"] + t_keep,
                  collapse=(T(mem), T(share), T(np.array([c[2] for c, _ in part]))),
                  perm=(torch.as_tensor(idx, device=net.device), T(sc)), rec=w, out_from=cfg["settle"])
        o, cur = s["o"].cpu().numpy(), s["rec"][:, :, 0].cpu().numpy()
        for k, (c, i) in enumerate(part):
            q = C.rhythm(o[:, k], base["out_amp"][i])
            y = cur[:, k]
            width = float((y > (y.min() + y.max()) / 2).mean() * q["period"]) if q["label"] == "oscillating" else None
            out.append({"cond": c[0], "cue": cues[i], "label": q["label"], "period": q["period"],
                        "ratio": q["period"] / base["P"][i], "inh_width_ms": width})
    return out


def e1a_summary(rec):
    """stat = median over cues of period ratio, counting a lost rhythm as 0. Verdict rule fixed in DESIGN.md."""
    by = {}
    for r in rec:
        by.setdefault(r["cond"], []).append(r["ratio"] if r["label"] == "oscillating" else 0.0)
    st = {k: float(np.median(v)) for k, v in by.items()}
    osc = {k: float(np.mean(np.array(v) > 0)) for k, v in by.items()}
    fam = lambda p: float(np.median([v for k, v in st.items() if k.startswith(p)]))
    s, tap, sub = st["IntI_1.0"], st["TapI_1.0"], fam("TapIsub_")
    if s <= 0.8 and s < tap and s < sub:
        v = "support"
    elif 0.9 <= s <= 1.1 and osc["IntI_1.0"] >= 0.9:
        v = "refuted"
    else:
        v = "inconclusive"
    return {"verdict": v, "IntI": s, "TapI": tap, "TapIsub_median": sub, "randI_median": fam("randI_"), "perm_median": fam("perm_"),
            "effect": min(tap, sub) - s, "stat": st, "frac_oscillating": osc}


def orbit_activity(net, x0, P):
    """[T,N] activity over three cycles at the development cue, on the CPU (a few MB)."""
    return C.run(net, [C.DEV_CUE], x0, int(round(3 * P)), keep="all")["X"][:, 0].double().cpu().numpy()


def split_phase(idx, phase, K):
    return np.array_split(idx[np.argsort(phase[idx], kind="stable")], K)


def scaled(m, first_int, n_tapI, sy, sz, tau_z=None):
    """The authors' two adjustments: multiply Tap-I -> Int-I and Int-I -> Int-I weights (optionally set tau of Int-I)."""
    W = m["W"].copy()
    W[first_int:, 1:1 + n_tapI] *= sy
    W[first_int:, first_int:] *= sz
    tau = m["tau"].copy()
    if tau_z is not None:
        tau[first_int:] = tau_z
    return {**m, "W": W, "tau": tau}


def periods(models, cues, amp, device, T, chunk=60000):
    """Period of every model at every cue: [n_models, n_cues]."""
    G = max(len(m["bias"]) for m in models)
    nc, step = len(cues), max(1, chunk // len(cues))
    out = []
    for a in range(0, len(models), step):
        b = M.stack(models[a:a + step], G)
        n = len(b["bias"])
        b = {k: np.repeat(v, nc, axis=0) for k, v in b.items()}
        t = lambda q: torch.as_tensor(np.tile(q, n), dtype=torch.float64, device=device)
        out.append(M.period(M.tens(b, device), t(cues), t(amp), T=T).reshape(n, nc))
    return np.concatenate(out)


def e1b(net, g, base, cues, cfg, seed):
    """Closed-loop models, all tau 10 ms, each allowed the same two multipliers chosen at the fitting cues."""
    rng = np.random.default_rng(2000 + seed)
    i5 = int(np.argmin(np.abs(np.array(cues) - C.DEV_CUE)))
    ok = [i for i in range(len(cues)) if np.isfinite(base["P"][i])]
    fit = [i for i in ok if cues[i] in cfg["fit_cues"]]
    test = [i for i in ok if cues[i] not in cfg["fit_cues"]]
    if len(fit) < len(cfg["fit_cues"]) or not test:
        return {"error": "intact network lacks a rhythm at the fitting cues"}
    X = orbit_activity(net, base["x"][i5:i5 + 1], base["P"][i5])
    E, I, Z = g["TapE"], g["TapI"], g["IntI"]
    arms = {"K1": ([E, I, Z], 1)}
    for K in cfg["Ks"]:
        if len(Z) >= 2 * K:
            arms[f"phase{K}"] = ([E, I, *split_phase(Z, g["phase"], K)], 1)
            for d in range(cfg["draws"]):
                arms[f"rand{K}_{d}"] = ([E, I, *np.array_split(rng.permutation(Z), K)], 1)
        if len(I) >= 2 * K:
            ph = (g["phase"] + 0.5) % 1.0             # Tap phases wrap around zero
            arms[f"tap{K}"] = ([E, *split_phase(I, ph, K), Z], K)
    avg = {k: (M.average(net, gr, X), 1 + nt, nt) for k, (gr, nt) in arms.items()}
    T = int(max(4000, 7 * np.nanmax(base["P"])))
    grid = [(a, b) for a in np.linspace(0.2, 1.2, cfg["grid"]) for b in np.linspace(0.2, 1.2, cfg["grid"])]
    cu = np.array(cues)
    P = lambda ms, ix: periods(ms, cu[ix], base["tap_amp"][ix], net.device, T, cfg["rchunk"])
    err = lambda p, ix: C.capped_err(p, base["P"][ix])
    res = {}

    def tune(names, taus):
        """Best multipliers (and tau_z) per arm at the fitting cues, then scores at the test cues."""
        cand = [(n, s, t) for n in names for s in grid for t in taus]
        e = []
        for a in range(0, len(cand), 5000):           # build models in pieces: keeps RAM low
            e.append(err(P([scaled(*avg[n], *s, t) for n, s, t in cand[a:a + 5000]], fit), fit).mean(1))
        e = np.concatenate(e).reshape(len(names), -1)
        best = [cand[i * e.shape[1] + int(q.argmin())] for i, q in enumerate(e)]
        p = P([scaled(*avg[n], *s, t) for n, s, t in best], test)
        for i, (n, s, t) in enumerate(best):
            key = n if len(taus) == 1 else "tau_free"
            res[key] = {"mult": [float(v) for v in s], "tau_z": float(t or 10), "fit_err": float(e[i].min()),
                        "test_err": float(err(p[i], test).mean()), "frac_osc": float(np.isfinite(p[i]).mean()),
                        "periods": p[i].tolist()}

    names = list(avg)
    for G in sorted({len(avg[n][0]["bias"]) for n in names}):
        tune([n for n in names if len(avg[n][0]["bias"]) == G], [None])
    tune(["K1"], cfg["taus"])
    fixed = [n for n in names if not n.startswith("rand")]
    pu = P([avg[n][0] for n in fixed], test)
    untuned = {n: float(np.isfinite(q).mean()) for n, q in zip(fixed, pu)}
    tf = res["tau_free"]
    pe = np.abs(np.log(np.array(tf["periods"], float) / base["P"][test]))
    gate = tf["frac_osc"] >= 0.8 and np.nanmedian(pe) <= np.log(1.25)
    rnd = {K: [v["test_err"] for n, v in res.items() if n.startswith(f"rand{K}_")] for K in cfg["Ks"]}
    out = {"G4_pass": bool(gate), "test_cues": cu[test].tolist(), "ref_periods": base["P"][test].tolist(),
           "untuned_frac_osc": untuned, "arms": {k: v for k, v in res.items() if not k.startswith("rand")},
           "random": {str(K): v for K, v in rnd.items() if v}}
    if "phase4" in res:
        out["contrast_rand_minus_phase"] = float(np.median(rnd[4])) - res["phase4"]["test_err"]
    if not gate:
        out["verdict"] = "uninformative (G4 failed)"
    elif "phase4" not in res:
        out["verdict"] = "uninformative (Int-I too small to split)"
    else:
        p4, r4, k1 = res["phase4"]["test_err"], float(np.median(rnd[4])), res["K1"]["test_err"]
        if k1 <= np.log(1.25):
            out["verdict"] = "refuted: two multipliers suffice, no slowness needed"
        elif p4 <= 0.5 * r4:
            out["verdict"] = "support"
        elif abs(p4 - r4) < 0.1 * max(r4, 1e-9):
            out["verdict"] = "refuted: order adds nothing"
        else:
            out["verdict"] = "inconclusive"
    return out


def tau_eff(net, g, base, cues):
    """DESCRIPTIVE ONLY: single-group tau_z whose lag matches Int-I when driven by recorded group rates. It returns about
    10 ms for almost any wiring (check_driven_test.py), so it carries no verdict."""
    i5 = int(np.argmin(np.abs(np.array(cues) - C.DEV_CUE)))
    if not np.isfinite(base["P"][i5]):
        return []
    grid, out = np.geomspace(2, 200, 60), []
    S = [s for s in ("TapE", "TapI", "IntE") if len(g[s])]
    rec = torch.zeros(net.N, len(S) + 1, dtype=net.dtype, device=net.device)
    for k, s in enumerate(S):
        rec[g[s], k] = 1.0 / len(g[s])
    rec[g["IntI"], -1] = 1.0
    W = net.W.double().cpu().numpy()
    m = M.average(net, [g["IntI"]], orbit_activity(net, base["x"][i5:i5 + 1], base["P"][i5]))
    b = M.tens(M.stack([{**m, "tau": np.array([t])} for t in grid]), net.device)
    ws = torch.tensor([[[W[np.ix_(g["IntI"], g[s])].sum(1).mean() for s in S]]], device=net.device).expand(len(grid), -1, -1)
    nu = torch.full((len(grid), 1), float(len(g["IntI"])), dtype=torch.float64, device=net.device)
    for i, c in enumerate(cues):
        P = base["P"][i]
        if not np.isfinite(P):
            continue
        r = C.run(net, [c], base["x"][i:i + 1], int(10 * P), rec=rec)["rec"].double()
        o = M.driven(b, ws, r[:, :, :-1], torch.tensor([c], dtype=torch.float64, device=net.device), nu)
        true = C.lag(r[:, 0, -1], r[:, 0, 0], P, 5).item()
        e = np.abs(C.circ(C.lag(o[:, :, 0], r[:, 0, 0][:, None], P, 5).cpu().numpy() - true))
        out.append({"cue": c, "rnn_lag_cycles": true, "tau_eff": float(grid[e.argmin()]), "min_err": float(e.min())})
    return out
