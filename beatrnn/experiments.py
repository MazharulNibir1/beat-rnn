"""Experiments: run the analyses and write raw metrics (JSON) and arrays (NPZ) to the results folder."""
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from . import analysis as A
from . import reduced as Rd


def clean(o):
    """JSON-safe copy: arrays to lists, NaN to null."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(clean(obj), open(path, "w"), indent=1)


# ================================ reduced model (CPU, float64) =====================================
class _Serial:
    """Same `map` as a process pool, in this process."""
    @staticmethod
    def map(f, jobs, chunksize=1):
        return [f(j) for j in jobs]


def run_reduced(cfg, out, workers=1):
    if workers == 1:
        return _run_reduced(cfg, out, _Serial)
    with mp.get_context("spawn").Pool(workers) as pool:
        return _run_reduced(cfg, out, pool)


def _run_reduced(cfg, out, pool):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    arrays, res = {}, {}
    m3, m2 = Rd.ReducedModel(), Rd.ReducedModel(dim=2)

    for name, m in (("three_var", m3), ("two_var", m2)):
        branches, bif = Rd.all_branches(m)
        fold, hopf = Rd.key_points(bif)
        cues = np.unique(np.concatenate([fold + np.geomspace(1e-4, 0.1, cfg["n_near"]),
                                         np.linspace(fold + 0.1, hopf + 0.05, cfg["n_far"])]))
        cyc = Rd.orbits(pool, [(m, I, {"T": 20000 if I < fold + 2e-3 else 6000}) for I in cues])
        rows = np.array([[I, o["period"], o["min"][-1], o["max"][-1], np.ptp(o["v"][:, 0])]
                         for I, o in zip(cues, cyc) if o])
        for i, (l, v, e) in enumerate(branches):
            arrays[f"{name}_branch{i}_lam"], arrays[f"{name}_branch{i}_v"] = l, v
            arrays[f"{name}_branch{i}_unstable"] = (e.real > 0).sum(1)
        arrays[f"{name}_cycles"] = rows
        r = {"bifurcations": bif, "onset_fold": fold, "hopf": hopf,
             "onset_cycle": m.onset(fold - 0.05, fold + 0.05, tol=cfg["onset_tol"], settle=4000, T=20000)}
        # SNIC: period ~ (I - Ic)^(-1/2).  Homoclinic to a hyperbolic saddle: period ~ -log(I - Ic) / lambda_u.
        d, P = rows[:, 0] - fold, rows[:, 1]
        near = d < 0.01
        if near.sum() >= 4:
            r["period_exponent"] = np.polyfit(np.log(d[near]), np.log(P[near]), 1)[0]

            def r2(u):
                f = np.polyval(np.polyfit(u, P[near], 1), u)
                return float(1 - ((P[near] - f)**2).sum() / ((P[near] - P[near].mean())**2).sum())
            r["r2_sqrt_law"], r["r2_log_law"] = r2(d[near]**-0.5), r2(np.log(d[near]))
        res[name] = r

    r = res["three_var"]
    r["fixed_points"] = {str(I): [{"v": v, "lead_re": m3.eig(v)[0].real, "n_unstable": int((m3.eig(v).real > 0).sum())}
                                  for v in m3.fixed_points(I)] for I in (-1.0, 0.0, 0.1, 0.5, 1.8)}
    r["behaviour"] = {}
    for I in (-1.0, 0.5, 1.8):
        arrays[f"trace_{I}"] = m3.euler([0.1, 0.11, 0.0], I, 500)[1]
        r["behaviour"][str(I)] = "oscillating" if m3.orbit(I) else "steady"
    r["periods"] = {}
    for I in (0.197, 0.3, 0.5, 0.8, 1.2):
        o = m3.orbit(I)
        arrays[f"cycle_{I}"] = o["v"]
        r["periods"][str(I)] = {"euler_1ms": m3.euler_period(I, 1.0), "euler_0.1ms": m3.euler_period(I, 0.1),
                                "adaptive": o["period"]}
    o = m3.orbit(0.5)
    x, y, z = o["v"].T
    lag = (o["t"][z.argmax()] - o["t"][x.argmax()]) % o["period"]
    r["sync"] = {"corr_xy": np.corrcoef(x, y)[0, 1], "z_lag_ms": lag, "z_lag_phase": lag / o["period"]}
    # frequency range, both for the true dynamics and under the paper's 1-ms Euler scheme
    P = arrays["three_var_cycles"][:, 1]
    e = np.array([m3.euler_period(I) for I in np.linspace(0.3, 1.8, cfg["n_far"])])
    r["freq_range_hz"] = {"adaptive": [1000 / P.max(), 1000 / P.min()], "euler_1ms_max": 1000 / np.nanmin(e)}

    arrays["two_var_trace"] = m2.euler([0.1, 0.0], 0.2, 500)[1]
    o = m2.orbit(0.2)
    arrays["two_var_cycle"], res["two_var"]["period_at_0.2"] = o["v"], o["period"]

    # tau_z as control parameter (Fig S4b, c)
    with_tau = lambda tz: Rd.ReducedModel(Rd.replace(Rd.Params(), tau=np.array([10.0, 10.0, tz])))
    res["tau_z_hopf_ms"] = Rd.tau_z_hopf()
    grid, res["tau_z_curves"] = [], []
    for tz in cfg["tau_z_grid"]:
        m = with_tau(tz)
        res["tau_z_curves"].append([tz, *Rd.key_points(Rd.all_branches(m)[1])])
        for I, o in zip(cfg["tau_z_cues"], Rd.orbits(pool, [(m, I, {}) for I in cfg["tau_z_cues"]])):
            grid.append([tz, I, o["period"] if o else np.nan])
    arrays["tau_z_grid"] = np.array(grid)
    tzs = np.linspace(5, 60, cfg["n_far"])
    arrays["tau_z_envelope"] = np.array([[tz, o["min"][2], o["max"][2]] if o else [tz, np.nan, np.nan]
                                         for tz, o in zip(tzs, Rd.orbits(pool, [(with_tau(tz), 0.5, {}) for tz in tzs]))])

    # weights before hand tuning (Methods claim)
    mu, res["untuned"] = Rd.ReducedModel(Rd.untuned()), []
    for I in (0.3, 0.5, 0.8, 1.2):
        fps, o = mu.fixed_points(I), mu.orbit(I)
        res["untuned"].append({"cue": I, "n_fixed_points": len(fps), "period": o["period"] if o else None,
                               "lead_re": [mu.eig(v)[0].real for v in fps],
                               "lead_im": [abs(mu.eig(v)[0].imag) for v in fps]})

    res["frozen_z"] = frozen_z(arrays, cfg, pool)
    ens = pool.map(Rd.rounding_sample, range(cfg["n_rounding"]))
    res["rounding"] = {}
    for k in ens[0]:
        q = np.array([e[k] for e in ens])
        res["rounding"][k] = {"median": np.nanmedian(q), "p2.5": np.nanpercentile(q, 2.5),
                              "p97.5": np.nanpercentile(q, 97.5), "n_missing": int(np.isnan(q).sum())}
    np.savez_compressed(out / "reduced.npz", **arrays)
    save(out / "reduced.json", res)
    return clean(res)


def frozen_z(arrays, cfg, pool, I=0.5):
    """Fig S5: the x-y subsystem with z held constant at I_cc = 0.5."""
    m = Rd.ReducedModel(freeze_z=True)
    lam, vs, es = [], [], []
    bif = {"fold": [], "hopf": []}
    for z0, z1 in ((-0.2, 0.2), (0.2, -0.2)):
        for v0 in m.fixed_points(I, z0):
            l, v, e = m.continuation(v0, z0, z1, by="z", I=I, ds=1e-3)
            b = m.bifurcations(l, v, e, by="z", I=I)
            for k in bif:
                bif[k] += [q for q in b[k] if all(abs(q["lam"] - p["lam"]) > 1e-6 for p in bif[k])]
            lam.append(l), vs.append(v), es.append((e.real > 0).sum(1))
    arrays["frozen_lam"], arrays["frozen_v"], arrays["frozen_unstable"] = map(np.concatenate, (lam, vs, es))
    zs = np.linspace(-0.2, 0.05, cfg["n_frozen"])
    hi = Rd.orbits(pool, [(m, I, {"z": z, "v0": np.array([0.3, 0.3])}) for z in zs])
    lo = Rd.orbits(pool, [(m, I, {"z": z, "v0": np.array([-0.05, 0.3])}) for z in zs])
    # In a plane, integrating backwards in time turns the enclosing unstable cycle into an attractor.
    jobs = [(z, fp) for z in zs for fp in m.fixed_points(I, z) if fp[0] > 0.02 and m.eig(fp, I, z)[0].real < 0]
    un = dict(zip([z for z, _ in jobs],
                  Rd.orbits(pool, [(m, I, {"z": z, "v0": fp + 1e-3, "backward": True}) for z, fp in jobs])))
    cols = lambda c: [c["min"][0], c["max"][0], c["period"]] if c else [np.nan] * 3
    rows = [[z] + cols(h or l) + cols(un.get(z)) for z, h, l in zip(zs, hi, lo)]
    rows = arrays["frozen_cycles"] = np.array(rows, float)
    k = np.where(np.isfinite(rows[:, 1]) & np.isfinite(rows[:, 4]))[0]
    return {"hopf": bif["hopf"], "fold": bif["fold"], "n_z_with_both_cycles": len(k),
            "z_of_ranges": rows[k[0], 0] if len(k) else None,
            "stable_cycle_x_range": rows[k[0], 1:3] if len(k) else None,
            "unstable_cycle_x_range": rows[k[0], 4:6] if len(k) else None}


# ================================ trained RNN (GPU) ================================================
TRAINED = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
FLOW_CUES = (-0.5, -0.2, 0.1, 1.0, 1.5, 2.0)
AVG_NAMES = ("TapE", "TapI", "IntI")


def edges(cues, per):
    """Lowest and highest cue of the contiguous oscillating stretch that covers most of 0.2-0.8."""
    k = np.where(np.isfinite(per))[0]
    if not len(k):
        return np.nan, np.nan
    runs = np.split(k, np.where(np.diff(k) > 1)[0] + 1)
    best = max(runs, key=lambda q: ((cues[q] >= 0.195) & (cues[q] <= 0.805)).sum() + 1e-3 * len(q))
    return float(cues[best[0]]), float(cues[best[-1]])


def analyse_seed(params, k, seed, cfg, out, tag, device="cuda", mcfg=None, provenance=None):
    """All RNN analyses for the network in slot k (training seed `seed`)."""
    net = A.Net(params, k, mcfg, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    res, arr = {"seed": seed, "provenance": provenance}, {}
    sweep = lambda c, **kw: A.tempo_sweep(net, c, cfg["settle"], cfg["record"], **kw)

    # Tempo sweep, noise-free, from the trained initial state, and again from a state on the 0.5 cycle to
    # expose bistability (a cycle that exists but is not reached from x0).
    cues = np.round(np.arange(cfg["cue_lo"], cfg["cue_hi"] + 1e-9, cfg["cue_step"]), 4)
    per, amp = sweep(cues)
    _, _, xo = A.simulate(net, [0.5], 3000)
    per2, amp2 = sweep(cues, x_init=xo.expand(len(cues), -1))
    arr.update(sweep_cues=cues, sweep_period=per, sweep_amp=amp, sweep_period_cyc=per2, sweep_amp_cyc=amp2)
    lo, hi = edges(cues, per2)
    at = lambda c: int(np.argmin(np.abs(cues - c)))
    res["osc_range"], res["osc_range_from_x0"] = [lo, hi], edges(cues, per)
    res["steady_at"] = {str(c): amp[at(c)] < 0.02 and amp2[at(c)] < 0.02 for c in FLOW_CUES}
    inner = (cues >= 0.199) & (cues <= 0.801)
    res["frac_inner_cues_oscillating"] = np.isfinite(per[inner]).mean()
    if np.isfinite(lo):
        res["amp_at_onset"], res["period_at_onset"] = amp2[at(lo)], per2[at(lo)]
        res["amp_at_end"], res["period_at_end"] = amp2[at(hi)], per2[at(hi)]
    res["amp_at_0.8"] = amp2[at(0.8)]

    # with noise, as in Fig 1f
    ncues = np.round(np.arange(0.1, 1.1001, cfg["noisy_step"]), 4)
    m, s = A.noisy_iti(net, ncues, cfg["noisy_T"], 2000, seed=seed)
    arr.update(noisy_cues=ncues, noisy_mean=m, noisy_sd=s)
    mt, st = A.noisy_iti(net, TRAINED, cfg["noisy_T"], 2000, seed=100 + seed)
    err = np.abs(mt - 100 / TRAINED) / (100 / TRAINED)
    res.update(trained_iti=mt, trained_iti_sd=st, median_iti_error=np.median(np.where(np.isnan(err), 9.99, err)),
               iti_monotone=np.isfinite(mt).all() and (np.diff(mt) < 0).all())

    # trajectories: circumference and PCA, with noise and (control C3) without
    for name, noise in (("noisy", True), ("noisefree", False)):
        t = A.trajectories(net, TRAINED, cfg["traj_T"], 2000, noise=noise, seed=seed)
        rho = lambda q: spearmanr(100 / TRAINED, q).statistic if np.isfinite(q).all() else np.nan
        res[f"traj_{name}"] = {"var_top3": t["var_top3"], "circ_mean": t["circ_mean"], "circ_sd": t["circ_sd"],
                               "rho_mean": rho(t["circ_mean"]), "rho_sd": rho(t["circ_sd"])}
        arr[f"proj_{name}"] = t["proj"].astype(np.float32)
        for i, q in enumerate(t["taps"]):
            arr[f"proj_taps_{name}_{i}"] = q

    g = A.groups(net, 0.5)
    res["groups"] = None
    if g is None:            # no rhythm at 5 Hz: unit groups are undefined, so everything below is too
        return finish(out, tag, seed, res, arr)
    M, ne = g["masks"], net.ne
    n = {q: int(v.sum()) for q, v in M.items()}
    aE, aI = max(ne - n["silentE"], 1), max(net.N - ne - n["silentI"], 1)
    res["groups"] = n
    res["group_share"] = {"TapE": n["TapE"] / aE, "IntE": n["IntE"] / aE, "TapI": n["TapI"] / aI, "IntI": n["IntI"] / aI}
    res["group_weights"], res["group_Win"] = A.group_weights(net, M)
    arr["phase"], arr["x_window"], arr["taps"] = g["phase"], g["x"][:1500].astype(np.float32), g["taps"]
    for q in AVG_NAMES:
        arr[f"mask_{q}"] = M[q]
    ph = np.full((7, net.N), np.nan)
    for i, c in enumerate(TRAINED):
        p = A.peak_phase(net, c)[0]
        ph[i] = ph[i] if p is None else p
    arr["phase_by_tempo"] = ph
    cc = lambda q: np.nanmean([A.circ_corr(a[q], b[q]) for a, b in zip(ph[:-1], ph[1:])])
    res["order_corr"] = {"E": cc(slice(0, ne)), "I": cc(slice(ne, None))}

    # group-averaged time courses across cues (Fig S6)
    avg_cues = [round(max(lo, -1), 3), 0.4, 0.8, round(hi, 3)]
    _, X, _ = A.simulate(net, avg_cues, 4000, keep="x", keep_from=3000)
    X = X.cpu().numpy()
    arr["avg_cues"] = np.array(avg_cues)
    arr["avg"] = np.stack([X[:, :, M[q]].mean(2) if M[q].any() else np.zeros(X.shape[:2]) for q in AVG_NAMES])

    # silencing (Fig S2)
    sc = np.round(np.arange(0.2, 1.0001, cfg["silence_step"]), 4)
    span = lambda p: np.nanmax(p) - np.nanmin(p) if np.isfinite(p).any() else np.nan
    res["silencing"] = {"cues": sc}
    for q in ("none", "IntE", "TapE", "TapI", "IntI"):
        p, a = sweep(sc, silence=None if q == "none" else M[q])
        res["silencing"][q] = {"frac_osc": np.isfinite(p).mean(), "period_span": span(p), "period": p, "amp": a}

    res["fixed_points"] = rnn_bifurcations(net, M, gen, lo, hi, cfg, arr)
    flow_fields(net, M, gen, seed, g["iti"], cfg, res, arr)
    return finish(out, tag, seed, res, arr)


def rnn_bifurcations(net, M, gen, lo, hi, cfg, arr):
    """Exact fixed points and eigenvalues across cue. Tests for a saddle-node at the low end, a Hopf at the high end."""
    fine = lambda c: c + np.linspace(-0.1, 0.1, cfg["fp_fine"]) if np.isfinite(c) else np.array([])
    grid = np.unique(np.round(np.concatenate([np.arange(-0.6, 2.01, cfg["fp_coarse"]), fine(lo), fine(hi)]), 4))
    by = [A.fixed_points(net, c, A.fp_starts(net, c, M, gen, cfg["fp_starts"])) for c in grid]
    arr["fp_table"] = np.array([[c, f["out"], f["lead_re"], f["lead_im"], f["n_unstable"]]
                                for c, fps in zip(grid, by) for f in fps]).reshape(-1, 5)
    out = {"cues": grid, "n_fixed_points": [len(f) for f in by]}
    node = [next((f for f in fps if f["n_unstable"] == 0), None) for fps in by]
    low = [i for i in range(len(grid) - 1) if node[i] and not node[i + 1] and grid[i] < 0.5]
    if low:         # last cue at which a stable point still exists below the oscillating range
        i = low[-1]
        saddles = [f for f in by[i] if f["n_unstable"] == 1]
        # node-saddle distance here and one coarse step lower: it should shrink towards onset
        dist = lambda j: min(((f["x"] - node[j]["x"]).norm().item() for f in by[j] if f["n_unstable"] == 1),
                             default=np.nan) if node[j] else np.nan
        j = int(np.argmin(np.abs(grid - (grid[i] - 0.1))))
        out["low"] = {"cue_between": [grid[i], grid[i + 1]], "lead_re": node[i]["lead_re"],
                      "lead_im": node[i]["lead_im"], "saddle_present": bool(saddles),
                      "node_saddle_distance": dist(i), "node_saddle_distance_0.1_below": dist(j)}
    high = [i for i in range(1, len(grid)) if node[i] and not node[i - 1] and grid[i] > 0.5]
    if high:        # first cue at which a stable point exists above the oscillating range
        i = high[0]
        im = node[i]["lead_im"]
        out["high"] = {"cue_between": [grid[i - 1], grid[i]], "lead_re": node[i]["lead_re"], "lead_im": im,
                       "hopf_period_ms": 2 * np.pi / im if im > 0 else None}
    return out


def flow_fields(net, M, gen, seed, iti, cfg, res, arr):
    """Fig 5: vector fields in a fixed plane, at steady state for six cues and at three instants of one cycle."""
    pl = A.projection_plane(net, M, seed=seed)
    res["plane_var2"], res["plane_var3"] = pl["var2"], pl["var3"]
    b = A.balance_inits(net, M, 1, gen)
    _, X, _ = A.simulate(net, FLOW_CUES, 2000, x_init=b.expand(len(FLOW_CUES), -1), keep="x", keep_from=0)
    paths = [A.project(pl, X[:, i]) for i in range(len(FLOW_CUES))]
    o, Xc, _ = A.simulate(net, [0.5], 4000, keep="x", keep_from=3000)
    k0 = A.tap_times(o[3000:, 0])[0]                     # start the cycle at a tap
    cyc = A.project(pl, Xc[k0:, 0])
    pts = np.concatenate([q[100:] for q in paths] + [cyc])
    mid = (pts.max(0) + pts.min(0)) / 2
    half = 0.8 * np.ptp(pts, axis=0) + 1e-3
    ext = [(mid[i] - half[i], mid[i] + half[i]) for i in (0, 1)]
    arr["flow_ext"] = np.array(ext)
    for i, c in enumerate(FLOW_CUES):
        for nm, q in zip(("g1", "g2", "u", "v", "speed"), A.flow_field(net, pl, X[-1, i], c, ext, cfg["flow_n"])):
            arr[f"flow_{nm}_{i}"] = q
        arr[f"flow_path_{i}"] = paths[i]
    for j, frac in enumerate((40 / 222, 90 / 222, 200 / 222)):      # the paper's instants, as cycle fractions
        t = int(frac * iti)
        for nm, q in zip(("g1", "g2", "u", "v", "speed"),
                         A.flow_field(net, pl, Xc[k0 + t, 0], 0.5, ext, cfg["flow_n"])):
            arr[f"flowosc_{nm}_{j}"] = q
        arr[f"flowosc_path_{j}"], arr[f"flowosc_t_{j}"] = cyc[:t + 1], t


def finish(out, tag, seed, res, arr):
    d = Path(out) / "rnn" / tag
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"seed{seed}.npz", **arr)
    save(d / f"seed{seed}.json", res)
    return clean(res)


def untrained_control(params, seeds, cfg, out, name, device="cuda", mcfg=None):
    """Control C1: do the networks oscillate before training?"""
    res = []
    for k, s in enumerate(seeds):
        p, a = A.tempo_sweep(A.Net(params, k, mcfg, device), TRAINED, cfg["settle"], cfg["record"])
        res.append({"seed": s, "frac_osc": np.isfinite(p).mean(), "amp": a})
    save(Path(out) / "rnn" / f"{name}.json", res)
    return clean(res)
