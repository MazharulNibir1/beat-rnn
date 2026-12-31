"""Apply the criteria of TARGETS.md to the saved metrics. No thresholds live anywhere else."""
import csv
import json
from pathlib import Path

import numpy as np

W_PAPER = [[8.949, -7.40, -2.952], [9.123, -7.386, -3.072], [8.935, -7.817, -2.599]]
OK, PART, NO = "reproduced", "partial", "not reproduced"


def nz(v):
    return np.nan if v is None else float(v)


def row(i, claim, paper, ours, status, note=""):
    return {"id": i, "claim": claim, "paper": paper, "ours": ours, "status": status, "note": note}


def reduced_rows(r):
    t, w = r["three_var"], r["two_var"]
    near = lambda a, b, tol: abs(nz(a) - b) <= tol
    st = lambda full, some: OK if full else PART if some else NO
    rows = [row("M1", "Hopf, 3-variable model (I_cc)", "1.57", f"{t['hopf']:.4f}",
                st(near(t["hopf"], 1.57, 0.02), np.isfinite(nz(t["hopf"])))),
            row("M2", "Onset, 3-variable model (I_cc)", "0.19", f"{t['onset_fold']:.4f}",
                st(near(t["onset_fold"], 0.19, 0.01), np.isfinite(nz(t["onset_fold"]))),
                f"stable cycle first found at {t['onset_cycle']:.4f}")]
    a, b = near(w["onset_fold"], 0.07, 0.01), near(w["hopf"], 2.16, 0.02)
    rows.append(row("M3", "2-variable model: onset, Hopf (I_cc)", "0.07, 2.16",
                    f"{w['onset_fold']:.4f}, {w['hopf']:.4f}", st(a and b, a or b)))
    rows.append(row("M4", "Hopf in tau_z at I_cc = 0.5", "6.6 ms", f"{r['tau_z_hopf_ms']:.3f} ms",
                    st(near(r["tau_z_hopf_ms"], 6.6, 0.1), True)))
    b = t["behaviour"]
    good = [b["-1.0"] == "steady", b["0.5"] == "oscillating", b["1.8"] == "steady"]
    rows.append(row("M5", "Behaviour at I_cc = -1 / 0.5 / 1.8", "steady / oscillating / steady",
                    " / ".join(b.values()), st(all(good), any(good))))
    pp = {"0.197": 629, "0.3": 113, "0.5": 88, "0.8": 78, "1.2": 74}
    e = {k: nz(t["periods"][k]["euler_1ms"]) for k in pp}
    good = [abs(e[k] / v - 1) <= (0.25 if k == "0.197" else 0.05) for k, v in pp.items()]
    rows.append(row("M6", "Periods at I_cc 0.197, 0.3, 0.5, 0.8, 1.2 (ms)", "629, 113, 88, 78, 74",
                    ", ".join(f"{q:.0f}" for q in e.values()), st(all(good), sum(good) >= 3),
                    "1-ms Euler, as in the paper; accurate integration gives "
                    + ", ".join(f"{t['periods'][k]['adaptive']:.0f}" for k in pp)))
    f = t["freq_range_hz"]
    good = [abs(f["euler_1ms_max"] - 17) <= 1, f["adaptive"][0] <= 1]
    rows.append(row("M7", "Frequency range (Hz)", "1 to 17", f"{f['adaptive'][0]:.2f} to {f['euler_1ms_max']:.1f}",
                    st(all(good), any(good)), f"maximum with accurate integration {f['adaptive'][1]:.1f}"))
    n = [(len(t["fixed_points"][k]), sum(q["n_unstable"] == 0 for q in t["fixed_points"][k])) for k in ("0.0", "0.1")]
    rows.append(row("M8", "Fixed points below onset (all / stable)", "3 / 1", f"{n[0][0]} / {n[0][1]}",
                    st(all(q == (3, 1) for q in n), any(q[0] == 3 for q in n))))
    s = t["sync"]
    good = [s["corr_xy"] > 0.95, 0 < s["z_lag_phase"] < 0.5]
    rows.append(row("M9", "x, y synchronous and z lags", "qualitative",
                    f"corr {s['corr_xy']:.3f}, z lags {s['z_lag_ms']:.0f} ms", st(all(good), any(good))))
    u = r["untuned"]
    stab = {tuple(sorted(np.sign(q["lead_re"]))) for q in u}
    P = [q["period"] for q in u if q["period"]]
    good = len(stab) == 1 and (not P or max(P) / min(P) < 1.05)
    rows.append(row("M10", "Un-tuned weights: no cue dependence", "qualitative",
                    f"{'no change of stability' if len(stab) == 1 else 'stability changes'}; "
                    f"{'oscillates' if P else 'no oscillation at any cue tested'}", st(good, len(stab) == 1)))
    d = {k: abs(t["periods"][k]["euler_1ms"] / t["periods"][k]["euler_0.1ms"] - 1) for k in ("0.3", "0.5", "0.8", "1.2")}
    rows.append(row("M11", "dt = 1 vs 0.1 ms changes little", "\"not noticeably\"",
                    "period differs by " + ", ".join(f"{100 * v:.1f}%" for v in d.values()),
                    st(max(d.values()) < 0.05, min(d.values()) < 0.05), "at I_cc 0.3, 0.5, 0.8, 1.2"))
    z = r["frozen_z"]
    good = [bool(z["hopf"]), bool(z["fold"]), z["n_z_with_both_cycles"] > 0]
    fmt = lambda q: "none" if q is None else f"{q[0]:.3f} to {q[1]:.3f}"
    rows.append(row("M12", "Frozen z: Hopf, saddle-node, nested cycles", "stable cycle x ~ -0.02 to 0.29",
                    f"Hopf at z {', '.join('%.4f' % h['lam'] for h in z['hopf'])}; fold at z "
                    f"{', '.join('%.4f' % h['lam'] for h in z['fold'])}; stable cycle x {fmt(z['stable_cycle_x_range'])}, "
                    f"unstable {fmt(z['unstable_cycle_x_range'])}", st(all(good), any(good))))
    return rows


def rnn_rows(seeds, best_rmse, n_trained):
    """seeds: metrics of the analysed networks. n_trained: every seed that was trained, failures included."""
    N = n_trained
    med = lambda f: float(np.nanmedian([nz(f(s)) for s in seeds])) if seeds else np.nan
    rng = lambda f: (lambda q: f"{np.nanmedian(q):.3g} [{np.nanmin(q):.3g}, {np.nanmax(q):.3g}]"
                     if np.isfinite(q).any() else "n/a")(np.array([nz(f(s)) for s in seeds] or [np.nan]))

    def grade(crit, loose=None):
        """crit: numeric criterion met; loose: qualitative statement met. Fractions are of all trained seeds."""
        def ok(f):
            n = 0
            for s in seeds:
                try:
                    n += bool(f(s))
                except (KeyError, TypeError, IndexError):   # metric undefined for this seed counts as not met
                    pass
            return n
        a = ok(crit)
        b = max(a, ok(loose)) if loose else a
        return (OK if a >= 0.8 * N else PART if max(a, b) >= 0.5 * N else NO), f"{a}/{N} trained seeds meet the criterion"

    rows = [row("R1", "Validation RMSE", "0.13", f"best per seed: {np.median(best_rmse):.3f} "
                f"[{np.min(best_rmse):.3f}, {np.max(best_rmse):.3f}]",
                OK if np.mean(np.array(best_rmse) <= 0.13) >= 0.8 else
                PART if np.mean(np.array(best_rmse) <= 0.13) >= 0.5 else NO,
                f"{int(np.sum(np.array(best_rmse) <= 0.13))}/{N} trained seeds reach 0.13")]

    def add(i, claim, paper, ours, crit, loose=None, extra=""):
        s, note = grade(crit, loose)
        rows.append(row(i, claim, paper, ours, s, note + ("; " + extra if extra else "")))

    add("R2", "Tempo kept in continuation, 7 tempi (median ITI error)", "~11% at 5 Hz", rng(lambda s: s["median_iti_error"]),
        lambda s: s["iti_monotone"] and s["median_iti_error"] <= 0.15, lambda s: s["iti_monotone"])
    add("R3", "Interpolates and extrapolates (oscillating cue range)", "0.18 to 0.95",
        f"{rng(lambda s: s['osc_range'][0])} to {rng(lambda s: s['osc_range'][1])}",
        lambda s: s["frac_inner_cues_oscillating"] == 1 and s["osc_range"][0] < 0.195 and s["osc_range"][1] > 0.805,
        lambda s: s["frac_inner_cues_oscillating"] == 1)
    G = {"TapE": 0.86, "IntE": 0.14, "TapI": 0.72, "IntI": 0.28}
    qual = lambda s: s["group_share"]["TapE"] > 0.5 and s["group_share"]["TapI"] > 0.5 and \
        s["group_share"]["IntI"] > s["group_share"]["IntE"]
    add("R4", "Unit groups Tap-E, Int-E, Tap-I, Int-I", "86, 14, 72, 28%",
        ", ".join(f"{100 * med(lambda s, q=q: (s.get('group_share') or {}).get(q)):.0f}" for q in G) + "% (medians)",
        lambda s: qual(s) and all(abs(s["group_share"][q] - v) <= 0.15 for q, v in G.items()), qual)
    add("R5", "Variance in top 3 PCs of the rates", "61%", rng(lambda s: s["traj_noisy"]["var_top3"]),
        lambda s: abs(s["traj_noisy"]["var_top3"] - 0.61) <= 0.15)
    add("R6", "Circumference mean and SD rise with period (Spearman)", "qualitative",
        f"mean {rng(lambda s: s['traj_noisy']['rho_mean'])}, SD {rng(lambda s: s['traj_noisy']['rho_sd'])}",
        lambda s: s["traj_noisy"]["rho_mean"] >= 0.9 and s["traj_noisy"]["rho_sd"] >= 0.9,
        lambda s: s["traj_noisy"]["rho_mean"] >= 0.9,
        f"noise-free control, mean: {rng(lambda s: s['traj_noisefree']['rho_mean'])}")
    q = lambda s, k: s["silencing"][k]
    parts = [lambda s: q(s, "IntE")["frac_osc"] >= 0.5, lambda s: q(s, "TapE")["frac_osc"] == 0,
             lambda s: q(s, "TapI")["frac_osc"] == 0,
             # The paper says a rhythm survives without Int-I, at nearly one period. No rhythm at all therefore does
             # not count (the first version of this line wrongly accepted it).
             lambda s: q(s, "IntI")["period_span"] is not None
             and q(s, "IntI")["period_span"] < 0.5 * q(s, "none")["period_span"]]
    add("R7", "Silencing: share of cues still oscillating without Int-E / Tap-E / Tap-I / Int-I", "most / 0 / 0 / narrow",
        " / ".join(f"{med(lambda s, k=k: (s.get('silencing') or {}).get(k, {}).get('frac_osc')):.2f}"
                   for k in ("IntE", "TapE", "TapI", "IntI")) + " (medians)",
        lambda s: all(p(s) for p in parts), lambda s: sum(p(s) for p in parts) >= 3)
    need = ("-0.5", "-0.2", "1.5", "2.0")
    add("R8", "Steady state at low and high cue", "all of -0.5, -0.2, 1.5, 2.0",
        ", ".join(f"{k}: {sum(s['steady_at'][k] for s in seeds)}/{len(seeds)}" for k in need),
        lambda s: all(s["steady_at"][k] for k in need), lambda s: sum(s["steady_at"][k] for k in need) >= 3)
    low, high = lambda s: s["fixed_points"]["low"], lambda s: s["fixed_points"]["high"]
    add("R9", "Low-cue onset through a saddle-node", "cue 0.18", rng(lambda s: s["osc_range"][0]),
        lambda s: low(s)["lead_im"] < 1e-6 and low(s)["saddle_present"] and
        low(s)["node_saddle_distance"] < low(s)["node_saddle_distance_0.1_below"] and s["amp_at_onset"] >= s["amp_at_0.8"],
        lambda s: low(s)["lead_im"] < 1e-6 and low(s)["saddle_present"])
    add("R10", "High-cue end through a Hopf", "cue ~0.95", rng(lambda s: s["osc_range"][1]),
        lambda s: high(s)["lead_im"] > 1e-6 and abs(np.mean(high(s)["cue_between"]) - s["osc_range"][1]) <= 0.05
        and s["amp_at_end"] < s["amp_at_0.8"], lambda s: high(s)["lead_im"] > 1e-6)
    add("R11", "Variance in the Fig 5 plane, 2 and 3 PCs", "80%, 85%",
        f"{rng(lambda s: s.get('plane_var2'))}, {rng(lambda s: s.get('plane_var3'))}",
        lambda s: abs(s["plane_var2"] - 0.80) <= 0.1 and abs(s["plane_var3"] - 0.85) <= 0.1)
    names = "xyz"
    dist = lambda s: np.array(s["group_weights"], float) / np.array(W_PAPER) - 1
    gw = [np.array(s["group_weights"], float) for s in seeds if s.get("group_weights")]
    m = np.nanmedian(gw, 0) if gw else np.full((3, 3), np.nan)
    add("R12", "Group-averaged weights W_kj", ", ".join(f"{names[i]}{names[j]} {W_PAPER[i][j]}" for i in range(3) for j in range(3)),
        ", ".join(f"{names[i]}{names[j]} {m[i, j]:.2f}" for i in range(3) for j in range(3)) + " (medians)",
        lambda s: np.all(np.abs(dist(s)) <= 0.25), lambda s: np.mean(np.abs(dist(s)) <= 0.25) >= 0.5)
    add("R13", "Firing order across tempi better preserved in I than E (circular corr.)", "qualitative",
        f"I {rng(lambda s: (s.get('order_corr') or {}).get('I'))}, E {rng(lambda s: (s.get('order_corr') or {}).get('E'))}",
        lambda s: s["order_corr"]["I"] > s["order_corr"]["E"])
    if not seeds:       # nothing reached the target error, so only R1 was tested
        for r in rows[1:]:
            r.update(ours="n/a", status="not testable", note="no network reached the target RMSE; not a failed test")
    return rows


def write(rows, out, name):
    out = Path(out)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(out / f"{name}.json", "w"), indent=1)
    head = "| ID | Claim | Paper | Ours | Status | Note |\n|---|---|---|---|---|---|\n"
    (out / f"{name}.md").write_text(head + "".join(
        "| " + " | ".join(str(r[k]) for k in ("id", "claim", "paper", "ours", "status", "note")) + " |\n" for r in rows))
