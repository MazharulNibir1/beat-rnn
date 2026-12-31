"""Figures. Colours: Tap-E orange, Tap-I blue, Int-I aqua (the paper uses red, blue, green)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

C = {"TapE": "#f47230", "TapI": "#257de0", "IntI": "#00b894"}
LAB = {"TapE": "Tap-E (x)", "TapI": "Tap-I (y)", "IntI": "Int-I (z)"}
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = LinearSegmentedColormap.from_list("blue", ["#0b2a52", "#257de0", "#cfe2f9"])     # dark = slow tempo / slow flow
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9,
                     "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8,
                     "figure.dpi": 150, "axes.grid": False, "text.color": INK})
NAMES = ("TapE", "TapI", "IntI")


def done(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def bif_panel(ax, d, name, comp, r):
    i = 0
    while f"{name}_branch{i}_lam" in d:
        l, v, u = d[f"{name}_branch{i}_lam"], d[f"{name}_branch{i}_v"][:, comp], d[f"{name}_branch{i}_unstable"]
        ax.plot(l, np.where(u == 0, v, np.nan), color=INK, lw=2.2, label="stable fixed point" if i == 0 else None)
        ax.plot(l, np.where(u > 0, v, np.nan), color=MUTED, lw=1.2, ls=(0, (3, 2)), label="unstable fixed point" if i == 0 else None)
        i += 1
    c = d[f"{name}_cycles"]
    ax.plot(c[:, 0], c[:, 2], color=C["IntI"], label="stable cycle, min and max")
    ax.plot(c[:, 0], c[:, 3], color=C["IntI"])
    for q, n in ((r["onset_fold"], "onset"), (r["hopf"], "Hopf")):
        ax.axvline(q, color=GRID, zorder=0)
        ax.annotate(f"{n}\n{q:.3f}", (q, 0.145), fontsize=7, color=MUTED, ha="center")
    ax.set(xlabel="context cue I_cc", ylabel="Int-I activity z", ylim=(-0.2, 0.2))


def reduced_figures(res, npz, out):
    d, out, t = np.load(npz), Path(out), res["three_var"]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True)
    for a, I, n in zip(ax[0], (-1.0, 0.5, 1.8), "abc"):
        for j, k in enumerate(NAMES):
            a.plot(d[f"trace_{I}"][:, j], color=C[k], label=LAB[k], lw=1.5)
        a.set(title=f"{n}  I_cc = {I}", xlabel="time (ms)", ylabel="activity", ylim=(-0.2, 0.2))
    ax[0, 0].legend(loc="upper right")
    c = d["three_var_cycles"]
    ax[1, 0].plot(c[:, 0], c[:, 1], color=INK)
    ax[1, 0].set(title="d  oscillation period", xlabel="context cue I_cc", ylabel="period (ms)", ylim=(0, 1000), xlim=(0, 1.7))
    bif_panel(ax[1, 1], d, "three_var", 2, t)
    ax[1, 1].set_title("e  bifurcation diagram")
    ax[1, 1].legend(loc="lower right", fontsize=7)
    cs = (0.197, 0.3, 0.5, 0.8, 1.2)
    for i, I in enumerate(cs):
        v, P = d[f"cycle_{I}"], t["periods"][str(I)]["adaptive"]
        s = np.linspace(0, len(v) - 1, max(int(P), 2)).astype(int)          # one dot per ms
        ax[1, 2].plot(v[s, 0], v[s, 2], ".", ms=3, color=SEQ(i / 5), label=f"{I}: {P:.0f} ms")
    ax[1, 2].set(title="f  limit cycles, one dot per ms", xlabel="Tap-E activity x", ylabel="Int-I activity z",
                 xlim=(-0.2, 0.2), ylim=(-0.1, 0.17))
    ax[1, 2].legend(title="I_cc: period", loc="upper right", fontsize=7, title_fontsize=7, ncol=2)
    done(fig, out / "fig3_reduced_three_variable.png")

    from .reduced import ReducedModel
    m2 = ReducedModel(dim=2)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), constrained_layout=True)
    X, Z = np.meshgrid(np.linspace(-0.2, 0.2, 300), np.linspace(-0.2, 0.2, 300))
    f = m2.rhs(np.stack([X, Z]), 0.2)
    ax[0].contour(X, Z, f[0], [0], colors=C["TapE"])
    ax[0].contour(X, Z, f[1], [0], colors=C["IntI"])
    v = d["two_var_cycle"]
    s = np.linspace(0, len(v) - 1, int(res["two_var"]["period_at_0.2"])).astype(int)
    ax[0].plot(v[s, 0], v[s, 1], ".", color=MUTED, ms=3)
    for k, txt in (("TapE", "x nullcline"), ("IntI", "z nullcline")):
        ax[0].plot([], [], color=C[k], label=txt)
    ax[0].plot([], [], ".", color=MUTED, label="limit cycle, 1 dot per ms")
    ax[0].legend(fontsize=7, loc="upper left")
    ax[0].set(title="a  phase plane, I_cc = 0.2", xlabel="Tap-E activity x", ylabel="Int-I activity z")
    bif_panel(ax[1], d, "two_var", 1, res["two_var"])
    ax[1].set_title("b  bifurcation diagram")
    ax[1].set_xlim(-0.5, 2.5)
    for j, k in ((0, "TapE"), (1, "IntI")):
        ax[2].plot(d["two_var_trace"][:, j], color=C[k], label=LAB[k], lw=1.5)
    ax[2].set(title="c  time course, I_cc = 0.2", xlabel="time (ms)", ylabel="activity", ylim=(-0.2, 0.2))
    ax[2].legend(loc="upper right")
    done(fig, out / "fig4_reduced_two_variable.png")

    fz = ReducedModel(freeze_z=True)
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.3), constrained_layout=True)
    X, Y = np.meshgrid(np.linspace(-0.2, 0.2, 400), np.linspace(-0.2, 0.2, 400))
    for z, ls in ((-0.04, "-"), (0.01, "--")):
        f = fz.rhs(np.stack([X, Y]), 0.5, z)
        ax[0].contour(X, Y, f[0], [0], colors=C["TapE"], linestyles=ls, linewidths=1.4)
        ax[0].contour(X, Y, f[1], [0], colors=C["TapI"], linestyles=ls, linewidths=1.4)
        p = np.array(fz.fixed_points(0.5, z))
        ax[0].plot(p[:, 0], p[:, 1], "o", ms=6, color=INK if z < 0 else "white", mec=INK, zorder=5,
                   label=f"intersections at z = {z}: {len(p)}")
    ax[0].plot(*d["cycle_0.5"][:, :2].T, color=MUTED, lw=1)
    for k, txt in (("TapE", "x nullcline"), ("TapI", "y nullcline")):
        ax[0].plot([], [], color=C[k], label=txt)
    ax[0].plot([], [], color=MUTED, lw=1, label="limit cycle")
    ax[0].legend(fontsize=6.5, loc="lower right")
    ax[0].set(title="a  x-y plane, z fixed (dashed z = 0.01)", xlabel="Tap-E activity x", ylabel="Tap-I activity y",
              xlim=(-0.2, 0.2), ylim=(-0.2, 0.2))
    e = d["tau_z_envelope"]
    ax[1].plot(e[:, 0], e[:, 1], color=C["IntI"], label="stable cycle, min and max")
    ax[1].plot(e[:, 0], e[:, 2], color=C["IntI"])
    zf = ReducedModel().fixed_points(0.5)[-1][2]
    h = res["tau_z_hopf_ms"]
    ax[1].plot([5, h], [zf, zf], color=INK, lw=2.2, label="stable fixed point")
    ax[1].plot([h, 60], [zf, zf], color=MUTED, lw=1.2, ls=(0, (3, 2)), label="unstable fixed point")
    ax[1].axvline(h, color=GRID, zorder=0)
    ax[1].set(title=f"b  slow inhibition needed: Hopf at tau_z = {h:.2f} ms", xlabel="tau_z (ms)", ylabel="Int-I activity z")
    ax[1].legend(fontsize=7, loc="center right", bbox_to_anchor=(1, 0.68))
    g = d["tau_z_grid"]
    tz, cu = np.unique(g[:, 0]), np.unique(g[:, 1])
    im = ax[2].pcolormesh(cu, tz, g[:, 2].reshape(len(tz), len(cu)), cmap=SEQ.reversed(), norm=LogNorm(20, 1000), shading="nearest")
    k = np.array([[np.nan if q is None else q for q in r] for r in res["tau_z_curves"]], float)
    ax[2].plot(k[:, 1], k[:, 0], color=INK, label="saddle-node (onset)")
    ax[2].plot(k[:, 2], k[:, 0], color=INK, ls="--", label="Hopf")
    ax[2].set_xlim(-0.75, 2.1)
    ax[2].text(0.12, 45, "onset\n(saddle-\nnode)", ha="right", fontsize=7)
    ax[2].text(1.65, 45, "Hopf", fontsize=7)
    ax[2].set(title="c  period over cue and tau_z (white: steady)", xlabel="context cue I_cc", ylabel="tau_z (ms)")
    fig.colorbar(im, ax=ax[2], label="period (ms)")
    done(fig, out / "figS4_time_constant.png")

    fig, ax = plt.subplots(figsize=(5, 3.6), constrained_layout=True)
    l, v, u = d["frozen_lam"], d["frozen_v"][:, 0], d["frozen_unstable"]
    ax.plot(l[u == 0], v[u == 0], ".", ms=2.5, color=INK, label="stable fixed point")
    ax.plot(l[u > 0], v[u > 0], ".", ms=1.5, color=MUTED, label="unstable fixed point")
    c = d["frozen_cycles"]
    for a, col, n in ((1, C["IntI"], "stable cycle, min and max"), (4, C["TapE"], "unstable cycle, min and max")):
        ax.plot(c[:, 0], c[:, a], color=col, label=n)
        ax.plot(c[:, 0], c[:, a + 1], color=col)
    ax.set(title="x-y subsystem with z held fixed, I_cc = 0.5", xlabel="frozen z", ylabel="Tap-E activity x",
           xlim=(-0.2, 0.2), ylim=(-0.1, 0.35))
    ax.legend(fontsize=7, loc="upper right")
    done(fig, out / "figS5_frozen_z.png")


def training_curves(logs, out, target=0.13):
    fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
    for (name, lg), col in zip(logs.items(), ("#257de0", "#f47230", "#00b894")):
        it = [h["iter"] for h in lg["history"]]
        e = np.array([[np.nan if q is None or q > 9 else q for q in h["val_rmse"]] for h in lg["history"]], float)
        ax.plot(it, e, color=col, lw=0.8, alpha=0.45)
        ax.plot(it, np.nanmedian(e, 1), color=col, label=f"{name}: {e.shape[1]} seeds, median bold")
    ax.axhline(target, color=INK, lw=1, ls=":")
    ax.annotate("paper: 0.13", (0, target), xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.axhline(0.354, color=MUTED, lw=1, ls=":")
    ax.annotate("constant output: 0.354", (0, 0.354), xytext=(3, 3), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set(xlabel="training iteration", ylabel="validation RMSE", ylim=(0, 0.5))
    ax.legend(loc="lower left")
    done(fig, Path(out) / "training_curves.png")


def rnn_summary(seeds, npzs, out, tag):
    """Across-seed behaviour: tempo control, amplitude, silencing."""
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4), constrained_layout=True)
    for d in npzs:
        ax[0].plot(d["noisy_cues"], d["noisy_mean"], color=C["TapI"], lw=0.9, alpha=0.6)
        ax[1].plot(d["sweep_cues"], d["sweep_amp_cyc"], color=C["TapI"], lw=0.9, alpha=0.6)
    c = np.linspace(0.1, 1.1, 200)
    ax[0].plot([], [], color=C["TapI"], label="one trained network per line")
    ax[0].plot(c, 100 / c, color=INK, lw=1, ls=":", label="target, 100 / I_cc")
    k = np.arange(2, 9) / 10
    ax[0].plot(k, 100 / k, "o", color=C["TapE"], ms=6, mec="white", label="trained tempi")
    ax[0].set(title="a  tempo control with noise (Fig 1f)", xlabel="context cue I_cc", ylabel="inter-tap interval (ms)", ylim=(0, 1000))
    ax[0].legend(fontsize=7)
    ax[1].axvspan(0.2, 0.8, color="#f2f2f2", zorder=0)
    ax[1].set(title="b  output amplitude, noise-free (grey: trained range)", xlabel="context cue I_cc", ylabel="peak-to-peak output")
    lab = {"none": "intact", "IntE": "no Int-E", "IntI": "no Int-I", "TapE": "no Tap-E", "TapI": "no Tap-I"}
    rng = np.random.default_rng(0)
    for i, q in enumerate(lab):
        y = [s["silencing"][q]["frac_osc"] for s in seeds if s.get("silencing")]
        ax[2].plot(i + rng.uniform(-0.12, 0.12, len(y)), y, "o", ms=6, color=C["TapI"], mec="white", alpha=0.8)
    ax[2].set_xticks(range(5), lab.values())
    ax[2].set(title="c  silencing (one dot per network)", ylabel="share of cues 0.2-1.0 oscillating", ylim=(-0.05, 1.08))
    done(fig, Path(out) / f"rnn_{tag}_across_seeds.png")


def rnn_seed_figures(s, d, out, tag, ne=400):
    out, k = Path(out), s["seed"]
    # population trajectories
    fig = plt.figure(figsize=(13, 3.8))
    fig.subplots_adjust(left=0.01, right=0.98, wspace=0.28, top=0.85, bottom=0.15)
    for j, name in enumerate(("noisy", "noisefree")):
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")
        P = d[f"proj_{name}"]
        for i in range(7):
            ax.plot(*P[:1000, i].T, color=SEQ(i / 7), lw=0.7)
            q = d[f"proj_taps_{name}_{i}"]
            ax.plot(*P[q[q < 1000], i].T, "o", ms=3, color=INK)
        ax.set(xlabel="PC1", ylabel="PC2", zlabel="PC3")
        ax.set_title(f"{'ab'[j]}  rates, {'with' if j == 0 else 'without'} noise; dots = taps\n"
                     f"3 PCs: {100 * s[f'traj_{name}']['var_top3']:.0f}% (dark = 2 Hz, light = 8 Hz)")
        ax.tick_params(labelsize=6)
    ax = fig.add_subplot(1, 3, 3)
    per = 1000 / np.arange(2, 9)
    for name, col in (("noisy", C["TapI"]), ("noisefree", C["TapE"])):
        t = s[f"traj_{name}"]
        f = lambda q: np.array([np.nan if v is None else v for v in q], float)
        ax.errorbar(per, f(t["circ_mean"]), f(t["circ_sd"]), fmt="o-", ms=5, color=col, label=name.replace("free", "-free"))
    ax.set(title="c  trajectory length per cycle, mean and SD", xlabel="stimulus period (ms)", ylabel="arclength of r(t)", ylim=(0, None))
    ax.legend()
    done(fig, out / f"rnn_{tag}_seed{k}_trajectories.png")
    if not s.get("groups"):
        return

    # units and groups
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)
    T0 = d["taps"][0]
    R = np.maximum(d["x_window"][T0:T0 + 450], 0)
    R = (R - R.min(0)) / np.maximum(np.ptp(R, 0), 1e-9)
    ph = np.nan_to_num(d["phase"], nan=2.0)
    order = np.concatenate([np.argsort(ph[:ne]), ne + np.argsort(ph[ne:])])
    im = ax[0].imshow(R[:, order].T, aspect="auto", cmap=SEQ, extent=(0, len(R), len(ph), 0), interpolation="nearest")
    ax[0].axhline(ne, color="white", lw=2)
    for q in d["taps"] - T0:
        if 0 <= q < len(R):
            ax[0].axvline(q, color="white", lw=0.8, ls=":")
    ax[0].set(title="a  normalised rates, I_cc = 0.5 (E above, I below line)", xlabel="time from a tap (ms)", ylabel="unit, sorted by peak time")
    fig.colorbar(im, ax=ax[0])
    b = np.linspace(0, 1, 21)
    ax[1].hist(d["phase"][:ne], b, weights=np.full(ne, 1 / ne), color=C["TapE"], alpha=0.9, label="E", rwidth=0.9)
    ax[1].hist(d["phase"][ne:], b, weights=np.full(len(ph) - ne, 1 / (len(ph) - ne)), histtype="step", color=C["TapI"], lw=2, label="I")
    ax[1].axvspan(0.2, 0.8, color="#f2f2f2", zorder=0)
    ax[1].set(title="b  phase of peak rate (grey: inter-tap)", xlabel="phase of inter-tap interval", ylabel="share of population")
    ax[1].legend()
    X = d["x_window"][T0:T0 + 450]
    for q in NAMES:
        m = d[f"mask_{q}"]
        if m.any():
            y, e = X[:, m].mean(1), X[:, m].std(1) / np.sqrt(m.sum())
            ax[2].plot(y, color=C[q], label=f"{LAB[q]}, n = {m.sum()}")
            ax[2].fill_between(np.arange(len(y)), y - e, y + e, color=C[q], alpha=0.25, lw=0)
    ax[2].set(title="c  group-averaged activity (band: s.e.m.)", xlabel="time from a tap (ms)", ylabel="pre-rectified activity")
    ax[2].legend(fontsize=7)
    done(fig, out / f"rnn_{tag}_seed{k}_groups.png")

    # bifurcation structure
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4), constrained_layout=True)
    f = d["fp_table"]
    st = f[:, 4] == 0
    ax[0].plot(f[~st, 0], f[~st, 1], "o", ms=4, mfc="white", color=MUTED, label="unstable fixed point")
    ax[0].plot(f[st, 0], f[st, 1], "o", ms=4, color=INK, label="stable fixed point")
    ax[0].set(title="a  exact fixed points of the full network", xlabel="context cue I_cc", ylabel="output at fixed point")
    ax[0].legend(fontsize=7)
    for m, col, n in ((f[:, 3] < 1e-6, C["TapE"], "real"), (f[:, 3] >= 1e-6, C["TapI"], "complex pair")):
        ax[1].plot(f[m, 0], f[m, 2] * 1000, "o", ms=4, color=col, label=n, alpha=0.8)
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].set(title="b  leading eigenvalue at each fixed point", xlabel="context cue I_cc", ylabel="real part (1/s)")
    ax[1].legend(fontsize=7)
    ax[2].plot(d["sweep_cues"], d["sweep_period_cyc"], color=INK)
    ax[2].set(title="c  noise-free period", xlabel="context cue I_cc", ylabel="period (ms)", ylim=(0, None), xlim=(-0.6, 2))
    for a in ax:
        for q in s["osc_range"]:
            if q is not None:
                a.axvline(q, color=GRID, zorder=0)
    done(fig, out / f"rnn_{tag}_seed{k}_bifurcation.png")

    # flow fields
    if "flow_ext" not in d:
        return
    fig, ax = plt.subplots(3, 3, figsize=(9.5, 9.5), constrained_layout=True, sharex=True, sharey=True)
    items = [("flow_", i, f"steady state, I_cc = {c}") for i, c in enumerate((-0.5, -0.2, 0.1, 1.0, 1.5, 2.0))] + \
            [("flowosc_", j, f"cycle at I_cc = 0.5, t = {int(d[f'flowosc_t_{j}'])} ms after a tap") for j in range(3)]
    for a, (p, i, title) in zip(ax.flat, items):
        g1, g2 = d[f"{p}g1_{i}"], d[f"{p}g2_{i}"]
        im = a.pcolormesh(g1, g2, d[f"{p}speed_{i}"], cmap=SEQ, norm=LogNorm(0.01, 10), shading="nearest", rasterized=True)
        a.streamplot(g1, g2, d[f"{p}u_{i}"], d[f"{p}v_{i}"], color="white", linewidth=0.5, density=0.9, arrowsize=0.6)
        q = d[f"{p}path_{i}"]
        a.plot(q[:, 0], q[:, 1], color=C["TapE"], lw=1.6)
        a.plot(*q[-1], "o", color=C["TapE"], mec="white", ms=7)
        a.set(xlim=d["flow_ext"][0], ylim=d["flow_ext"][1], title=title)
    for a in ax[:, 0]:
        a.set_ylabel("PC2")
    for a in ax[-1]:
        a.set_xlabel("PC1")
    fig.colorbar(im, ax=ax, label="speed |dx/dt| (1/ms), dark = slow", shrink=0.5)
    done(fig, out / f"rnn_{tag}_seed{k}_flow.png")

    # time courses across cues
    cu = d["avg_cues"]
    fig, ax = plt.subplots(1, len(cu), figsize=(11.5, 2.8), constrained_layout=True, sharey=True)
    for i, a in enumerate(ax):
        for j, q in enumerate(NAMES):
            a.plot(d["avg"][j, :, i], color=C[q], label=LAB[q], lw=1.4)
        a.set(title=f"I_cc = {cu[i]:g}", xlabel="time (ms)")
    ax[0].set_ylabel("group-averaged activity")
    ax[0].legend(fontsize=7)
    done(fig, out / f"rnn_{tag}_seed{k}_timecourses.png")
