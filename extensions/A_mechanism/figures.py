"""Figures from saved results only (no simulation). Static PNGs in figures/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from zaext import e2
from beatrnn.reduced import Params

R = Path(__file__).parent / "results"
F = Path(__file__).parent / "figures"
BLUE, ORANGE, AQUA, INK, MUTE, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTE, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "figure.dpi": 150, "savefig.bbox": "tight"})
load = lambda d: [json.loads((R / d / f"seed{i}.json").read_text()) for i in range(12)]
A, D = load("e1a"), load("e2")
nan = lambda q: np.array(q, dtype=float)
jit = lambda n: np.linspace(-0.27, 0.27, n)


def e1a():
    order = sorted(range(12), key=lambda i: (A[i]["summary"]["verdict"] != "support", i))
    cues = [c for c in A[0]["cues"] if c != 0.5]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.25, 0.85], "wspace": 0.62})
    M = np.full((12, len(cues)), np.nan)
    for r, i in enumerate(order):
        for q in A[i]["records"]:
            if q["cond"] == "IntI_1.0" and q["cue"] in cues and q["label"] == "oscillating":
                M[r, cues.index(q["cue"])] = q["ratio"]
    cm = LinearSegmentedColormap.from_list("d", [ORANGE, "#f2f2f2", BLUE])
    cm.set_bad("#4a4a4a")
    ax[0].imshow(np.ma.masked_invalid(M), cmap=cm, vmin=0.5, vmax=1.5, aspect="auto")
    for r in range(12):
        for c in range(len(cues)):
            ax[0].text(c, r, "lost" if np.isnan(M[r, c]) else f"{M[r, c]:.2f}", ha="center", va="center", fontsize=7, color="white" if np.isnan(M[r, c]) else INK)
    k = sum(A[i]["summary"]["verdict"] == "support" for i in order)
    ax[0].axhline(k - 0.5, color="white", lw=4)
    ax[0].set_xticks(range(len(cues)), [f"{c:g}" for c in cues])
    ax[0].set_yticks(range(12), [f"net {i}  {A[i]['summary']['verdict']}" for i in order])
    ax[0].set_xticks(np.arange(-0.5, len(cues)), minor=True), ax[0].set_yticks(np.arange(-0.5, 12), minor=True)
    ax[0].grid(which="minor", color="white", lw=1.5), ax[0].tick_params(which="both", length=0)
    ax[0].set(xlabel="context cue (higher = faster tempo)", title="Planned test: period after removing Int-I firing order (ratio)")
    for s in ax[0].spines.values():
        s.set_visible(False)
    cond = [("TapI_1.0", "Tap-I, full"), ("IntI_0.25", "Int-I, 25%"), ("IntI_0.5", "Int-I, 50%"), ("IntI_0.75", "Int-I, 75%"), ("IntI_1.0", "Int-I, full (planned test)"),
            ("IntI_1.0_thr0.15", "Int-I full, wider group (0.15)"), ("IntI_1.0_thr0.25", "Int-I full, narrower group (0.25)")]
    for y, (c, n) in enumerate(cond):
        v = np.sort([a["summary"]["frac_oscillating"][c] for a in A])
        ax[1].scatter(v, y + jit(12), s=30, color=ORANGE if c == "TapI_1.0" else BLUE, edgecolor="white", lw=0.8, zorder=3)
        ax[1].plot([np.median(v)] * 2, [y - 0.36, y + 0.36], color=INK, lw=2, zorder=4)
    ax[1].set_yticks(range(len(cond)), [n for _, n in cond]), ax[1].invert_yaxis()
    ax[1].set(xlim=(-0.04, 1.04), xlabel="share of 12 cues that keep a rhythm", title="Dot = one network, bar = median")
    ax[1].grid(axis="x", color=GRID, zorder=0), ax[1].tick_params(axis="y", length=0)
    fig.savefig(F / "e1a_firing_order.png"), plt.close(fig)


def dots(ax, y, v, col):
    v = np.sort(v)
    ax.scatter(v, y + jit(len(v)), s=30, color=col, edgecolor="white", lw=0.8, zorder=3)
    ax.plot([np.median(v)] * 2, [y - 0.36, y + 0.36], color=INK, lw=2, zorder=4)


def order():
    """Post hoc: corrected groups (left) and the whole inhibitory population, which needs no cut-off (right)."""
    B = load("../results_regrouped/e1a")
    q = json.loads((R / "explore_order_E.json").read_text())
    sub = lambda a: np.mean([v for k, v in a["summary"]["frac_oscillating"].items() if k.startswith("TapIsub_")])
    fo = lambda S, k: [a["summary"]["frac_oscillating"][k] for a in S]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.7), gridspec_kw={"wspace": 0.55})
    rows = [("Planned groups: Int-I (62-79 units)", fo(A, "IntI_1.0"), BLUE), ("Planned groups: Tap-I (18-37 units)", fo(A, "TapI_1.0"), ORANGE),
            ("Corrected groups: Int-I (21-31 units)", fo(B, "IntI_1.0"), BLUE), ("Corrected: random Tap-I subset, same size", [sub(a) for a in B], ORANGE),
            ("Corrected groups: all of Tap-I (67-74 units)", fo(B, "TapI_1.0"), ORANGE)]
    for y, (_, v, c) in enumerate(rows):
        dots(ax[0], y, v, c)
    ax[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    ax[0].set_title("Firing order removed in one group")
    kinds = [("allI_1", "1 group (no order left)", MUTE)] + [(f"allI_{n}{K}", f"{K} groups {t}", c) for K in (2, 4, 8) for n, t, c in (("phase", "by firing order", BLUE), ("rand", "at random", ORANGE))]
    for y, (k, _, c) in enumerate(kinds):
        dots(ax[1], y, [np.mean([z > 0 for m, v in q[str(i)]["records"].items() if m == k or m.startswith(k + "_") for z in v]) for i in range(12)], c)
    ax[1].set_yticks(range(len(kinds)), [k[1] for k in kinds])
    ax[1].set_title("All inhibitory units, averaged within groups")
    for x in ax:
        x.invert_yaxis(), x.tick_params(axis="y", length=0), x.grid(axis="x", color=GRID, zorder=0)
        x.set(xlim=(-0.04, 1.04), xlabel="share of cues that keep a rhythm\n(dot = one network, bar = median)")
    fig.savefig(F / "e1a_posthoc_corrected_groups.png"), plt.close(fig)


def weights():
    q = json.loads((R / "check_gate_failure.json").read_text())
    g = json.loads((Path(__file__).parents[2] / "checks/regrouped.json").read_text())
    n = ["Tap-E", "Tap-I", "Int-I"]
    P = Params().W.copy()
    P[2, 1], P[2, 2] = -7.817, -2.599                       # the paper's averages before hand tuning
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for y, (i, j) in enumerate(np.ndindex(3, 3)):
        lab = lambda t: t if y == 0 else None
        ax.scatter([q[f"seed{s}"]["W"][i][j] for s in range(12)], np.full(12, y - 0.17), s=26, color=BLUE, edgecolor="white", lw=0.7, zorder=3, label=lab("ours, planned groups"))
        ax.scatter([r["weights"][i][j] for r in g], np.full(12, y + 0.17), s=26, color=AQUA, marker="s", edgecolor="white", lw=0.7, zorder=3, label=lab("ours, corrected groups"))
        ax.scatter(P[i, j], y, s=60, marker="D", color=ORANGE, edgecolor="white", lw=0.8, zorder=4, label=lab("paper's network"))
    ax.axvline(0, color=MUTE, lw=0.8)
    ax.set_yticks(range(9), [f"{n[j]} to {n[i]}" for i, j in np.ndindex(3, 3)]), ax.invert_yaxis(), ax.tick_params(axis="y", length=0)
    ax.set(xlabel="average weight (summed over senders)", title="Most average weights are far weaker than in the paper")
    ax.grid(axis="x", color=GRID, zorder=0), ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3)
    fig.savefig(F / "e1b_average_weights.png"), plt.close(fig)


def prc():
    pub = json.loads((R / "predictions/published.json").read_text())["prc"]
    fig, ax = plt.subplots(3, 3, figsize=(9.5, 6.6), sharex=True, sharey=True, gridspec_kw={"hspace": 0.32, "wspace": 0.08})
    for c, p in enumerate(e2.PRIMARY):
        Q = e2.slope(nan(pub[p]["D"]), 0)
        for r in range(3):
            x = np.arange(Q.shape[1] + 1) / Q.shape[1]
            w = lambda v: np.append(v, v[0]) / np.sqrt((v**2).mean())
            for d in D:
                ax[r, c].plot(x, w(e2.slope(nan(d["rnn"][p]["D"]), 0)[r]), color=BLUE, lw=1, alpha=0.5, label="our 12 networks" if d is D[0] else None)
            ax[r, c].plot(x, w(Q[r]), color=ORANGE, lw=2, label="paper's reduced model (predicted)")
            m = np.median([k["cos"] for d in D for k in d["published"]["cases"] if k["pos"] == p and k["group"] == e2.GROUPS[r]])
            ax[r, c].axhline(0, color=MUTE, lw=0.7)
            ax[r, c].set_title(f"{['Tap-E', 'Tap-I', 'Int-I'][r]} pushed: similarity {m:.2f}", fontsize=8.5, fontweight="normal")
            if r == 2:
                ax[r, c].set_xlabel(f"phase of push (0 = Tap-E peak)\nposition {p} in the rhythm's cue range")
        ax[c, 0].set_ylabel("shift of later beats\n(scaled; up = earlier)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.97))
    fig.savefig(F / "e2_phase_response.png"), plt.close(fig)


def scores():
    S = {s["seed"]: {(p, k): e2.slope(nan(s["rnn"][p]["D"]), 0)[k] for p in e2.PRIMARY for k in range(3)} for s in D}
    ceil = [np.median([e2.cos(c[k], np.mean([o[k] for t, o in S.items() if t != s], axis=0)) for k in c]) for s, c in S.items()]
    g = lambda k: [d["published"]["median"][k] for d in D]
    rows = [("Paper's reduced model", g("cos"), BLUE), ("Its curve for the wrong population", g("wrong_group"), MUTE), ("Its curve, shifted in phase", g("shift_median"), MUTE),
            ("Best sine wave (fitted to the answer)", g("sinusoid"), MUTE), ("Average of our other networks", ceil, MUTE)]
    fig, ax = plt.subplots(figsize=(7, 2.9))
    for y, (n, v, c) in enumerate(rows):
        ax.scatter(np.sort(v), y + jit(12), s=30, color=c, edgecolor="white", lw=0.8, zorder=3)
        ax.text(1.06, y, f"{np.median(v):.2f}", va="center")
    for x in (0.5, 0.8):
        ax.axvline(x, color=INK, lw=0.9, ls=(0, (4, 3)))
    ax.text(0.49, -0.62, "refuted below 0.5", ha="right", fontsize=8, color=MUTE), ax.text(0.81, -0.62, "support from 0.8", fontsize=8, color=MUTE)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]), ax.tick_params(axis="y", length=0)
    ax.set(ylim=(4.5, -0.85), xlim=(-0.35, 1.03), xlabel="similarity to the measured curves (cosine; dot = one network, number = median)")
    ax.grid(axis="x", color=GRID, zorder=0)
    fig.savefig(F / "e2_scores.png"), plt.close(fig)


if __name__ == "__main__":
    for f in (e1a, order, weights, prc, scores):
        f()
    print("figures written:", len(list(F.glob("*.png"))))
