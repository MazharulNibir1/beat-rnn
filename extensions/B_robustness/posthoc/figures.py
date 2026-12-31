"""Figures for E1. All marked post hoc except the planned verdict table, which stays in results/summary.md."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

H = Path(__file__).resolve().parents[1]
R, G = H / "results/posthoc", H / "figures"
COL = {"EI-RNN": "#257de0", "HORN": "#f47230", "HORN-v": "#00b894"}
MARK = {"EI-RNN": "o", "HORN": "s", "HORN-v": "^"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "axes.grid": True,
                     "grid.color": "#e9e9e9", "axes.axisbelow": True, "axes.titlesize": 10.5, "axes.titlelocation": "left", "legend.frameon": False})
load = lambda n: json.loads((R / n).read_text())
arr = lambda x: np.array(x, float)
TITLE = {"matched": "Stopped at first RMSE 0.13 (planned networks)", "best": "Best checkpoint of the same training runs"}


def fig_hold():
    """Counts from results/lead_check/log_*.txt (cross-checked by posthoc/tempo_input.py); clean condition dashed."""
    f, ax = plt.subplots(1, 2, figsize=(9.8, 4.2), sharey=True, layout="constrained")
    for a, which in zip(ax, ("matched", "best")):
        for arm in COL:
            log = R.parent / "lead_check" / f"log_{'best_' if which == 'best' else ''}{arm}.txt"
            n = {}
            for line in log.read_text().splitlines():
                g = re.match(rf"\S+ +{which} +(.+?) *: right (\[.*?\]) of 56", line)
                if g:
                    n[g[1]] = json.loads(g[2])
            a.plot(range(6), n["clean"], color=COL[arm], lw=1.2, ls="--", zorder=2)
            a.plot(range(6), n["training noise"], color=COL[arm], marker=MARK[arm], lw=2, ms=7, mec="white", label=arm, clip_on=False, zorder=3)
        a.set_xticks(range(6), ["0-1", "1-2", "2-4", "4-8", "10-15", "45-50"])
        a.set(title=TITLE[which], xlabel="seconds after the pulses end", ylim=(0, 58))
        a.axvspan(-.25, .5, color="#f1f1f1", zorder=0)
        a.text(.55, 2, "shaded: what training scored", fontsize=8.5, color="#6b6b6b")
    ax[0].set_ylabel("trials within 10% of the requested tempo\n(of 56 = 8 networks x 7 cues)")
    ax[1].plot([], [], color="#3b3b3b", lw=2, label="solid: input as in training")
    ax[1].plot([], [], color="#3b3b3b", lw=1.2, ls="--", label="dashed: noise-free input")
    ax[1].legend(loc="lower left", bbox_to_anchor=(0.0, .1), fontsize=9)
    f.suptitle("Who keeps the requested tempo? (post hoc)", x=.01, ha="left", fontweight="bold")
    f.savefig(G / "posthoc_tempo_hold.png", dpi=150)


def fig_attractors():
    """Mean training input added, otherwise noise-free (posthoc/tempo_input.py). Main spectral period, whether or not the beat is steady."""
    f, ax = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
    q = np.arange(2, 9) / 10
    for r, which in enumerate(("matched", "best")):
        for c, arm in enumerate(COL):
            a = ax[r, c]
            P = arr(load(f"input_{arm}_{which}.json")["ratio"]["mean"])[..., -1] * 100 / q
            a.plot(q, 100 / q, color="#3b3b3b", lw=1.2, zorder=2, label="requested")
            for s in range(len(P)):
                jit = (s - 3.5) * .008
                a.plot(q + jit, P[s], ls="", marker=MARK[arm], ms=5.5, color=COL[arm], mec="white", mew=.6, zorder=3, label="network" if s == 0 else None)
                k = np.isnan(P[s])
                a.plot(q[k] + jit, np.full(k.sum(), 58), ls="", marker="_", ms=6, color="#6b6b6b", zorder=3)
            a.set_yscale("log")
            a.set_yticks([62.5, 125, 250, 500], ["62", "125", "250", "500"])
            a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            a.set(ylim=(52, 900), title=f"{arm}, {'first RMSE 0.13' if which == 'matched' else 'best checkpoint'}")
            if r: a.set_xlabel("cue")
            if c == 0: a.set_ylabel("period (ms)")
    ax[0, 0].legend(loc="upper right", fontsize=8.5)
    f.suptitle("Tempo 45-50 s after the pulses, with the mean input of training (post hoc). One mark per network; dash = silent", x=.01, ha="left", fontsize=11)
    f.savefig(G / "posthoc_final_tempo.png", dpi=150)


def fig_edges():
    f, ax = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    d = load("edges_edge_HORN.json")
    off = arr(d["offsets"])
    x = np.arange(len(off))
    for a, arm in zip(ax, ("HORN", "HORN-v")):
        d = load(f"edges_edge_{arm}.json")
        for s, row in enumerate(d["from_beat"]):
            a.plot(x, [q["swing"] for q in row], color=COL[arm], lw=1.6, marker=MARK[arm], ms=5, mec="white", mew=.6, zorder=3)
        a.axvline(3.5, color="#3b3b3b", lw=1)
        a.set_xticks(x, [f"{o:+g}" for o in off], fontsize=8.5)
        a.set(xlabel="cue minus the reported onset", ylim=(-.03, 1.6))
    ax[0].set(title="HORN: already active below every reported 'onset'", ylabel="output swing after 80-100 s")
    ax[1].set(title="HORN-v: 6 of 8 are silent below; 2 are not")
    f.suptitle("Is the reported onset the birth of a beat? One line per network, first-RMSE-0.13 networks (post hoc)", x=.01, ha="left", fontweight="bold", fontsize=11)
    f.savefig(G / "posthoc_edges.png", dpi=150)


def fig_ei():
    """Period above the onset, noise-free against the mean training input."""
    f, ax = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, layout="constrained")
    for a, (name, arm, t) in zip(ax, (("ei_onset.json", "EI-RNN", "EI-RNN, noise-free: 6 of 8 diverge"),
                                      ("onset_mean_EI-RNN.json", "EI-RNN", "EI-RNN, training input: 8 of 8 diverge"),
                                      ("onset_mean_HORN-v.json", "HORN-v", "HORN-v, training input: none diverge"))):
        for q in load(name):
            a.loglog(arr(q["d"]), arr(q["period"]), color=COL[arm], marker=MARK[arm], lw=1.6, ms=4.5, mec="white", mew=.5)
        g = np.array([1e-5, 1e-2])
        a.loglog(g, 70 * g**-.5, color="#3b3b3b", lw=1, ls="--", label="slope -1/2")
        a.set(title=t, xlabel="cue above the lowest beating cue")
    ax[0].set_ylabel("period (ms)")
    ax[0].legend(fontsize=8.5, loc="upper right")
    f.suptitle("Does the period grow without limit where the beat begins? First-RMSE-0.13 networks (post hoc)", x=.01, ha="left", fontweight="bold", fontsize=11)
    f.savefig(G / "posthoc_onset_input.png", dpi=150)


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:] or ("hold", "attractors", "edges", "ei"):
        globals()[f"fig_{n}"]()
