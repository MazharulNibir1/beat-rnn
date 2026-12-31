"""Diagnostic for R9 (changes no verdict): follow the QUIET stable point on its own.

The R9 test looks at the last stable point of any kind before the beat-only range. When the second stable state (steady
output) outlives the quiet one, that test describes the wrong branch. Here: at which cue does the quiet point vanish,
is its leading eigenvalue real, and does a one-dimensional saddle approach it (in output) as it vanishes?"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
res = {}
for name, d in (("zero", ROOT / "results/rnn/train_adam_matched"), ("mean", ROOT / "checks/pulse_mean/rnn/x")):
    res[name] = []
    for s in range(12):
        z = np.load(d / f"seed{s}.npz")
        f, sc, per = z["fp_table"], z["sweep_cues"], z["sweep_period_cyc"]
        cues = np.unique(f[:, 0])
        cues = cues[cues < 0.5]
        track, sad = [], []
        for c in cues:
            g = f[f[:, 0] == c]
            st, u1 = g[g[:, 4] == 0], g[g[:, 4] == 1]
            q = st[st[:, 3] < 1e-6]                       # quiet node: stable with a real leading eigenvalue
            if not len(q):
                if track:
                    break
                continue
            q = q[q[:, 1].argmin()]
            track.append([c, q[1], q[2] * 1000])
            sad.append(np.abs(u1[:, 1] - q[1]).min() if len(u1) else np.nan)
        t = np.array(track)
        upper = [c for c in cues if ((f[:, 0] == c) & (f[:, 4] == 0) & (f[:, 3] >= 1e-6)).any()]
        k = int(np.argmin(np.abs(t[:, 0] - (t[-1, 0] - 0.1))))
        res[name].append({"seed": s, "quiet_vanishes_after": t[-1, 0], "lead_re_per_s_last": t[-1, 2], "lead_re_0.1_below": t[k, 2],
                          "saddle_gap_last": sad[-1], "saddle_gap_0.1_below": sad[k], "other_state_until": max(upper) if upper else None,
                          "period_just_above": float(per[np.argmin(np.abs(sc - t[-1, 0] - 0.01))])})
    r = res[name]
    ok = [x["seed"] for x in r if x["saddle_gap_last"] < x["saddle_gap_0.1_below"] and x["lead_re_per_s_last"] > x["lead_re_0.1_below"]]
    print(name, "quiet node ends at a saddle-node:", len(ok), "of 12; other state outlives it in", [x["seed"] for x in r if x["other_state_until"] and x["other_state_until"] > x["quiet_vanishes_after"]])
    for x in r:
        print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
json.dump(res, open(ROOT / "checks/pulse_mean/quiet_node.json", "w"), indent=1)
