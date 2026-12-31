"""Low-cue states with and without the mean pulse input, from saved arrays (run after checks/pulse_mean.py run).

Two different things: (a) two stable FIXED points (quiet rest and steady sustained output), and
(b) a stable fixed point coexisting with a BEAT at the same cue."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
res = {}
for name, d in (("zero", ROOT / "results/rnn/train_adam_matched"), ("mean", ROOT / "checks/pulse_mean/rnn/x")):
    rows = []
    for s in range(12):
        z = np.load(d / f"seed{s}.npz")
        f, c = z["fp_table"], z["sweep_cues"]
        beat = np.isfinite(z["sweep_period"]) | np.isfinite(z["sweep_period_cyc"])
        st = lambda q: f[(np.abs(f[:, 0] - q) < 1e-6) & (f[:, 4] == 0)]
        both = [float(q) for q in np.unique(np.round(f[:, 0], 2)) if len(st(q)) and beat[np.argmin(np.abs(c - q))]
                and np.abs(c - q).min() < 1e-6]
        rows.append({"seed": s, "n_stable_fp": [len(st(q)) for q in (-0.5, -0.2, 0.0)],
                     "outputs_at_0": st(0.0)[:, 1].round(2).tolist(),
                     "coexist_low": [q for q in both if q < 0.5], "coexist_high": [q for q in both if q > 0.5]})
    res[name] = rows
    print(name, "two stable fixed points at -0.5, -0.2, 0:", [sum(r["n_stable_fp"][i] >= 2 for r in rows) for i in range(3)], "of 12;",
          "rest+beat at some low cue:", [r["seed"] for r in rows if r["coexist_low"]], "steady+beat at some high cue:", [r["seed"] for r in rows if r["coexist_high"]])
    print("   low cues", {r["seed"]: [min(r["coexist_low"]), max(r["coexist_low"])] for r in rows if r["coexist_low"]})
json.dump(res, open(ROOT / "checks/pulse_mean/states.json", "w"), indent=1)
