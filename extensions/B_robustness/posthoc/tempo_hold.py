"""POST HOC (added after the planned results were seen). How long does each network keep the REQUESTED tempo?

Standard trial (cue plus 1 s of pulses), then cue only for 50 s, noise-free. Uses hornbeat.sim, so it is independent of
results/lead_check/drift_check.py. Per window it stores the spectral period used there, and, from 2-4 s on, a period from
threshold crossings (hornbeat.sim._cycles), which does not mistake a harmonic for the beat.
    python posthoc/tempo_hold.py EI-RNN matched
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import numpy as np
import torch

from hornbeat import trainer
from hornbeat.analyse import CUES, clean, sync
from hornbeat.sim import Sim, _cycles

WIN = [(0, 1), (1, 2), (2, 4), (4, 8), (10, 15), (45, 50)]


def spectral(o):
    if np.ptp(o) < 0.02:
        return np.nan
    z, n = (o - o.mean()) * np.hanning(len(o)), 2**17
    P, f = abs(np.fft.rfft(z, n)), np.fft.rfftfreq(n, 1e-3)
    k = (f > 1.2) & (f < 20)
    return 1000 / f[k][P[k].argmax()]


def crossing(o):
    if np.ptp(o) < 0.02:
        return np.nan, np.nan
    n, p, _, cv = _cycles(o.astype(float))
    return p, cv


def main(tag, which):
    arm = tag.split("_")[0]
    p, F, _, seeds = trainer.load(HERE / "results/final" / tag / "checkpoint.pt", which)
    s = Sim(arm, p, F, len(CUES))
    sync(s, CUES)
    o = s.run(50000)
    S, C = o.shape[1:]
    R = np.full((3, S, C, len(WIN)), np.nan)
    swing = np.zeros((S, C, len(WIN)))
    for i in range(S):
        for c in range(C):
            for w, (a, b) in enumerate(WIN):
                q = o[a * 1000:b * 1000, i, c]
                swing[i, c, w] = np.ptp(q)
                R[0, i, c, w] = spectral(q)
                if b - a >= 2:
                    R[1:, i, c, w] = crossing(q)
    d = HERE / "results/posthoc"
    d.mkdir(exist_ok=True)
    out = dict(tag=tag, which=which, seeds=seeds, cues=CUES, windows=WIN, spectral=R[0], crossing=R[1], cv=R[2], swing=swing)
    (d / f"tempo_{tag}_{which}.json").write_text(json.dumps(clean(out)))
    np.savez_compressed(d / f"traces_{tag}_{which}.npz", first=o[:3000].astype(np.float16), last=o[-3000:].astype(np.float16))
    T = (100 / CUES)[None, :, None]
    ok = lambda P, tol: (abs(P / T - 1) < tol).sum((0, 1)).tolist()
    drift = (abs(R[0] / R[0][..., 1:2] - 1) < 0.1).sum((0, 1)).tolist()
    print(f"{tag} {which}: of {S * C}, spectral within 10% {ok(R[0], .1)}, within 15% {ok(R[0], .15)}; crossing within 10% {ok(R[1], .1)[2:]}")
    print(f"   within 10% of own 1-2 s tempo {drift}; silent {(swing < .02).sum((0, 1)).tolist()}; right at 45-50 s by cue {(abs(R[0] / T - 1) < .1)[..., -1].sum(0).tolist()}")


main(*sys.argv[1:3])
