"""EXPLORATORY, after seeing data (CPU). Why did no averaged model oscillate in any of the 12 networks: bug or real?
Checks at cue 0.5: averaging against the reproduction's own function; three starting states; no amplitude floor; a much wider grid;
rate-weighted averages, which reproduce each group's mean drive better. Also the planted network, where averaging is valid."""
import argparse, json, sys
import numpy as np, torch
import run as R
from beatrnn import analysis as A
from zaext import core as C, e1, e2, rmodel as M

torch.set_num_threads(2)


def n_osc(avg, sy, sz, taus, start, floor, cue=0.5):
    """Number of (multiplier, multiplier, tau_z) settings with a rhythm."""
    c = [e1.scaled(avg, 2, 1, a, b, t) for a in sy for b in sz for t in taus]
    m, o = M.tens(M.stack(c), "cpu"), torch.ones(len(c), dtype=torch.float64)
    old = torch.full_like
    # period() starts from (0.1, 0.11, 0); shift the start by running from a chosen state instead
    M_start = torch.tensor(start, dtype=torch.float64).expand(len(c), -1)
    def patched(x, v, **k):
        return M_start.clone() if v == 0.0 and x.shape == m["bias"].shape else old(x, v, **k)
    torch.full_like = patched
    try:
        real = M.period.__wrapped__ if hasattr(M.period, "__wrapped__") else M.period
        p = real(m, o * cue, o * floor, settle=3000, probe=1500, T=4000)
    finally:
        torch.full_like = old
    return int(np.isfinite(p).sum()), len(c)


def analyse(n, g):
    x, l = C.orbit(n, [0.5])
    P = l[0]["period"]
    X = e1.orbit_activity(n, x, P)
    gr = [g[q] for q in e2.GROUPS]
    avg = M.average(n, gr, X)
    amp = np.ptp(X[:, gr[0]].mean(1))
    ref, win = A.group_weights(n, {q: np.isin(np.arange(n.N), g[q]) for q in e2.GROUPS})
    r = np.maximum(X, 0)
    W, rb = n.W.double().cpu().numpy(), r.mean(0)
    wt = {**avg, "W": np.array([[(W[np.ix_(i, j)] @ rb[j]).mean() / rb[j].mean() for j in gr] for i in gr])}
    g0, tz = np.linspace(0.2, 1.2, 11), np.geomspace(10, 200, 6)
    wide, tw = np.linspace(0, 4, 13), np.geomspace(5, 1000, 8)
    s0 = [0.1, 0.11, 0.0]
    drive = lambda m, k: np.sqrt(np.mean((lambda d: (d - d.mean())**2)(m["W"][k] @ np.stack([r[:, j].mean(1) for j in gr]) - (r @ W[gr[k]].T).mean(1)))) / np.ptp((r @ W[gr[k]].T).mean(1))
    return {"W_match": float(np.abs(np.array(ref) - avg["W"]).max()), "win_match": float(np.abs(np.array(win) - avg["win"]).max()),
            "W": avg["W"], "main": n_osc(avg, g0, g0, tz, s0, 0.1 * 0 + amp), "no_floor": n_osc(avg, g0, g0, tz, s0, 0.001),
            "start_on_cycle": n_osc(avg, g0, g0, tz, [float(X[0, j].mean()) for j in gr], amp),
            "start_big": n_osc(avg, g0, g0, tz, [0.5, 0.1, 0.0], amp), "wide": n_osc(avg, wide, wide, tw, s0, amp),
            "weighted_wide": n_osc(wt, wide, wide, tw, s0, amp),
            "drive_err": [float(drive(avg, k)) for k in range(3)], "drive_err_weighted": [float(drive(wt, k)) for k in range(3)]}


if __name__ == "__main__":
    out = {}
    j = R.Job(argparse.Namespace(stage="check", smoke=False, device="cpu", out="results", thr=None, stop_at=9e9,
                                 ckpt=str(R.zaext.REPRO / "results/rnn/train_adam/checkpoint.pt")))
    for k, s in enumerate(j.seeds):
        n = j.net(k)
        out[f"seed{s}"] = analyse(n, j.groups(n))
    sys.path.insert(0, "tests")
    import planted as PL
    n = PL.net(0.8, dtype=torch.float32)
    out["planted"] = analyse(n, C.unit_groups(n, 0.05))
    R.save(R.ROOT / "results/check_gate_failure.json", out)
    for k, v in out.items():
        print(k, "Wdiff %.1e" % v["W_match"], "|", *(f"{q}:{v[q][0]}/{v[q][1]}" for q in ("main", "no_floor", "start_on_cycle", "start_big", "wide", "weighted_wide")),
              "| drive err", np.round(v["drive_err"], 2), np.round(v["drive_err_weighted"], 2))
