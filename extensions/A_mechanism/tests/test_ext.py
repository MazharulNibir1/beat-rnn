"""CPU tests on planted networks with known answers. Run: OMP_NUM_THREADS=2 python -m pytest -q tests"""
import argparse
import json

import numpy as np
import pytest
import torch

import planted as PL
import run as R
from beatrnn import analysis as A
from beatrnn.reduced import ReducedModel
from zaext import core as C, e1, e2, rmodel as M

torch.set_num_threads(2)
CFG = dict(lams=[1.0], draws=3, settle=3000, chunk=1024)


@pytest.fixture(scope="module")
def on():
    n = PL.net(0.8)
    return n, C.run(n, [0.5], n.x0, 4000, out_from=4000)["x"]


def test_simulator_matches_reproduction():
    n = PL.net(0.5)
    o, _, x = A.simulate(n, [0.3, 0.7], 800)
    s = C.run(n, [0.3, 0.7], n.x0, 800)
    assert np.allclose(o, s["o"].numpy(), atol=1e-12) and torch.allclose(x, s["x"], atol=1e-12)


def test_collapse_keeps_total_and_zero_dose_changes_nothing(on):
    n, x = on
    mem, sh = torch.zeros(1, n.N, dtype=n.dtype), torch.zeros(1, n.N, dtype=n.dtype)
    mem[0, -20:] = 1
    sh[0, -20:] = torch.rand(20, dtype=n.dtype)
    sh /= sh.sum()
    r0 = x.clamp_min(0)
    tot = torch.zeros(n.N, 1, dtype=n.dtype)
    tot[-20:] = 1
    for lam in (0.0, 0.6, 1.0):                  # rates sent on the first step sum to the same total
        s = C.run(n, [0.5], x, 1, collapse=(mem, sh, torch.tensor([lam], dtype=n.dtype)), rec=tot)
        assert abs(s["rec"][0, 0, 0] - r0[0, -20:].sum()) < 1e-12
    a = C.run(n, [0.5], x, 500)["o"]
    b = C.run(n, [0.5], x, 500, collapse=(mem, sh, torch.zeros(1, dtype=n.dtype)))["o"]
    assert torch.equal(a, b)


@pytest.mark.parametrize("seq,verdict", [(0.0, "refuted"), (0.8, "support")])
def test_e1a_recovers_planted_truth(seq, verdict):
    n = PL.net(seq, dtype=torch.float32)
    g, cu = C.unit_groups(n, 0.05), [0.4, 0.5, 0.6]
    assert len(g["IntI"]) == 20
    q = e1.e1a_summary(e1.e1a(n, g, e1.intact(n, g, cu), cu, CFG, 0))
    assert q["verdict"] == verdict and abs(q["stat"]["none"] - 1) < 1e-3
    if seq == 0:
        assert abs(q["IntI"] - 1) < 5e-3


def test_batched_model_matches_reproduction():
    cu = np.array([-0.5, 0.3, 0.5, 0.8, 1.8])
    p = e1.periods([M.published(), M.published(10)], cu, np.full(5, 0.1), "cpu", 4000)
    ref = [ReducedModel().euler_period(c) for c in cu]
    assert np.isnan(p[0, [0, 4]]).all() and np.allclose(p[0, 1:4], ref[1:4], rtol=2e-3)
    assert 1 - p[0, 3] / p[0, 1] >= 0.2 and p[1, 2] < p[0, 2]


def test_softplus_fit():
    u = np.linspace(-0.1, 0.1, 400)
    a, b, c = M.fit_softplus(u, 0.012 * np.logaddexp(0, 87 * u + 0.781))
    assert np.allclose(c * np.logaddexp(0, a * u - b), 0.012 * np.logaddexp(0, 87 * u + 0.781), atol=1e-4)


def test_phase_shift_sign_and_size(on):
    n, x = on
    X = C.run(n, [0.5], x, 3000, keep="all")
    P = C.rhythm(X["o"][:, 0].numpy())["period"]
    vec = torch.stack([X["X"][104, 0] - X["X"][99, 0], 0 * x[0]])     # jump five steps ahead at step 100
    y = C.run(n, [0.5, 0.5], x, 2500, kick=(np.array([100, -1]), vec), out_from=1000)["o"]
    h = C.harmonic(y, P, 10)
    assert abs(np.angle((h[0] / h[1]).item()) / (2 * np.pi) - 5 / P) < 1e-3


def test_direct_kicks_match_adjoint(on):
    n, x = on
    g = C.unit_groups(n, 0.05)
    q = e2.rnn_prc(n, g, 0.5, x, {"phases": 16}, adjoint=True)
    d = e2.slope(q["D"], 2) / np.array(q["amp"])[:, None]
    for a, b in zip(q["Z"], d):
        assert e2.cos(a, b) > 0.98 and abs(np.linalg.norm(a) / np.linalg.norm(b) - 1) < 0.1


def test_score_perfect_and_wrong():
    q = e2.model_prc(M.published(), 0.5, "cpu", {"phases": 16})
    pr = {p: q for p in e2.PRIMARY}
    s = e2.score(pr, pr, 1)
    assert s["n_cases"] == 9 and s["median"]["cos"] > 0.9999 and s["verdict"] == "support"
    neg = {p: {"D": -q["D"]} for p in e2.PRIMARY}
    assert e2.score(pr, neg, 1)["verdict"] == "refuted"


def job(stage, tmp, **kw):
    a = argparse.Namespace(stage=stage, smoke=True, device="cpu", out=str(tmp / "res"), ckpt=str(tmp / "ck.pt"), thr=0.05, stop_at=4e9, ref="output")
    a.__dict__.update(kw)
    j = R.Job(a)
    {"time": R.time_job, "freeze": R.freeze_job, "e1a": R.e1a_job, "e1b": R.e1b_job, "e2": R.e2_job, "report": R.report_job}[stage](j)
    return j


def test_pipeline_end_to_end(tmp_path):
    PL.checkpoint(tmp_path / "ck.pt", [0.8, 0.0, 0.5], reached=[1, 1, 0])
    with pytest.raises(SystemExit):
        job("e2", tmp_path)                                      # no frozen predictions yet
    for s in ("time", "freeze", "e1a", "e1b"):
        j = job(s, tmp_path)
    assert j.seeds == [0, 1] and j.info["failed_seeds"] == [2]
    pf = tmp_path / "res/predictions/seed0.json"
    keep = pf.read_text()
    pf.write_text(keep.replace("gate_pass", "gate_pasS", 1))
    with pytest.raises(SystemExit):
        job("e2", tmp_path)                                      # tampered prediction is refused
    pf.write_text(keep)
    job("e2", tmp_path)
    f = tmp_path / "res/e2/seed0.json"
    t = f.stat().st_mtime_ns
    job("e2", tmp_path)                                          # finished seeds are skipped
    assert f.stat().st_mtime_ns == t
    job("report", tmp_path)
    r = json.loads((tmp_path / "res/summary.json").read_text())
    assert r["n_networks"] == 2 and sum(r["E1a"]["counts"].values()) == 2
    f.unlink()
    with pytest.raises(SystemExit):
        job("e2", tmp_path, stop_at=0)                           # time limit stops new work
    with pytest.raises(SystemExit):
        job("report", tmp_path)                                  # incomplete results fail loudly


def test_regrouping_shifts_phase_reference():
    n = PL.net(0.8)
    a, b = C.unit_groups(n, 0.2), C.unit_groups(n, 0.2, "E")
    d = (a["phase"] - b["phase"]) % 1.0
    assert np.nanstd(np.exp(2j * np.pi * d)) < 1e-6              # one common offset for every unit
    assert set(map(len, (b["TapE"], b["TapI"]))) and len(b["phase"]) == n.N
