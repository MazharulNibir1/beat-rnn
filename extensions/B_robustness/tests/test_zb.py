"""CPU tests on small networks. Run: OMP_NUM_THREADS=2 python3 -m pytest -q tests"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from beatrnn.model import ModelConfig, init_params
from beatrnn.train import Optimizer
from hornbeat import analyse, models, trainer
from hornbeat.sim import Sim, rhythm
from onset_law import classify

HP = {"alpha": 0.04, "gamma": 0.01, "rho0": 1.5}
NEW = [a for a in models.ARMS if a != "EI-RNN"]
dbl = lambda d: {k: v.double() for k, v in d.items()}


def small(arm, N=7, S=2):
    return models.init(arm, N, [1, 2][:S], [HP, dict(HP, alpha=0.02, gamma=0.003)][:S], "cpu")


def reference(arm, p, F, u, N):
    """Plain autograd forward, written straight from the equations in models.py."""
    o = []
    if arm == "tanh-RNN":
        x = p["x0"][:, None].expand(-1, u.shape[2], -1)
        for t in range(len(u)):
            x = 0.9 * x + 0.1 * (torch.einsum("sij,sbj->sbi", p["W"], torch.tanh(x)) + torch.einsum("sbk,sik->sbi", u[t], p["Win"]) + p["b"][:, None])
            o.append(torch.einsum("sbi,si->sb", torch.tanh(x), p["Wout"]) + p["bout"][:, None])
        return torch.stack(o)
    w, al, ga = F["omega"][:, None], F["alpha"][:, None, None], F["gamma"][:, None, None]
    x = y = torch.zeros(u.shape[1], u.shape[2], N, dtype=u.dtype)
    for t in range(len(u)):
        h = torch.einsum("sbk,sik->sbi", u[t], p["Win"]) + p["b"][:, None]
        if "W" in p:
            h = h + torch.einsum("sij,sbj->sbi", p["W"], w * x if arm == "HORN-pos" else y) / math.sqrt(N)
        if "vt" in p:
            v = p["vt"][:, None] * math.sqrt(N) * w**2 / al              # vt = v / v_c
            h = h + v * x / math.sqrt(N)
        y = y + al * torch.tanh(h) - 2 * ga * y - w**2 * x
        x = x + y
        o.append(torch.einsum("sbi,si->sb", x * w * 2 * ga / al, p["Wout"]) + p["bout"][:, None])
    return torch.stack(o)


@pytest.mark.parametrize("arm", NEW)
def test_backward_matches_autograd(arm):
    N, S, B, T = 7, 2, 3, 40
    p, F = map(dbl, small(arm, N))
    if "W" in p:
        p["W"] *= 5                                          # strong coupling, so every path matters
    g = torch.Generator().manual_seed(0)
    u, y = torch.rand(T, S, B, 2, generator=g, dtype=torch.float64), torch.rand(T, S, B, generator=g, dtype=torch.float64)
    m = (torch.rand(T, S, B, generator=g) > 0.2).double()
    net = models.Net(arm, N, S, B, T, "cpu", F, dtype=torch.float64)
    o = net.forward(p, u, noise=False)
    loss, gr, _ = net.loss_and_grads(p, o, y, m)
    q = {k: v.clone().requires_grad_() for k, v in p.items()}
    o2 = reference(arm, q, F, u, N)
    L = (((o2 - y) * m)**2).sum((0, 2)) / m.sum((0, 2))
    L.sum().backward()
    assert torch.allclose(o, o2, rtol=1e-10) and torch.allclose(loss, L, rtol=1e-10)
    assert set(gr) == set(p)
    for k in p:
        assert q[k].grad.abs().max() > 0, k
        assert torch.allclose(gr[k], q[k].grad, rtol=1e-8, atol=1e-14), k


def test_step_equals_authors_horn():
    f = Path(__file__).resolve().parents[4] / "3_effenberger2025_horn/refs/official_horn/model.py"
    spec = importlib.util.spec_from_file_location("official", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    N, T = 6, 60
    p, F = small("HORN", N, S=1)
    ref = mod.HORN(2, N, 1, 1.0, float(F["alpha"][0]), F["omega"][0], float(F["gamma"][0]), "cpu")
    with torch.no_grad():
        ref.i2h.weight.copy_(p["Win"][0]), ref.i2h.bias.copy_(p["b"][0])
        ref.h2h.weight.copy_(p["W"][0]), ref.h2h.bias.zero_()
        u = torch.rand(T, 1, 2)
        r = ref(u, record=True)
        net = models.Net("HORN", N, 1, 1, T, "cpu", F)
        net.forward(p, u[:, None], noise=False)
    assert torch.allclose(net.x[1:, 0, 0], r["rec_x_t"][0], rtol=1e-3, atol=1e-4)


def test_parameter_counts():
    n = lambda a: sum(v.numel() for v in models.init(a, 500, [0], [HP], "cpu")[0].values())
    ei = 500 * 499 + 2 * 500 + 500 + 500 + 1 + 500             # no self-connections; trained initial state
    assert ei == n("HORN") == 252001 and n("HORN-v") == 252501


def test_adam_equals_reproduction():
    p = init_params(ModelConfig(N=10), [0, 1], "cpu")
    q = {k: v.clone() for k, v in p.items()}
    a, b = Optimizer(p, "adam", 1e-3, 1.0), trainer.Adam(q, torch.full((2,), 1e-3), torch.ones(2))
    for i in range(5):
        g = {k: torch.randn(v.shape, generator=torch.Generator().manual_seed(i)) * (i + .1) for k, v in p.items()}
        a.step(p, g), b.step(q, g)
    assert all(torch.allclose(p[k], q[k], rtol=1e-5, atol=1e-8) for k in p)


@pytest.mark.parametrize("arm", models.ARMS)
def test_streaming_simulator_matches_training_forward(arm):
    N, T, C = 10, 200, 3
    u = torch.zeros(T, 2, C, 2)
    u[..., 0] = torch.tensor([.2, .5, .8])
    u[20:30, ..., 1] = 1
    p, F, net = trainer.build(arm, N, [1, 2], [HP, HP], C, T, "cpu")
    o = net.forward(p, u, sigma_rec=0.0) if arm == "EI-RNN" else net.forward(p, u, noise=False)
    s = Sim(arm, dbl(p), dbl(F), C)
    s.set_cue([.2, .5, .8])
    assert np.allclose(s.run(T, stim=u[:, 0, :, 1].numpy()), o.numpy(), rtol=2e-3, atol=1e-4)


@pytest.mark.parametrize("arm", models.ARMS)
def test_fixed_point_and_multipliers(arm):
    """Newton's result is stationary; its multipliers match a finite-difference Jacobian of the simulated map."""
    N = 10                                                   # the reproduction's E/I mask needs at least two inhibitory units
    p, F, _ = trainer.build(arm, N, [3], [HP], 1, 2, "cpu")
    p, F = dbl(p), dbl(F)
    if arm == "EI-RNN":
        p["brec"] += torch.linspace(-.3, .4, N)
    s = Sim(arm, p, F, 1, chunk=1)
    s.set_cue([.4])
    g = torch.Generator().manual_seed(0)
    x = None
    for i in range(20):                                      # a few starts: Newton need not converge from zero
        x = s.newton(0, .4, i * .1 * torch.randn(N, generator=g, dtype=torch.float64))
        if x is not None:
            break
    assert x is not None
    k = 2 * N if s.horn else N

    def put(v):
        s.x.copy_(v[None, None, :N])
        if s.horn:
            s.y.copy_(v[None, None, N:])

    def step(v):
        put(v)
        s._loop()
        return torch.cat([s.x[0, 0], s.y[0, 0]]) if s.horn else s.x[0, 0].clone()
    z = torch.cat([x, torch.zeros(N, dtype=torch.float64)]) if s.horn else x
    assert torch.allclose(step(z), z, atol=1e-9 * (1 + float(z.abs().max())))
    J, e = torch.zeros(k, k, dtype=torch.float64), 1e-6
    for i in range(k):
        d = torch.zeros(k, dtype=torch.float64)
        d[i] = e
        J[:, i] = (step(z + d) - step(z - d)) / (2 * e)
    a, b = torch.linalg.eigvals(J).numpy(), s.multipliers(0, .4, x)
    assert max(np.abs(b - q).min() for q in a) < 1e-4 and max(np.abs(a - q).min() for q in b) < 1e-4


def test_rhythm_measure():
    t = np.arange(20000.)
    r = rhythm(np.exp(3 * np.cos(2 * np.pi * t / 333.3)))
    assert r["osc"] and abs(r["period"] - 333.3) < .1 and abs(r["period2"] - 333.3) < .1
    assert not rhythm(np.exp(-t / 5000) * np.cos(t / 50))["osc"]
    assert not rhythm(np.full(20000, .3))["osc"]


def pair():
    """The hand-built position-coupled HORN pair of check_onset_test.py, written as trained parameters."""
    N, w2, g2 = 2, 0.01, 0.2
    al, w = w2 * .5, math.sqrt(w2)
    W = torch.tensor([[[5., -5.], [5., 1.]]]) / w * math.sqrt(N)       # tanh(.5 (10 x1 - 10 x2 + cue)), tanh(.5 (10 x1 + 2 x2 - 1))
    F = {"omega": torch.full((1, N), w), "alpha": torch.tensor([al]), "gamma": torch.tensor([g2 / 2])}
    p = {"Win": torch.tensor([[[5., 0.], [0., 0.]]]), "b": torch.tensor([[-16.8, -.5]]), "Wout": torch.tensor([[.05, 0.]]), "bout": torch.zeros(1), "W": W}
    return dbl(p), dbl(F)                                               # cue c here = 10 c - 33.6 there


def test_whole_onset_pipeline_on_known_snic():
    """Beat curve -> onset -> period law -> resting state, on a system whose two fixed points merge at cue -3.16168 (0.304383 here)."""
    p, F = pair()
    cfg = dict(analyse.FULL, cue_lo=.25, cue_hi=.4, settle=4000, measure=20000, sect=20, rounds=4, long_ms=60000)
    p["b"][0, 0] = -16.8
    s = Sim("HORN-pos", p, F, 7)
    s.set_cue([.4] * 7)
    s.x[..., 0], s.x[..., 1] = .3, -.3
    s.run(1000)
    cue = lambda q: (q + 33.6) / 10
    p["Win"][0, 0, 0], shift = 5., cue(-3.16168) - .304383
    p["b"][0, 0] += 5. * shift
    c = analyse.cue_curve("HORN-pos", p, F, (s.x.clone(), s.y.clone()), cfg)
    r = analyse.onsets("HORN-pos", p, F, c, cfg, lambda m: None)[0]
    assert abs(r["onset"] - .304383) < 2e-4, r["onset"]
    assert r["law"] == "sqrt" and r["rest"] == "merge" and r["verdict"] == "SNIC", (r["law"], r["rest"])


def test_nonsmooth_merger_gives_log_law():
    """x' = |x| + d, the merger of a ReLU network: passage time through |x| < 1 is 2 ln((1 + d) / d)."""
    d = analyse.D
    assert classify(d, 200 + 20 * 2 * np.log((1 + d) / d))[0] == "log"
    assert analyse.verdict("EI-RNN", "log", "merge") == "SNIC" and analyse.verdict("tanh-RNN", "log", "merge") == "unresolved"


def test_train_and_resume(tmp_path):
    task = dict(onset_max=20., sync_ms=100., total_ms=200., freqs=[10, 20])
    c = dict(arm="HORN-v", N=12, seeds=[0, 1], hp=[dict(HP, lr=5e-3, clip=1.)] * 2, iters=8, batch=4, check_every=4, target_rmse=.13, val_seed=22, task=task)
    q = lambda m: None
    assert trainer.train(c, tmp_path / "a", "cpu", q)
    assert not trainer.train(c, tmp_path / "b", "cpu", q, stop_at=1)      # interrupted at the first check
    assert not trainer.train(c, tmp_path / "b", "cpu", q, stop_at=1)      # and again later
    assert trainer.train(c, tmp_path / "b", "cpu", q)
    a, b = (torch.load(tmp_path / d / "checkpoint.pt", weights_only=True) for d in "ab")
    assert all(torch.allclose(a["best"][k], b["best"][k]) for k in a["best"])
    p, F, _, seeds = trainer.load(tmp_path / "a" / "checkpoint.pt", "matched", "cpu")
    assert len(seeds) == int((a["matched_at"] >= 0).sum())


@pytest.mark.parametrize("arm", ["EI-RNN", "HORN", "HORN-v"])
def test_analysis_runs_end_to_end(arm, tmp_path):
    p, F, _ = trainer.build(arm, 10, [0, 1], [HP, HP], 1, 2, "cpu")
    tiny = dict(analyse.SMOKE, cont_ms=600, extend_ms=1200, settle=200, measure=600, long_ms=500, sect=2, rounds=1, bank_ms=200, cue_step=.25)
    r = analyse.analyse(arm, dbl(p), dbl(F), [0, 1], tmp_path / "r", tiny, lambda m: None)
    assert len(r) == 2 and (tmp_path / "r.json").exists()
