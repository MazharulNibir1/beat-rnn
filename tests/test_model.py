"""RNN: gradients, constraints, task, checkpoint handling. GPU."""
import json
import math

import numpy as np
import pytest
import torch

from beatrnn import analysis as A
from beatrnn.model import (PARAMS, BatchedRNN, ModelConfig, add_input_noise, connectivity_mask, effective, ei_signs,
                           init_params)
from beatrnn.task import TaskConfig, make_batch
from beatrnn.train import Optimizer, TargetNotReached, load_networks, train

SMALL = ModelConfig(N=40)


def small_batch(device, S=2, B=3, seed=0, tcfg=TaskConfig(onset_max=10, sync_ms=60, total_ms=120)):
    g = torch.Generator(device=device).manual_seed(seed)
    f = torch.randint(20, 60, (S, B), generator=g, device=device).float()
    u, y, m = make_batch(tcfg, f, torch.full((S, B), 4.0, device=device))
    return u, y, m


def reference_forward(p, u, noise, cfg, device):
    """Plain autograd version of Eqs 5-7, written independently of BatchedRNN."""
    w = effective(p, connectivity_mask(cfg, device), ei_signs(cfg, device))
    a, x = cfg.alpha, w["x0"][:, None].expand(-1, u.shape[2], -1)
    r, xs, out = x.relu(), [x], []
    for t in range(len(u)):
        inp = torch.einsum("sbk,snk->sbn", u[t], w["Win"])
        rec = torch.einsum("sbj,sij->sbi", r, w["W"])
        x = (1 - a) * x + a * (rec + inp + w["brec"][:, None]) + noise[t]
        r = x.relu()
        xs.append(x)
        out.append(torch.einsum("sbn,sn->sb", r, w["Wout"]) + w["bout"][:, None])
    return torch.stack(out), xs, w


@pytest.mark.parametrize("graph", [False, True])
def test_manual_gradient_matches_autograd(device, graph):
    cfg = SMALL
    u, y, m = small_batch(device)
    T, S, B = u.shape[:3]
    p = init_params(cfg, [0, 1], device)
    net = BatchedRNN(cfg, S, B, T, device, use_graph=graph)
    o = net.forward(p, u, torch.Generator(device=device).manual_seed(5))
    noise = math.sqrt(2 * cfg.alpha) * cfg.sigma_rec * torch.randn(
        (T, S, B, cfg.N), generator=torch.Generator(device=device).manual_seed(5), device=device)
    q = {k: v.clone().requires_grad_() for k, v in p.items()}
    o2, _, _ = reference_forward(q, u, noise, cfg, device)
    assert torch.allclose(o, o2, atol=1e-5)
    loss2 = ((o2 - y)**2 * m).sum((0, 2)) / m.sum((0, 2))
    loss2.sum().backward()
    loss, g, _ = net.loss_and_grads(p, o, y, m)
    assert torch.allclose(loss, loss2, rtol=1e-4)
    for k in PARAMS:
        assert torch.allclose(g[k], q[k].grad, atol=1e-5, rtol=2e-3), k


def test_regulariser_gradient_is_immediate_derivative(device):
    """Omega's gradient, with activities and backpropagated errors held fixed, against autograd."""
    cfg = SMALL
    u, y, m = small_batch(device)
    T, S, B = u.shape[:3]
    p = init_params(cfg, [3, 4], device)
    net = BatchedRNN(cfg, S, B, T, device, use_graph=False)
    o = net.forward(p, u, sigma_rec=0.0)
    _, g0, _ = net.loss_and_grads(p, o, y, m, 0.0)
    _, g1, om = net.loss_and_grads(p, o, y, m, 1.0)
    raw = p["Wrec"].clone().requires_grad_()
    W = (net.mask * raw).clamp_min(0) * net.ei
    L, act = net.lam[1:], (net.r[:-1] > 0).float()
    v = (1 - cfg.alpha) * L + cfg.alpha * torch.einsum("tsbi,sij->tsbj", L, W) * act
    den = (L**2).sum(-1)
    ok = den >= 1e-20
    om2 = (torch.where(ok, (v**2).sum(-1) / den.clamp_min(1e-20), torch.ones_like(den)) - 1)**2
    om2 = om2.sum((0, 2)) / ok.sum((0, 2))
    om2.sum().backward()
    assert torch.allclose(om, om2, rtol=1e-3)
    d = g1["Wrec"] - g0["Wrec"]
    assert torch.allclose(d, raw.grad, atol=1e-3 * raw.grad.abs().max().item())


def test_constraints_survive_training_steps(device):
    """Dale's law, no self-connections, non-negative input weights: at init and after updates."""
    cfg = ModelConfig(N=50)
    u, y, m = small_batch(device)
    p = init_params(cfg, [0, 1], device)
    net, opt = BatchedRNN(cfg, 2, 3, u.shape[0], device), Optimizer(p, "adam", 0.05, 1.0)
    W0 = effective(p, net.mask, net.ei)["W"].clone()
    for _ in range(10):
        o = net.forward(p, u)
        opt.step(p, net.loss_and_grads(p, o, y, m, 2.0)[1])
    w = effective(p, net.mask, net.ei)
    ne = cfg.n_exc
    assert ne == 40 and (w["W"] - W0).abs().max() > 0
    for W in (W0, w["W"]):
        assert (W[:, :, :ne] >= 0).all() and (W[:, :, ne:] <= 0).all()
        assert W.diagonal(dim1=1, dim2=2).abs().max() == 0
    assert (w["Win"] >= 0).all() and (w["Wout"][:, :ne] >= 0).all() and (w["Wout"][:, ne:] <= 0).all()


def test_initial_spectral_radius(device):
    cfg = ModelConfig()
    p = init_params(cfg, [0], device)
    W = effective(p, connectivity_mask(cfg, device), ei_signs(cfg, device))["W"][0]
    assert torch.linalg.eigvals(W).abs().max().item() == pytest.approx(1.5, rel=1e-3)


def test_clipping_and_exploded_gradient_guard(device):
    p = init_params(SMALL, [0, 1], device)
    before = {k: v.clone() for k, v in p.items()}
    g = {k: torch.ones_like(v) for k, v in p.items()}
    g["Wrec"][1, 0, 0] = float("nan")
    Optimizer(p, "sgd", 0.1, 1.0).step(p, g)
    moved = math.sqrt(sum(((p[k][0] - before[k][0])**2).sum().item() for k in PARAMS))
    assert moved == pytest.approx(0.1, rel=1e-3)                            # lr * max_norm
    assert torch.equal(p["Win"][1], before["Win"][1])
    assert torch.allclose(p["Wrec"][1], before["Wrec"][1] * (1 - 0.1 * 0.02))


def test_task_definition(device):
    f = torch.tensor([2.0, 5.0], device=device)
    u, y, m = make_batch(TaskConfig(), f, torch.tensor([0.0, 37.0], device=device))
    assert u.shape == (2100, 2, 2) and u[500, 0, 0].item() == pytest.approx(0.2) and u[500, 1, 0].item() == pytest.approx(0.5)
    s = u[:, 1, 1].cpu().numpy()
    on = np.where(np.diff(s, prepend=0) > 0)[0]
    assert (on == 37 + 200 * np.arange(6)).all()                            # last pulse starts 1 s after onset
    assert s[1100:].sum() == 0 and s[37:47].sum() == 10 and s[47] == 0
    pk = y[:, 1].cpu().numpy()
    assert np.allclose(pk[on], 1, atol=1e-4) and pk[:37].sum() == 0 and pk[137] == pytest.approx(0, abs=1e-4)
    assert m[:, 1].sum().item() == 2037


def test_noise_has_the_specified_stationary_sd(device):
    """tau x' = -x + sqrt(2 tau sigma^2) xi has stationary SD sigma, whatever the step size."""
    for dt in (1.0, 0.5):
        cfg = ModelConfig(N=100, dt=dt, x0=0.0)
        p = {k: torch.zeros_like(v) for k, v in init_params(cfg, [0], device).items()}
        T = int(400 / dt)
        net = BatchedRNN(cfg, 1, 200, T, device, use_graph=False, train=False)
        net.forward(p, torch.zeros(T, 1, 200, 2, device=device), torch.Generator(device=device).manual_seed(0))
        assert net.x[-1].std().item() == pytest.approx(cfg.sigma_rec, rel=0.05)
    u = add_input_noise(ModelConfig(), torch.full((200000,), 1.0, device=device), torch.Generator(device=device).manual_seed(0))
    assert u.std().item() == pytest.approx(math.sqrt(20) * 0.01, rel=0.02)


def test_tf32_training_matches_full_precision(device):
    cfg = ModelConfig()
    u, y, m = small_batch(device, S=2, B=4, tcfg=TaskConfig())
    p, L, G = init_params(cfg, [0, 1], device), [], []
    try:
        for tf in (False, True):
            torch.backends.cuda.matmul.allow_tf32 = tf
            net = BatchedRNN(cfg, 2, 4, u.shape[0], device)
            o = net.forward(p, u, torch.Generator(device=device).manual_seed(1))
            l, g, _ = net.loss_and_grads(p, o, y, m)
            L.append(l), G.append(g["Wrec"].clone())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.allclose(L[0], L[1], rtol=1e-2)
    assert torch.nn.functional.cosine_similarity(G[0].flatten(1), G[1].flatten(1)).min() > 0.999


TINY = {"seeds": [0, 1, 2], "optimizer": "adam", "lr": 1e-3, "iters": 2, "batch": 2, "max_grad_norm": 1.0,
        "lambda_omega": 2.0, "check_every": 1, "target_rmse": 1e-6, "model": {"N": 40},
        "task": {"onset_max": 10.0, "sync_ms": 60.0, "total_ms": 120.0, "freqs": [20, 40]}}


def test_unreached_target_is_never_served_as_trained(device, tmp_path):
    ck = train(TINY, tmp_path, device, log=lambda m: None)
    p, info = load_networks(ck, "matched")
    assert info["seeds"] == [] and info["failed_seeds"] == [0, 1, 2] and p["Wrec"].shape[0] == 0
    assert torch.isnan(torch.load(ck, weights_only=True)["matched"]["Wrec"]).all()   # nothing usable behind the helper either
    with pytest.raises(TargetNotReached):
        load_networks(ck, "matched", seeds=[1])
    assert json.load(open(tmp_path / "train_log.json"))["matched_at"] == [-1, -1, -1]
    assert load_networks(ck, "best")[1]["seeds"] == [0, 1, 2]


def test_interrupted_training_resumes_identically(device, tmp_path):
    cfg = dict(TINY, iters=6, check_every=2)
    full = torch.load(train(cfg, tmp_path / "a", device, log=lambda m: None), weights_only=True)

    class Stop(Exception):
        pass

    def bomb(msg):
        if "it      4" in msg:          # raised before iteration 4 is saved, so work since 2 is lost
            raise Stop
    with pytest.raises(Stop):
        train(cfg, tmp_path / "b", device, log=bomb)
    part = torch.load(train(cfg, tmp_path / "b", device, log=lambda m: None), weights_only=True)
    for k in PARAMS:
        assert torch.allclose(full["last"][k], part["last"][k], atol=1e-6), k


def test_partly_reached_target_keeps_seed_identity(device, tmp_path):
    ck = train(TINY, tmp_path, device, log=lambda m: None)
    d = torch.load(ck, weights_only=True)
    d["matched_at"] = torch.tensor([-1, 1, -1])
    for k in PARAMS:
        d["matched"][k][1] = d["best"][k][1]
    torch.save(d, ck)
    p, info = load_networks(ck, "matched")
    assert info["seeds"] == [1] and info["failed_seeds"] == [0, 2]
    assert torch.equal(p["Wrec"][0], d["best"]["Wrec"][1].cpu())


# -- analysis code, checked on networks whose dynamics are known ---------------------------------
def toy_net(W, b, device, dtype=torch.float64):
    n = object.__new__(A.Net)
    t = lambda v: torch.as_tensor(np.asarray(v, float), device=device, dtype=dtype)
    N = len(b)
    n.cfg = ModelConfig(N=N, frac_exc=0.5)
    n.W, n.brec, n.bout, n.x0 = t(W), t(b), t(0.0), t(np.full(N, 0.1))
    n.Wout, n.Wcue, n.Wstim = t([1.0] + [0.0] * (N - 1)), t(np.eye(N)[0]), t(np.zeros(N))
    n.device, n.dtype, n.N, n.ne = device, dtype, N, N // 2
    return n


def test_fixed_point_solver_finds_known_solutions(device):
    """x' = -x + 2 relu(x) - 1 + I: at I = 0 the fixed points are x = -1 (stable) and x = 1 (unstable)."""
    n = toy_net([[2.0, 0], [0, 0]], [-1.0, -1.0], device)
    f = A.fixed_points(n, 0.0, torch.randn(20, 2, device=device, generator=torch.Generator(device).manual_seed(0)))
    assert sorted((round(q["x"][0].item(), 9), q["n_unstable"]) for q in f) == [(-1.0, 0), (1.0, 1)]


def test_simulator_agrees_with_training_forward(device):
    cfg = SMALL
    p = init_params(cfg, [0, 1], device)
    u = torch.zeros(300, 2, 1, 2, device=device)
    u[..., 0] = 0.5
    o = BatchedRNN(cfg, 2, 1, 300, device, train=False).forward(p, u, sigma_rec=0.0)
    o2, _, _ = A.simulate(A.Net(p, 1, cfg, device), [0.5], 300)
    assert np.allclose(o[:, 1, 0].cpu().numpy(), o2[:, 0], atol=1e-4)


def test_rhythm_detection():
    t = np.arange(8000)
    P, a = A.rhythm(0.5 + 0.4 * np.cos(2 * np.pi * t / 222))
    assert P == pytest.approx(222, rel=0.01) and a == pytest.approx(0.8, rel=0.01)
    assert np.isnan(A.rhythm(np.exp(-t / 2000) * np.cos(2 * np.pi * t / 200))[0])   # decaying ring is not a rhythm
    assert np.isnan(A.rhythm(np.full(8000, 0.5))[0])
    noisy = 0.5 + 0.4 * np.cos(2 * np.pi * t / 222) + 0.03 * np.random.default_rng(0).normal(size=8000)
    assert np.diff(A.tap_times(noisy)).mean() == pytest.approx(222, rel=0.02)


def test_circular_correlation():
    p = np.random.default_rng(0).uniform(size=500)
    assert A.circ_corr(p, (p + 0.3) % 1) == pytest.approx(1, abs=0.02)
    assert abs(A.circ_corr(p, np.random.default_rng(1).uniform(size=500))) < 0.15


def test_silencing_rule_needs_a_surviving_rhythm():
    """R7: the paper's rhythm survives without Int-I at nearly one period, so a dead network must not pass."""
    import copy
    from pathlib import Path

    from beatrnn import verdict
    f = Path(__file__).resolve().parents[1] / "results/rnn/train_adam_matched/seed0.json"
    if not f.exists():
        pytest.skip("needs results of the full run")
    s = json.loads(f.read_text())
    for g, frac in (("IntE", 1.0), ("TapE", 0.0), ("TapI", 0.0)):
        s["silencing"][g]["frac_osc"] = frac
    s["silencing"]["none"]["period_span"] = 400.0
    status = {}
    for name, span in (("dead", None), ("narrow", 20.0), ("wide", 300.0)):
        c = copy.deepcopy(s)
        c["silencing"]["IntI"]["period_span"] = span
        status[name] = next(r for r in verdict.rnn_rows([c], [0.1], 1) if r["id"] == "R7")["note"][:3]
    assert status == {"dead": "0/1", "narrow": "1/1", "wide": "0/1"}
