"""CPU tests of the tempo-keeping confirmation (confirm_tempo.py, confirm_stats.py)."""
import ast
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import confirm_stats as cs
import confirm_tempo as ct
from hornbeat import trainer
from hornbeat.sim import Sim

B = Path(__file__).resolve().parents[1]


def test_period_measure_is_the_one_used_in_e1():
    ns = {"np": np}
    for n in ast.parse((B / "posthoc/tempo_hold.py").read_text()).body:
        if isinstance(n, ast.FunctionDef) and n.name == "spectral":
            exec(ast.unparse(n), ns)
    r = np.random.default_rng(0)
    for f in (2, 3.3, 5, 8):
        o = np.cos(2 * np.pi * f * np.arange(5000) / 1000) + .3 * r.normal(size=5000)
        assert ct.spectral(o) == ns["spectral"](o)
    assert np.isnan(ct.spectral(np.full(5000, .2))) and np.isnan(ct.spectral(np.full(5000, np.nan)))


def test_silent_and_wrong_tempo_do_not_count():
    assert ct.on_tempo([1, 1.099, .901, 1.11, .89, np.nan, 2]).tolist() == [True, True, True, False, False, False, False]


@pytest.mark.parametrize("arm", ct.ARMS)
def test_simulator_matches_the_checked_noise_free_one(arm):
    hp = dict(ct.HP[arm], rho0=1.5)
    p, F, _ = trainer.build(arm, 10, [1, 2], [hp, hp], 1, 2, "cpu")
    o = ct.simulate(arm, p, F, "noise-free", 2, 0, T=600)
    s = Sim(arm, {k: v.double() for k, v in p.items()}, {k: v.double() for k, v in F.items()}, 7)
    s.set_cue(ct.CUES)
    t = np.arange(600)[:, None]
    ref = s.run(600, stim=((t % np.round(100 / ct.CUES, 4)) < 10).astype(float))
    assert np.array_equal(o[..., 0], o[..., 1]) and np.allclose(o[..., 0], ref, atol=2e-3 * max(1, np.ptp(ref)))


def test_noise_has_the_training_mean_and_differs_between_repeats():
    p, F, _ = trainer.build("HORN", 10, [1], [ct.HP["HORN"]], 1, 2, "cpu")
    o = ct.simulate("HORN", p, F, "training noise", 2, 0, T=300)
    assert not np.allclose(o[..., 0], o[..., 1])
    z = (ct.S_IN * torch.randn(1_000_000, generator=torch.Generator().manual_seed(0))).clamp_min(0)
    assert abs(float(z.mean()) - ct.MEAN) < 1e-4 and abs(ct.MEAN - .0178) < 1e-4


def test_seed_guard():
    ct.check_seeds()
    with pytest.raises(SystemExit, match="overlap"):
        ct.check_seeds([[100, 2002]])                      # an E1 seed, found in the real training logs
    with pytest.raises(SystemExit, match="repeated"):
        ct.check_seeds([[5000, 5000]])
    used = ct.used_seeds()
    assert set(range(12)) | set(range(100, 108)) | {900, 901} <= set(used)


def test_settings_are_e1s():
    for a in ct.ARMS:
        ct.check_settings(a)


def test_exact_tests_against_enumeration():
    a, b = [7, 7, 6, 7], [5, 7, 6, 4, 6]
    x, hits, n = np.array(a + b), 0, 0
    obs = abs(np.mean(a) - np.mean(b))
    for c in itertools.combinations(range(9), 4):
        m = np.zeros(9, bool); m[list(c)] = True
        hits += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12; n += 1
    assert abs(cs.perm_test(a, b) - hits / n) < 1e-12
    d = [3, -1, 2, 5, 0]
    s = [abs(sum(q * z for q, z in zip(d, g))) >= 9 for g in itertools.product((1, -1), repeat=5)]
    assert abs(cs.sign_flip(d) - np.mean(s)) < 1e-12


def test_statistics_with_zero_variance():
    assert cs.perm_test([35] * 16, [35] * 16) == 1
    assert cs.perm_test([35] * 16, [20] * 16) < 1e-8
    d, lo, hi = cs.interval([1.] * 16, [1.] * 16, .975)
    assert d == 0 and lo < 0 < hi < cs.MARGIN                # an identical ceiling refutes, with a non-zero interval
    r = cs.decide([35] * 16, dict(x=[28] * 8 + [30] * 8, y=[35] * 15 + [30]), 35)
    assert r["x"]["verdict"] == "supported" and r["y"]["verdict"] == "refuted"
    assert cs.holm([.01, .04]) == [.02, .04] and cs.holm([.04, .03]) == [.06, .06]


def test_permutation_false_positive_rate():
    r = np.random.default_rng(1)
    p = [cs.perm_test(*np.split(r.binomial(7, .9, 32), 2)) for _ in range(400)]
    assert np.mean(np.array(p) < .05) < .075


def test_measure_and_report_end_to_end(tmp_path, monkeypatch):
    """Tiny networks: a seed that never matched, or has bad weights, stays in and scores zero."""
    d = tmp_path / "eval"
    d.mkdir()
    monkeypatch.setattr(ct, "simulate", lambda arm, p, F, cond, R, seed: np.repeat(np.repeat(
        np.cos(2 * np.pi * np.arange(51000)[:, None] / 1000 * ct.CUES * 10)[:, None, :, None], len(p["b"] if "b" in p else p["brec"]), 1), R, 3))
    for a in ct.ARMS:
        hp = dict(ct.HP[a], rho0=1.5)
        p, F, _ = trainer.build(a, 10, [1, 2], [hp, hp], 1, 2, "cpu")
        m = {k: v.clone() for k, v in p.items()}
        for v in m.values(): v[1] = np.nan
        torch.save(dict(cfg=dict(arm=a, seeds=[1, 2]), F=F, best=p, matched=m, matched_at=torch.tensor([50, -1]), best_rmse=torch.tensor([.1, .2])), tmp_path / f"{a}.pt")
        for w in ("best", "matched"):
            for c in ct.CONDITIONS:
                for b in range(2):
                    r = ct.measure(tmp_path / f"{a}.pt", w, c, 1, 0, "cpu")
                    assert r["usable"] == [True, w == "best"]
                    (d / f"{a}_{w}_{c.replace(' ', '_')}_{b}.json").write_text(json.dumps(r))
    res = ct.report(d, tmp_path)
    assert res["best | training noise"]["scores"]["HORN"] == [7, 7, 7, 7] and res["matched | training noise"]["scores"]["HORN"] == [7, 0, 7, 0]
    assert sum(v.get("primary", False) for v in res.values()) == 1 and (tmp_path / "confirm_summary.md").exists()


def test_training_resumes_to_the_same_weights(tmp_path):
    over = dict(N=12, seeds=[0, 1], hp=[ct.HP["HORN-v"]] * 2, iters=8, batch=4, check_every=4,
                task=dict(onset_max=20., sync_ms=100., total_ms=200., freqs=[10, 20]))
    ct.train("HORN-v", 0, "cpu", tmp_path / "a", **over)
    cfg = dict(dict(ct.RECIPE, arm="HORN-v"), **over)
    assert not trainer.train(cfg, tmp_path / "b/HORN-v/batch0", "cpu", lambda m: None, stop_at=1)
    ct.train("HORN-v", 0, "cpu", tmp_path / "b", **over)
    a, b = (torch.load(tmp_path / q / "HORN-v/batch0/checkpoint.pt", weights_only=True) for q in "ab")
    assert all(torch.equal(a["best"][k], b["best"][k]) for k in a["best"])
