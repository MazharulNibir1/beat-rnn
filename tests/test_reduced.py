"""Reduced model: known dynamics, published bifurcation values, numerical convergence. CPU, float64."""
import numpy as np
import pytest

from beatrnn import reduced as R


@pytest.fixture(scope="module")
def bif3():
    return R.all_branches(R.ReducedModel())[1]


def test_jacobian_and_derivatives_match_finite_differences():
    for m in (R.ReducedModel(), R.ReducedModel(dim=2), R.ReducedModel(freeze_z=True)):
        v, h = np.array([0.01, -0.02, 0.005])[:m.n], 1e-6
        num = np.column_stack([(m.rhs(v + h * e, 0.5) - m.rhs(v - h * e, 0.5)) / (2 * h) for e in np.eye(m.n)])
        assert np.allclose(m.jac(v, 0.5), num, atol=1e-6)
    m, u = R.ReducedModel(), np.array([0.003, 0.01, -0.004])
    for k in (1, 2, 3):
        num = (m.F(u + 1e-6, k - 1) - m.F(u - 1e-6, k - 1)) / 2e-6
        assert np.allclose(m.F(u, k), num, rtol=1e-4)


def test_fast_rhs_is_the_same_model():
    rng = np.random.default_rng(0)
    for m in (R.ReducedModel(), R.ReducedModel(dim=2), R.ReducedModel(freeze_z=True)):
        for v in rng.uniform(-0.4, 0.4, (20, m.n)):
            assert np.allclose(m.fast_rhs(0.5, 0.01)(0, v), m.rhs(v, 0.5, 0.01), rtol=1e-10, atol=1e-14)


def test_published_bifurcation_points(bif3):
    fold, hopf = R.key_points(bif3)
    assert fold == pytest.approx(0.19, abs=0.01) and hopf == pytest.approx(1.57, abs=0.02)
    fold, hopf = R.key_points(R.all_branches(R.ReducedModel(dim=2))[1])
    assert fold == pytest.approx(0.07, abs=0.01) and hopf == pytest.approx(2.16, abs=0.02)
    assert R.tau_z_hopf() == pytest.approx(6.6, abs=0.1)


def test_fold_and_hopf_conditions_hold(bif3):
    m = R.ReducedModel()
    f, h = bif3["fold"][0], bif3["hopf"][0]
    assert np.abs(m.rhs(np.array(f["v"]), f["lam"])).max() < 1e-10
    assert np.abs(m.eig(np.array(f["v"]))).min() < 1e-7                     # a zero eigenvalue
    e = m.eig(np.array(h["v"]))
    assert abs(e[0].real) < 1e-8 and abs(e[0].imag) > 0.01                  # an imaginary pair


def test_supercritical_hopf_predicts_small_cycles(bif3):
    """Negative Lyapunov coefficient means a stable cycle just below the Hopf cue, amplitude ~ sqrt(distance)."""
    m, h = R.ReducedModel(), bif3["hopf"][0]
    assert h["l1"] < 0
    amp = [np.ptp(m.orbit(h["lam"] - d, settle=20000, T=4000)["v"][:, 0]) for d in (0.001, 0.004)]
    assert amp[1] / amp[0] == pytest.approx(2.0, rel=0.1)
    assert m.orbit(h["lam"] + 0.02, settle=20000) is None


def test_decay_at_the_hopf_point(bif3):
    """At the Hopf point linear theory is silent; l1 < 0 says perturbations still shrink. Check by simulation."""
    m, h = R.ReducedModel(), bif3["hopf"][0]
    s = m.solve(np.array(h["v"]) + [0.004, 0.004, 0.0], h["lam"], 20000)
    r = np.abs(s.y - np.array(h["v"])[:, None]).max(0)
    assert r[-50:].max() < 0.5 * r[:50].max()


def test_fixed_points_below_onset():
    m = R.ReducedModel()
    for I in (0.0, 0.1):
        fps = m.fixed_points(I)
        assert len(fps) == 3 and sum((m.eig(v).real < 0).all() for v in fps) == 1
    assert len(m.fixed_points(0.5)) == 1


def test_nullcline_intersections_of_fig_s4a():
    """Paper: one intersection at z = -0.04 and three at z = 0.01 (I_cc = 0.5)."""
    m = R.ReducedModel(freeze_z=True)
    assert len(m.fixed_points(0.5, -0.04)) == 1 and len(m.fixed_points(0.5, 0.01)) == 3


def test_three_regimes():
    m = R.ReducedModel()
    assert m.orbit(-1.0) is None and m.orbit(1.8) is None
    o = m.orbit(0.5)
    assert o["cv"] < 1e-3 and np.corrcoef(o["v"][:, 0], o["v"][:, 1])[0, 1] > 0.95


def test_period_diverges_with_saddle_node_scaling():
    """Close to the fold the period follows (I - Ic)^(-1/2): four times the distance, about half the period."""
    m = R.ReducedModel()
    Ic = R.key_points(R.all_branches(m)[1])[0]
    P = [m.orbit(Ic + d, settle=5000, T=40000)["period"] for d in (1e-5, 4e-5)]
    assert P[0] / P[1] == pytest.approx(2.0, rel=0.1)


def test_euler_is_first_order():
    m = R.ReducedModel()
    ref = m.orbit(0.5)["period"]
    e = [m.euler_period(0.5, dt) - ref for dt in (0.4, 0.2, 0.1)]
    assert e[0] / e[1] == pytest.approx(2, rel=0.15) and e[1] / e[2] == pytest.approx(2, rel=0.15)


def test_signs_of_table_1():
    p = R.Params()
    assert (p.W[:, 0] > 0).all() and (p.W[:, 1:] < 0).all() and (p.Win > 0).all()
