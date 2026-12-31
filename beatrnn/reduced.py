"""Three- and two-variable reduced models (paper Eqs 1-4) and their bifurcation analysis.

Runs on the CPU in float64: these are 2-3 dimensional ODEs, where a GPU would only add overhead.

State v = (x, y, z) = mean pre-rectified activity of Tap-E, Tap-I, Int-I. Times in ms.
    tau_k v_k' = -v_k + sum_j W_kj F_j(v_j) + Win_k * I_cc + b_k
    F_j(v)     = c_j log(1 + exp(a_j v - b_j))
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve


def _arr(*v):
    return field(default_factory=lambda: np.array(v, dtype=float))


@dataclass
class Params:
    """Defaults are Table 1 of the paper, as printed."""
    W: np.ndarray = field(default_factory=lambda: np.array([
        [8.949, -7.40, -2.952],
        [9.123, -7.386, -3.072],
        [8.935, -4.0, -1.0]]))
    Win: np.ndarray = _arr(0.048, 0.055, 0.068)
    bias: np.ndarray = _arr(0.0, 0.0, -0.1)
    tau: np.ndarray = _arr(10.0, 10.0, 50.0)
    a: np.ndarray = _arr(150.134, 62.873, 87.0)
    b: np.ndarray = _arr(-0.476, 0.481, -0.781)
    c: np.ndarray = _arr(0.007, 0.016, 0.012)


# Weights before the authors' hand tuning (Methods, "Reduced model")
UNTUNED_WZY, UNTUNED_WZZ = -7.817, -2.599


def untuned():
    p = Params()
    p.W[2, 1], p.W[2, 2] = UNTUNED_WZY, UNTUNED_WZZ
    return p


class ReducedModel:
    """dim=3: full model. dim=2: y is replaced by ratio*x (paper: y = 1.1x) and the y equation dropped.

    freeze_z: treat z as a constant (Fig S5); the state is then (x, y).
    """

    def __init__(self, p=None, dim=3, ratio=1.1, freeze_z=False):
        self.p, self.dim, self.ratio, self.freeze_z = p or Params(), dim, ratio, freeze_z
        # columns of `lift` map the reduced state to (x, y, z); `rows` are the equations kept
        if freeze_z:
            self.lift, self.rows = np.eye(3)[:, :2], [0, 1]
        elif dim == 3:
            self.lift, self.rows = np.eye(3), [0, 1, 2]
        else:
            self.lift, self.rows = np.array([[1.0, 0], [ratio, 0], [0, 1.0]]), [0, 2]
        self.n = len(self.rows)

    def full(self, v, z=0.0):
        """(x, y, z) for a reduced state; v may carry trailing axes."""
        out = np.tensordot(self.lift, np.asarray(v, float), axes=(1, 0))
        if self.freeze_z:
            out[2] = z
        return out

    # F and its first three derivatives (needed for the Lyapunov coefficient)
    def F(self, u, order=0):
        a, b, c = (q.reshape((3,) + (1,) * (np.ndim(u) - 1)) for q in (self.p.a, self.p.b, self.p.c))
        s = a * u - b
        if order == 0:
            return c * np.logaddexp(0.0, s)
        g = 0.5 * (1 + np.tanh(s / 2))
        return [c * a * g,
                c * a**2 * g * (1 - g),
                c * a**3 * g * (1 - g) * (1 - 2 * g)][order - 1]

    def rhs(self, v, I, z=0.0):
        u = self.full(v, z)
        p = self.p
        ex = (slice(None),) + (None,) * (np.ndim(u) - 1)
        du = (-u + np.tensordot(p.W, self.F(u), axes=(1, 0)) + p.Win[ex] * I + p.bias[ex]) / p.tau[ex]
        return du[self.rows]

    def jac(self, v, I=0.0, z=0.0):
        u = self.full(v, z)
        J = (-np.eye(3) + self.p.W * self.F(u, 1)[None, :]) / self.p.tau[:, None]
        return (J @ self.lift)[self.rows]

    # -- simulation ---------------------------------------------------------------------------
    def euler(self, v0, I, T, dt=1.0, z=0.0):
        """Forward Euler, the paper's scheme (dt = 1 ms). Returns t, v[time, state]."""
        n = int(round(T / dt))
        out = np.empty((n + 1, self.n))
        out[0] = v = np.array(v0, float)
        f, v, idx = self.fast_rhs(I, z), v.tolist(), range(self.n)
        for i in range(n):
            d = f(0.0, v)
            v = [v[j] + dt * d[j] for j in idx]
            out[i + 1] = v
        return np.arange(n + 1) * dt, out

    def fast_rhs(self, I, z=0.0, sign=1.0):
        """Same equations as `rhs` for a single state, in plain floats: ~10x faster inside an ODE solver."""
        p = self.p
        W, a, b, c = p.W.tolist(), p.a.tolist(), p.b.tolist(), p.c.tolist()
        h = (p.Win * I + p.bias).tolist()
        k = [sign / q for q in p.tau.tolist()]
        rows, dim, ratio, frozen = self.rows, self.dim, self.ratio, self.freeze_z

        def soft(s):
            return s + math.log1p(math.exp(-s)) if s > 0 else math.log1p(math.exp(s))

        def f(t, v):
            v = v.tolist() if hasattr(v, "tolist") else v
            u = (v[0], v[1], z) if frozen else (v if dim == 3 else (v[0], ratio * v[0], v[1]))
            F0, F1, F2 = (c[j] * soft(max(min(a[j] * u[j] - b[j], 1e6), -700.0)) for j in (0, 1, 2))
            return [k[i] * (-u[i] + W[i][0] * F0 + W[i][1] * F1 + W[i][2] * F2 + h[i]) for i in rows]
        return f

    def solve(self, v0, I, T, z=0.0, events=None, backward=False, **kw):
        """Accurate adaptive integration, used for all bifurcation results."""
        return solve_ivp(self.fast_rhs(I, z, -1.0 if backward else 1.0), (0, T), v0, method="LSODA",
                         rtol=1e-9, atol=1e-11, events=events, **kw)

    # -- fixed points -------------------------------------------------------------------------
    def fixed_points(self, I, z=0.0, n_start=13, box=0.6):
        """All fixed points found by multi-start root finding, sorted by x.

        The softplus bends within ~0.02 of zero, so starts are dense there as well as across the box.
        """
        g = np.union1d(np.linspace(-box, box, n_start), np.linspace(-0.06, 0.06, n_start))
        found = []
        for x0 in g:
            for z0 in g if not self.freeze_z else [0]:
                full0 = np.array([x0, x0 * self.ratio, z0])
                v, _, ok, _ = fsolve(self.rhs, full0[self.rows], args=(I, z), fprime=self.jac,
                                     full_output=True, xtol=1e-13)
                if ok == 1 and np.abs(self.rhs(v, I, z)).max() < 1e-10 and \
                        all(np.abs(v - w).max() > 1e-6 for w in found):
                    found.append(v)
        return sorted(found, key=lambda v: v[0])

    def eig(self, v, I=0.0, z=0.0):
        e = np.linalg.eigvals(self.jac(v, I, z))
        return e[np.argsort(-e.real)]

    def continuation(self, v0, lam0, lam1, by="I", I=0.0, ds=2e-3, max_steps=60000):
        """Pseudo-arclength continuation of fixed points in I_cc (by='I') or frozen z (by='z').

        Follows the branch around folds. Returns lam[k], v[k, state], eig[k, state].
        """
        f = (lambda v, l: self.rhs(v, l)) if by == "I" else (lambda v, l: self.rhs(v, I, l))
        J = (lambda v, l: self.jac(v, l)) if by == "I" else (lambda v, l: self.jac(v, I, l))
        # scale so that a step in lambda and in the state are comparable (states are ~0.1)
        sc = 0.1 if by == "I" else 1.0
        h = 1e-6

        def ext_jac(v, l):
            return np.column_stack([J(v, l), (f(v, l + h) - f(v, l - h)) / (2 * h) / sc])

        def null(M, prev):
            t = np.linalg.svd(M)[2][-1]
            return t if t @ prev > 0 else -t

        u = np.append(v0, lam0 * sc)
        t = null(ext_jac(u[:-1], u[-1] / sc), np.append(np.zeros(self.n), np.sign(lam1 - lam0)))
        lo, hi = min(lam0, lam1) - 1e-9, max(lam0, lam1) + 1e-9
        lam, vs, es = [], [], []
        for _ in range(max_steps):
            l = u[-1] / sc
            if not lo <= l <= hi:
                break
            lam.append(l), vs.append(u[:-1].copy()), es.append(np.linalg.eigvals(J(u[:-1], l)))
            pred = u + ds * t
            w = pred.copy()
            for _ in range(20):
                res = np.append(f(w[:-1], w[-1] / sc), t @ (w - pred))
                step = np.linalg.solve(np.vstack([ext_jac(w[:-1], w[-1] / sc), t]), -res)
                w += step
                if np.abs(step).max() < 1e-13:
                    break
            t = null(ext_jac(w[:-1], w[-1] / sc), t)
            u = w
        return np.array(lam), np.array(vs), np.array(es)

    def bifurcations(self, lam, vs, es, by="I", I=0.0):
        """Refine folds and Hopf points along a continuation branch.

        Fold: a real eigenvalue is zero at a turning point. Hopf: a complex pair crosses zero.
        """
        out = {"fold": [], "hopf": []}
        ev = (lambda v, l: self.eig(v, l)) if by == "I" else (lambda v, l: self.eig(v, I, l))
        f = (lambda v, l: self.rhs(v, l)) if by == "I" else (lambda v, l: self.rhs(v, I, l))
        J = (lambda v, l: self.jac(v, l)) if by == "I" else (lambda v, l: self.jac(v, I, l))
        dl = np.sign(np.diff(lam))
        for k in np.where(dl[1:] != dl[:-1])[0] + 1:
            s = fsolve(lambda q: np.append(f(q[:-1], q[-1]), np.linalg.det(J(q[:-1], q[-1]))),
                       np.append(vs[k], lam[k]), xtol=1e-13)
            out["fold"].append({"lam": float(s[-1]), "v": s[:-1].tolist()})

        def pair(e):
            c = e[np.abs(e.imag) > 1e-9]
            return c.real.max() if len(c) else np.nan

        re = np.array([pair(e) for e in es])
        for k in np.where(re[1:] * re[:-1] < 0)[0]:
            def g(l, v0=vs[k]):
                v = fsolve(f, v0, args=(l,), xtol=1e-13)
                return pair(ev(v, l))
            a, b = sorted((lam[k], lam[k + 1]))
            try:
                l = brentq(g, a, b, xtol=1e-10)
            except ValueError:
                continue
            v = fsolve(f, vs[k], args=(l,), xtol=1e-13)
            w = np.abs(ev(v, l).imag).max()
            out["hopf"].append({"lam": float(l), "v": v.tolist(), "period_ms": float(2 * np.pi / w),
                                "l1": self.lyapunov(v, *((l,) if by == "I" else (I, l)))})
        return out

    def lyapunov(self, v, I=0.0, z=0.0):
        """First Lyapunov coefficient at a Hopf point (Kuznetsov 2004, Eq 5.39).

        Negative = supercritical (a stable small cycle is born), positive = subcritical.
        """
        A = self.jac(v, I, z)
        u = self.full(v, z)
        WT = self.p.W / self.p.tau[:, None]
        L = self.lift
        F2, F3 = self.F(u, 2), self.F(u, 3)
        B = lambda p, q: (WT @ (F2 * (L @ p) * (L @ q)))[self.rows]
        C = lambda p, q, r: (WT @ (F3 * (L @ p) * (L @ q) * (L @ r)))[self.rows]
        e, V = np.linalg.eig(A)
        k = np.argmax(e.imag)
        w, q = e[k].imag, V[:, k] / np.linalg.norm(V[:, k])
        e2, P = np.linalg.eig(A.T)
        p = P[:, np.argmin(np.abs(e2 + 1j * w))]
        p = p / np.conj(np.vdot(p, q))          # normalise so <p, q> = conj(p).q = 1
        E = np.eye(self.n)
        t1 = np.vdot(p, C(q, q, q.conj()))
        t2 = np.vdot(p, B(q, np.linalg.solve(A, B(q, q.conj()))))
        t3 = np.vdot(p, B(q.conj(), np.linalg.solve(2j * w * E - A, B(q, q))))
        return float((t1 - 2 * t2 + t3).real / (2 * w))

    # -- periodic orbits ----------------------------------------------------------------------
    def orbit(self, I, z=0.0, v0=None, settle=3000.0, T=6000.0, backward=False, min_amp=1e-4):
        """Limit cycle reached from v0. Returns None if the state settles or diverges.

        Period = mean gap between upward crossings of the mid level of x, after transients.
        """
        if v0 is None:
            v0 = np.array([0.1, 0.11, 0.0])[self.rows]
        far = lambda t, v: np.abs(v).max() - 50
        far.terminal = True
        s = self.solve(v0, I, settle, z, backward=backward, events=far)
        if s.status == 1:
            return None
        s = self.solve(s.y[:, -1], I, T, z, backward=backward, dense_output=True, events=far)
        if s.status == 1:
            return None
        t = np.arange(0, T, 0.25)
        x = s.sol(t)
        lo, hi = x[0].min(), x[0].max()
        # compare early and late amplitude: a decaying spiral is not a cycle
        h = len(t) // 2
        if hi - lo < min_amp or np.ptp(x[0, h:]) < 0.9 * np.ptp(x[0, :h]):
            return None
        mid = (lo + hi) / 2
        k = np.where((x[0, :-1] < mid) & (x[0, 1:] >= mid))[0]
        if len(k) < 3:
            return None
        tc = t[k] + 0.25 * (mid - x[0, k]) / (x[0, k + 1] - x[0, k])
        P = float(np.mean(np.diff(tc)))
        tt = np.linspace(tc[0], tc[0] + P, 2000)
        cyc = s.sol(tt)
        return {"period": P, "t": tt - tt[0], "v": cyc.T, "min": cyc.min(1), "max": cyc.max(1),
                "cv": float(np.std(np.diff(tc)) / P)}

    def euler_period(self, I, dt=1.0, v0=None, settle=3000.0, T=6000.0):
        """Period under forward Euler with step dt (the paper used 1 ms). NaN if it does not oscillate."""
        if v0 is None:
            v0 = np.array([0.1, 0.11, 0.0])[self.rows]
        t, v = self.euler(v0, I, settle + T, dt)
        x = v[t >= settle, 0]
        if np.ptp(x[len(x) // 2:]) < 1e-4:
            return np.nan
        mid = (x.min() + x.max()) / 2
        k = np.where((x[:-1] < mid) & (x[1:] >= mid))[0]
        if len(k) < 3:
            return np.nan
        tc = k + (mid - x[k]) / (x[k + 1] - x[k])
        return float((tc[-1] - tc[0]) / (len(tc) - 1) * dt)

    def onset(self, lo, hi, tol=1e-6, **kw):
        """Bisection for the cue at which a stable cycle first exists (lo: none, hi: cycle)."""
        while hi - lo > tol:
            m = 0.5 * (lo + hi)
            lo, hi = (lo, m) if self.orbit(m, **kw) else (m, hi)
        return 0.5 * (lo + hi)


def all_branches(model, lo=-2.0, hi=2.6):
    """Continue every fixed-point branch over [lo, hi] in I_cc and collect the bifurcations.

    In the 3-variable model the saddle-node lies on a lower branch that is disconnected from the
    branch carrying the Hopf point, so starting only at high cue would miss it.
    """
    branches, bif = [], {"fold": [], "hopf": []}

    def known(v, lam_v):
        return any(len(br[0]) and np.min(np.abs(br[0] - lam_v) + np.abs(br[1] - v).max(1)) < 2e-2
                   for br in branches)

    for start, end in ((hi, lo), (lo, hi)):
        for v0 in model.fixed_points(start):
            if known(v0, start):
                continue
            lam, vs, es = model.continuation(v0, start, end)
            branches.append((lam, vs, es))
            b = model.bifurcations(lam, vs, es)
            for k in bif:
                bif[k] += b[k]
    return branches, bif


def key_points(bif):
    """Low-cue fold and high-cue Hopf: the two ends of the oscillatory range."""
    return (max((f["lam"] for f in bif["fold"]), default=np.nan),
            max((h["lam"] for h in bif["hopf"]), default=np.nan))


def tau_z_hopf(I=0.5, lo=2.0, hi=20.0):
    """tau_z at which the fixed point loses stability (Fig S4b); the fixed point itself is tau-independent."""
    m = ReducedModel()
    v = m.fixed_points(I)[-1]

    def g(tz):
        return ReducedModel(replace(Params(), tau=np.array([10.0, 10.0, tz]))).eig(v, I)[0].real
    return float(brentq(g, lo, hi, xtol=1e-8))


def rounding_sample(seed):
    """Every Table 1 entry drawn uniformly inside its rounding interval; returns the bifurcation points."""
    rng = np.random.default_rng(seed)
    dec = {"W": np.array([[3, 2, 3], [3, 3, 3], [3, np.inf, np.inf]]),  # -4 and -1 were hand-set: exact
           "Win": 3, "a": np.array([3, 3, 1]), "b": 3, "c": 3}
    p, r = Params(), {}
    for k, d in dec.items():
        v = getattr(p, k)
        setattr(p, k, v + 0.5 * 10.0 ** (-np.asarray(d, float)) * rng.uniform(-1, 1, v.shape))
    for name, m in (("m3", ReducedModel(p)), ("m2", ReducedModel(p, dim=2))):
        r[name + "_fold"], r[name + "_hopf"] = key_points(all_branches(m, -0.5, 2.6)[1])
    return r


def _orbit_job(job):
    model, I, kw = job
    return model.orbit(I, **kw)


def orbits(pool, jobs):
    """[(model, I, kwargs), ...] -> limit cycles, in parallel."""
    return pool.map(_orbit_job, jobs, chunksize=1)
