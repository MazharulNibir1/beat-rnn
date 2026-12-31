"""Streaming noise-free simulation of trained networks (float64), rhythm measurement, and fixed points."""
import math

import numpy as np
import torch
from beatrnn.model import ModelConfig, connectivity_mask, effective, ei_signs
from numba import njit

from .models import HORN_ARMS, constants


class Sim:
    """All networks of one arm x C trials, one constant cue per trial. State is updated in place; memory does not grow with T."""

    def __init__(self, arm, p, F, C, stats=False, chunk=100, no_recurrence=False):
        self.arm, self.horn, self.C, self.K, self.stats = arm, arm in HORN_ARMS, C, chunk, stats
        ref = p["Win"]
        S, N, dev, dt = ref.shape[0], ref.shape[1], ref.device, ref.dtype
        self.S, self.N, self.dev = S, N, dev
        z = lambda *s: torch.zeros(s, device=dev, dtype=dt)
        if arm == "EI-RNN":
            cfg = ModelConfig(N=N)
            w = effective(p, connectivity_mask(cfg, dev).to(dt), ei_signs(cfg, dev).to(dt))
            self.W, self.Win, self.b, self.out, self.bout, self.s0 = w["W"], w["Win"], w["brec"], w["Wout"], w["bout"], w["x0"]
            self.act, self.dact = lambda x: x.clamp_min(0), lambda x: (x > 0).to(dt)
        else:
            self.Win, self.b, self.bout = p["Win"], p["b"], p["bout"]
            self.W = p["W"] if "W" in p else z(S, N, N)
            self.act, self.dact = torch.tanh, lambda x: 1 - torch.tanh(x)**2
            if self.horn:
                self.c = constants(F)
                self.W = self.W / math.sqrt(N)
                self.out, self.s0 = p["Wout"] * self.c["qs"][:, 0], z(S, N)
                self.v = p["vt"] * self.c["vc_rn"][:, 0] if "vt" in p else z(S, N)       # v / sqrt(n)
            else:
                self.out, self.s0 = p["Wout"], p["x0"]
        if no_recurrence:
            self.W = torch.zeros_like(self.W)
            if self.horn:
                self.v = torch.zeros_like(self.v)
        self.a = 0.1
        self.WT = (1.0 if self.horn else self.a) * self.W.transpose(1, 2).contiguous()
        self.x, self.y, self.drv = z(S, C, N), z(S, C, N), z(S, C, N)
        self.stim, self.o = z(chunk, 1, C, 1), z(chunk, S, C)
        self.m1, self.m2 = z(S, C, N), z(S, C, N)
        self.Ws = self.Win[:, None, :, 1].clone()
        self.reset()
        self.graph = None
        if dev.type == "cuda":
            with torch.no_grad():
                self._loop()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self._loop()
            self.reset()

    def reset(self):
        self.x.copy_(self.s0[:, None]), self.y.zero_(), self.m1.zero_(), self.m2.zero_()

    def set_cue(self, cue):
        """cue: [C] or [S, C]"""
        cue = torch.as_tensor(np.asarray(cue, float), device=self.dev, dtype=self.x.dtype).expand(self.S, self.C)
        self.drv.copy_(self.b[:, None] + cue[..., None] * self.Win[:, None, :, 0])

    def _loop(self):
        x, y, a = self.x, self.y, self.a
        for k in range(self.K):
            d = self.drv + self.stim[k] * self.Ws
            if self.horn:
                c = self.c
                h = torch.baddbmm(d, x * c["w"] if self.arm == "HORN-pos" else y, self.WT) if self.arm != "HORN-norec" else d
                if self.arm == "HORN-v":
                    h = h + self.v[:, None] * x
                y.mul_(1 - c["g2"]).add_(c["alpha"] * torch.tanh(h)).sub_(c["w2"] * x)
                x.add_(y)
                r = x
            else:
                x.copy_(torch.baddbmm(a * d, self.act(x), self.WT).add_(x, alpha=1 - a))
                r = self.act(x)
            torch.add(torch.bmm(r, self.out[..., None])[..., 0], self.bout[:, None], out=self.o[k])
            if self.stats:
                self.m1.add_(x)
                self.m2.addcmul_(x, x)

    @torch.no_grad()
    def run(self, T, stim=None, keep_from=0):
        """Advance T ms (a multiple of the chunk). stim: [T, C] pulses. Returns the output [T - keep_from, S, C], float32, CPU."""
        n = int(round(T / self.K))
        out = torch.empty((n * self.K - keep_from, self.S, self.C), dtype=torch.float32)
        s = None if stim is None else torch.as_tensor(np.asarray(stim, float), device=self.dev, dtype=self.x.dtype)
        self.stim.zero_()
        for i in range(n):
            if s is not None:
                self.stim[:, 0, :, 0] = s[i * self.K:(i + 1) * self.K]
            self.graph.replay() if self.graph is not None else self._loop()
            j = i * self.K - keep_from
            if j >= 0:
                out[j:j + self.K] = self.o
        self.stim.zero_()
        return out.numpy()

    # -- fixed points ------------------------------------------------------------------------------
    def _drive(self, s, cue):
        return self.b[s] + cue * self.Win[s, :, 0]

    def _xc(self, s):
        """Matrix through which position enters tanh (HORN)."""
        V = torch.diag(self.v[s])
        return V + self.W[s] * self.c["w"][s, 0] if self.arm == "HORN-pos" else V

    @torch.no_grad()
    def newton(self, s, cue, x, iters=60):
        """Fixed point of network s near x, or None."""
        d, I = self._drive(s, cue), torch.eye(self.N, device=self.dev, dtype=self.x.dtype)
        for _ in range(iters):
            if self.horn:
                w2, al, X = self.c["w2"][s, 0], self.c["alpha"][s, 0], self._xc(s)
                h = X @ x + d
                f = al * torch.tanh(h) / w2 - x
                J = (al * (1 - torch.tanh(h)**2) / w2)[:, None] * X - I
            else:
                f = self.W[s] @ self.act(x) + d - x
                J = self.W[s] * self.dact(x) - I
            dx, info = torch.linalg.solve_ex(J, -f)
            if info != 0 or not torch.isfinite(dx).all():
                return None
            x = x + dx
            if dx.abs().max() < 1e-10 * (1 + x.abs().max()):
                return x
        return None

    @torch.no_grad()
    def multipliers(self, s, cue, x):
        """Eigenvalues of the one-step map at a fixed point, full state (position and velocity for HORN). Stable if all |.| < 1."""
        I = torch.eye(self.N, device=self.dev, dtype=self.x.dtype)
        if self.horn:
            w2, al, X = self.c["w2"][s, 0], self.c["alpha"][s, 0], self._xc(s)
            D = (al * (1 - torch.tanh(X @ x + self._drive(s, cue))**2))[:, None]
            P = D * X - torch.diag(w2)
            A = (1 - self.c["g2"][s, 0]) * I + (D * self.W[s] if self.arm != "HORN-pos" else 0)
            M = torch.cat([torch.cat([I + P, A], 1), torch.cat([P, A], 1)], 0)
        else:
            M = (1 - self.a) * I + self.a * self.W[s] * self.dact(x)
        return torch.linalg.eigvals(M).cpu().numpy()


# -- rhythm ----------------------------------------------------------------------------------------
@njit
def _cycles(o):
    """Schmitt-triggered cycles. Returns count, crossing-based and peak-based mean period, CV of the intervals."""
    lo, hi = o.min(), o.max()
    mid, band = 0.5 * (lo + hi), 0.1 * (hi - lo)
    armed, cand, pk, pi = False, -1.0, -np.inf, 0
    tc, tp = [0.0][:0], [0.0][:0]
    for i in range(1, len(o)):
        if o[i] < mid - band:
            if not armed and len(tc) > 0:
                tp.append(pi + 0.0)
            armed, cand = True, -1.0
        if armed and o[i - 1] < mid <= o[i]:
            cand = i - 1 + (mid - o[i - 1]) / (o[i] - o[i - 1])
        if armed and o[i] > mid + band and cand >= 0:
            tc.append(cand)
            armed, pk = False, -np.inf
        if not armed and o[i] > pk:
            pk, pi = o[i], i
    for j in range(len(tp)):                       # parabolic refinement of the maxima
        i = int(tp[j])
        if 0 < i < len(o) - 1:
            q = o[i - 1] - 2 * o[i] + o[i + 1]
            if q < 0:
                tp[j] = i + 0.5 * (o[i - 1] - o[i + 1]) / q
    n = len(tc)
    if n < 3 or len(tp) < 3:
        return n, np.nan, np.nan, np.nan
    d = np.diff(np.array(tc))
    return n, d.mean(), (tp[-1] - tp[0]) / (len(tp) - 1), d.std() / d.mean()


def rhythm(o, min_amp=0.02):
    """One noise-free trace after settling: dict(osc, period, period2, cv, amp)."""
    o = np.asarray(o, np.float64)
    h = len(o) // 2
    if not np.isfinite(o).all():
        return dict(osc=False, period=np.nan, period2=np.nan, cv=np.nan, amp=np.nan)
    early, late = np.ptp(o[:h]), np.ptp(o[h:])
    n, p1, p2, cv = _cycles(o) if late >= min_amp else (0, np.nan, np.nan, np.nan)
    osc = bool(n >= 3 and late >= 0.9 * early and cv < 0.05)
    return dict(osc=osc, period=p1 if osc else np.nan, period2=p2 if osc else np.nan, cv=cv, amp=float(late))
