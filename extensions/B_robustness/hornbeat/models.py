"""HORN variants and a tanh-RNN with a batched, hand-written backward pass (same interface as beatrnn.model.BatchedRNN).

HORN, per unit i, 1 ms steps (Effenberger et al. 2025, Methods):
    h  = (W z + v x) / sqrt(n) + Win u + b          z = y (velocity coupling)  or  z = omega x (position coupling)
    y' = y + alpha tanh(h) - 2 gamma y - omega^2 x + noise
    x' = x + y'
    o  = sum_i Wout_i q_i + bout,   q_i = omega_i x_i * 2 gamma / alpha
q is x in units of the unit's own resonant amplitude. It is a fixed rescaling that only conditions the readout
(raw x differs by orders of magnitude between slow and fast units). v is trained as vt = v / v_c, v_c = sqrt(n) omega^2 / alpha.
State noise on y has a passive standard deviation of about 1% of the resonant velocity amplitude alpha / (2 gamma).

tanh-RNN: x' = (1-a) x + a (W tanh(x) + Win u + b) + noise,  o = Wout tanh(x') + bout, a = dt / tau = 0.1.
Every tensor has a leading network axis S; alpha and gamma may differ between networks (tuning).
"""
import math

import torch

HORN_ARMS = ("HORN", "HORN-v", "HORN-pos", "HORN-norec", "HORN-1freq")
ARMS = ("EI-RNN", "tanh-RNN") + HORN_ARMS


def param_names(arm):
    if arm == "EI-RNN":
        return ("Win", "Wrec", "Wout", "brec", "bout", "x0")
    if arm == "tanh-RNN":
        return ("Win", "W", "Wout", "b", "bout", "x0")
    return ("Win", "Wout", "b", "bout") + (() if arm == "HORN-norec" else ("W",)) + (("vt",) if arm == "HORN-v" else ())


def init(arm, N, seeds, hp, device):
    """Trainable parameters and fixed constants. hp: list of dicts, one per network."""
    P = {k: [] for k in param_names(arm)}
    F = {"omega": [], "alpha": [], "gamma": []}
    for s, h in zip(seeds, hp):
        g = torch.Generator().manual_seed(int(s))
        U = lambda *shape: 2 * torch.rand(*shape, generator=g) - 1
        if arm == "tanh-RNN":
            P["Win"].append(0.1 * torch.rand(N, 2, generator=g))
            P["W"].append(h["rho0"] / math.sqrt(N) * torch.randn(N, N, generator=g))
            P["Wout"].append(0.1 * U(N))
            P["b"].append(torch.zeros(N))
            P["x0"].append(torch.full((N,), 0.1))
        else:                                   # ranges of torch.nn.Linear, as in the authors' code
            P["Win"].append(U(N, 2) / math.sqrt(2))
            P["b"].append(U(N) / math.sqrt(2) + U(N) / math.sqrt(N))
            P["Wout"].append(U(N) / math.sqrt(N))
            if "W" in P:
                P["W"].append(U(N, N) / math.sqrt(N))
            if "vt" in P:
                P["vt"].append(2 * torch.rand(N, generator=g))
            f = torch.full((N,), 4.0) if arm == "HORN-1freq" else 2 ** (4 * torch.rand(N, generator=g))   # 1-16 Hz
            F["omega"].append(2 * math.pi * f / 1000)
            F["alpha"].append(torch.tensor(float(h["alpha"])))
            F["gamma"].append(torch.tensor(float(h["gamma"])))
        P["bout"].append(torch.zeros(()))
    st = lambda d: {k: torch.stack(v).to(device) for k, v in d.items() if v}
    return st(P), st(F)


def constants(F):
    """Broadcastable [S, 1, N] or [S, 1, 1] constants of the HORN update."""
    a, g, w = F["alpha"][:, None, None], F["gamma"][:, None, None], F["omega"][:, None]
    return {"alpha": a, "g2": 2 * g, "w2": w**2, "w": w, "qs": w * 2 * g / a, "vc_rn": w**2 / a,
            "noise": 0.01 * a / g.sqrt()}


class Net:
    """S networks x B trials x T steps. Memory is allocated once; the time loops are replayed as CUDA graphs."""

    def __init__(self, arm, N, S, B, T, device, F=None, a=0.1, sigma_rec=0.01, use_graph=True, dtype=torch.float32):
        self.arm, self.N, self.S, self.B, self.T, self.device = arm, N, S, B, T, torch.device(device)
        self.horn, self.a, self.sigma = arm in HORN_ARMS, a, sigma_rec
        z = lambda *s: torch.zeros(s, device=device, dtype=dtype)
        self.x, self.drive = z(T + 1, S, B, N), z(T, S, B, N)
        self.lx, self.go = z(T + 1, S, B, N), z(T, S, B, N)
        self.WT, self.WB = z(S, N, N), z(S, N, N)
        if self.horn:
            self.y, self.ly, self.eps = z(T + 1, S, B, N), z(S, B, N), z(T, S, B, N)
            self.f, self.G = z(T, S, B, N), z(T, S, B, N)
            self.c, self.v, self.z = constants(F), z(S, 1, N), z(S, B, N)
        else:
            self.r = z(T + 1, S, B, N)
        self.graph = use_graph and self.device.type == "cuda"
        self._f, self._b = self._capture(self._forward_loop), self._capture(self._backward_loop)

    def _capture(self, fn):
        if not self.graph:
            return fn
        with torch.no_grad():
            fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
        return g.replay

    # -- time loops ------------------------------------------------------------------------------
    def _forward_loop(self):
        if not self.horn:
            for t in range(self.T):
                torch.baddbmm(self.drive[t], self.r[t], self.WT, out=self.x[t + 1])
                self.x[t + 1].add_(self.x[t], alpha=1 - self.a)
                torch.tanh(self.x[t + 1], out=self.r[t + 1])
            return
        c = self.c
        for t in range(self.T):
            x, y, f, y1 = self.x[t], self.y[t], self.f[t], self.y[t + 1]
            if self.arm == "HORN-norec":
                f.copy_(self.drive[t])
            else:
                src = torch.mul(x, c["w"], out=self.z) if self.arm == "HORN-pos" else y
                torch.baddbmm(self.drive[t], src, self.WT, out=f)
            if self.arm == "HORN-v":
                f.addcmul_(self.v, x)
            f.tanh_()
            torch.mul(y, 1 - c["g2"], out=y1)
            y1.addcmul_(c["alpha"], f).addcmul_(c["w2"], x, value=-1).add_(self.eps[t])
            torch.add(x, y1, out=self.x[t + 1])

    def _backward_loop(self):
        T = self.T
        if not self.horn:                                   # lx[t] = dL/dx_t
            self.lx[T].copy_(self.go[T - 1]).mul_(1 - self.r[T]**2)
            for t in range(T - 1, -1, -1):
                nxt, cur = self.lx[t + 1], self.lx[t]
                torch.bmm(nxt, self.WB, out=cur)
                if t > 0:
                    cur.add_(self.go[t - 1])
                cur.mul_(1 - self.r[t]**2).add_(nxt, alpha=1 - self.a)
            return
        c = self.c
        self.lx[T].copy_(self.go[T - 1])
        self.ly.zero_()
        for t in range(T - 1, -1, -1):
            mu, g, cur = self.ly.add_(self.lx[t + 1]), self.G[t], self.lx[t]     # mu = dL/dy_{t+1}, all paths
            torch.mul(self.f[t], self.f[t], out=g).neg_().add_(1).mul_(mu).mul_(c["alpha"])   # dL/dh_t
            torch.mul(mu, c["w2"], out=cur).neg_().add_(self.lx[t + 1])
            if self.arm == "HORN-v":
                cur.addcmul_(self.v, g)
            if t > 0:
                cur.add_(self.go[t - 1])
            mu.mul_(1 - c["g2"])
            if self.arm != "HORN-norec":
                torch.bmm(g, self.WB, out=self.z)
                if self.arm == "HORN-pos":
                    cur.addcmul_(self.z, c["w"])
                else:
                    mu.add_(self.z)

    # -- interface ---------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, p, u, gen=None, noise=True):
        rn = 1 / math.sqrt(self.N)
        k = 1.0 if self.horn else self.a
        torch.matmul(u, (k * p["Win"]).transpose(1, 2), out=self.drive)
        self.drive += k * p["b"][:, None]
        self.u, sig = u, self.sigma if noise else 0.0
        if self.horn:
            if "W" in p:
                self.WT.copy_(rn * p["W"].transpose(1, 2))
                self.WB.copy_(rn * p["W"])
            if "vt" in p:
                self.v.copy_(p["vt"][:, None] * self.c["vc_rn"])       # v / sqrt(n) = vt * omega^2 / alpha
            self.x[0].zero_(), self.y[0].zero_()
            if sig:
                self.eps.normal_(generator=gen).mul_(self.c["noise"] * sig / 0.01)
            else:
                self.eps.zero_()
            self._f()
            return torch.einsum("tsbn,sn->tsb", self.x[1:], p["Wout"] * self.c["qs"][:, 0]) + p["bout"][:, None]
        if sig:
            self.lx[1:].normal_(generator=gen)                          # reuse the adjoint buffer for the noise
            self.drive.add_(self.lx[1:], alpha=math.sqrt(2 * k) * sig)
        self.WT.copy_(k * p["W"].transpose(1, 2))
        self.WB.copy_(k * p["W"])
        self.x[0] = p["x0"][:, None]
        self.r[0] = torch.tanh(self.x[0])
        self._f()
        return torch.einsum("tsbn,sn->tsb", self.r[1:], p["Wout"]) + p["bout"][:, None]

    @torch.no_grad()
    def loss_and_grads(self, p, o, target, mask, lam_omega=0.0):
        S, B, T, N = self.S, self.B, self.T, self.N
        norm = mask.sum((0, 2))
        err = (o - target) * mask
        loss = (err**2).sum((0, 2)) / norm
        g_o = 2 * err / norm[:, None]
        flat = lambda q: q.transpose(0, 1).reshape(S, T * B, -1)
        if self.horn:
            self.go.copy_(g_o[..., None] * (p["Wout"] * self.c["qs"][:, 0])[:, None])
            self._b()
            G = flat(self.G)
            g = {"Wout": torch.einsum("tsb,tsbn->sn", g_o, self.x[1:]) * self.c["qs"][:, 0]}
            if "W" in p:
                src = self.x[:-1] * self.c["w"] if self.arm == "HORN-pos" else self.y[:-1]
                g["W"] = torch.bmm(G.transpose(1, 2), flat(src)) / math.sqrt(N)
            if "vt" in p:
                g["vt"] = torch.einsum("tsbn,tsbn->sn", self.G, self.x[:-1]) * self.c["vc_rn"][:, 0]
        else:
            self.go.copy_(g_o[..., None] * p["Wout"][:, None])
            self._b()
            G = self.a * flat(self.lx[1:])
            g = {"Wout": torch.einsum("tsb,tsbn->sn", g_o, self.r[1:]), "x0": self.lx[0].sum(1),
                 "W": torch.bmm(G.transpose(1, 2), flat(self.r[:-1]))}
        g["Win"] = torch.bmm(G.transpose(1, 2), flat(self.u))
        g["b"], g["bout"] = G.sum(1), g_o.sum((0, 2))
        return loss, g, None
