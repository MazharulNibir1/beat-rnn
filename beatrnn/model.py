"""Excitatory-inhibitory rate RNN (paper Eqs 5-7) with a batched, hand-written backward pass.

    tau x' = -x + W r + Win u + b + sqrt(2 tau sigma^2) xi,   r = max(0, x),   o = Wout r + bout

Every tensor has a leading seed axis S, so several independently initialised networks train side by side.

Parameterisation follows pycog (Song, Yang & Wang 2016), the library the paper used: the trained matrix `Wrec`
is multiplied by a fixed connectivity mask, rectified, and then given the sign of its presynaptic unit:
    W = relu(mask * Wrec) * ei           (Dale's law, zero diagonal)
    Win, Wout: relu(.), and Wout also takes the presynaptic sign.
Convention: W[i, j] is the weight from unit j to unit i.
"""
import math
from dataclasses import dataclass

import torch

PARAMS = ("Win", "Wrec", "Wout", "brec", "bout", "x0")


@dataclass
class ModelConfig:
    N: int = 500
    frac_exc: float = 0.8
    tau: float = 10.0           # ms
    dt: float = 1.0             # ms
    sigma_in: float = 0.01
    sigma_rec: float = 0.01
    rho0: float = 1.5           # initial spectral radius (pycog default)
    x0: float = 0.1             # initial state, trained (pycog default)

    @property
    def alpha(self):
        return self.dt / self.tau

    @property
    def n_exc(self):
        return int(round(self.N * self.frac_exc))


def ei_signs(cfg, device="cpu"):
    s = torch.ones(cfg.N, device=device)
    s[cfg.n_exc:] = -1
    return s


def connectivity_mask(cfg, device="cpu"):
    """pycog default for E/I networks: all-to-all, no self-connections, I scaled so each row is
    mean-balanced, rows normalised to unit length."""
    N, ne = cfg.N, cfg.n_exc
    C = torch.ones(N, N, dtype=torch.float64)
    C.fill_diagonal_(0)
    C[:, ne:] *= C[:, :ne].sum(1, keepdim=True) / C[:, ne:].sum(1, keepdim=True)
    C /= C.norm(dim=1, keepdim=True)
    return C.float().to(device)


def init_params(cfg, seeds, device):
    """pycog default initialisation, one independent draw per seed."""
    mask = connectivity_mask(cfg)
    ei = ei_signs(cfg)
    out = {k: [] for k in PARAMS}
    for s in seeds:
        g = torch.Generator().manual_seed(int(s))
        N = cfg.N
        out["Win"].append(0.1 * torch.rand(N, 2, generator=g))
        out["Wout"].append(0.1 * torch.rand(N, generator=g))
        # Gamma(shape 2, mean 0.1*mask) = sum of two exponentials
        e = -torch.log1p(-torch.rand(2, N, N, generator=g, dtype=torch.float64)).sum(0)
        W = (0.05 * mask * e).float()
        rho = torch.linalg.eigvals((mask * W * ei).to(device)).abs().max().cpu()
        out["Wrec"].append(W * cfg.rho0 / rho)
        out["brec"].append(torch.zeros(N))
        out["bout"].append(torch.zeros(()))
        out["x0"].append(torch.full((N,), cfg.x0))
    return {k: torch.stack(v).to(device) for k, v in out.items()}


def effective(p, mask, ei):
    """Constrained weights actually used by the dynamics."""
    return {"Win": p["Win"].clamp_min(0), "W": (mask * p["Wrec"]).clamp_min(0) * ei,
            "Wout": p["Wout"].clamp_min(0) * ei, "brec": p["brec"], "bout": p["bout"], "x0": p["x0"]}


def add_input_noise(cfg, u, gen):
    """u = max(0, I + sqrt(2 tau / dt) sigma_in N(0,1)).

    Multiplied by alpha in the Euler step this gives alpha*I + sqrt(2 alpha sigma_in^2) N, our reading of the
    paper's input equation (and pycog's implementation). Used for non-negative inputs only.
    """
    s = math.sqrt(2 * cfg.tau / cfg.dt) * cfg.sigma_in
    return (u + s * torch.randn(u.shape, generator=gen, device=u.device)).clamp_min(0)


class BatchedRNN:
    """Forward and backward passes for S networks x B trials x T steps with preallocated memory.

    On CUDA the two time loops are recorded once as CUDA graphs and replayed, which removes the
    per-step Python cost. The gradient is checked against torch.autograd in tests/test_model.py.
    """

    def __init__(self, cfg, S, B, T, device, use_graph=True, train=True):
        self.cfg, self.S, self.B, self.T, self.device = cfg, S, B, T, torch.device(device)
        self.mask, self.ei = connectivity_mask(cfg, device), ei_signs(cfg, device)
        z = lambda *s: torch.zeros(s, device=device)
        N = cfg.N
        self.x, self.r = z(T + 1, S, B, N), z(T + 1, S, B, N)
        self.drive = z(T, S, B, N)          # alpha * (input + bias) + noise
        self.WT = z(S, N, N)                # alpha * W transposed
        self.train_mode = train
        if train:
            self.lam = z(T + 1, S, B, N)    # dL/dx_t
            self.go = z(T, S, B, N)         # dL/dr_t through the readout
            self.aW = z(S, N, N)            # alpha * W
        self.graph = use_graph and self.device.type == "cuda"
        self._fwd = self._capture(self._loop_forward)
        self._bwd = self._capture(self._loop_backward) if train else None

    def _capture(self, fn):
        if not self.graph:
            return fn
        fn()                                 # warm-up outside capture
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            fn()
        return g.replay

    def _loop_forward(self):
        a = self.cfg.alpha
        for t in range(self.T):
            torch.baddbmm(self.drive[t], self.r[t], self.WT, out=self.x[t + 1])
            self.x[t + 1].add_(self.x[t], alpha=1 - a)
            torch.clamp_min(self.x[t + 1], 0, out=self.r[t + 1])

    def _loop_backward(self):
        a, T = self.cfg.alpha, self.T
        self.lam[T].copy_(self.go[T - 1]).mul_(self.r[T] > 0)
        for t in range(T - 1, -1, -1):
            nxt, cur = self.lam[t + 1], self.lam[t]
            torch.bmm(nxt, self.aW, out=cur)
            if t > 0:
                cur.add_(self.go[t - 1])     # o_t is read from r_t for t = 1..T
            cur.mul_(self.r[t] > 0).add_(nxt, alpha=1 - a)

    @torch.no_grad()
    def forward(self, p, u, gen=None, sigma_rec=None):
        """u: [T, S, B, 2] inputs, noise already added. Returns outputs [T, S, B]."""
        cfg, w = self.cfg, effective(p, self.mask, self.ei)
        self.w = w
        a = cfg.alpha
        sr = cfg.sigma_rec if sigma_rec is None else sigma_rec
        torch.matmul(u, (a * w["Win"]).transpose(1, 2), out=self.drive)
        self.drive += a * w["brec"][:, None]
        if sr > 0:
            self.drive.add_(torch.randn(self.drive.shape, generator=gen, device=self.device),
                            alpha=math.sqrt(2 * a) * sr)
        self.WT.copy_(a * w["W"].transpose(1, 2))
        self.x[0] = w["x0"][:, None]
        self.r[0] = self.x[0].clamp_min(0)
        self._fwd()
        self.u = u
        return torch.einsum("tsbn,sn->tsb", self.r[1:], w["Wout"]) + w["bout"][:, None]

    @torch.no_grad()
    def loss_and_grads(self, p, o, target, mask, lam_omega=0.0, bound=1e-20):
        """Per-seed masked MSE, its gradient w.r.t. the raw parameters, and pycog's regulariser.

        Omega (Pascanu et al. 2013, as used by Song et al.) penalises backpropagated gradients that shrink or
        grow from one step to the next: mean over steps of (|dL/dx_{t+1} dx_{t+1}/dx_t|^2/|dL/dx_{t+1}|^2 - 1)^2.
        As there, only its immediate derivative with respect to W is used.
        """
        w, a, (S, B, T) = self.w, self.cfg.alpha, (self.S, self.B, self.T)
        N = self.cfg.N
        norm = mask.sum((0, 2))                                     # per seed
        err = (o - target) * mask
        loss = (err**2).sum((0, 2)) / norm
        g_o = 2 * err / norm[:, None]
        self.go.copy_(g_o[..., None] * w["Wout"][:, None])
        self.aW.copy_(a * w["W"])
        self._bwd()
        flat = lambda q: q.transpose(0, 1).reshape(S, T * B, -1)
        L1, R0 = flat(self.lam[1:]), flat(self.r[:-1])
        gW = a * torch.bmm(L1.transpose(1, 2), R0)
        omega = torch.zeros(S, device=self.device)
        if lam_omega:
            act = (R0 > 0).float()
            v = (1 - a) * L1 + torch.bmm(L1, self.aW) * act
            den = (L1**2).sum(-1)
            ok = den >= bound
            ratio = torch.where(ok, (v**2).sum(-1) / den.clamp_min(bound), torch.ones_like(den))
            n_ok = ok.sum(1).clamp_min(1)
            omega = ((ratio - 1)**2).sum(1) / n_ok
            coef = torch.where(ok, 4 * a * (ratio - 1) / den.clamp_min(bound), torch.zeros_like(den)) / n_ok[:, None]
            gW += lam_omega * torch.bmm((coef[..., None] * L1).transpose(1, 2), v * act)
        U = flat(self.u)
        # chain rule through mask, rectification and sign
        g = {"Win": a * torch.bmm(L1.transpose(1, 2), U) * (p["Win"] > 0),
             "Wrec": gW * self.ei * self.mask * (p["Wrec"] * self.mask > 0),
             "Wout": torch.einsum("tsb,tsbn->sn", g_o, self.r[1:]) * self.ei * (p["Wout"] > 0),
             "brec": a * L1.sum(1), "bout": g_o.sum((0, 2)), "x0": self.lam[0].sum(1)}
        return loss, g, omega
