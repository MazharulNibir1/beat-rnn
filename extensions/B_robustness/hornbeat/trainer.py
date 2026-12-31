"""Training shared by every arm: the reproduction's task, noise, validation set and Adam recipe, with per-network settings."""
import json
import math
import time
from pathlib import Path

import torch
from beatrnn.model import BatchedRNN, ModelConfig, add_input_noise, init_params
from beatrnn.task import TaskConfig, make_batch, random_conditions
from beatrnn.train import atomic_save, validation_set

from . import models


def build(arm, N, seeds, hp, B, T, device):
    if arm == "EI-RNN":
        P = [init_params(ModelConfig(N=N, rho0=h["rho0"]), [s], device) for s, h in zip(seeds, hp)]
        return {k: torch.cat([q[k] for q in P]) for k in P[0]}, {}, BatchedRNN(ModelConfig(N=N), len(seeds), B, T, device)
    p, F = models.init(arm, N, seeds, hp, device)
    return p, F, models.Net(arm, N, len(seeds), B, T, device, F)


def bc(s, v):
    return s.view(-1, *([1] * (v.dim() - 1)))


class Adam:
    """As beatrnn.train.Optimizer('adam'), but with one learning rate and clipping norm per network."""

    def __init__(self, p, lr, clip):
        self.lr, self.clip, self.k = lr, clip, 0
        self.m, self.v = ({k: torch.zeros_like(q) for k, q in p.items()} for _ in range(2))

    @torch.no_grad()
    def step(self, p, g):
        n = torch.sqrt(sum((v**2).flatten(1).sum(1) if v.dim() > 1 else v**2 for v in g.values()))
        bad = ~torch.isfinite(n) | (n > 1e10)
        c = torch.where(n > self.clip, self.clip / n, torch.ones_like(n))
        self.k += 1
        for k in p:
            gk = torch.where(bc(bad, g[k]), torch.zeros_like(g[k]), g[k] * bc(c, g[k]))
            if k == "Wrec":
                gk = torch.where(bc(bad, gk), 0.02 * p[k], gk)
            self.m[k].lerp_(gk, 0.1)
            self.v[k].lerp_(gk**2, 0.001)
            p[k] -= bc(self.lr, gk) * (self.m[k] / (1 - 0.9**self.k)) / ((self.v[k] / (1 - 0.999**self.k)).sqrt() + 1e-8)
        return bad


def train(cfg, out, device="cuda", log=print, stop_at=None):
    """cfg: arm, N, seeds, hp (list, one per seed), iters, batch, check_every, target_rmse, val_seed. Resumable.

    stop_at: epoch seconds after which training stops at the next check and returns False.
    """
    torch.backends.cuda.matmul.allow_tf32 = True        # as in the reproduction; analysis uses full precision
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    arm, N, seeds, hp, B = cfg["arm"], cfg["N"], cfg["seeds"], cfg["hp"], cfg["batch"]
    tcfg, ncfg = TaskConfig(**cfg.get("task", {})), ModelConfig()
    T, S = int(round((tcfg.onset_max + tcfg.total_ms) / tcfg.dt)), len(seeds)
    p, F, net = build(arm, N, seeds, hp, B, T, device)
    lam = hp[0].get("lambda_omega", 0.0)
    assert all(h.get("lambda_omega", 0.0) == lam for h in hp)
    vec = lambda k: torch.tensor([float(h[k]) for h in hp], device=device)
    opt = Adam(p, vec("lr"), vec("clip"))
    gen = torch.Generator(device=device).manual_seed(10_000 + seeds[0])
    val = validation_set(tcfg, ncfg, S, B, cfg["val_seed"], device)
    inf = torch.full((S,), math.inf, device=device)
    st = {"p": p, "init": {k: v.clone() for k, v in p.items()}, "best": {k: v.clone() for k, v in p.items()},
          "matched": {k: torch.full_like(v, math.nan) for k, v in p.items()}, "best_rmse": inf.clone(),
          "matched_at": torch.full((S,), -1, device=device), "n_bad": torch.zeros(S, device=device)}
    hist, start, t0 = [], 0, time.time()
    if (out / "resume.pt").exists():
        q = torch.load(out / "resume.pt", map_location=device, weights_only=True)
        if q["cfg"] == cfg:
            st = q["st"]
            p, hist, start, opt.k, opt.m, opt.v = st["p"], q["hist"], q["it"], q["k"], q["m"], q["v"]
            gen.set_state(q["rng"].cpu())
            t0 -= hist[-1]["wall_s"]
            log(f"resuming at update {start}")
    for it in range(start, cfg["iters"] + 1):
        if (it % cfg["check_every"] == 0 or it == cfg["iters"]) and not (start and it == start):
            o = net.forward(p, val[0], torch.Generator(device=device).manual_seed(777))
            e = torch.sqrt((((o - val[1]) * val[2])**2).sum((0, 2)) / val[2].sum((0, 2)))
            e = torch.where(torch.isfinite(e), e, inf)
            up, hit = e < st["best_rmse"], (e <= cfg["target_rmse"]) & (st["matched_at"] < 0)
            for k in p:
                st["best"][k] = torch.where(bc(up, p[k]), p[k], st["best"][k])
                st["matched"][k] = torch.where(bc(hit, p[k]), p[k], st["matched"][k])
            st["best_rmse"] = torch.minimum(st["best_rmse"], e)
            st["matched_at"] = torch.where(hit, it, st["matched_at"])
            hist.append({"iter": it, "wall_s": round(time.time() - t0, 1), "val_rmse": e.tolist()})
            if it % (4 * cfg["check_every"]) == 0 or it == cfg["iters"]:
                log(f"{arm} update {it} {hist[-1]['wall_s']:.0f}s RMSE " + " ".join(f"{q:.3f}" for q in e.tolist()))
            atomic_save({"cfg": cfg, "it": it, "st": st, "hist": hist, "k": opt.k, "m": opt.m, "v": opt.v,
                         "rng": gen.get_state()}, out / "resume.pt")
            if stop_at and time.time() > stop_at:
                log("time limit reached; checkpoint kept")
                return False
        if it == cfg["iters"]:
            break
        f, on = random_conditions(tcfg, (S, B), gen, device)
        u, y, m = make_batch(tcfg, f, on)
        o = net.forward(p, add_input_noise(ncfg, u, gen), gen)
        _, g, _ = net.loss_and_grads(p, o, y, m, lam)
        st["n_bad"] += opt.step(p, g)
    atomic_save({"cfg": cfg, "F": F, **{k: st[k] for k in ("init", "best", "matched", "matched_at", "best_rmse")}}, out / "checkpoint.pt")
    fin = lambda v: [q if math.isfinite(q) else None for q in v]
    (out / "train_log.json").write_text(json.dumps({"cfg": cfg, "history": [dict(h, val_rmse=fin(h["val_rmse"])) for h in hist],
        "best_rmse": fin(st["best_rmse"].tolist()), "matched_at": st["matched_at"].tolist(), "exploded_steps": st["n_bad"].tolist()}, indent=1))
    torch.backends.cuda.matmul.allow_tf32 = False
    (out / "resume.pt").unlink(missing_ok=True)
    return True


def load(path, which, device="cuda", dtype=torch.float64):
    """Trained networks of one arm. 'matched' leaves out seeds that never reached the target RMSE."""
    ck = torch.load(path, map_location=device, weights_only=True)
    ok = [i for i, a in enumerate(ck["matched_at"].tolist()) if which != "matched" or a >= 0]
    p = {k: v[ok].to(dtype) for k, v in ck[which].items()}
    if ok and not all(torch.isfinite(v).all() for v in p.values()):
        raise ValueError("non-finite weights")
    return p, {k: v[ok].to(dtype) for k, v in ck["F"].items()}, ck["cfg"], [ck["cfg"]["seeds"][i] for i in ok]
