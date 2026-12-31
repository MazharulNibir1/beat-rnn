"""Training loop: clipped SGD with pycog defaults (paper), or Adam (our documented deviation)."""
import json
import math
import time
from pathlib import Path

import torch

from .model import PARAMS, BatchedRNN, ModelConfig, add_input_noise, init_params
from .task import TaskConfig, make_batch, random_conditions


def grad_norm(g):
    return torch.sqrt(sum((v**2).flatten(1).sum(1) if v.dim() > 1 else v**2 for v in g.values()))


def _bc(s, v):
    """Broadcast a per-seed scalar over a parameter tensor."""
    return s.view(-1, *([1] * (v.dim() - 1)))


class Optimizer:
    """SGD or Adam with one independent state per seed; the gradient norm is clipped per seed."""

    def __init__(self, p, kind, lr, max_norm):
        self.kind, self.lr, self.max_norm, self.k = kind, lr, max_norm, 0
        if kind == "adam":
            self.m = {k: torch.zeros_like(v) for k, v in p.items()}
            self.v = {k: torch.zeros_like(v) for k, v in p.items()}
        elif kind != "sgd":
            raise ValueError(kind)

    @torch.no_grad()
    def step(self, p, g):
        n = grad_norm(g)
        bad = ~torch.isfinite(n) | (n > 1e10)
        c = torch.where(n > self.max_norm, self.max_norm / n, torch.ones_like(n))
        self.k += 1
        lr = self.lr
        for k in PARAMS:
            gk = torch.where(_bc(bad, g[k]), torch.zeros_like(g[k]), g[k] * _bc(c, g[k]))
            if k == "Wrec":                  # pycog safeguard: shrink Wrec after an exploded gradient
                gk = torch.where(_bc(bad, gk), 0.02 * p[k], gk)
            if self.kind == "sgd":
                p[k] -= lr * gk
            else:
                self.m[k].lerp_(gk, 0.1)
                self.v[k].lerp_(gk**2, 0.001)
                mh, vh = self.m[k] / (1 - 0.9**self.k), self.v[k] / (1 - 0.999**self.k)
                p[k] -= lr * mh / (vh.sqrt() + 1e-8)
        return n, bad


def validation_set(tcfg, mcfg, S, B, seed, device):
    """Fixed validation trials: all tempi equally often, random onsets, shared across seeds."""
    gen = torch.Generator(device=device).manual_seed(seed)
    f = torch.tensor(tcfg.freqs, device=device, dtype=torch.float32).repeat(B // len(tcfg.freqs) + 1)[:B]
    on = torch.floor(torch.rand(B, generator=gen, device=device) * tcfg.onset_max / tcfg.dt) * tcfg.dt
    u, y, m = make_batch(tcfg, f, on)
    u = add_input_noise(mcfg, u, gen)
    ex = lambda q: q.unsqueeze(1).expand(q.shape[0], S, *q.shape[1:])
    return ex(u), ex(y), ex(m)


def atomic_save(obj, path):
    """Write then rename, so an interrupted run never leaves a half-written checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg, out_dir, device="cuda", log=print):
    """cfg: dict with keys seeds, optimizer, lr, iters, batch, ... (see configs/). Saves checkpoints and a log.

    An interrupted run continues from its last validation check when called again with the same cfg.
    Per seed, keeps `matched` (first validation RMSE <= target_rmse, the error the paper reports) and `best`.
    """
    # TF32 (10-bit mantissa) matrix products make the batched time loop ~5x faster on the A100. The rounding
    # error (~1e-3 relative) is well below the injected noise. Analysis code always uses full precision.
    torch.backends.cuda.matmul.allow_tf32 = cfg.get("tf32", True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mcfg, tcfg = ModelConfig(**cfg.get("model", {})), TaskConfig(**cfg.get("task", {}))
    seeds, S, B = cfg["seeds"], len(cfg["seeds"]), cfg["batch"]
    T = int(round((tcfg.onset_max + tcfg.total_ms) / tcfg.dt))
    p = init_params(mcfg, seeds, device)
    init = {k: v.clone() for k, v in p.items()}
    net = BatchedRNN(mcfg, S, B, T, device)
    opt = Optimizer(p, cfg["optimizer"], cfg["lr"], cfg["max_grad_norm"])
    gen = torch.Generator(device=device).manual_seed(10_000 + seeds[0])
    val = validation_set(tcfg, mcfg, S, B, cfg.get("val_seed", 22), device)

    best = {k: v.clone() for k, v in p.items()}
    # NaN until a seed reaches the target, so an unreached seed can never pass for a trained network
    matched = {k: torch.full_like(v, math.nan) for k, v in p.items()}
    best_rmse = torch.full((S,), math.inf, device=device)
    matched_at = torch.full((S,), -1, device=device)
    hist, n_bad, t0, start = [], torch.zeros(S, device=device), time.time(), 0
    if (out / "resume.pt").exists():
        q = torch.load(out / "resume.pt", map_location=device, weights_only=True)
        if q["cfg"] == cfg:
            p, best, matched, best_rmse, matched_at, n_bad = (q[k] for k in ("p", "best", "matched", "best_rmse", "matched_at", "n_bad"))
            hist, start, opt.k = q["hist"], q["it"], q["k"]
            if opt.kind == "adam":
                opt.m, opt.v = q["m"], q["v"]
            gen.set_state(q["rng"].cpu())
            t0 -= hist[-1]["wall_s"]
            log(f"resuming at iteration {start}")
    for it in range(start, cfg["iters"] + 1):
        if (it % cfg["check_every"] == 0 or it == cfg["iters"]) and not (start and it == start):
            gv = torch.Generator(device=device).manual_seed(777)
            o = net.forward(p, val[0], gv)
            e = torch.sqrt((((o - val[1]) * val[2])**2).sum((0, 2)) / val[2].sum((0, 2)))
            e = torch.where(torch.isfinite(e), e, torch.full_like(e, math.inf))
            up = e < best_rmse
            hit = (e <= cfg["target_rmse"]) & (matched_at < 0)
            for k in PARAMS:
                best[k] = torch.where(_bc(up, p[k]), p[k], best[k])
                matched[k] = torch.where(_bc(hit, p[k]), p[k], matched[k])
            best_rmse = torch.minimum(best_rmse, e)
            matched_at = torch.where(hit, it, matched_at)
            hist.append({"iter": it, "wall_s": round(time.time() - t0, 1), "val_rmse": e.tolist()})
            log(f"it {it:6d} {hist[-1]['wall_s']:8.1f}s  val RMSE " + " ".join(f"{q:.3f}" for q in e.tolist()))
            atomic_save({"cfg": cfg, "init": init, "best": best, "matched": matched, "last": p,
                         "matched_at": matched_at.cpu(), "best_rmse": best_rmse.cpu()}, out / "checkpoint.pt")
            st = {"cfg": cfg, "it": it, "k": opt.k, "p": p, "best": best, "matched": matched, "best_rmse": best_rmse,
                  "matched_at": matched_at, "n_bad": n_bad, "hist": hist, "rng": gen.get_state()}
            if opt.kind == "adam":
                st.update(m=opt.m, v=opt.v)
            atomic_save(st, out / "resume.pt")
            json.dump({"cfg": cfg, "history": hist, "best_rmse": best_rmse.tolist(),
                       "matched_at": matched_at.tolist(), "exploded_steps": n_bad.tolist()},
                      open(out / "train_log.json", "w"), indent=1)
        if it == cfg["iters"]:
            break
        f, on = random_conditions(tcfg, (S, B), gen, device)
        u, y, m = make_batch(tcfg, f, on)
        o = net.forward(p, add_input_noise(mcfg, u, gen), gen)
        _, g, _ = net.loss_and_grads(p, o, y, m, cfg["lambda_omega"])
        _, bad = opt.step(p, g)
        n_bad += bad
    torch.backends.cuda.matmul.allow_tf32 = False
    (out / "resume.pt").unlink(missing_ok=True)
    return out / "checkpoint.pt"


class TargetNotReached(ValueError):
    pass


def load_networks(path, which="matched", seeds=None):
    """The only supported way to read a checkpoint. Returns (params, info).

    which: 'matched' = weights when validation RMSE first reached the target. Seeds that never reached it
           are left out and listed in info['failed_seeds']; asking for one by name raises TargetNotReached.
           'best' = lowest validation RMSE, whatever that was. 'init' = before training.
    info['seeds'][i] is the seed held in slot i of every returned tensor.
    """
    ck = torch.load(path, map_location="cpu", weights_only=True)
    all_seeds, at = list(ck["cfg"]["seeds"]), ck["matched_at"].tolist()
    reached = {s: a >= 0 for s, a in zip(all_seeds, at)}
    if which not in ("matched", "best", "init"):
        raise ValueError(which)
    if seeds is not None and which == "matched" and not all(reached[s] for s in seeds):
        raise TargetNotReached(f"seeds {[s for s in seeds if not reached[s]]} never reached the target RMSE")
    pick = list(seeds) if seeds is not None else [s for s in all_seeds if which != "matched" or reached[s]]
    idx = [all_seeds.index(s) for s in pick]
    params = {k: v[idx] for k, v in ck[which].items()}
    if any(not torch.isfinite(v).all() for v in params.values()):
        raise ValueError(f"non-finite weights in '{which}' checkpoint of {path}")
    return params, {"seeds": pick, "all_seeds": all_seeds, "which": which, "cfg": ck["cfg"],
                    "failed_seeds": [s for s in all_seeds if not reached[s]],
                    "matched_at": dict(zip(all_seeds, at)),
                    "best_rmse": dict(zip(all_seeds, ck["best_rmse"].tolist()))}
