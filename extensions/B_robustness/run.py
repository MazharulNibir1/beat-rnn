"""E1 stages (one queue job each). All output is short; run under the queue so it goes to queue/logs/.

    python run.py smoke                       GPU timing and a graph-vs-plain check; no results
    python run.py tune HORN                   12 settings x 2 tuning seeds, 30% of the updates
    python run.py final HORN                  8 new seeds with the chosen setting
    python run.py analyse HORN --which matched
    python run.py report
The training recipe (updates, batch, target RMSE, validation seed) is read from the reproduction's configs/train_adam.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import numpy as np
import torch
from beatrnn.model import BatchedRNN, ModelConfig
from beatrnn.task import TaskConfig
from beatrnn.train import validation_set

from hornbeat import analyse as A
from hornbeat import models, trainer
from hornbeat.sim import Sim

RES = HERE / "results"
CORE = ("EI-RNN", "HORN", "HORN-v")
EXTRA = ("tanh-RNN", "HORN-pos", "HORN-norec", "HORN-1freq")      # added in this order if time allows
TUNE_SEEDS, FINAL_SEEDS = [900, 901], list(range(100, 108))
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
dbl = lambda d: {k: v.double() for k, v in d.items()}


def recipe():
    c = json.loads((HERE.parents[1] / "configs/train_adam.json").read_text())
    assert c["optimizer"] == "adam"
    return {k: c[k] for k in ("iters", "batch", "check_every", "target_rmse", "val_seed")}, c


def settings(arm):
    """12 settings per arm. Number 0 is the reproduction's (RNNs) or the HORN authors' defaults. HORN arms share one list."""
    c = recipe()[1]
    if arm in models.HORN_ARMS:
        r = np.random.default_rng(1)
        first = dict(lr=1e-3, clip=1.0, alpha=0.04, gamma=0.01)
        draw = lambda i: dict(lr=float(10**r.uniform(-3.5, -2)), clip=float(r.choice([0.3, 1, 3])),
                              alpha=float(r.choice([0.01, 0.02, 0.04, 0.08])), gamma=float(r.choice([3e-4, 1e-3, 3e-3, 1e-2])))
    else:
        r = np.random.default_rng(2)
        lam = c["lambda_omega"] if arm == "EI-RNN" else 0.0        # the tanh-RNN is trained without the regulariser
        first = dict(lr=c["lr"], clip=c["max_grad_norm"], rho0=1.5, lambda_omega=lam)
        draw = lambda i: dict(lr=float(10**r.uniform(-3.5, -2.5)), clip=float(r.choice([0.3, 1, 3])),
                              rho0=float(r.choice([1.0, 1.25, 1.5, 2.0])), lambda_omega=lam if i < 6 else 0.0)
    return [first] + [draw(i) for i in range(1, 12)]


def tune(arm, N=500):
    rc = recipe()[0]
    rc["iters"] = int(0.3 * rc["iters"])
    hp, out, score = settings(arm), RES / "tune" / arm, []
    for b in range(2):                                             # two batches of 6 settings x 2 seeds
        d = out / f"batch{b}"
        if not (d / "checkpoint.pt").exists():
            cfg = dict(rc, arm=arm, N=N, seeds=TUNE_SEEDS * 6, hp=[h for h in hp[6 * b:6 * b + 6] for _ in TUNE_SEEDS])
            trainer.train(cfg, d, log=log)
            torch.cuda.empty_cache()
        best = json.loads((d / "train_log.json").read_text())["best_rmse"]
        score += [float(np.mean([np.inf if q is None else q for q in best[2 * i:2 * i + 2]])) for i in range(6)]
    k = int(np.argmin(score))
    (out / "chosen.json").write_text(json.dumps(dict(chosen=k, hp=hp[k], score=[s if np.isfinite(s) else None for s in score], settings=hp), indent=1))
    log(f"{arm}: setting {k} chosen, mean best RMSE {score[k]:.3f}; default setting {score[0]:.3f}")


def final(arm, N=500):
    hp = json.loads((RES / "tune" / arm / "chosen.json").read_text())["hp"]
    tag = arm if N == 500 else f"{arm}_n{N}"
    if not (RES / "final" / tag / "checkpoint.pt").exists():
        cfg = dict(recipe()[0], arm=arm, N=N, seeds=FINAL_SEEDS, hp=[hp] * len(FINAL_SEEDS))
        trainer.train(cfg, RES / "final" / tag, log=log)
    r = json.loads((RES / "final" / tag / "train_log.json").read_text())
    log(f"{tag}: {sum(m >= 0 for m in r['matched_at'])} of 8 seeds reached the target RMSE")


def test_rmse(arm, p, F, N):
    """RMSE on fresh noisy trials (never used for training or choices), one network at a time."""
    B, T, res = 35, 2100, []
    p, F = ({k: v.float() for k, v in d.items()} for d in (p, F))
    u, y, m = validation_set(TaskConfig(), ModelConfig(), 1, B, 4242, "cuda")
    for i in range(len(p["Win"])):
        Fi = {k: v[i:i + 1] for k, v in F.items()}
        net = (BatchedRNN(ModelConfig(N=N), 1, B, T, "cuda", use_graph=False, train=False) if arm == "EI-RNN"
               else models.Net(arm, N, 1, B, T, "cuda", Fi, use_graph=False))
        o = net.forward({k: v[i:i + 1] for k, v in p.items()}, u, torch.Generator(device="cuda").manual_seed(4242))
        res.append(float(torch.sqrt((((o - y) * m)**2).sum() / m.sum())))
    return res


def analyse(tag, which, cfg=A.FULL):
    p, F, c, seeds = trainer.load(RES / "final" / tag / "checkpoint.pt", which)
    arm, out = c["arm"], RES / "analysis" / f"{tag}_{which}"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not seeds:
        Path(f"{out}.json").write_text(json.dumps(dict(arm=arm, networks=[])))
        return log(f"{tag}: no network reached the target RMSE; nothing to analyse")
    e = test_rmse(arm, p, F, c["N"])
    torch.cuda.empty_cache()
    A.analyse(arm, p, F, seeds, out, cfg, log)
    d = json.loads(Path(f"{out}.json").read_text())
    for r, q in zip(d["networks"], e):
        r["test_rmse"] = q
    Path(f"{out}.json").write_text(json.dumps(d))
    log(f"{tag} {which}: onset verdicts " + ", ".join(str(r["onset"].get("verdict", r["onset"]["status"])) for r in d["networks"]))


def smoke():
    """Timing at full size, and CUDA-graph gradients against the plain loop. Writes results/smoke.json."""
    rc, out = recipe()[0], {}
    for arm in CORE + EXTRA[:2]:
        torch.cuda.reset_peak_memory_stats()
        hp, S, B, T = settings(arm)[0], 8, rc["batch"], 2100
        torch.backends.cuda.matmul.allow_tf32 = True
        p, F, net = trainer.build(arm, 500, FINAL_SEEDS, [hp] * S, B, T, "cuda")
        gen = torch.Generator(device="cuda").manual_seed(0)
        u, y, m = validation_set(TaskConfig(), ModelConfig(), S, B, 1, "cuda")
        opt = trainer.Adam(p, torch.full((S,), 1e-3, device="cuda"), torch.ones(S, device="cuda"))
        ts = []
        for i in range(100):
            t = time.time()
            o = net.forward(p, u, gen)
            l, g, _ = net.loss_and_grads(p, o, y, m, hp.get("lambda_omega", 0.0))
            opt.step(p, g)
            l.sum().item()
            ts.append(time.time() - t)
        r = dict(s_per_update=float(np.median(ts[10:])), rmse_after_100=[round(float(q)**.5, 3) for q in l], gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
        if arm != "EI-RNN":
            o = net.forward(p, u, noise=False)
            g = {k: v.clone() for k, v in net.loss_and_grads(p, o, y, m)[1].items()}
            net._f, net._b = net._forward_loop, net._backward_loop
            g2 = net.loss_and_grads(p, net.forward(p, u, noise=False), y, m)[1]
            r["graph_vs_plain"] = max(float((g[k] - g2[k]).norm() / g2[k].norm()) for k in g)
            del g2
        del net, opt, u, y, m, o, g
        torch.cuda.empty_cache()
        for C in (33, 502):
            s = Sim(arm, dbl(p), dbl(F), C)
            s.set_cue(np.linspace(0, 1, C))
            s.run(200)
            t = time.time()
            s.run(2000)
            r[f"sim_us_per_step_C{C}"] = (time.time() - t) / 2000 * 1e6
            del s
        torch.cuda.empty_cache()
        t = time.time()
        torch.linalg.eigvals(torch.randn(1000, 1000, device="cuda", dtype=torch.float64))
        r["eig1000_s"] = time.time() - t
        upd = r["s_per_update"]
        r["tune_h"], r["final_h"] = upd * 1.5 * 2 * 0.3 * rc["iters"] / 3600, upd * rc["iters"] / 3600
        # steps: cue curve 30k; onset search 400k, period runs 120k, test 1 up to 250k, resting states about 2 x 100k x 8
        r["analyse_h"] = (r["sim_us_per_step_C502"] * 3e4 + r["sim_us_per_step_C33"] * 2.4e6) / 3.6e9
        out[arm] = r
        log(f"{arm}: {upd:.3f} s/update, {r['gpu_gb']:.1f} GB; estimated hours tune {r['tune_h']:.2f}, final {r['final_h']:.2f}, analysis {r['analyse_h']:.2f}")
        RES.mkdir(exist_ok=True)
        (RES / "smoke.json").write_text(json.dumps(out, indent=1))
        assert r.get("graph_vs_plain", 0) < 1e-2, r
    # the whole analysis path on two untrained networks, with short runs
    p, F, _ = trainer.build("HORN-v", 500, [1, 2], [settings("HORN-v")[0]] * 2, 1, 2, "cuda")
    test_rmse("HORN-v", p, F, 500)
    A.analyse("HORN-v", dbl(p), dbl(F), [1, 2], RES / "smoke_analysis", A.SMOKE, log)
    import resource
    log(f"smoke passed; peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["smoke", "tune", "final", "analyse", "report"])
    ap.add_argument("arm", nargs="?", choices=CORE + EXTRA)
    ap.add_argument("--which", default="matched", choices=["matched", "best"])
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    if a.stage == "smoke": smoke()
    elif a.stage == "tune": tune(a.arm)
    elif a.stage == "final": final(a.arm, a.n)
    elif a.stage == "analyse": analyse(a.arm if a.n == 500 else f"{a.arm}_n{a.n}", a.which)
    else:
        from hornbeat.report import report
        report(RES, log)
