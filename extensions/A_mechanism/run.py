"""Stages:  time | freeze | e1a | e1b | e2 | report.   python run.py <stage> [--smoke --ckpt F --out D --device cpu]
Results are written per seed, so a restarted job skips finished seeds. Prints a few lines per seed."""
import argparse
import calendar
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import torch

import zaext  # puts the reproduction package on the path
from beatrnn.analysis import Net
from beatrnn.model import ModelConfig
from beatrnn.train import load_networks
from zaext import core as C, e1, e2, rmodel as M

ROOT = Path(__file__).resolve().parent
FULL = {"thr": 0.2, "others": [0.15, 0.25], "lams": [0.25, 0.5, 0.75, 1.0], "draws": 20, "settle": 4000, "chunk": 1024,
        "Ks": [2, 4, 8], "grid": 21, "taus": np.geomspace(10, 200, 12).tolist(), "local": np.linspace(-0.75, 0.75, 7).tolist(),
        "fit_cues": [0.3, 0.5, 0.7], "rchunk": 60000, "phases": 40, "range_step": 0.01, "min_nets": 5}
SMOKE = {**FULL, "others": [], "lams": [1.0], "draws": 2, "Ks": [4], "grid": 6, "taus": [10.0, 30.0, 90.0], "local": [-0.5, 0, 0.5],
         "phases": 10, "range_step": 0.05, "rchunk": 6000, "min_nets": 1}
CUES = sorted(C.EVAL_CUES + [C.DEV_CUE])


def clean(q):
    if isinstance(q, dict):
        return {str(k): clean(v) for k, v in q.items()}
    if isinstance(q, (list, tuple)):
        return [clean(v) for v in q]
    if isinstance(q, np.ndarray):
        return clean(q.tolist())
    if isinstance(q, (np.floating, float)):
        return float(q) if np.isfinite(q) else None
    return q.item() if isinstance(q, np.generic) else q


def save(f, q):
    f.parent.mkdir(parents=True, exist_ok=True)
    t = f.with_suffix(".tmp")
    t.write_text(json.dumps(clean(q)))
    t.replace(f)


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def unnull(q):
    return np.array(q, dtype=float)          # None -> nan


class Job:
    def __init__(s, a):
        s.a, s.cfg, s.dev, s.out = a, SMOKE if a.smoke else FULL, a.device, Path(a.out)
        if a.thr:
            s.cfg = {**s.cfg, "thr": a.thr}
        s.id = sha(a.ckpt)[:16]
        s.params, s.info = load_networks(a.ckpt, "matched")
        s.mcfg = ModelConfig(**s.info["cfg"].get("model", {}))
        s.seeds = s.info["seeds"]
        if len(s.seeds) < s.cfg["min_nets"]:
            sys.exit(f"only {len(s.seeds)} networks reached the target; at least {s.cfg['min_nets']} are needed")
        print(f"{a.stage}: {len(s.seeds)} networks; never reached target: {s.info['failed_seeds']}", flush=True)

    def net(s, k, dtype=torch.float32):
        return Net(s.params, k, cfg=s.mcfg, device=s.dev, dtype=dtype)

    def todo(s, stage):
        """Yields unfinished networks. A result from another checkpoint is redone."""
        for k, seed in enumerate(s.seeds):
            f = s.out / stage / f"seed{seed}.json"
            if f.exists() and json.loads(f.read_text()).get("ckpt") == s.id:
                continue
            if time.time() > s.a.stop_at:
                sys.exit("time limit for GPU work reached; unfinished networks remain")
            t = time.time()

            def done(q, f=f, seed=seed, t=t):
                save(f, {"seed": seed, "ckpt": s.id, "seconds": time.time() - t, **q})
                print(f"  seed {seed}: {q.get('note', 'done')} ({time.time() - t:.0f}s)", flush=True)
            yield k, seed, done

    def groups(s, net):
        need = 2 if s.a.ref == "output" else 8            # 8: set in advance for the post hoc regrouping
        g = C.unit_groups(net, s.cfg["thr"], s.a.ref)
        return None if g is None or min(len(g[k]) for k in e2.GROUPS) < need else g


def time_job(s):
    """Positive control G1 on the published model, then a speed test on one trained network."""
    d = {"ckpt": s.id}
    p = e1.periods([M.published()], np.array([0.3, 0.8]), np.array([0.1, 0.1]), s.dev, 4000)[0]
    d["G1"] = {"periods": p, "drop": 1 - p[1] / p[0], "pass": bool(1 - p[1] / p[0] >= 0.2)}
    net, sync = s.net(0), (torch.cuda.synchronize if s.dev == "cuda" else lambda: None)

    def clock(f, n):
        f(20)
        sync()
        t = time.time()
        f(n)
        sync()
        return (time.time() - t) / n * 1000
    n64 = net.to(torch.float64)
    R1, R2, n = (64, 32, 50) if s.a.smoke else (650, 961, 300)
    ms = {"rnn32": clock(lambda n: C.run(net, np.full(R1, 0.5), net.x0, n), n),
          "rnn64": clock(lambda n: C.run(n64, np.full(R2, 0.5), n64.x0, n), n)}
    c, S = s.cfg, len(s.seeds)
    b = M.tens(M.stack([M.published()] * c["rchunk"], 6), s.dev)
    o = torch.ones(c["rchunk"], dtype=torch.float64, device=s.dev)
    ms["model"] = clock(lambda n: M.period(b, o * 0.5, o * 0.1, settle=n, probe=1, T=1), n)
    arms = 1 + sum(c["draws"] + 2 for _ in c["Ks"])
    fitb = np.ceil(len(c["taus"]) * c["grid"]**2 * 7 / c["rchunk"])
    est = {"e1a": S * 14000 * ms["rnn32"], "e1b": S * (np.ceil(arms * c["grid"]**2 * 3 / c["rchunk"]) + fitb + 6) * 9500 * ms["model"],
           "freeze": S * (fitb + 2) * 9500 * ms["model"], "e2": S * 6 * (24 * 250 + 14000) * ms["rnn64"]}
    d.update(ms_per_step=ms, est_minutes={k: v / 6e4 for k, v in est.items()})
    save(s.out / "timing.json", d)
    print("G1", d["G1"]["pass"], "| ms/step", {k: round(v, 3) for k, v in ms.items()}, "| est min",
          {k: round(v, 1) for k, v in d["est_minutes"].items()})
    if not d["G1"]["pass"]:
        sys.exit("positive control G1 failed")


def e1a_job(s):
    for k, seed, done in s.todo("e1a"):
        net = s.net(k)
        g = s.groups(net)
        if g is None:
            done({"note": "no usable groups", "failed": True})
            continue
        base = e1.intact(net, g, CUES)
        ot = {t: C.unit_groups(net, t, s.a.ref) for t in s.cfg["others"]}
        rec = e1.e1a(net, g, base, CUES, s.cfg, seed, ot)
        ev = [r for r in rec if r["cue"] != C.DEV_CUE]
        if not ev:
            done({"note": "no rhythm at any evaluation cue", "failed": True})
            continue
        q = e1.e1a_summary(ev)
        chk = max(abs(r["ratio"] - 1) if r["label"] == "oscillating" else 1 for r in rec if r["cond"] == "none")
        done({"note": f"{q['verdict']}; Int-I {q['IntI']:.2f} Tap-I {q['TapI']:.2f} matched Tap-I {q['TapIsub_median']:.2f}",
              "sham_max_change": chk, "n_cues": len({r["cue"] for r in ev}), "groups": {n: len(g[n]) for n in (*e2.GROUPS, "IntE")},
              "intact_periods": base["P"], "cues": CUES, "summary": q, "records": rec})


def e1b_job(s):
    for k, seed, done in s.todo("e1b"):
        net = s.net(k)
        g = s.groups(net)
        if g is None:
            done({"note": "no usable groups", "failed": True})
            continue
        base = e1.intact(net, g, CUES)
        q = e1.e1b(net, g, base, CUES, s.cfg, seed)
        done({"note": q.get("verdict", q.get("error")), "result": q, "tau_eff_descriptive": e1.tau_eff(net, g, base, CUES)})


def freeze_job(s):
    """Everything E2 predicts, written before any RNN is kicked."""
    pdir = s.out / "predictions"
    mf = pdir / "MANIFEST.json"
    kicked = any((s.out / "e2").glob("seed*.json")) if (s.out / "e2").exists() else False
    if kicked:
        frozen(s)
        return print("perturbation results exist; the frozen manifest is intact and is left unchanged")
    if not (pdir / "published.json").exists():
        pm = M.published()
        r = e2.model_range(pm, 0.1, s.dev, s.cfg)
        save(pdir / "published.json", {"range": r, "prc": {p: e2.model_prc(pm, r[0] + f * (r[1] - r[0]), s.dev, s.cfg)
                                                           for p, f in e2.POS.items()}})
    for k, seed, done in s.todo("predictions"):
        net = s.net(k)
        g = s.groups(net)
        if g is None:
            done({"note": "no usable groups", "gate_pass": False, "prc": None})
            continue
        rng = e2.rnn_range(net, s.cfg)
        base = e1.intact(net, g, CUES)
        m, fit = e2.fit_model(net, g, base, CUES, s.cfg)
        q = {"rnn_range": rng, "fit": fit, "gate_pass": fit["gate_pass"], "prc": None}
        if fit["gate_pass"]:
            mr = e2.model_range(m, float(np.nanmedian(base["tap_amp"])), s.dev, s.cfg)
            q.update(model=m, model_range=mr, prc={p: e2.model_prc(m, mr[0] + f * (mr[1] - mr[0]), s.dev, s.cfg)
                                                   for p, f in e2.POS.items()} if mr else None)
        done({"note": f"range {rng}, gate {'pass' if fit['gate_pass'] else 'fail'}", **q})
    files = {f.name: sha(f) for f in sorted(pdir.glob("*.json")) if f.name != "MANIFEST.json"}
    save(mf, {"ckpt": s.id, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files})
    print(f"froze {len(files)} prediction files")


def frozen(s):
    mf = s.out / "predictions" / "MANIFEST.json"
    if not mf.exists():
        sys.exit("no frozen predictions: run the freeze stage first")
    q = json.loads(mf.read_text())
    if q["ckpt"] != s.id:
        sys.exit("predictions were frozen for a different checkpoint")
    for n, h in q["files"].items():
        if sha(mf.parent / n) != h:
            sys.exit(f"{n} was changed after freezing")
    return q


def e2_job(s):
    man = frozen(s)
    pub = json.loads((s.out / "predictions" / "published.json").read_text())["prc"]
    un = lambda d: {p: {**v, "D": unnull(v["D"])} if v else None for p, v in d.items()} if d else {}
    for k, seed, done in s.todo("e2"):
        pred = json.loads((s.out / "predictions" / f"seed{seed}.json").read_text())
        net = s.net(k)
        g, r = s.groups(net), pred.get("rnn_range")
        if g is None or r is None:
            done({"note": "no usable groups or range", "failed": True})
            continue
        n64 = net.to(torch.float64)
        x_on = C.run(n64, [C.DEV_CUE], n64.x0, 6000, out_from=6000)["x"]
        dev = e2.rnn_prc(n64, g, C.DEV_CUE, x_on, s.cfg, adjoint=True)
        if dev is None:
            done({"note": "no rhythm at the development cue", "failed": True})
            continue
        size, lin = e2.pick_size(dev["D"])
        direct = e2.slope(dev["D"], 2) / np.array(dev["amp"])[:, None]
        rnn = {p: e2.rnn_prc(n64, g, r[0] + f * (r[1] - r[0]), x_on, s.cfg) for p, f in e2.POS.items()}
        own = e2.score(rnn, un(pred["prc"]), size) if pred["gate_pass"] and pred["prc"] else {"verdict": "uninformative (gate failed)"}
        pb = e2.score(rnn, un(pub), size)
        done({"note": f"own model {own['verdict']}; published {pb['verdict']}; linear {lin}", "frozen_utc": man["frozen_utc"],
              "kick_size": e2.SIZES[size], "linear": lin, "adjoint_cos": [e2.cos(a, b) for a, b in zip(dev["Z"], direct)],
              "adjoint_gain": [float(np.linalg.norm(a) / np.linalg.norm(b)) for a, b in zip(dev["Z"], direct)],
              "own": own, "published": pb, "rnn": rnn, "dev": dev})


def boot(v, n=10000):
    v = np.asarray(v, float)
    m = np.median(np.random.default_rng(0).choice(v, (n, len(v))), axis=1)
    return [float(np.median(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def report_job(s):
    """Across-network summary. The trained network is the unit; failed or uninformative ones stay in the denominator."""
    from scipy.stats import wilcoxon
    load = lambda d: [json.loads(f.read_text()) for f in sorted((s.out / d).glob("seed*.json"), key=lambda f: int(f.stem[4:]))]
    A, B, D = ([q for q in load(d) if q["ckpt"] == s.id] for d in ("e1a", "e1b", "e2"))
    n, res = len(s.seeds), {"n_networks": len(s.seeds), "seeds_that_failed_training": s.info["failed_seeds"]}

    def tally(v):
        c = {}
        for q in v:
            c[q] = c.get(q, 0) + 1
        top = max(c, key=c.get) if c else None
        return {"counts": c, "overall": top if top and c[top] >= 0.8 * n else "no verdict in 80% of networks"}

    def test(name, v, verdicts):
        v = [q for q in v if q is not None and np.isfinite(q)]
        res[name] = {**tally(verdicts), "n_with_effect": len(v)}
        if v:
            res[name]["effect_median_ci95"] = boot(v)
            res[name]["p_wilcoxon"] = float(wilcoxon(v).pvalue) if np.any(v) else 1.0
    test("E1a", [q["summary"]["effect"] for q in A if not q.get("failed")], ["failed" if q.get("failed") else q["summary"]["verdict"] for q in A])
    test("E1b", [q["result"].get("contrast_rand_minus_phase") for q in B if not q.get("failed")],
         ["failed" if q.get("failed") else q["result"].get("verdict", "failed") for q in B])
    ok = [q for q in D if not q.get("failed")]
    for w in ("own", "published"):
        med = [q[w]["median"] for q in ok if q[w].get("median")]
        test(f"E2_{w}", [m["cos"] - m["wrong_group"] for m in med], [q[w]["verdict"] for q in ok] + ["failed"] * (len(D) - len(ok)))
        if med:
            res[f"E2_{w}"]["cos_median_ci95"] = boot([m["cos"] for m in med])
    # ceiling: how well the average of the other networks predicts this one
    cur = {}
    for q in ok:
        z = e2.SIZES.index(q["kick_size"])
        R = {p: e2.slope(unnull(q["rnn"][p]["D"]), z) for p in e2.PRIMARY if q["rnn"].get(p)}
        cur[q["seed"]] = {(p, k): r[k] for p, r in R.items() for k in range(3) if np.isfinite(r[k]).all()}
    ceil = []
    for sd, c in cur.items():
        v = []
        for key in c:
            o = [d[key] for t, d in cur.items() if t != sd and key in d]
            if o:
                v.append(e2.cos(c[key], np.mean(o, axis=0)))
        if v:
            ceil.append(np.median(v))
    if ceil:
        res["E2_ceiling_other_networks"] = boot(ceil)
    prim = {k: res[k]["p_wilcoxon"] for k in ("E1a", "E2_own") if "p_wilcoxon" in res[k]}
    hi = 0.0
    for i, (k, p) in enumerate(sorted(prim.items(), key=lambda t: t[1])):
        hi = max(hi, min(1.0, p * (2 - i)))
        res[k]["p_holm"] = hi
    save(s.out / "summary.json", res)
    for k in ("E1a", "E1b", "E2_own", "E2_published"):
        print(k, res[k]["overall"], res[k]["counts"], res[k].get("effect_median_ci95"))
    if min(len(A), len(B), len(D)) < n:
        sys.exit(f"incomplete: E1a {len(A)}, E1b {len(B)}, E2 {len(D)} of {n} networks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["time", "freeze", "e1a", "e1b", "e2", "report"])
    ap.add_argument("--ckpt", default=str(zaext.REPRO / "results/rnn/train_adam/checkpoint.pt"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--thr", type=float, help="tap window half-width; smoke tests on planted networks only")
    ap.add_argument("--ref", choices=["output", "E"], default="output", help="phase reference; E is the post hoc regrouping")
    ap.add_argument("--stop-at", default="2026-12-30T20:45:00", help="UTC; no new network is started after this")
    a = ap.parse_args()
    a.stop_at = calendar.timegm(time.strptime(a.stop_at, "%Y-%m-%dT%H:%M:%S"))
    if not Path(a.ckpt).exists():
        sys.exit(f"checkpoint not found: {a.ckpt}")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    if a.device == "cuda" and not torch.cuda.is_available():
        sys.exit("no GPU")
    {"time": time_job, "freeze": freeze_job, "e1a": e1a_job, "e1b": e1b_job, "e2": e2_job, "report": report_job}[a.stage](Job(a))
    g = torch.cuda.max_memory_reserved() / 1e9 if a.device == "cuda" else 0
    print(f"{a.stage} finished; peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB, GPU {g:.1f} GB")
