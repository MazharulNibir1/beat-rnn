"""Confirmation of tempo-keeping in NEW networks. Plan, metric and rules: CONFIRM_TEMPO.md (written before any new network).

    python confirm_tempo.py train HORN 0        new seeds, batch 0 or 1 (8 networks each); resumes after an interruption
    python confirm_tempo.py eval HORN           both checkpoints, three input conditions; one file each, finished ones are skipped
    python confirm_tempo.py report              CPU only
    python confirm_tempo.py e1 HORN best        same measurement on the old E1 networks (check of this code)
    python confirm_tempo.py seeds               only the seed-overlap check
Writes only to results/confirm/. Training and loading are hornbeat.trainer, unchanged.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
sys.path[:0] = [str(HERE), str(PAPER)]
import numpy as np

import confirm_stats as cs

OUT = HERE / "results/confirm"
ARMS = ("EI-RNN", "HORN", "HORN-v")
SEEDS = [list(range(2001, 2009)), list(range(2011, 2019))]                     # two batches of 8, as E1 was one batch of 8
_horn = dict(lr=0.00935633578717363, clip=1.0, alpha=0.04, gamma=0.01)
HP = {"EI-RNN": dict(lr=0.002933836804956897, clip=3.0, rho0=1.5, lambda_omega=0.0), "HORN": _horn, "HORN-v": _horn}
RECIPE = dict(iters=4000, batch=20, check_every=50, target_rmse=0.13, val_seed=22, N=500)
CUES = np.arange(2, 9) / 10
WIN = [(0, 1), (1, 2), (2, 4), (4, 8), (10, 15), (45, 50)]                     # seconds after the pulses end; the last is primary
TOL, REPEATS, EVAL_SEED = 0.10, 5, 60606
CONDITIONS = ("training noise", "mean only", "noise-free")
PRIMARY = ("best", "training noise")
S_IN = math.sqrt(2 * 10.0 / 1.0) * 0.01                                        # input noise SD before clipping (beatrnn.model)
MEAN = S_IN / math.sqrt(2 * math.pi)
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


# -- guards ----------------------------------------------------------------------------------------
def used_seeds(root=PAPER):
    """Network seeds in every training log, resume file and config of this paper's folder, except this confirmation's own."""
    found = {}
    skip = lambda f: OUT in f.parents or ".venv" in f.parts
    for f in list(root.rglob("train_log.json")) + list(root.rglob("configs/*.json")):
        if skip(f):
            continue
        d = json.loads(f.read_text())
        for s in (d.get("cfg", d) or {}).get("seeds", []):
            found.setdefault(int(s), str(f.relative_to(root)))
    for f in root.rglob("resume.pt"):                                          # interrupted or running training
        if not skip(f):
            import torch
            for k in range(6):                                                 # another job may be saving or removing this file right now
                try:
                    seeds = torch.load(f, map_location="cpu", weights_only=True, mmap=True)["cfg"]["seeds"]
                    break
                except FileNotFoundError:                                      # that training finished: its train_log.json holds the seeds
                    g = f.with_name("train_log.json")
                    seeds = json.loads(g.read_text())["cfg"]["seeds"]
                    break
                except Exception:
                    if k == 5:
                        raise
                    time.sleep(5)
            for s in seeds:
                found.setdefault(int(s), str(f.relative_to(root)))
    return found


def check_seeds(new=None, used=None):
    new, used = [s for b in (new or SEEDS) for s in b], used_seeds() if used is None else used
    if len(set(new)) != len(new):
        raise SystemExit("repeated seed in the new list")
    clash = {s: used[s] for s in new if s in used}
    if clash:
        raise SystemExit(f"new seeds overlap earlier runs: {clash}")
    return len(used)


def check_settings(arm):
    """The frozen settings must equal those of E1's final networks."""
    c = json.loads((HERE / "results/final" / arm / "train_log.json").read_text())["cfg"]
    if any(c[k] != v for k, v in RECIPE.items()) or any(h != HP[arm] for h in c["hp"]):
        raise SystemExit(f"{arm}: settings differ from E1's final networks")


# -- training --------------------------------------------------------------------------------------
def train(arm, b, device="cuda", out=None, **over):
    from hornbeat import trainer
    check_seeds()
    check_settings(arm)
    d = (out or OUT) / arm / f"batch{b}"
    if (d / "checkpoint.pt").exists():
        return log(f"{arm} batch {b}: already finished")
    cfg = dict(RECIPE, arm=arm, seeds=SEEDS[b], hp=[HP[arm]] * len(SEEDS[b]))
    trainer.train(dict(cfg, **over), d, device, log=log)
    r = json.loads((d / "train_log.json").read_text())
    log(f"{arm} batch {b}: {sum(m >= 0 for m in r['matched_at'])} of {len(SEEDS[b])} reached RMSE {RECIPE['target_rmse']}")


# -- measurement -----------------------------------------------------------------------------------
def spectral(o):
    """Main period (ms) of one window: peak of the Hann-windowed spectrum, 1.2-20 Hz. NaN if silent. As in posthoc/tempo_hold.py."""
    if not np.isfinite(o).all() or np.ptp(o) < 0.02:
        return np.nan
    z, n = (o - o.mean()) * np.hanning(len(o)), 2**17
    P, f = abs(np.fft.rfft(z, n)), np.fft.rfftfreq(n, 1e-3)
    k = (f > 1.2) & (f < 20)
    return 1000 / f[k][P[k].argmax()]


def simulate(arm, p, F, cond, repeats, seed, T=51000):
    """Cue plus 1 s of pulses, then cue only. Single precision, as in training. Returns output [T, S, 7, repeats]."""
    import torch
    from beatrnn.model import ModelConfig, connectivity_mask, effective, ei_signs
    from beatrnn.task import TaskConfig, make_batch
    from hornbeat import models
    p, F = ({k: v.float() for k, v in d.items()} for d in (p, F))
    dev, (S, N, _), R = p["Win"].device, p["Win"].shape, repeats
    u0, _, _ = make_batch(TaskConfig(onset_max=0.0, total_ms=float(T)), torch.as_tensor(CUES * 10, dtype=torch.float32), torch.zeros(7))
    u0 = u0.repeat_interleave(R, 1).to(dev)                                    # [T, 7 R, 2]
    if cond == "mean only":
        u0[..., 1] += MEAN * (u0[..., 1] == 0)
    noisy, C, a = cond == "training noise", 7 * R, 0.1
    g = torch.Generator(device=dev).manual_seed(seed)
    if arm == "EI-RNN":
        cfg = ModelConfig(N=N)
        w = effective(p, connectivity_mask(cfg, dev), ei_signs(cfg, dev))
        WT, Win, Wo, bo = a * w["W"].transpose(1, 2), a * w["Win"], w["Wout"], w["bout"]
        base, x, sd = a * w["brec"][:, None], w["x0"][:, None].expand(S, C, N).clone(), math.sqrt(2 * a) * cfg.sigma_rec
    else:
        c = models.constants(F)
        WT, Win, bo = (p["W"] / math.sqrt(N)).transpose(1, 2), p["Win"], p["bout"]
        Wo, base = p["Wout"] * c["qs"][:, 0], p["b"][:, None]
        v = p["vt"][:, None] * c["vc_rn"] if "vt" in p else None
        x, sd = torch.zeros(S, C, N, device=dev), c["noise"]
        y = x.clone()
    WinT, out = Win.transpose(1, 2), torch.empty(T, S, C)
    chunk, K = [], 500
    with torch.no_grad():
        for t in range(T):
            u = u0[t].expand(S, C, 2)
            if noisy:
                u = (u + S_IN * torch.randn((S, C, 2), generator=g, device=dev)).clamp_min(0)
            I = torch.baddbmm(base, u, WinT)
            if arm == "EI-RNN":
                x = torch.baddbmm((1 - a) * x + I, x.clamp_min(0), WT)
                if noisy:
                    x = x + sd * torch.randn(x.shape, generator=g, device=dev)
                r = x.clamp_min(0)
            else:
                h = torch.baddbmm(I, y, WT)
                if v is not None:
                    h = h + v * x
                y = y + c["alpha"] * torch.tanh(h) - c["g2"] * y - c["w2"] * x
                if noisy:
                    y = y + sd * torch.randn(y.shape, generator=g, device=dev)
                x = r = x + y
            chunk.append(torch.bmm(r, Wo[..., None])[..., 0] + bo[:, None])
            if len(chunk) == K or t == T - 1:
                out[t + 1 - len(chunk):t + 1] = torch.stack(chunk).cpu()
                chunk = []
    return out.numpy().reshape(T, S, 7, R)


def ratios(o):
    """Main period / requested period, [S, 7, repeats, windows]. NaN where silent or not finite."""
    T = 100 / CUES
    return np.array([[[[spectral(o[1000 + 1000 * a:1000 + 1000 * b, s, c, r]) / T[c] for a, b in WIN]
                       for r in range(o.shape[3])] for c in range(7)] for s in range(o.shape[1])])


def on_tempo(r):
    return np.abs(np.asarray(r, float) - 1) < TOL                              # NaN (silent) counts as not on tempo


def measure(path, which, cond, repeats, seed, device="cuda"):
    """A seed with no usable weights (never 'matched', or non-finite) keeps its place, with every ratio NaN."""
    import torch
    ck = torch.load(path, map_location=device, weights_only=True)
    arm, seeds, P, F = ck["cfg"]["arm"], ck["cfg"]["seeds"], ck[which], ck["F"]
    ok = [i for i in range(len(seeds)) if all(torch.isfinite(v[i]).all() for v in P.values()) and math.isfinite(float(ck["best_rmse"][i]))
          and (which != "matched" or int(ck["matched_at"][i]) >= 0)]
    R = np.full((len(seeds), 7, repeats, len(WIN)), np.nan)
    if ok:
        R[ok] = ratios(simulate(arm, {k: v[ok] for k, v in P.items()}, {k: v[ok] for k, v in F.items()}, cond, repeats, seed))
    return dict(arm=arm, which=which, condition=cond, seeds=seeds, usable=[i in ok for i in range(len(seeds))], ratio=R.tolist(),
                best_rmse=ck["best_rmse"].tolist(), matched_at=ck["matched_at"].tolist())


def evaluate(arm):
    d = OUT / "eval"
    d.mkdir(parents=True, exist_ok=True)
    for which in ("best", "matched"):
        for k, cond in enumerate(CONDITIONS):
            for b in range(2):
                f = d / f"{arm}_{which}_{cond.replace(' ', '_')}_{b}.json"
                if f.exists():
                    continue
                r = measure(OUT / arm / f"batch{b}" / "checkpoint.pt", which, cond, REPEATS if cond == "training noise" else 1, EVAL_SEED + b)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(r))
                tmp.replace(f)
                log(f"{f.stem}: on tempo by window {on_tempo(r['ratio']).mean((0, 1, 2)).round(3).tolist()}")


# -- report ----------------------------------------------------------------------------------------
def scores(files):
    """Integer score per network in the primary window (tempi x repeats on tempo), and per-tempo counts [networks, 7]."""
    d = [json.loads(Path(f).read_text()) for f in files]
    ok = np.concatenate([on_tempo(q["ratio"])[..., -1] for q in d])
    curve = np.concatenate([on_tempo(q["ratio"]).mean((1, 2)) for q in d])
    return ok.sum((1, 2)), ok.sum(2), curve, ok.shape[1] * ok.shape[2]


def report(d=None, out=None):
    d, out = d or OUT / "eval", out or OUT
    L, res = ["# Tempo-keeping confirmation (generated by confirm_tempo.py report; rules in CONFIRM_TEMPO.md)", ""], {}
    for which in ("best", "matched"):
        for cond in CONDITIONS:
            S = {a: scores([d / f"{a}_{which}_{cond.replace(' ', '_')}_{b}.json" for b in range(2)]) for a in ARMS}
            n = S["EI-RNN"][3]
            D = cs.decide(S["EI-RNN"][0], {a: S[a][0] for a in ARMS[1:]}, n)
            prim = (which, cond) == PRIMARY
            res[f"{which} | {cond}"] = dict(primary=prim, scores={a: S[a][0].tolist() for a in ARMS}, out_of=n, contrasts=D,
                                            by_cue={a: S[a][1].mean(0).tolist() for a in ARMS}, windows={a: S[a][2].mean(0).tolist() for a in ARMS})
            L += [f"## {'PRIMARY: ' if prim else 'Secondary: '}{which} checkpoint, {cond}", "", "| Type | mean on tempo at 45-50 s | networks losing at least one trial | per network, of " + str(n) + " |", "|---|---|---|---|"]
            L += [f"| {a} | {S[a][0].mean() / n:.3f} | {(S[a][0] < n).sum()} of {len(S[a][0])} | {S[a][0].tolist()} |" for a in ARMS] + [""]
            L += [f"- EI-RNN minus {k}: {v['difference']:+.3f} (97.5% interval {v['low']:+.3f} to {v['high']:+.3f}), Holm p = {v['p_holm']:.2g}"
                  + (f": **{v['verdict']}**" if prim else " (no verdict: secondary)") for k, v in D.items()] + [""]
    h = scores([d / f"HORN_best_training_noise_{b}.json" for b in range(2)])[1]
    gap = h[:, [0, 1, 2, 4, 5, 6]].sum(1) - 6 * h[:, 3]                         # 6 x (mean of other tempi - 5 Hz), integers
    p5 = cs.sign_flip(gap)
    share = float(gap.mean() / 6 / REPEATS)
    res["5 Hz (secondary)"] = dict(other_minus_5hz=share, p=p5, confirmed=bool(p5 < .05 and share > 0))
    L += ["## Secondary question: is 5 Hz HORN's weak spot? (best, training noise)", "",
          f"On-tempo share at the other six tempi minus 5 Hz: {share:+.3f}, sign-flip p = {p5:.2g}: " + ("yes" if res["5 Hz (secondary)"]["confirmed"] else "not shown"), ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "confirm_summary.json").write_text(json.dumps(res, indent=1))
    (out / "confirm_summary.md").write_text("\n".join(L))
    for k, v in res["best | training noise"]["contrasts"].items():
        log(f"EI-RNN minus {k}: {v['difference']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}] p {v['p_holm']:.2g}: {v['verdict']}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["train", "eval", "report", "e1", "seeds"])
    ap.add_argument("arm", nargs="?", choices=ARMS)
    ap.add_argument("extra", nargs="?")
    a = ap.parse_args()
    if a.stage == "train": train(a.arm, int(a.extra))
    elif a.stage == "eval": evaluate(a.arm)
    elif a.stage == "report": report()
    elif a.stage == "seeds": log(f"no overlap with the {check_seeds()} seeds found in earlier runs")
    else:
        r = measure(HERE / "results/final" / a.arm / "checkpoint.pt", a.extra, "training noise", 1, 987)      # seed of the earlier check
        ok = on_tempo(r["ratio"])[:, :, 0]
        (OUT / "e1_check").mkdir(parents=True, exist_ok=True)
        (OUT / "e1_check" / f"{a.arm}_{a.extra}.json").write_text(json.dumps(r))
        log(f"E1 {a.arm} {a.extra}: right by window {ok.sum((0, 1)).tolist()} of 56; per network {ok[..., -1].sum(1).tolist()}; by cue {ok[..., -1].sum(0).tolist()}")
