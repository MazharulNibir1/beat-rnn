"""Regenerate every result:  python run_all.py            (full run)
                             python run_all.py --smoke    (minutes; checks the code path only, NOT results)
Stages can be run singly:    python run_all.py --stages reduced train analyse report
"""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_cfg(name):
    return json.loads((ROOT / "configs" / f"{name}.json").read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stages", nargs="+", default=["reduced", "train", "analyse", "report"],
                    choices=["reduced", "train", "analyse", "report"])
    ap.add_argument("--runs", nargs="+", default=["train_adam", "train_sgd"], help="training configs to use")
    ap.add_argument("--retrain", action="store_true", help="train again even if a finished checkpoint exists")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=1, help="processes for the ODE stage (about 0.1 GB RAM each)")
    a = ap.parse_args()
    # imported here so that ODE worker processes, which re-import this file, do not load PyTorch
    import numpy as np

    from beatrnn import experiments as X
    from beatrnn import plots, verdict
    from beatrnn.train import load_networks, train
    mode = "smoke" if a.smoke else "full"
    res = ROOT / ("smoke_output/results" if a.smoke else "results")
    fig = ROOT / ("smoke_output/figures" if a.smoke else "figures")
    res.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)
    if a.smoke:
        log("SMOKE MODE: a tiny undertrained network. Outputs check the code path and are not results.")

    red_cfg, ana = load_cfg("reduced")[mode], load_cfg("analysis")[mode]
    runs = {n: load_cfg(n) for n in (["train_smoke"] if a.smoke else a.runs)}

    if "reduced" in a.stages:
        log("reduced models (CPU)")
        X.run_reduced(red_cfg, res, a.workers)
    if "train" in a.stages:
        for n, c in runs.items():
            log_file = res / "rnn" / n / "train_log.json"
            if not a.retrain and log_file.exists():
                old = json.loads(log_file.read_text())
                if old["cfg"] == c and old["history"][-1]["iter"] == c["iters"]:
                    log(f"{n}: finished checkpoint with the same config found, skipping (use --retrain to redo)")
                    continue
            log(f"training {n}: {len(c['seeds'])} seeds, {c['iters']} iterations")
            if a.retrain:
                (res / "rnn" / n / "resume.pt").unlink(missing_ok=True)
            train(c, res / "rnn" / n, a.device, log)

    if "analyse" in a.stages:
        for n, c in runs.items():
            path = res / "rnn" / n / "checkpoint.pt"
            which = c["analyse"]
            p, info = load_networks(path, which)
            log(f"{n}: analysing '{which}' weights of seeds {info['seeds']}; "
                f"seeds that never reached RMSE {c['target_rmse']}: {info['failed_seeds'] or 'none'}")
            # Keep results only if they come from this checkpoint, this analysis config and a listed seed. A restarted
            # job therefore continues with the missing seeds and never mixes networks from different trainings.
            folder, stamp = res / "rnn" / f"{n}_{which}", {"analysis_cfg": ana, "checkpoint_mtime": path.stat().st_mtime}
            keep = set()
            for f in folder.glob("seed*.json"):
                d = json.loads(f.read_text())
                if d.get("provenance") == stamp and d["seed"] in info["seeds"] and f.with_suffix(".npz").exists():
                    keep.add(d["seed"])
            for f in folder.glob("seed*"):
                if int(f.stem[4:]) not in keep:
                    f.unlink()
            for k, s in enumerate(info["seeds"]):
                if s in keep:
                    log(f"  seed {s}: already analysed")
                    continue
                r = X.analyse_seed(p, k, s, ana, res, f"{n}_{which}", a.device, provenance=stamp)
                log(f"  seed {s}: oscillates for I_cc {r['osc_range']}, groups {r['groups']}")
            p, info = load_networks(path, "init")
            X.untrained_control(p, info["seeds"], ana, res, f"{n}_untrained", a.device)

    if "report" in a.stages:
        red = json.loads((res / "reduced.json").read_text())
        rows = verdict.reduced_rows(red)
        verdict.write(rows, res, "verdict_reduced")
        plots.reduced_figures(red, res / "reduced.npz", fig)
        logs = {n: json.loads((res / "rnn" / n / "train_log.json").read_text()) for n in runs}
        plots.training_curves(logs, fig)
        for n, c in runs.items():
            tag = f"{n}_{c['analyse']}"
            seeds = sorted((json.loads(f.read_text()) for f in (res / "rnn" / tag).glob("seed*.json")), key=lambda s: s["seed"])
            best = [np.inf if e is None else e for e in logs[n]["best_rmse"]]
            rr = verdict.rnn_rows(seeds, best, len(c["seeds"]))
            verdict.write(rr, res, f"verdict_{tag}")
            npz = [np.load(res / "rnn" / tag / f"seed{s['seed']}.npz") for s in seeds]
            if seeds:
                plots.rnn_summary(seeds, npz, fig, tag)
            for s, d in zip(seeds, npz):
                plots.rnn_seed_figures(s, d, fig / "seeds", tag)
            rows = rows + [dict(r, id=f"{r['id']} ({n})") for r in rr]
        if a.smoke:
            log("claims table written, but smoke numbers are not results")
        else:
            for r in rows:
                print(f"{r['id']:18s} {r['status']:15s} {r['ours']}")
    import resource
    log(f"done; peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB, peak GPU "
        f"{X.torch.cuda.max_memory_reserved() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
