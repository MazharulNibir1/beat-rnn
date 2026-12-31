"""POST HOC: compares clean, mean-input and full-noise results from saved files. Writes results_noise_check/summary.json."""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).parent
O = R / "results_noise_check"
L = lambda d: [json.loads((d / f"seed{i}.json").read_text()) for i in range(12)]
fam = lambda rec, k: [v for c, v in rec.items() if c == k or (c.startswith(k + "_") and c[len(k) + 1:].isdigit())]
med = lambda v: round(float(np.median(v)), 2)
out = {}
print("E1a, planned rhythm rule: median share of 12 cues kept (Int-I / matched Tap-I / all Tap-I), verdicts")
for name, d in (("corrected clean", R / "results_regrouped/e1a"), ("corrected mean", O / "mean_corrected/e1a"), ("planned clean", R / "results/e1a"), ("planned mean", O / "mean_planned/e1a")):
    A = L(d)
    f = [a["summary"]["frac_oscillating"] for a in A]
    v = [a["summary"]["verdict"] for a in A]
    kept = [r["ratio"] for a in A for r in a["records"] if r["cond"] == "IntI_1.0" and r["cue"] != 0.5 and r["label"] == "oscillating"]
    out["E1a " + name] = {"IntI": med([q["IntI_1.0"] for q in f]), "sub": med([np.mean([x for k, x in q.items() if k.startswith("TapIsub_")]) for q in f]), "TapI": med([q["TapI_1.0"] for q in f]),
                          "verdicts": {k: v.count(k) for k in set(v)}, "n_cues": min(a["n_cues"] for a in A), "beats_sub": sum(a["summary"]["IntI"] < a["summary"]["TapIsub_median"] for a in A),
                          "kept": len(kept), "kept_ratio": med(kept), "n_IntI": [min(a["groups"]["IntI"] for a in A), max(a["groups"]["IntI"] for a in A)]}
    print(" ", name, out["E1a " + name])
print("All inhibitory units in groups, planned rhythm rule, 7 cues")
for ref in ("E", "output"):
    for name, f in (("clean", R / f"results/explore_order_{ref}.json"), ("mean", R / f"results/explore_order_mean_input_{ref}.json")):
        q = list(json.loads(f.read_text()).values())
        x = {k: med([np.mean(np.array(fam(s["records"], k)) > 0) for s in q]) for k in ("allI_1", "allI_phase4", "allI_rand4", "allI_phase8", "allI_rand8")}
        c = [[s["records"]["allI_phase8"][i] for s in q] for i in range(7)]
        x["phase8 lost by cue"] = [sum(z == 0 for z in v) for v in c]
        x["phase8 ratio by cue"] = [med([z for z in v if z > 0]) for v in c]
        x["wins8"] = sum(np.mean(np.array(fam(s["records"], "allI_phase8")) > 0) > np.mean(np.array(fam(s["records"], "allI_rand8")) > 0) for s in q)
        out[f"order {ref} {name}"] = x
        print(" ", ref, name, x)
print("Spectral rule, corrected groups, 7 cues")
F = L(O / "full_noise")
for m in ("clean", "mean", "full"):
    x = {}
    for k in ("IntI", "sub", "TapI", "allI_1", "phase4", "rand4", "phase8", "rand8"):
        x[k] = med([np.mean([z["kept"] for v in fam(s[m]["records"], k) for z in v]) for s in F])
    p = [[v for s in F for v in s[m]["records"]["phase8"] if v["cue"] == c] for c in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
    x["phase8 lost by cue"] = [sum(not z["kept"] for z in v) for v in p]
    x["phase8 ratio by cue"] = [med([z["ratio"] for z in v if z["kept"]]) if any(z["kept"] for z in v) else None for v in p]
    tgt = np.array([500, 1000 / 3, 250, 200, 1000 / 6, 1000 / 7, 125])
    x["intact within 10% by cue"] = [int(sum(abs(s[m]["intact_period"][i] / tgt[i] - 1) < 0.1 for s in F)) for i in range(7)]
    x["wins8"] = sum(np.mean([z["kept"] for v in fam(s[m]["records"], "phase8") for z in v]) > np.mean([z["kept"] for v in fam(s[m]["records"], "rand8") for z in v]) for s in F)
    x["wins IntI<sub"] = sum(np.mean([z["kept"] for v in fam(s[m]["records"], "IntI") for z in v]) < np.mean([z["kept"] for v in fam(s[m]["records"], "sub") for z in v]) for s in F)
    out["spectral " + m] = x
    print(" ", m, x)
if (O / "mean_planned/e2/seed11.json").exists():
    for name, d in (("clean", R / "results/e2"), ("mean", O / "mean_planned/e2")):
        D = L(d)
        v = [q["published"]["verdict"] for q in D]
        out["E2 " + name] = {**{k: med([q["published"]["median"][k] for q in D]) for k in ("cos", "wrong_group", "shift_median", "sinusoid", "gain_ratio")}, "published": {k: v.count(k) for k in set(v)},
                             "own": sorted({q["own"]["verdict"] for q in D}), "linear": sum(q["linear"] for q in D)}
        print("E2", name, out["E2 " + name])
(O / "summary.json").write_text(json.dumps(out, indent=1, default=int))
