"""Write this experiment's queue jobs. Core arms first; extra arms wait for the core finals, in the order fixed in DESIGN.md."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = HERE.parents[2] / "queue/jobs"
PY = HERE.parents[1] / ".venv/bin/python"
CORE = ["EI-RNN", "HORN", "HORN-v"]
EXTRA = ["tanh-RNN", "HORN-pos", "HORN-norec", "HORN-1freq"]


def job(i, args, after, mem, prio):
    d = dict(cwd=str(HERE), cmd=f"{PY} -W ignore run.py {args}", mem_gb=mem, ram_gb=3, priority=prio, after=after)
    tmp = JOBS / f"{i}.tmp"
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(JOBS / f"{i}.json")


finals = [f"ZB_2{k}_final_{a}" for k, a in enumerate(CORE)]
for k, a in enumerate(CORE):
    job(f"ZB_1{k}_tune_{a}", f"tune {a}", ["ZB_00_smoke"], 16, 2)
    job(finals[k], f"final {a}", [f"ZB_1{k}_tune_{a}"], 11, 2)
    job(f"ZB_3{k}_matched_{a}", f"analyse {a} --which matched", [finals[k]], 5, 2)
    job(f"ZB_4{k}_best_{a}", f"analyse {a} --which best", [finals[k]], 5, 4)
for k, a in enumerate(EXTRA):
    job(f"ZB_5{k}a_tune_{a}", f"tune {a}", finals, 16, 3)
    job(f"ZB_5{k}b_final_{a}", f"final {a}", [f"ZB_5{k}a_tune_{a}"], 11, 3)
    job(f"ZB_5{k}c_matched_{a}", f"analyse {a} --which matched", [f"ZB_5{k}b_final_{a}"], 5, 3)
for k, a in enumerate(["HORN", "HORN-v"]):
    job(f"ZB_6{k}a_final_{a}_n250", f"final {a} --n 250", [f"ZB_53b_final_HORN-1freq"], 7, 4)
    job(f"ZB_6{k}b_matched_{a}_n250", f"analyse {a} --n 250 --which matched", [f"ZB_6{k}a_final_{a}_n250"], 5, 4)
job("ZB_90_report", "report", [f"ZB_3{k}_matched_{a}" for k, a in enumerate(CORE)], 0.5, 2)
