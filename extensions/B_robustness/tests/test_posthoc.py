"""Checks of the post hoc measurement code (CPU)."""
import ast
from pathlib import Path

import numpy as np

SRC = (Path(__file__).resolve().parents[1] / "posthoc/tempo_hold.py").read_text()
ns = {"np": np}
from hornbeat.sim import _cycles  # noqa: E402
ns["_cycles"] = _cycles
for node in ast.parse(SRC).body:                        # only the two measures; the script itself needs a GPU
    if isinstance(node, ast.FunctionDef) and node.name in ("spectral", "crossing"):
        exec(ast.unparse(node), ns)


def test_both_period_measures_recover_trained_tempi():
    for f in range(2, 9):
        t = np.arange(5000) / 1000
        o = .5 + .5 * np.cos(2 * np.pi * f * t + .7)
        assert abs(ns["spectral"](o) * f / 1000 - 1) < .02 and abs(ns["crossing"](o)[0] * f / 1000 - 1) < .01
        assert abs(ns["spectral"](o[:1000]) * f / 1000 - 1) < .1       # the short window used at 0-1 s


def test_silence_is_not_a_tempo():
    assert np.isnan(ns["spectral"](np.full(5000, .3))) and np.isnan(ns["crossing"](np.full(5000, .3))[0])
