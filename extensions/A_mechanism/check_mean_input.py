"""POST HOC: the existing analyses with the mean of the clipped training input noise added on the pulse channel.
Usage: check_mean_input.py <run.py arguments>   or   check_mean_input.py order <output|E> <device>
The mean is a constant drive, so it is added to each unit's bias. No existing analysis code is changed."""
import math
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import zaext  # noqa: F401
from beatrnn import analysis as A

_init = A.Net.__init__


def mean_input(cfg):
    """Mean of max(0, s N(0,1)) with s the per-step input noise of beatrnn.model.add_input_noise."""
    return math.sqrt(2 * cfg.tau / cfg.dt) * cfg.sigma_in / math.sqrt(2 * math.pi)


def init(self, *a, **k):
    _init(self, *a, **k)
    self.brec = self.brec + mean_input(self.cfg) * self.Wstim


if __name__ == "__main__":
    A.Net.__init__ = init
    if sys.argv[1] == "order":
        import run as R
        save = R.save                                  # same script, separate output file
        R.save = lambda f, q: save(f.with_name(f.name.replace("explore_order", "explore_order_mean_input")), q)
        sys.argv = ["explore_order.py", *sys.argv[2:]]
        sys.modules["run"] = R
        runpy.run_path(str(Path(__file__).parent / "explore_order.py"), run_name="__main__")
    else:
        sys.argv = ["run.py", *sys.argv[1:]]
        runpy.run_path(str(Path(__file__).parent / "run.py"), run_name="__main__")
