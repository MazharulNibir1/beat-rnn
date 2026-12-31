"""Which law does the period follow near the onset of oscillation?  (E1 onset test, see DESIGN.md)

Laws, for distance d = |cue - onset| > 0:
  finite   T = a + b d   or  T = a + b sqrt(d)     Hopf; or two cycles born together
  log      T = a - b ln(d)                         cycle hits a saddle that survives (homoclinic)
  sqrt     T = a + b / sqrt(d)                     fixed points merge on the cycle (SNIC)
b >= 0 for log and sqrt. The onset itself is uncertain, so every law may shift d by a small delta >= 0.
"""
import numpy as np

BASIS = {"finite_lin": lambda d: d, "finite_root": np.sqrt, "log": lambda d: -np.log(d), "sqrt": lambda d: d**-0.5}
CLASS = {"finite_lin": "finite", "finite_root": "finite", "log": "log", "sqrt": "sqrt"}


def fit(d, T):
    """Relative RMS residual of the best fit of each law."""
    d, T = np.asarray(d, float), np.asarray(T, float)
    out = {}
    for name, f in BASIS.items():
        best = np.inf
        for delta in np.r_[0, d.min() * np.logspace(-2, 0.5, 26)]:
            X = np.c_[np.ones_like(d), f(d + delta)] / T[:, None]
            c, *_ = np.linalg.lstsq(X, np.ones_like(T), rcond=None)
            if name in ("log", "sqrt") and c[1] <= 0:
                continue
            best = min(best, np.sqrt(np.mean((X @ c - 1)**2)))
        out[name] = best
    return out


def classify(d, T, margin=2.0, flat=0.03):
    """'finite', 'log', 'sqrt', or 'undetermined' if the runner-up class fits within `margin` of the best.

    A period that changes by less than `flat` over the sampled range fits every law with b near 0. It is called
    'finite', which here means only: no divergence larger than `flat` was seen. The change is taken between the
    mean of the three nearest and three farthest points.
    """
    r = fit(d, T)
    i = np.argsort(d); T = np.asarray(T, float)
    is_flat = abs(T[i[:3]].mean() / T[i[-3:]].mean() - 1) < flat
    by = {}
    for k, v in r.items():
        by[CLASS[k]] = min(by.get(CLASS[k], np.inf), v)
    o = sorted(by, key=by.get)
    if is_flat:
        return "finite", by
    return (o[0] if by[o[1]] >= margin * max(by[o[0]], 1e-12) else "undetermined"), by
