"""Statistics fixed in CONFIRM_TEMPO.md. One integer score per network; the network is the unit of analysis."""
import itertools

import numpy as np
from scipy.stats import t as student

MARGIN = 1 / 14          # smallest difference that matters: one lost tempo (of 7) in every second network
ALPHA = 0.05


def perm_test(a, b):
    """Exact two-sided permutation p for a difference in mean. a, b: integer scores. Valid with ties and zero variance."""
    a, b = [int(v) for v in a], [int(v) for v in b]
    n, x = len(a), a + b
    ways = [dict() for _ in range(n + 1)]                # ways[k][s] = number of k-subsets with sum s
    ways[0][0] = 1
    for v in x:
        for k in range(n - 1, -1, -1):
            for s, c in ways[k].items():
                ways[k + 1][s + v] = ways[k + 1].get(s + v, 0) + c
    N, tot = len(x), sum(x)
    d = lambda s: abs(s * N - tot * n)                   # proportional to |mean(a) - mean(b)|, exact integers
    obs, W = d(sum(a)), ways[n]
    return sum(c for s, c in W.items() if d(s) >= obs) / sum(W.values())


def sign_flip(d):
    """Exact two-sided sign-flip p for paired integer differences."""
    ways = {0: 1}
    for v in (abs(int(q)) for q in d):
        new = {}
        for s, c in ways.items():
            for z in (v, -v):
                new[s + z] = new.get(s + z, 0) + c
        ways = new
    o = abs(int(sum(int(q) for q in d)))
    return sum(c for s, c in ways.items() if abs(s) >= o) / sum(ways.values())


def interval(a, b, level):
    """Difference in mean and Welch-type interval, min(n) - 1 degrees of freedom. a, b: scores as fractions of 1.

    A group at the ceiling has zero sample variance, which would make the interval too narrow. So no group's SD may be
    below the SD it would have if one of its networks had lost one of the 7 tempi.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    sd = lambda v: max(v.std(ddof=1), 1 / (7 * np.sqrt(len(v))))
    se = np.sqrt(sd(a)**2 / len(a) + sd(b)**2 / len(b))
    h = student.ppf(.5 + level / 2, min(len(a), len(b)) - 1) * se
    d = a.mean() - b.mean()
    return float(d), float(d - h), float(d + h)


def holm(p):
    p, o, run, out = np.asarray(p, float), np.argsort(p), 0.0, np.zeros(len(p))
    for i, k in enumerate(o):
        run = max(run, min(1.0, p[k] * (len(p) - i)))
        out[k] = run
    return out.tolist()


def decide(ref, others, trials):
    """ref, others[name]: integer scores out of `trials`. Primary contrasts ref - other, one row per other."""
    names = list(others)
    adj = holm([perm_test(ref, others[k]) for k in names])
    out = {}
    for k, p in zip(names, adj):
        d, lo, hi = interval(np.asarray(ref) / trials, np.asarray(others[k]) / trials, 1 - ALPHA / len(names))
        v = "supported" if p < ALPHA and d >= MARGIN else ("refuted" if hi < MARGIN else "inconclusive")
        out[k] = dict(difference=d, low=lo, high=hi, p_holm=p, verdict=v)
    return out


def power(n, sims=2000, seed=0):
    """Chance of each verdict for HORN (best checkpoint) if a share q of E1's lost tempi recurs. E1 scores of 7 per network."""
    r, e1, res = np.random.default_rng(seed), dict(HORN=[5, 6, 6, 5, 7, 6, 7, 5], HORNv=[3, 3, 3, 5, 3, 3, 5, 4]), {}
    for q, ei_loss in itertools.product((1, .67, .5, .25, 0), (0, .02)):
        c = dict(supported=0, refuted=0, inconclusive=0)
        for _ in range(sims):
            draw = lambda s: 7 - r.binomial(7 - r.choice(s, n), q)
            ei = r.binomial(7, 1 - ei_loss, n)
            c[decide(ei, dict(HORN=draw(e1["HORN"]), HORNv=draw(e1["HORNv"])), 7)["HORN"]["verdict"]] += 1
        res[(q, ei_loss)] = {k: round(v / sims, 2) for k, v in c.items()}
    return res


if __name__ == "__main__":
    for n in (8, 12, 16):
        for k, v in power(n).items():
            print(n, "share of E1 loss, EI loss rate:", k, v)
