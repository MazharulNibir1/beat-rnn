"""Synthetic check of the onset test: systems whose onset type is known (CPU, no training)."""
import sys
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, str(Path(__file__).resolve().parent))
from onset_law import classify

G2, OM2 = 0.2, 0.01; AL = OM2 * 0.5      # overdamped units: position coupling then gives a Wilson-Cowan pair

@njit
def deriv(k, s, p):
    x, y = s
    if k == 1:                           # Bogdanov-Takens normal form, stable cycle ends on a surviving saddle
        return np.array([y, p - x + x*x - x*y])
    r2 = x*x + y*y                       # k == 2: stable and unstable cycles born together, then rotate
    g = p - 0.25 + r2 - r2*r2
    w = 1 + 0.5 * (r2 - 0.5)
    return np.array([g*x - w*y, g*y + w*x])

@njit
def period(kind, p, cap, warm, h):
    """Mean period (ms) from upward crossings of a section, or 0 if none / not sustained. Steps are 1 ms for HORNs."""
    if kind == 0: s = np.array([.3, -.3, 0., 0.]); lev = 0.0
    elif kind >= 3: s = np.array([5., 0.]); lev = 0.0
    elif kind == 1: s = np.array([0.5*(1-np.sqrt(1-4*p)) + .05, 0.]); lev = 0.0
    else: s = np.array([1., 0.]); lev = 0.0
    n = int((cap*6 + warm)/h); last = -1.; tot = 0.; m = 0; prev = 0.; amp = 0.
    w2 = (2*np.pi*4/1000)**2; ga = 0.02 if kind == 3 else 0.03; al = 0.04
    for i in range(n):
        if kind == 0:
            a = np.tanh(.5*(10*s[0] - 10*s[1] + p)); b = np.tanh(.5*(10*s[0] + 2*s[1] - 1))
            s[2] += AL*a - G2*s[2] - OM2*s[0]; s[3] += AL*b - G2*s[3] - OM2*s[1]
            s[0] += s[2]; s[1] += s[3]; q = s[0]
        elif kind >= 3:                  # published velocity-coupled HORN unit; the cue p enters inside tanh
            s[1] += al*np.tanh(1.0*s[1] + p) - ga*s[1] - w2*s[0]; s[0] += s[1]
            q = s[1]
        else:
            k1 = deriv(kind, s, p); k2 = deriv(kind, s+.5*h*k1, p); k3 = deriv(kind, s+.5*h*k2, p); k4 = deriv(kind, s+h*k3, p)
            s = s + h/6*(k1+2*k2+2*k3+k4); q = s[1]
        if not abs(q) < 1e6: return 0.
        if i*h > warm:
            amp = max(amp, abs(q))
            if prev < lev <= q:
                t = (i - 1 + (lev-prev)/(q-prev))*h
                if last >= 0: tot += t-last; m += 1
                last = t
                if m >= 4: break
        prev = q
    return tot/m if m >= 2 and amp > 1e-4 else 0.

def onset(kind, lo, hi, cap, warm, h):    # lo silent, hi oscillating
    for _ in range(45):
        mid = .5*(lo+hi)
        if period(kind, mid, cap, warm, h) > 0: hi = mid
        else: lo = mid
        if abs(hi-lo) < 1e-9*max(1, abs(hi)): break
    return hi

def curves():
    d = np.logspace(-5, -2, 16)
    out = {}
    # name: kind, silent side, oscillating side, cap, warm-up, step, cue scale, expected
    for name, (k, lo, hi, cap, warm, h, sc, exp) in {
        "HORN pair, position coupling (3 fixed points -> 1)": (0, -3.5, -3.0, 20000., 5000., 1., 1., "sqrt"),
        "Bogdanov-Takens cycle onto a saddle": (1, None, None, 300., 1500., .02, 1., "log"),
        "HORN unit, light damping (resting state turns stable at cue 0.8814, cycle outlives it)": (3, 1.5, 0.0, 20000., 400000., 1., 1., "finite"),
        "HORN unit, heavier damping (Hopf predicted at cue 0.5493 by SI Eq. 34)": (4, 1.5, 0.0, 20000., 400000., 1., 1., "finite"),
        "two cycles born together": (2, -.05, .05, 300., 3000., .02, 1., "finite")}.items():
        if k == 1:                       # cycle exists between Hopf (p = 0) and homoclinic (p near -6/25)
            g = np.linspace(-.01, -.4, 40); on = [period(k, q, cap, warm, h) > 0 for q in g]
            j = max(i for i, v in enumerate(on) if v); lo, hi = g[j+1], g[j]
        c = onset(k, lo, hi, cap, warm, h); sg = np.sign(hi-lo)
        T = np.array([period(k, c+sg*x*sc, cap, warm, h) for x in d]); ok = T > 0
        out[name] = (d[ok], T[ok], exp, c)
    return out

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("PART 1: simulated systems, onset found by bisection, 5 distances per decade, 1e-5 to 1e-2")
    for name, (d, T, exp, c) in curves().items():
        s = np.polyfit(np.log(d), np.log(T), 1)[0]; mid = (d >= .99e-4)
        s2 = np.polyfit(np.log(d[mid]), np.log(T[mid]), 1)[0]
        lab, by = classify(d, T)
        row = {}
        for n in (.001, .003, .01, .03):
            L = [classify(d, T*(1+n*rng.normal(size=len(T))))[0] for _ in range(200)]
            row[n] = (np.mean([q == exp for q in L]), np.mean([q not in (exp, "undetermined") for q in L]))
        print(f"\n{name}\n  onset {c:.6f}, {len(d)} points, period {T.min():.1f} to {T.max():.1f}; old log-log slope {s:.3f} (1e-4..1e-2: {s2:.3f})")
        print(f"  expected {exp}, got {lab}; residuals " + ", ".join(f"{k} {v:.1e}" for k, v in by.items()))
        print("  with added period error, correct/wrong (rest undetermined): " + ", ".join(f"{n:.1%}: {v[0]:.0%}/{v[1]:.0%}" for n, v in row.items()))
    print("\nPART 2: idealised laws. r = share of the period at d=1e-2 that comes from the diverging term")
    for lo_d in (1e-5, 1e-4):
        d = np.logspace(np.log10(lo_d), -2, int(round(5*(-2-np.log10(lo_d))))+1)
        for n in (.001, .01):
            print(f" distances from {lo_d:.0e}, period error {n:.1%}")
            for law, f in (("sqrt", lambda x: x**-.5*.1), ("log", lambda x: -np.log(x)/np.log(100))):
                for r in (.02, .05, .1, .2, .5):
                    cnt = {}
                    for _ in range(200):
                        delta = lo_d*rng.uniform(0, 1)
                        T = 200*((1-r) + r*f(d+delta))*(1+n*rng.normal(size=len(d)))
                        k = classify(d, T)[0]; cnt[k] = cnt.get(k, 0)+1
                    print(f"   {law:4s} r={r:<4}: " + ", ".join(f"{k} {v/200:.0%}" for k, v in sorted(cnt.items(), key=lambda q: -q[1])))
            for nm, f in (("lin", lambda x: x), ("root", np.sqrt)):
                cnt = {}
                for _ in range(200):
                    T = 200*(1 + rng.uniform(-.3, .3)*f(d/1e-2))*(1+n*rng.normal(size=len(d)))
                    k = classify(d, T)[0]; cnt[k] = cnt.get(k, 0)+1
                print(f"   finite ({nm}): " + ", ".join(f"{k} {v/200:.0%}" for k, v in sorted(cnt.items(), key=lambda q: -q[1])))

    print("\nPART 3: do two fixed points of the hand-built HORN pair merge at its onset cue?")
    def count(p):
        x = np.linspace(-.4999999, .4999999, 2_000_001); z = (10*x + p - 2*np.arctanh(2*x))/10
        return int(np.sum(np.diff(np.sign(z - .5*np.tanh(.5*(10*x + 2*z - 1)))) != 0))
    lo, hi = -3.5, -3.0
    print(f"  fixed points at cue {lo}: {count(lo)}, at cue {hi}: {count(hi)}")
    for _ in range(25):
        m = .5*(lo+hi); lo, hi = (m, hi) if count(m) > 1 else (lo, m)
    print(f"  they merge at cue {hi:.5f} (period-based onset above)")
