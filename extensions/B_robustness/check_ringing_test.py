"""Synthetic check of the ringing test: do starts of different size converge? (CPU, untrained toy HORNs)"""
import numpy as np
from numba import njit

@njit
def run(W, v, w2, g2, al, c, x0, T, win):
    n = len(c); x = x0.copy(); y = np.zeros(n); out = np.zeros(T//win); rn = 1/np.sqrt(n)
    xs = al*np.tanh(c)/w2                      # the single resting state when v = 0
    for t in range(T):
        y = y + al*np.tanh(rn*(W@y + v*x) + c) - g2*y - w2*x; x = x + y
        k = t//win
        if k < len(out): out[k] = max(out[k], np.sqrt(np.sum((x-xs)**2)))
    return out

def rho(W, w2, g2, al, c):
    n = len(c); A = (al*(1-np.tanh(c)**2)/np.sqrt(n))[:, None]*W + np.eye(n) - np.diag(g2)
    O = np.diag(w2); return abs(np.linalg.eigvals(np.block([[np.eye(n)-O, A], [-O, A]]))).max()

def main():
    rng = np.random.default_rng(1); n = 6; al = np.full(n, .04); w = 2*np.pi*rng.uniform(2, 8, n)/1000; c = rng.normal(size=n)*.3
    Z = np.zeros((n, n)); K = rng.normal(size=(n, n))
    def tuned(target, gam):                    # scale random coupling until the resting state has growth `target` per ms
        lo, hi = 0., 200.
        for _ in range(60):
            m = .5*(lo+hi)
            if np.log(rho(K*m, w**2, np.full(n, 2*gam), al, c)) > target: hi = m
            else: lo = m
        return K*hi
    cases = [("no recurrence, gamma 1e-5 (rings for minutes)", Z, 1e-5), ("no recurrence, gamma 3e-4 (search floor)", Z, 3e-4),
             ("recurrent, resting state just stable (-1e-5/ms)", tuned(-1e-5, .003), .003),
             ("recurrent, weakly self-sustained (+1e-4/ms)", tuned(1e-4, .003), .003),
             ("recurrent, clearly self-sustained (+2e-3/ms)", tuned(2e-3, .003), .003)]
    print("spread = SD of log amplitude over starts x0.25, x0.5, x1, x2, x4. Persistence = amplitude now / amplitude at 1-2 s, start x1")
    base = rng.normal(size=n)*.5
    for nm, W, g in cases:
        xs = al*np.tanh(c)/w**2
        A = np.array([run(W, np.zeros(n), w**2, np.full(n, 2*g), al, c, xs+s*base, 50000, 1000) for s in (.25, .5, 1, 2, 4)])
        L = np.log(np.maximum(A, 1e-300)); r = L.std(0)/L[:, 0].std()
        print(f"{nm:50s} rho-1 {rho(W, w**2, np.full(n, 2*g), al, c)-1:+.1e} | persistence 20 s {A[2,19]/A[2,1]:.2g}, 50 s {A[2,49]/A[2,1]:.2g} | spread left 20 s {r[19]:.2f}, 50 s {r[49]:.2f}")
    # network with self-feedback v: number of resting states and determinant formula
    bad = 0; worst = 0
    for _ in range(300):
        n = rng.integers(1, 12); w2 = rng.uniform(.01, .06, n)**2; a = rng.uniform(.01, .1, n); W = rng.normal(size=(n, n)); c = rng.normal(size=n)
        g2 = rng.uniform(0, .05, n); v = rng.uniform(0, 3, n)*w2*np.sqrt(n)/a; x = np.zeros(n)
        for _ in range(5000): x = a*np.tanh(v*x/np.sqrt(n)+c)/w2
        D = a*(1-np.tanh(v*x/np.sqrt(n)+c)**2)/np.sqrt(n); P = np.diag(D*v-w2); A = np.eye(n)+D[:, None]*W-np.diag(g2)
        M = np.block([[np.eye(n)+P, A], [P, A]]); d = np.linalg.det(M-np.eye(2*n)); f = np.prod(w2-D*v)
        worst = max(worst, abs(abs(d)/abs(f)-1))
    print(f"network with v: |det(M-I)| = product of (omega_i^2 - alpha_i g_i v_i/sqrt(n)); worst relative error {worst:.1e}")
main()
