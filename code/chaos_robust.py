"""Chaos robustness: instability and chaos onset gains over 1,000 random parameter sets (paper Section 6.3)."""

import os
import numpy as np

rs = np.random.RandomState(1)
NP = 1000
g = rs.uniform(0.5, 6, NP)
th = rs.uniform(0.5, 4, NP)
lam = rs.uniform(0.2, 0.95, NP)
rho = rs.uniform(0.2, 0.95, NP)
S_ = rs.uniform(0.5, 6, NP)
nu = rs.uniform(0.3, 0.95, NP)
beta = rs.uniform(0.05, 2, NP)
agrid = np.linspace(0.05, 8, 80)
NG = len(agrid)


def rep(v):
    return np.repeat(v, NG)


G, TH, LAM, RHO, SS, NU, BE = map(rep, (g, th, lam, rho, S_, nu, beta))
A = np.tile(agrid, NP)
K = 2 * A / G  # a = k*g*0.5


def step(X, Kv):
    x, m, u = X[:, 0], X[:, 1], X[:, 2]
    pc = np.tanh(G * m)
    pf = -np.tanh(TH * x)
    n = 1 / (1 + np.exp(-np.clip(BE * u, -50, 50)))
    r = Kv * (n * pc + (1 - n) * pf)
    return np.stack([NU * x + r, LAM * m + (1 - LAM) * r, RHO * u + (1 - RHO) * SS * r * (pc - pf)], 1)


X = rs.randn(NP * NG, 3) * 0.1
eps = 1e-8
X2 = X + eps * np.array([1, 0, 0])
acc = np.zeros(NP * NG)
T, burn = 3000, 800
for t in range(T):
    X = step(X, K)
    X2 = step(X2, K)
    d = np.maximum(np.linalg.norm(X2 - X, axis=1), 1e-300)
    if t >= burn:
        acc += np.log(d / eps)
    X2 = X + (X2 - X) * (eps / d)[:, None]
LE = (acc / (T - burn)).reshape(NP, NG)
unst = []
chaos = []
for i in range(NP):
    w = np.where(LE[i] > -0.01)[0]
    unst.append(agrid[w[0]] if len(w) else np.nan)
    c = np.where(LE[i] > 0.01)[0]
    chaos.append(agrid[c[0]] if len(c) else np.nan)
unst = np.array(unst)
chaos = np.array(chaos)
print("sets", NP, "gain grid max", agrid.max())
print("unstable within grid:", np.isfinite(unst).mean())
print("unstable gain percentiles 1,5,50:", np.nanpercentile(unst, [1, 5, 50]))
print("min unstable", np.nanmin(unst))
print("chaotic within grid:", np.isfinite(chaos).mean())
if np.isfinite(chaos).any():
    print("chaos onset percentiles 1,5,50:", np.nanpercentile(chaos, [1, 5, 50]), "min", np.nanmin(chaos))
np.savez(os.path.join(os.environ.get("OUT_DIR", "."), "chaos_robust_out.npz"), unst=unst, chaos=chaos)
