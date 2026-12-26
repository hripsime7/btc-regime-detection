"""Variance ratios and momentum gain (paper Section 6.4, Table 5). Newey-West errors, 24 lags."""

import io, contextlib, numpy as np, pandas as pd, warnings, statsmodels.api as sm
from statsmodels.tsa.stattools import bds

warnings.filterwarnings("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    import regimes3 as m3
c, r, SPLIT, REG = m3.c, m3.r.dropna(), m3.SPLIT, m3.REG
P = {"2018-21": r[r.index < SPLIT], "2022-26": r[r.index >= SPLIT]}


def acf(x, k):
    x = x - x.mean()
    return (x[k:] * x[:-k]).sum() / (x * x).sum()


def vr_test(x, q):
    x = x.values - x.values.mean()
    n = len(x)
    s1 = (x**2).sum() / n
    xq = np.convolve(x, np.ones(q), "valid")
    sq = (xq**2).sum() / (n * q)
    vr = sq / s1
    d = x**2
    den = (d.sum()) ** 2
    theta = sum((2 * (q - j) / q) ** 2 * (d[j:] * d[:-j]).sum() / den * n for j in range(1, q))
    return vr, (vr - 1) / np.sqrt(theta / n)


print("ACF of hourly log returns, lags 1,2,3,6,12,24")
for p, x in P.items():
    print(
        p,
        [round(acf(x.values, k), 4) for k in [1, 2, 3, 6, 12, 24]],
        " 95%% band +-%.3f" % (1.96 / np.sqrt(len(x))),
    )
print("\nLo-MacKinlay variance ratios (heteroskedasticity-robust z) -> 1 = Brownian/random walk")
for p, x in P.items():
    print(p, {q: "%.3f (z=%.2f)" % vr_test(x, q) for q in [2, 4, 8, 24, 72]})


# ---------- momentum gain: r_{t+1} = a * m_t(lambda) + e ; EWMA m_t = lam*m_{t-1} + (1-lam) r_t
def mom(lam):
    return m3.r.ewm(alpha=1 - lam, adjust=False).mean()


fwd = m3.r.shift(-1)


def fit(lam, mask, extra=None):
    d = pd.DataFrame({"y": fwd, "m": mom(lam)}).loc[mask].dropna()
    res = sm.OLS(d.y * 1e4, sm.add_constant(d.m * 1e4)).fit(cov_type="HAC", cov_kwds={"maxlags": 24})
    return res.params["m"], res.tvalues["m"], res.rsquared, len(d)


tr, te = (c.index < SPLIT), (c.index >= SPLIT)
print("\nMomentum gain a (r_{t+1} on EWMA momentum m_t), HAC t-stats")
rows = []
for lam in [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]:
    a1, t1, R1, _ = fit(lam, tr)
    a2, t2, R2, _ = fit(lam, te)
    rows.append(
        dict(
            lam=lam,
            a_train=a1,
            t_train=t1,
            R2_train=R1 * 100,
            a_test=a2,
            t_test=t2,
            R2_test=R2 * 100,
            rho1_impl_train=a1 * (1 - lam),
        )
    )
print(pd.DataFrame(rows).round(3).to_string(index=False))
# out-of-sample R2 with lambda & a frozen from training
best = max(rows, key=lambda x: x["R2_train"])
lam = best["lam"]
a_tr = best["a_train"]  # slope is dimensionless (bp per bp), so it transfers directly to the test period
d = pd.DataFrame({"y": fwd * 1e4, "m": mom(lam) * 1e4}).loc[te].dropna()
pred = a_tr * d.m
oos = 1 - ((d.y - pred) ** 2).sum() / (d.y**2).sum()
print(f"\nBest train lambda={lam}; out-of-sample R2 (Campbell-Thompson, vs zero forecast) = {oos*100:.4f}%")

# ---------- regime-dependent momentum gain (rule regime: trend vs flat)
print("\nMomentum gain by RULE regime (lambda=%.2f): a, HAC t, n" % lam)
for p, mask in [("2018-21", tr), ("2022-26", te)]:
    out = {}
    for nm, sel in [
        ("trend(+-1)", REG["Rule"] != 0),
        ("flat(0)", REG["Rule"] == 0),
        ("bull", REG["Rule"] == 1),
        ("bear", REG["Rule"] == -1),
    ]:
        a, t, R2, n = fit(lam, mask & sel.reindex(c.index).fillna(False).values)
        out[nm] = "a=%.3f t=%.2f n=%d" % (a, t, n)
    print(p, out)
print("\nMomentum gain by volatility tercile (24h vol, train-based cut), lambda=%.2f" % lam)
rv = m3.r.rolling(24).std()
cuts = rv[tr].quantile([1 / 3, 2 / 3]).values
for p, mask in [("2018-21", tr), ("2022-26", te)]:
    out = {}
    for nm, sel in [
        ("low", rv < cuts[0]),
        ("mid", (rv >= cuts[0]) & (rv < cuts[1])),
        ("high", rv >= cuts[1]),
    ]:
        a, t, R2, n = fit(lam, mask & sel.values)
        out[nm] = "a=%.3f t=%.2f n=%d" % (a, t, n)
    print(p, out)

# ---------- BDS on vol-standardised returns, by calendar year
print(
    "\nBDS test (m=2..5, eps=1.0 sd) on EWMA-vol-standardised returns, by year (z-stats; |z|>1.96 rejects iid)"
)
vol = np.sqrt((m3.r**2).ewm(alpha=0.06, adjust=False).mean()).shift(1)
zr = (m3.r / vol).dropna()
for y in range(2018, 2027):
    x = zr[zr.index.year == y].values
    if len(x) < 2000:
        continue
    s, pv = bds(x, max_dim=5, distance=1.0)
    print(y, len(x), "z:", np.round(s, 2), " p:", np.round(pv, 3))
