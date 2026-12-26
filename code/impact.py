"""Price impact (Kyle lambda, Amihud) and its link to trend-following profit (paper Section 6.5, Table 6).

Lambda uses trailing 720h of past data. It is a co-movement, not causal impact.
"""

import numpy as np, pandas as pd, warnings, statsmodels.api as sm
import os

DATA = os.environ.get("BTC_CSV", "BTCUSDT_1h_1_Jan_2018.csv")  # hourly Binance CSV
OUT = os.environ.get("OUT_DIR", ".")  # output folder
warnings.filterwarnings("ignore")
raw = pd.read_csv(DATA, parse_dates=["open_time"]).set_index("open_time").sort_index()
c = raw.close
r = np.log(c).diff()
S = "2022-01-01"
usd_m = raw.volume * c / 1e6  # dollar volume, $m
ofi = (2 * raw.taker_buy_base - raw.volume) * c / 1e6  # net aggressive buying, $m
rb = r * 1e4
W = 720
lam = (
    rb.rolling(W).cov(ofi) / ofi.rolling(W).var()
)  # Kyle lambda: bp per $m of net taker flow (30-day window, past only)
amihud = (rb.abs() / usd_m).rolling(W).median()  # bp per $m traded (illiquidity)
print(
    "Kyle lambda (bp per $m net flow) by year, full-year OLS + median of rolling 30d estimate; Amihud median; mean $m volume/h"
)
rows = []
for y in range(2018, 2027):
    k = raw.index.year == y
    d = pd.DataFrame({"r": rb[k], "o": ofi[k]}).dropna()
    rows.append(
        dict(
            year=y,
            lam_ols=np.polyfit(d.o, d.r, 1)[0],
            lam_roll_med=lam[k].median(),
            amihud=amihud[k].median(),
            usd_vol_m=usd_m[k].mean(),
            neg_lam_share=(lam[k] <= 0).mean(),
        )
    )
Y = pd.DataFrame(rows).set_index("year")
print(Y.round(3).to_string())
loglam = np.log(lam.where(lam > 0))
logam = np.log(amihud)
m = rb.ewm(alpha=0.5, adjust=False).mean()
fwd = rb.shift(-1)
vol = np.log(r.rolling(24).std())
ema = lambda n: c.ewm(span=n, adjust=False).mean()
pos = np.sign(ema(20) - ema(50))
gross = pos * fwd
z = lambda s: (s - s.mean()) / s.std()
D = pd.DataFrame(
    {
        "y": fwd,
        "m": m,
        "lam": z(loglam),
        "ami": z(logam),
        "vol": z(vol),
        "t": (c.index.year + c.index.dayofyear / 365.25 - 2018) / 4.5 - 1,
    }
).dropna()


def inter(d, cols):
    X = pd.DataFrame({"m": d.m})
    for k in cols:
        X["m_" + k] = d.m * d[k]
        X[k] = d[k]
    res = sm.OLS(d.y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 24})
    return res


print("\nHourly interaction regressions: r_{t+1} = a*m + b*m*X (z-scored, past-only lambda); HAC t")
for lab, msk in [("pooled", D.index > D.index[0]), ("2018-21", D.index < S), ("2022-26", D.index >= S)]:
    d = D[msk]
    for cols in [["lam", "vol"], ["lam", "vol", "t"]] if lab == "pooled" else [["lam", "vol"]]:
        res = inter(d, cols)
        print(
            lab,
            "+".join(cols),
            {k: "%.3f (%.1f)" % (res.params[k], res.tvalues[k]) for k in ["m"] + ["m_" + q for q in cols]},
            "n=%d" % len(d),
        )
print("\nSame with Amihud illiquidity instead of Kyle lambda")
for lab, msk in [("pooled", D.index > D.index[0]), ("2018-21", D.index < S), ("2022-26", D.index >= S)]:
    d = D[msk]
    res = inter(d, ["ami", "vol"])
    print(lab, {k: "%.3f (%.1f)" % (res.params[k], res.tvalues[k]) for k in ["m", "m_ami", "m_vol"]})
# ---- EMA20/50 gross edge by tercile of past lambda (terciles from pooled sample)
G = pd.DataFrame({"g": gross, "lam": loglam}).dropna()
G["q"] = pd.qcut(G.lam, 3, labels=["low impact", "mid", "high impact"])
print("\nEMA20/50 gross edge (bp/h, HAC t) by tercile of trailing Kyle lambda")
for lab, msk in [("pooled", G.index > G.index[0]), ("2018-21", G.index < S), ("2022-26", G.index >= S)]:
    out = {}
    for q in ["low impact", "mid", "high impact"]:
        d = G[msk & (G.q == q).values].g
        if len(d) > 300:
            rr = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 24})
            out[q] = "%.2f (%.1f) n=%d" % (rr.params[0], rr.tvalues[0], len(d))
    print(lab, out)


# ---- monthly panel: strategy edge on LAGGED lambda, controlling vol, |trend|, time
def strat(nm):
    if nm == "EMA20/50":
        p = np.sign(ema(20) - ema(50))
    elif nm == "EMA50/200":
        p = np.sign(ema(50) - ema(200))
    else:
        hi, lo = raw.high.rolling(55).max().shift(1), raw.low.rolling(55).min().shift(1)
        p = pd.Series(np.where(c > hi, 1, np.where(c < lo, -1, np.nan)), index=c.index).ffill().fillna(0)
    return p * fwd


M = (
    pd.DataFrame({"lam": loglam, "ami": logam, "vol": vol, "ret": r})
    .resample("MS")
    .agg({"lam": "mean", "ami": "mean", "vol": "mean", "ret": "sum"})
)
M["abs_trend"] = M.ret.abs()
M["lam_l"] = M.lam.shift(1)
M["ami_l"] = M.ami.shift(1)
M["t"] = np.arange(len(M)) / 12.0
print(
    "\nMONTHLY panel: strategy gross edge (bp/h) on lagged log-lambda, controlling vol, |monthly return|, time (HAC 3). coef on lam_l (t)"
)
rowsP = []
for nm in ["EMA20/50", "EMA50/200", "Donchian55"]:
    M["edge"] = strat(nm).resample("MS").mean()
    d = M.dropna(subset=["edge", "lam_l", "vol", "abs_trend"])
    for spec, cols in [
        ("lam_l only", ["lam_l"]),
        ("+vol+|trend|", ["lam_l", "vol", "abs_trend"]),
        ("+vol+|trend|+time", ["lam_l", "vol", "abs_trend", "t"]),
    ]:
        dz = d[cols + ["edge"]].copy()
        dz[cols] = (dz[cols] - dz[cols].mean()) / dz[cols].std()
        res = sm.OLS(dz.edge, sm.add_constant(dz[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        rowsP.append(
            dict(strategy=nm, spec=spec, coef_lam_l=res.params["lam_l"], t=res.tvalues["lam_l"], n=len(dz))
        )
P = pd.DataFrame(rowsP)
print(P.round(3).to_string(index=False))
M.to_csv(os.path.join(OUT, "monthly_impact.csv"))
Y.to_csv(os.path.join(OUT, "impact_by_year.csv"))
P.to_csv(os.path.join(OUT, "impact_monthly_panel.csv"), index=False)
# ---- bound in real units: followers' net aggressive flow compatible with focal drift bound
lam_p = {"2018-21": lam[lam.index < S].median(), "2022-26": lam[lam.index >= S].median()}
volp = {"2018-21": usd_m[usd_m.index < S].mean(), "2022-26": usd_m[usd_m.index >= S].mean()}
for p, bound in [("2018-21", 0.078), ("2022-26", 0.049)]:
    print(
        f"{p}: median lambda {lam_p[p]:.3f} bp/$m; mean volume ${volp[p]:.0f}m/h; focal-drift bound {bound} bp/h => net follower flow <= ${bound/lam_p[p]:.2f}m/h = {100*bound/lam_p[p]/volp[p]:.2f}% of hourly volume"
    )
