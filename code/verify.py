"""Independent re-derivation of headline numbers plus look-ahead placebo tests. Run this first."""

import numpy as np, pandas as pd
import os

DATA = os.environ.get("BTC_CSV", "BTCUSDT_1h_1_Jan_2018.csv")  # hourly Binance CSV
OUT = os.environ.get("OUT_DIR", ".")  # output folder
df = pd.read_csv(DATA, parse_dates=["open_time"]).set_index("open_time").sort_index()
c = df.close
r = np.log(c).diff()
print(
    "bars",
    len(df),
    "| first",
    df.index[0],
    "| last",
    df.index[-1],
    "| dup idx",
    df.index.duplicated().sum(),
    "| NaN close",
    c.isna().sum(),
)
gaps = df.index.to_series().diff()
print("gaps>1h:", int((gaps > pd.Timedelta("1h")).sum()), " max gap h:", gaps.max() / pd.Timedelta("1h"))
print("hourly sd (bp): %.1f" % (r.std() * 1e4))
S = "2022-01-01"


def sharpe(x):
    return x.mean() / x.std() * np.sqrt(8760)


def run(pos, cost=0.0005, extra_lag=0):
    p = pos.shift(extra_lag)
    # position chosen at close t earns return r_{t+1}: pnl_{t+1} = p_t * r_{t+1}; cost on change of p
    pnl = p.shift(1) * r - cost * p.diff().abs().shift(1)
    pnl = pnl.dropna()
    return sharpe(pnl[pnl.index < S]), sharpe(pnl[pnl.index >= S])


ema = lambda n: c.ewm(span=n, adjust=False).mean()
for nm, pos in [
    ("EMA20/50", np.sign(ema(20) - ema(50))),
    ("EMA50/200", np.sign(ema(50) - ema(200))),
    ("Buy&Hold", pd.Series(1.0, index=c.index)),
]:
    print(f"{nm:10s} net Sharpe 2018-21 / 2022-26: %.2f / %.2f" % run(pos))
pos = np.sign(ema(20) - ema(50))
print("EMA20/50 with ONE EXTRA bar of delay      : %.2f / %.2f" % run(pos, extra_lag=1))
print("EMA20/50 with 24-bar delay                : %.2f / %.2f" % run(pos, extra_lag=24))
cheat = pos.shift(-1)
pnl = (cheat.shift(1) * r).dropna()  # deliberately PEEKING one bar ahead
print(
    "PEEKING one bar ahead (what a leak looks like): %.1f / %.1f"
    % (sharpe(pnl[pnl.index < S]), sharpe(pnl[pnl.index >= S]))
)
rng = np.random.RandomState(0)
rp = pd.Series(rng.choice([-1, 1], len(c)), index=c.index).rolling(24).mean().apply(np.sign).fillna(0)
print("Random slow-ish sign series (placebo)     : %.2f / %.2f" % run(rp))


# variance ratio (plain) and momentum gain
def vr(x, q):
    x = x.dropna().values
    x = x - x.mean()
    return (np.convolve(x, np.ones(q), "valid") ** 2).mean() / q / (x**2).mean()


for lab, msk in [("2018-21", r.index < S), ("2022-26", r.index >= S)]:
    x = r[msk]
    print(lab, "VR(2,4,8) = %.3f %.3f %.3f" % (vr(x, 2), vr(x, 4), vr(x, 8)), end=" | ")
    m = r.ewm(alpha=0.5, adjust=False).mean()
    d = pd.DataFrame({"y": r.shift(-1), "m": m})[msk].dropna()
    a = np.polyfit(d.m, d.y, 1)[0]
    print("a(lam=.5) = %.3f" % a)
