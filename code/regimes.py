"""Core module: data loading, indicators and the rule-based regime (paper Section 4.1).

Timing: a position or regime decided at the close of bar t earns the return of bar t+1.
`fwd` is only used as an outcome, never as a feature.
"""

import os
import numpy as np
import pandas as pd
import warnings

DATA = os.environ.get("BTC_CSV", "BTCUSDT_1h_1_Jan_2018.csv")  # hourly Binance CSV
OUT = os.environ.get("OUT_DIR", ".")  # output folder
warnings.filterwarnings("ignore")

COST = 0.0005  # 5 bp per side
ANN = 8760
SPLIT = "2022-01-01"

df = pd.read_csv(DATA, parse_dates=["open_time"]).set_index("open_time")
df = df[["open", "high", "low", "close", "volume", "taker_buy_base"]]
c = df.close
r = np.log(c).diff()  # return of bar t
fwd = r.shift(-1)  # return earned by a position taken at close t


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def adx(df, n=14):
    """Wilder's ADX."""
    up, dn = df.high.diff(), -df.low.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat(
        [df.high - df.low, (df.high - df.close.shift()).abs(), (df.low - df.close.shift()).abs()], axis=1
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    mdi = 100 * pd.Series(mdm, df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


ADX = adx(df)
e20, e50 = ema(c, 20), ema(c, 50)
z = (c - c.rolling(20).mean()) / c.rolling(20).std()


def rule_regime(adx_thr=20):
    """+1 bullish, -1 bearish, 0 flat (Eq. 1). Uses information up to close t only."""
    reg = pd.Series(0, index=c.index)
    reg[(c > e50) & (e20 > e50) & (ADX > adx_thr)] = 1
    reg[(c < e50) & (e20 < e50) & (ADX > adx_thr)] = -1
    return reg


def diag(reg, name, start=None):
    """Print share, mean next-bar / next-24h return and duration per regime."""
    d = pd.DataFrame(
        {"reg": reg, "f1": fwd, "f24": np.log(c).shift(-24) - np.log(c), "rv": r.rolling(24).std()}
    ).dropna()
    if start:
        d = d[d.index >= start]
    g = d.groupby("reg").agg(
        share=("f1", "size"),
        f1_bp=("f1", lambda x: x.mean() * 1e4),
        f24_bp=("f24", lambda x: x.mean() * 1e4),
        vol_bp=("rv", lambda x: x.mean() * 1e4),
    )
    g["share"] /= len(d)
    runs = (reg != reg.shift()).cumsum()
    g["avg_dur_h"] = reg.groupby(runs).agg(["first", "size"]).groupby("first")["size"].mean()
    print(f"\n[{name}] regime diagnostics" + (f" (from {start})" if start else ""))
    print(g.round(2).to_string())
