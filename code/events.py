"""Lag-1 autocorrelation difference between periods and the contribution of extreme hours (paper Sections 6.4, 7)."""

import numpy as np, pandas as pd
import os

DATA = os.environ.get("BTC_CSV", "BTCUSDT_1h_1_Jan_2018.csv")  # hourly Binance CSV
OUT = os.environ.get("OUT_DIR", ".")  # output folder
df = pd.read_csv(DATA, parse_dates=["open_time"]).set_index("open_time").sort_index()
c = df.close
r = np.log(c).diff().dropna()
S = "2022-01-01"


def acf1(x):
    x = x - x.mean()
    return (x[1:] * x[:-1]).sum() / (x * x).sum()


def wins(x, k):
    lim = k * x.std()
    return x.clip(-lim, lim)


A, B = r[r.index < S], r[r.index >= S]
print(
    "ACF1  raw      : 2018-21 %.4f | 2022-26 %.4f | diff %.4f"
    % (acf1(A.values), acf1(B.values), acf1(A.values) - acf1(B.values))
)
for k in [4, 3, 2.5]:
    print(
        "ACF1  winsor %.1fsd: 2018-21 %.4f | 2022-26 %.4f | diff %.4f"
        % (
            k,
            acf1(wins(A, k).values),
            acf1(wins(B, k).values),
            acf1(wins(A, k).values) - acf1(wins(B, k).values),
        )
    )
print(
    "ACF1 on ranks (Spearman-type, robust to outliers): 2018-21 %.4f | 2022-26 %.4f"
    % (acf1(A.rank().values), acf1(B.rank().values))
)
# block bootstrap CI of the raw difference
rng = np.random.RandomState(0)
blk = 168


def boot(x, B_=1000):
    n = len(x)
    k = int(np.ceil(n / blk))
    out = []
    for _ in range(B_):
        ix = ((rng.randint(0, n, k)[:, None] + np.arange(blk)) % n).ravel()[:n]
        out.append(acf1(x[ix]))
    return np.array(out)


ba, bb = boot(A.values), boot(B.values)
dd = ba - bb
print(
    "block-bootstrap (1-week blocks): ACF1 2018-21 95%% CI [%.3f, %.3f]; 2022-26 [%.3f, %.3f]; DIFF 95%% CI [%.3f, %.3f]"
    % (*np.percentile(ba, [2.5, 97.5]), *np.percentile(bb, [2.5, 97.5]), *np.percentile(dd, [2.5, 97.5]))
)
# which hours drive the 2018-21 reversal? contribution of the largest |r| hours to the lag-1 product sum
x = A - A.mean()
prod = (x * x.shift(1)).dropna()
tot = prod.sum()
top = prod.abs().sort_values(ascending=False)
print(
    "\n2018-21: top 20 hours (by |r_t * r_t-1|) share of total lag-1 product sum: %.0f%%; top 100: %.0f%%"
    % (100 * prod[top.index[:20]].sum() / tot, 100 * prod[top.index[:100]].sum() / tot)
)
print("top-10 contributing hours:")
t10 = prod[top.index[:10]].sort_index()
print((t10 / abs(tot) * 100).round(1).to_string())
x2 = B - B.mean()
prod2 = (x2 * x2.shift(1)).dropna()
tot2 = prod2.sum()
top2 = prod2.abs().sort_values(ascending=False)
print(
    "\n2022-26: top 20 share of total: %.0f%%; top 100: %.0f%%"
    % (100 * prod2[top2.index[:20]].sum() / tot2, 100 * prod2[top2.index[:100]].sum() / tot2)
)
# excluding the 3 biggest crash weeks
for lab, a_, b_ in [
    ("COVID crash (2020-03-09..03-16)", "2020-03-09", "2020-03-16"),
    ("2021-05-12..05-26", "2021-05-12", "2021-05-26"),
]:
    m = (A.index >= a_) & (A.index <= b_)
    print(lab, "hours:", m.sum(), " ACF1 without them: %.4f" % acf1(A[~m].values))
