"""Main experiment: six strategies, raw and regime-filtered (paper Tables 2-3, Figure 3).

HMM is fitted on 2018-21 only and uses filtered (forward) probabilities, so there is no look-ahead.
Outputs ta_comparison.csv, ta_regime_filter_tests.csv, fig4_focal_parameters.png.
"""

import numpy as np, pandas as pd, matplotlib, warnings

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from hmmlearn.hmm import GaussianHMM
from regimes import df, c, r, fwd, rule_regime, SPLIT
import os

DATA = os.environ.get("BTC_CSV", "BTCUSDT_1h_1_Jan_2018.csv")  # hourly Binance CSV
OUT = os.environ.get("OUT_DIR", ".")  # output folder
warnings.filterwarnings("ignore")
ANN = 8760
COSTS = [0.0001, 0.0005, 0.0010]  # 1 / 5 / 10 bp per side
H, L = df.high, df.low

# ============================================================ regimes (known at close t only)
rv = r.rolling(24).std()
trend = np.log(c).diff(24) / (rv * np.sqrt(24))
feat = pd.DataFrame({"lrv": np.log(rv), "trend": trend, "last": r / rv}).dropna()
mu, sd = feat[feat.index < SPLIT].mean(), feat[feat.index < SPLIT].std()
X = (feat - mu) / sd
hm = GaussianHMM(3, covariance_type="full", n_iter=300, random_state=7).fit(X[X.index < SPLIT].values)
ll = hm._compute_log_likelihood(X.values)
la = np.log(hm.transmat_ + 1e-300)
a = np.log(hm.startprob_ + 1e-300) + ll[0]
P = np.zeros_like(ll)
P[0] = np.exp(a - logsumexp(a))
for t in range(1, len(ll)):  # forward algorithm only: filtered, no look-ahead
    a = logsumexp(a[:, None] + la, axis=0) + ll[t]
    P[t] = np.exp(a - logsumexp(a))
st = pd.Series(P.argmax(1), index=X.index)
m = (
    feat.trend[feat.index < SPLIT].groupby(st[st.index < SPLIT]).mean().sort_values()
)  # name states with TRAIN data only
lab = {m.index[0]: -1, m.index[-1]: 1}
lab.update({s: 0 for s in m.index if s not in lab})
hmm = st.map(lab).reindex(c.index).fillna(0).astype(int)
rule = rule_regime()
hyb = pd.Series(np.where(rule == hmm, rule, 0), index=c.index)
REG = {"Rule": rule, "HMM": hmm, "Hybrid": hyb}


# ============================================================ technical-analysis strategies (raw positions in {-1,0,1})
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def machine(el, xl, es, xs):
    el, xl, es, xs = (
        np.nan_to_num(v.values if hasattr(v, "values") else v).astype(bool) for v in (el, xl, es, xs)
    )
    s_, out = 0, np.zeros(len(el))
    for i in range(len(el)):
        if (s_ == 1 and xl[i]) or (s_ == -1 and xs[i]):
            s_ = 0
        if s_ == 0:
            s_ = 1 if el[i] else (-1 if es[i] else 0)
        out[i] = s_
    return pd.Series(out, index=c.index)


def ema_cross(f=20, s=50):
    return np.sign(ema(c, f) - ema(c, s)).fillna(0)


def price_ema(n=50):
    return np.sign(c - ema(c, n)).fillna(0)


def macd(f=12, s=26, g=9):
    ml = ema(c, f) - ema(c, s)
    return np.sign(ml - ema(ml, g)).fillna(0)


def donchian(n=55):
    k = max(n // 2, 2)
    hi, lo = H.rolling(n).max().shift(1), L.rolling(n).min().shift(1)
    return machine(c > hi, c < L.rolling(k).min().shift(1), c < lo, c > H.rolling(k).max().shift(1))


def rsi_mr(n=14, lo=30, hi=70):
    x = rsi(n)
    return machine(x < lo, x > 50, x > hi, x < 50)


def boll_mr(n=20, k=2.0):
    zz = (c - c.rolling(n).mean()) / c.rolling(n).std()
    return machine(zz < -k, zz > 0, zz > k, zz < 0)


STRATS = {
    "EMA 20/50 cross": ("trend", ema_cross),
    "EMA 50/200 cross": ("trend", lambda: ema_cross(50, 200)),
    "MACD 12/26/9": ("trend", macd),
    "Donchian 55/27": ("trend", donchian),
    "RSI 14 (30/70)": ("mr", rsi_mr),
    "Bollinger 20,2": ("mr", boll_mr),
}


def filt(raw, reg, kind):
    return raw.where(raw == reg, 0) if kind == "trend" else raw.where(reg == 0, 0)


# ============================================================ evaluation
def rets(pos, cost):
    p = pos.reindex(c.index).fillna(0)
    return (p * fwd - cost * p.diff().abs().fillna(0)).dropna()


def per(x, p):
    return x[x.index < SPLIT] if p == "2018-21" else x[x.index >= SPLIT]


def stats(x, pos, p):
    x = per(x, p)
    eq = x.cumsum()
    return dict(
        sharpe=x.mean() / x.std() * np.sqrt(ANN) if x.std() > 0 else np.nan,
        ann_ret=x.mean() * ANN,
        mdd=(eq - eq.cummax()).min(),
        turn_yr=per(pos.diff().abs().fillna(0), p).mean() * ANN,
    )


def paired_boot(d, B=3000, blk=10, seed=0):
    """d = per-bar return difference (filtered - raw). Daily sums, circular block bootstrap, two-sided p for mean != 0."""
    dd = d.resample("1D").sum().values
    n = len(dd)
    k = int(np.ceil(n / blk))
    rng = np.random.RandomState(seed)
    ix = (rng.randint(0, n, (B, k))[:, :, None] + np.arange(blk)).reshape(B, -1)[:, :n] % n
    bm = dd[ix].mean(1)
    obs = dd.mean()
    p = 2 * min((bm <= 0).mean(), (bm >= 0).mean())
    return obs * 365, min(max(p, 1 / B), 1.0)


rows, tests, curves = [], [], {}
for sn, (kind, fn) in STRATS.items():
    raw = fn()
    variants = {"Raw": raw, **{k: filt(raw, v, kind) for k, v in REG.items()}}
    for vn, pos in variants.items():
        for cs in COSTS:
            x = rets(pos, cs)
            for p in ["2018-21", "2022-26"]:
                rows.append(
                    dict(strategy=sn, kind=kind, variant=vn, cost_bp=cs * 1e4, period=p, **stats(x, pos, p))
                )
        curves[(sn, vn)] = rets(pos, 0.0005)
    for vn in REG:
        for p in ["2018-21", "2022-26"]:
            d = per(curves[(sn, vn)] - curves[(sn, "Raw")], p)
            a_, pv = paired_boot(d)
            tests.append(dict(strategy=sn, filter=vn, period=p, ann_gain_vs_raw=a_, p=pv))
R = pd.DataFrame(rows)
T = pd.DataFrame(tests)
# Holm correction over all tests
o = T.p.sort_values().index
mm = len(T)
adj = {}
run = 0
for rank, i in enumerate(o):
    run = max(run, (mm - rank) * T.p[i])
    adj[i] = min(run, 1)
T["p_holm"] = pd.Series(adj)

# playbook: trend strategy when market trends (agrees), mean-reversion when flat
for vn, reg in REG.items():
    pb = filt(ema_cross(), reg, "trend") + filt(boll_mr(), reg, "mr")
    for cs in COSTS:
        x = rets(pb, cs)
        for p in ["2018-21", "2022-26"]:
            R = pd.concat(
                [
                    R,
                    pd.DataFrame(
                        [
                            dict(
                                strategy="PLAYBOOK EMA20/50 + Bollinger",
                                kind="mix",
                                variant=vn,
                                cost_bp=cs * 1e4,
                                period=p,
                                **stats(x, pb, p),
                            )
                        ]
                    ),
                ]
            )
bh = pd.Series(1.0, index=c.index)
for p in ["2018-21", "2022-26"]:
    R = pd.concat(
        [
            R,
            pd.DataFrame(
                [
                    dict(
                        strategy="Buy & Hold",
                        kind="-",
                        variant="-",
                        cost_bp=5,
                        period=p,
                        **stats(rets(bh, 0.0005), bh, p),
                    )
                ]
            ),
        ]
    )
R.to_csv(f"{OUT}/ta_comparison.csv", index=False)
T.to_csv(f"{OUT}/ta_regime_filter_tests.csv", index=False)

pd.set_option("display.width", 200)
for p in ["2018-21", "2022-26"]:
    t = R[(R.period == p) & (R.cost_bp == 5)].pivot_table(
        index="strategy", columns="variant", values="sharpe", sort=False
    )
    print(f"\nNET SHARPE @5bp/side, {p}")
    print(t[[x for x in ["Raw", "Rule", "HMM", "Hybrid", "-"] if x in t.columns]].round(2).to_string())
print(
    "\nREGIME FILTER vs RAW: annualised log-return gain, block-bootstrap p (Holm-adjusted over %d tests)"
    % len(T)
)
print(
    T.assign(
        ann_gain_vs_raw=lambda d: (d.ann_gain_vs_raw * 100).round(1),
        p=lambda d: d.p.round(3),
        p_holm=lambda d: d.p_holm.round(3),
    ).to_string(index=False)
)
print("\nCOST SENSITIVITY (Sharpe, 2022-26)")
print(
    R[(R.period == "2022-26") & (R.variant.isin(["Raw", "Rule", "Hybrid"]))]
    .pivot_table(index=["strategy", "variant"], columns="cost_bp", values="sharpe", sort=False)
    .round(2)
    .to_string()
)

# ---------------- figure: Sharpe bars
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True, constrained_layout=True)
names = list(STRATS) + ["PLAYBOOK EMA20/50 + Bollinger"]
for a_, p in zip(ax, ["2018-21", "2022-26"]):
    t = (
        R[(R.period == p) & (R.cost_bp == 5)]
        .pivot_table(index="strategy", columns="variant", values="sharpe")
        .reindex(names)
    )
    t[["Raw", "Rule", "HMM", "Hybrid"]].plot.bar(
        ax=a_, width=0.8, color=["#888", "#2a9d8f", "#e9c46a", "#e76f51"]
    )
    a_.axhline(0, c="k", lw=0.6)
    a_.set_title(f"Net Sharpe (5 bp/side) - {p}")
    a_.set_xlabel("")
    a_.tick_params(axis="x", rotation=30)
    bhs = R[(R.strategy == "Buy & Hold") & (R.period == p)].sharpe.iloc[0]
    a_.axhline(bhs, c="b", ls="--", lw=1, label="Buy&Hold")
ax[0].legend()
fig.savefig(f"{OUT}/fig3_ta_vs_regime_filters.png", dpi=140)
plt.close()


# ============================================================ focal-parameter test (self-fulfilling prophecy), GROSS Sharpe
def gsharpe(pos, p):
    x = per(rets(pos, 0.0), p)
    return x.mean() / x.std() * np.sqrt(ANN)


SWEEPS = {
    "Price vs EMA(n)": (range(10, 301, 2), lambda n: price_ema(n), [20, 50, 100, 200]),
    "RSI(n) 30/70": (range(5, 41), lambda n: rsi_mr(n), [14]),
    "Bollinger(n, 2)": (range(10, 61), lambda n: boll_mr(n), [20]),
    "Donchian(n)": (range(10, 121, 2), lambda n: donchian(n), [20, 50]),
}
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8), constrained_layout=True)
exc = {p: {"focal": [], "other": []} for p in ["2018-21", "2022-26"]}
for a_, (nm, (rg, fn, focal)) in zip(ax, SWEEPS.items()):
    S = {p: pd.Series({n: gsharpe(fn(n), p) for n in rg}) for p in ["2018-21", "2022-26"]}
    for p, col in [("2018-21", "tab:blue"), ("2022-26", "tab:orange")]:
        s = S[p]
        a_.plot(s.index, s.values, c=col, lw=1, label=p)
        for n in s.index:
            nb = s[[j for j in s.index if j != n and abs(j - n) <= max(2, 0.1 * n)]]
            (exc[p]["focal"] if n in focal else exc[p]["other"]).append(s[n] - nb.mean())
        a_.scatter(focal, s.reindex(focal), c=col, s=30, zorder=3, edgecolor="k")
    a_.set_title(nm + "  (dots = textbook values)")
    a_.axhline(0, c="k", lw=0.5)
    a_.set_xlabel("n")
ax[0].legend()
ax[0].set_ylabel("gross Sharpe")
fig.savefig(f"{OUT}/fig4_focal_parameters.png", dpi=140)
plt.close()
print("\nFOCAL-PARAMETER TEST: mean (Sharpe at textbook value - mean Sharpe of nearby values), gross")
rng = np.random.RandomState(0)
for p in exc:
    f, o_ = np.array(exc[p]["focal"]), np.array(exc[p]["other"])
    obs = f.mean()
    perm = np.array([rng.choice(o_, len(f), replace=False).mean() for _ in range(20000)])
    print(
        f"{p}: focal excess = {obs:+.3f} Sharpe (n={len(f)}), permutation p (two-sided) = {2*min((perm>=obs).mean(), (perm<=obs).mean()):.3f}"
    )
