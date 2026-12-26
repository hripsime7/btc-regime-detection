"""Feature-plane analysis and regime classifiers (paper Figures 1-2, Section 5.1)."""

import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from scipy.stats import spearmanr
from hmmlearn.hmm import GaussianHMM
from sklearn.mixture import GaussianMixture
from regimes import c, r, fwd, rule_regime, SPLIT, diag
import os

DATA = os.environ.get("BTC_CSV", "BTCUSDT_1h_1_Jan_2018.csv")  # hourly Binance CSV
OUT = os.environ.get("OUT_DIR", ".")  # output folder


# ------------------------------------------------------------------ features (all known at close of bar t)
rv = r.rolling(24).std() * 1e4  # x: 24h realised volatility (bp per hour)
last = r * 1e4  # y: last-bar return (bp)
nxt = fwd * 1e4  # target: next-bar return (bp)
f24 = (np.log(c).shift(-24) - np.log(c)) * 1e4  # target: next-24h return (bp)
trend = np.log(c).diff(24) / (rv / 1e4 * np.sqrt(24))  # 24h return in units of its own volatility
F = pd.DataFrame({"rv": rv, "last": last, "nxt": nxt, "f24": f24, "trend": trend}).dropna()
train, test = F[F.index < SPLIT], F[F.index >= SPLIT]


# ------------------------------------------------------------------ 1. feature-matrix test
def grid(d, ex, ey):
    d = d.assign(xb=pd.cut(d.rv, ex, labels=False), yb=pd.cut(d["last"], ey, labels=False))
    g = d.groupby(["yb", "xb"]).nxt.agg(["mean", "std", "size"])
    g["t"] = g["mean"] / (g["std"] / np.sqrt(g["size"]))
    return g["mean"].unstack(), g["t"].unstack(), g["size"].unstack()


q = np.linspace(0, 1, 6)
ex = train.rv.quantile(q).values.copy()
ex[0], ex[-1] = -np.inf, np.inf
ey = train["last"].quantile(q).values.copy()
ey[0], ey[-1] = -np.inf, np.inf
mtr, ttr, _ = grid(train, ex, ey)
mte, tte, nte = grid(test, ex, ey)
print(
    "Cell-mean stability, next-bar return, train(2018-21) vs test(2022-26): Spearman =",
    round(spearmanr(mtr.values.ravel(), mte.values.ravel())[0], 3),
)
print("\ncorr(last-bar return, next-bar return) by volatility quintile")
for nm, d in [("train", train), ("test", test)]:
    xb = pd.cut(d.rv, ex, labels=False)
    print(nm, d.groupby(xb).apply(lambda g: g["last"].corr(g.nxt)).round(3).tolist())


def block_boot_corr(d, B=2000, blk=48, seed=0):
    rng = np.random.RandomState(seed)
    x, y = d["last"].values, d.nxt.values
    n = len(x)
    k = int(np.ceil(n / blk))
    out = []
    for _ in range(B):
        st = rng.randint(0, n, k)
        ix = ((st[:, None] + np.arange(blk)) % n).ravel()[:n]
        out.append(np.corrcoef(x[ix], y[ix])[0, 1])
    return np.percentile(out, [2.5, 97.5])


print("\nTop-volatility-quintile reversal, corr(last, next) with block-bootstrap 95% CI")
for nm, d in [("train", train), ("test", test)]:
    top = d[pd.cut(d.rv, ex, labels=False) == 4]
    print(nm, "n=%d corr=%.3f CI=%s" % (len(top), top["last"].corr(top.nxt), block_boot_corr(top).round(3)))
print(
    "\nTEST mean next-bar return (bp); rows = last-bar return quintile (low->high), cols = vol quintile (low->high)"
)
print(mte.round(2).to_string())
print("t-stats:")
print(tte.round(1).to_string())

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
for a, (m, t, ttl) in zip(ax[:2], [(mtr, ttr, "Train 2018-21"), (mte, tte, "Test 2022-26")]):
    im = a.imshow(m.values, origin="lower", cmap="RdYlGn", vmin=-6, vmax=6, aspect="auto")
    for i in range(5):
        for j in range(5):
            a.text(
                j, i, f"{m.values[i, j]:.1f}\n(t={t.values[i, j]:.1f})", ha="center", va="center", fontsize=7
            )
    a.set_xlabel("24h volatility quintile (low -> high)")
    a.set_ylabel("last-bar return quintile (low -> high)")
    a.set_title(f"Mean next-bar return (bp) - {ttl}")
fig.colorbar(im, ax=ax[1], shrink=0.8, label="bp")
s_ = test.sample(40000, random_state=1)
hb = ax[2].hexbin(
    s_.rv,
    s_["last"],
    C=s_.f24,
    reduce_C_function=np.mean,
    gridsize=30,
    extent=(10, 110, -150, 150),
    mincnt=30,
    cmap="RdYlGn",
    vmin=-60,
    vmax=60,
)
ax[2].set_xlabel("24h volatility (bp/h)")
ax[2].set_ylabel("last-bar return (bp)")
ax[2].set_title("Mean NEXT-24h return (bp), test")
fig.colorbar(hb, ax=ax[2], label="bp")
fig.savefig(f"{OUT}/fig1_feature_plane.png", dpi=140)
plt.close()


# ------------------------------------------------------------------ 2. data-driven regimes in the feature space
def label_by_trend(states, trend_s):
    """Name states using TRAIN-period mean trend only: highest = bull, lowest = bear, rest = flat."""
    tr_idx = states.index[states.index < SPLIT]
    m = trend_s.reindex(tr_idx).groupby(states.reindex(tr_idx)).mean().sort_values()
    lab = {m.index[0]: -1, m.index[-1]: 1}
    lab.update({s_: 0 for s_ in m.index if s_ not in lab})
    return states.map(lab)


feat = pd.DataFrame(
    {"lrv": np.log(rv), "trend": trend, "last": last / rv}
).dropna()  # standardise with TRAIN stats only
mu, sd = feat[feat.index < SPLIT].mean(), feat[feat.index < SPLIT].std()
X = (feat - mu) / sd
Xtr = X[X.index < SPLIT]

hm = GaussianHMM(3, covariance_type="full", n_iter=300, random_state=7).fit(Xtr.values)
ll = hm._compute_log_likelihood(X.values)
la = np.log(hm.transmat_ + 1e-300)
a = np.log(hm.startprob_ + 1e-300) + ll[0]
P = np.zeros_like(ll)
P[0] = np.exp(a - logsumexp(a))
for t in range(1, len(ll)):  # forward algorithm = filtered, no look-ahead
    a = logsumexp(a[:, None] + la, axis=0) + ll[t]
    P[t] = np.exp(a - logsumexp(a))
hst = pd.Series(P.argmax(1), index=X.index)
hmm2 = label_by_trend(hst, feat.trend).reindex(c.index).fillna(0).astype(int)

gm = GaussianMixture(3, covariance_type="full", random_state=7).fit(Xtr.values)
gst = pd.Series(gm.predict(X.values), index=X.index)  # per-bar, no temporal smoothing
gmm = label_by_trend(gst, feat.trend).reindex(c.index).fillna(0).astype(int)

rule = rule_regime()
hyb = pd.Series(np.where(rule == hmm2, rule, 0), index=c.index)
REG = {"Rule": rule, "HMM": hmm2, "GMM": gmm, "Hybrid(Rule&HMM)": hyb}
for k, v in REG.items():
    diag(v, k, SPLIT)

fig, ax = plt.subplots(1, 4, figsize=(18, 4.2), sharex=True, sharey=True)
smp = feat.index[feat.index >= SPLIT]
smp = smp[np.random.RandomState(0).choice(len(smp), 6000, replace=False)]
for a_, (k, v) in zip(ax, REG.items()):
    for val, col, nm in [(1, "tab:green", "bull"), (-1, "tab:red", "bear"), (0, "tab:gray", "flat")]:
        i = smp[v.reindex(smp).values == val]
        a_.scatter(feat.loc[i, "trend"], feat.loc[i, "lrv"].pipe(np.exp), s=3, c=col, alpha=0.4, label=nm)
    a_.set_title(k)
    a_.set_xlabel("24h trend (in own-vol units)")
ax[0].set_ylabel("24h volatility (bp/h)")
ax[0].legend(markerscale=4)
ax[0].set_ylim(0, 150)
ax[0].set_xlim(-6, 6)
plt.tight_layout()
plt.savefig(f"{OUT}/fig2_regimes_in_feature_space.png", dpi=140)
plt.close()
