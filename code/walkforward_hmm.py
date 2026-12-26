"""Walk-forward HMM (re-fitted each January, filtered probabilities) and bootstrap CI for the EMA 20/50 Sharpe decline."""

import os, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
src = open("regimes3.py").read().split("rows, tests, curves = [], [], {}")[0]
g = {}
exec(compile(src, "regimes3_prefix", "exec"), g)
c, feat, X, rule, REG, STRATS, filt, rets, per, paired_boot, SPLIT = (
    g[k] for k in "c feat X rule REG STRATS filt rets per paired_boot SPLIT".split()
)
GaussianHMM, logsumexp = g["GaussianHMM"], g["logsumexp"]
OUT = os.environ.get("OUT_DIR", ".")


def filtered_states(model, X):
    ll = model._compute_log_likelihood(X.values)
    la = np.log(model.transmat_ + 1e-300)
    a = np.log(model.startprob_ + 1e-300) + ll[0]
    st = np.zeros(len(ll), int)
    st[0] = a.argmax()
    for t in range(1, len(ll)):
        a = logsumexp(a[:, None] + la, axis=0) + ll[t]
        a -= logsumexp(a)
        st[t] = a.argmax()
    return pd.Series(st, index=X.index)


wf = pd.Series(0, index=c.index)
for yr in range(2022, 2027):
    cut = pd.Timestamp(f"{yr}-01-01")
    tr = feat[feat.index < cut]
    mu, sd = tr.mean(), tr.std()
    Xy = (feat - mu) / sd
    m = GaussianHMM(3, covariance_type="full", n_iter=300, random_state=7).fit(Xy[Xy.index < cut].values)
    st = filtered_states(m, Xy)
    mt = feat.trend[feat.index < cut].groupby(st[st.index < cut]).mean().sort_values()
    lab = {mt.index[0]: -1, mt.index[-1]: 1}
    lab.update({s: 0 for s in mt.index if s not in lab})
    sel = (st.index >= cut) & (st.index < pd.Timestamp(f"{yr+1}-01-01"))
    wf.loc[st.index[sel]] = st[sel].map(lab).values
wf = wf.astype(int)
hyb_wf = pd.Series(np.where(rule == wf, rule, 0), index=c.index)
print(
    "walk-forward HMM share of bars (2022-26): bull %.1f%% flat %.1f%% bear %.1f%%"
    % tuple(100 * (wf[wf.index >= SPLIT] == v).mean() for v in (1, 0, -1))
)
rows = []
for sn, (kind, fn) in STRATS.items():
    raw = fn()
    xr = rets(raw, 0.0005)
    for vn, reg in [("HMM-WF", wf), ("Hybrid-WF", hyb_wf)]:
        pos = filt(raw, reg, kind)
        x = rets(pos, 0.0005)
        xs = per(x, "2022-26")
        gain, p = paired_boot(per(x - xr, "2022-26"))
        rows.append(
            dict(
                strategy=sn, filter=vn, sharpe=xs.mean() / xs.std() * np.sqrt(8760), ann_gain_vs_raw=gain, p=p
            )
        )
T = pd.DataFrame(rows)
o = T.p.sort_values().index
mm = len(T)
run = 0
adj = {}
for rank, i in enumerate(o):
    run = max(run, (mm - rank) * T.p[i])
    adj[i] = min(run, 1)
T["p_holm"] = pd.Series(adj)
T.to_csv(f"{OUT}/walkforward_hmm.csv", index=False)
print(T.round(3).to_string(index=False))

# ---- block-bootstrap CI: EMA 20/50 Sharpe (5 bp), each period and the decline
x = rets(STRATS["EMA 20/50 cross"][1](), 0.0005)
a, b = per(x, "2018-21").values, per(x, "2022-26").values
rng = np.random.RandomState(1)
blk = 240
B = 3000


def boot(v):
    n = len(v)
    k = int(np.ceil(n / blk))
    ix = (rng.randint(0, n, (B, k))[:, :, None] + np.arange(blk)).reshape(B, -1)[:, :n] % n
    s = v[ix]
    return s.mean(1) / s.std(1) * np.sqrt(8760)


sa, sb = boot(a), boot(b)
d = sa - sb
sh = lambda v: v.mean() / v.std() * np.sqrt(8760)
print(
    "EMA20/50 Sharpe 2018-21 %.2f CI [%.2f, %.2f]; 2022-26 %.2f CI [%.2f, %.2f]; decline %.2f CI [%.2f, %.2f]"
    % (
        sh(a),
        *np.percentile(sa, [2.5, 97.5]),
        sh(b),
        *np.percentile(sb, [2.5, 97.5]),
        sh(a) - sh(b),
        *np.percentile(d, [2.5, 97.5]),
    )
)
