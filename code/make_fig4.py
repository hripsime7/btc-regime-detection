"""Figure 4: chaos-breakdown gains (from chaos_robust.py) and variance ratios vs model."""

import os

OUT = os.environ.get("OUT_DIR", ".")

OUT = os.environ.get("OUT_DIR", ".")  # output folder
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("OUT_DIR", ".")
z = np.load(os.path.join(OUT, "chaos_robust_out.npz"))
unst = z["unst"]
ch = z["chaos"]
df = pd.read_csv(os.environ.get("BTC_CSV", "BTCUSDT_1h_1_Jan_2018.csv"), parse_dates=["open_time"]).set_index(
    "open_time"
)
print(len(df), df.index[0], df.index[-1])
r = np.log(df.close).diff().dropna()


def vr_test(x, q):
    x = x - x.mean()
    n = len(x)
    s1 = (x**2).sum() / n
    xq = np.convolve(x, np.ones(q), "valid")
    vr = (xq**2).sum() / (n * q) / s1
    d = x**2
    den = (d.sum()) ** 2
    th = sum((2 * (q - j) / q) ** 2 * (d[j:] * d[:-j]).sum() / den * n for j in range(1, q))
    return vr, np.sqrt(th / n)


def vr_formula(a, lam, q):
    phi = lam + (1 - lam) * a
    rho = [a * (1 - lam) * phi ** (k - 1) for k in range(1, q)]
    return 1 + 2 * sum((1 - k / q) * rho[k - 1] for k in range(1, q))


SPL = pd.Timestamp("2022-01-01")
qs = [2, 3, 4, 6, 8, 12, 24, 48, 72]
per = {"2018–21": (r[r.index < SPL].values, -0.085), "2022–26": (r[r.index >= SPL].values, -0.019)}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
a = ax[0]
bins = np.logspace(np.log10(0.3), np.log10(8), 30)
a.hist(
    unst[np.isfinite(unst)],
    bins=bins,
    color="tab:orange",
    alpha=0.8,
    label="model becomes unstable (%d of 1000 sets)" % np.isfinite(unst).sum(),
)
a.hist(
    ch[np.isfinite(ch)],
    bins=bins,
    color="tab:red",
    alpha=0.8,
    label="model becomes chaotic (%d of 1000 sets)" % np.isfinite(ch).sum(),
)
a.axvspan(0.01, 0.15, color="tab:blue", alpha=0.35, label="BTC estimates, |a| < 0.15")
a.set_xscale("log")
a.set_xlim(0.01, 8)
a.set_xlabel("feedback strength a (log scale)")
a.set_ylabel("number of random parameter sets")
a.set_title(
    "(a) How strong must feedback be to break the model?\nBTC sits far to the left of every breakdown",
    fontsize=10,
)
a.legend(fontsize=8, loc="upper left")
b = ax[1]
cols = ["tab:blue", "tab:orange"]
for (p, (x, aa)), c in zip(per.items(), cols):
    e = [vr_test(x, q) for q in qs]
    b.errorbar(
        qs, [v for v, _ in e], yerr=[1.96 * s for _, s in e], fmt="o", c=c, ms=4, capsize=2, label=f"data {p}"
    )
    b.plot(qs, [vr_formula(aa, 0.5, q) for q in qs], "-", c=c, label=f"model {p}")
b.axhline(1, c="k", ls="--", lw=0.8)
b.set_xscale("log")
b.set_xticks([2, 4, 8, 24, 72])
b.set_xticklabels(["2", "4", "8", "24", "72"])
b.minorticks_off()
b.set_xlabel("horizon q (hours)")
b.set_ylabel("variance ratio (1 = random walk)")
b.set_title(
    "(b) Hourly BTC is close to a random walk\n(model with weak feedback matches the data)", fontsize=10
)
b.legend(fontsize=8)
fig.savefig(os.path.join(OUT, "fig5_chaos_momentum.png"), dpi=160)
