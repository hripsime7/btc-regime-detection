"""Deterministic sentiment skeleton and variance-ratio check (paper Section 6.3). Parameters are illustrative."""

import io, contextlib, numpy as np, pandas as pd, warnings, matplotlib
import os

DATA = os.environ.get("BTC_CSV", "BTCUSDT_1h_1_Jan_2018.csv")  # hourly Binance CSV
OUT = os.environ.get("OUT_DIR", ".")  # output folder
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
with contextlib.redirect_stdout(io.StringIO()):
    import regimes3 as m3
P = dict(g=4.66, th=2.13, lam=0.48, rho=0.54, S=5.02, nu=0.79, beta=0.1)  # illustrative parameters


def step(S, k, p=P):
    x, m, u = S[:, 0], S[:, 1], S[:, 2]
    pc = np.tanh(p["g"] * m)
    pf = -np.tanh(p["th"] * x)
    n = 1 / (1 + np.exp(-np.clip(p["beta"] * u, -50, 50)))
    r = k * (n * pc + (1 - n) * pf)
    return (
        np.stack(
            [
                p["nu"] * x + r,
                p["lam"] * m + (1 - p["lam"]) * r,
                p["rho"] * u + (1 - p["rho"]) * p["S"] * r * (pc - pf),
            ],
            1,
        ),
        r,
    )


ks = np.linspace(0.02, 4, 500)
eps = 1e-8
S = np.random.RandomState(0).randn(len(ks), 3) * 0.1
S2 = S + eps * np.array([1, 0, 0])
acc = np.zeros(len(ks))
T, burn = 4000, 1000
rec = []
for t in range(T):
    S, r1 = step(S, ks)
    S2, _ = step(S2, ks)
    d = np.maximum(np.linalg.norm(S2 - S, axis=1), 1e-300)
    if t >= burn:
        acc += np.log(d / eps)
    if t >= T - 60:
        rec.append(r1.copy())
    S2 = S + (S2 - S) * (eps / d)[:, None]
LE = acc / (T - burn)
rec = np.array(rec)
a_gain = ks * P["g"] * 0.5  # linear momentum gain a = k*g*n, n=1/2
pos = np.where(LE > 0.01)[0]
print(
    "LE>0.01 at %d of %d gains; first chaotic gain a=%.2f (k=%.2f); max LE=%.3f"
    % (len(pos), len(ks), a_gain[pos[0]], ks[pos[0]], LE.max())
)
# first loss of stability (LE ~ 0 from below)
stab = np.where(LE > -0.01)[0]
print("first gain with LE>-0.01 (loss of fixed-point stability): a=%.2f" % a_gain[stab[0]])
print("fraction of gains with LE>0 in a in [3,9]:", round((LE[(a_gain > 3) & (a_gain < 9)] > 0.01).mean(), 2))


# ---------- linear approximation of variance ratios vs data
def vr_test(x, q):
    x = x - x.mean()
    n = len(x)
    s1 = (x**2).sum() / n
    xq = np.convolve(x, np.ones(q), "valid")
    vr = (xq**2).sum() / (n * q) / s1
    d = x**2
    den = (d.sum()) ** 2
    th = sum((2 * (q - j) / q) ** 2 * (d[j:] * d[:-j]).sum() / den * n for j in range(1, q))
    se = np.sqrt(th / n)
    return vr, se


def vr_formula(a, lam, q):
    phi = lam + (1 - lam) * a
    rho = [a * (1 - lam) * phi ** (k - 1) for k in range(1, q)]
    return 1 + 2 * sum((1 - k / q) * rho[k - 1] for k in range(1, q))


r = m3.r.dropna()
SPL = m3.SPLIT
qs = [2, 3, 4, 6, 8, 12, 24, 48, 72]
emp = {
    p: [vr_test(x.values, q) for q in qs]
    for p, x in [("2018-21", r[r.index < SPL]), ("2022-26", r[r.index >= SPL])]
}
A = {"2018-21": (-0.085, 0.5), "2022-26": (-0.019, 0.5)}
tab = []
for p in emp:
    for q, (v, se) in zip(qs, emp[p]):
        tab.append((p, q, round(v, 3), round(1.96 * se, 3), round(vr_formula(*A[p], q), 3)))
print(pd.DataFrame(tab, columns=["period", "q", "VR_data", "CI95_half", "VR_formula"]).to_string(index=False))
pd.DataFrame(tab, columns=["period", "q", "VR_data", "CI95_half", "VR_formula"]).to_csv(
    f"{OUT}/vr_data_vs_formula.csv", index=False
)

fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.4), constrained_layout=True)
ax[0].plot(np.repeat(a_gain, rec.shape[0]), rec.T.ravel(), ",", c="k", alpha=0.5)
ax[0].set_xlabel(r"feedback gain $a=\kappa\gamma\bar n$")
ax[0].set_ylabel(r"$r_t$ (attractor)")
ax[0].set_title("(a) Route to chaos (deterministic skeleton)")
ax[0].axvspan(-0.15, 0.15, color="tab:red", alpha=0.6)
ax[0].annotate("BTC hourly:\n|a| < 0.15", (0.4, ax[0].get_ylim()[1] * 0.55), color="tab:red", fontsize=8)
ax[1].plot(a_gain, LE, c="tab:blue", lw=1)
ax[1].axhline(0, c="k", lw=0.7)
ax[1].axvspan(-0.15, 0.15, color="tab:red", alpha=0.6)
ax[1].set_xlabel(r"feedback gain $a$")
ax[1].set_ylabel("largest Lyapunov exponent")
ax[1].set_title("(b) Chaos needs gains far above BTC's")
cols = {"2018-21": "tab:blue", "2022-26": "tab:orange"}
for p in emp:
    v = np.array([e[0] for e in emp[p]])
    se = np.array([e[1] for e in emp[p]])
    ax[2].errorbar(qs, v, yerr=1.96 * se, fmt="o", c=cols[p], ms=4, capsize=2, label=f"data {p}")
    ax[2].plot(qs, [vr_formula(*A[p], q) for q in qs], "-", c=cols[p], lw=1.2, label=f"formula {p}")
ax[2].axhline(1, c="k", ls="--", lw=0.8)
ax[2].set_xscale("log")
ax[2].set_xticks([2, 4, 8, 24, 72])
ax[2].set_xticklabels(["2", "4", "8", "24", "72"])
ax[2].minorticks_off()
ax[2].set_xlabel("horizon q (hours)")
ax[2].set_ylabel("variance ratio VR(q)")
ax[2].set_title("(c) Brownian benchmark = 1")
ax[2].legend(fontsize=7)
fig.savefig(f"{OUT}/fig_chaos_skeleton.png", dpi=140)
