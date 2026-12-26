"""BDS test on GARCH(1,1)-t standardised returns, by year (paper Section 6.3). Rejection means nonlinearity, not chaos."""

import io, contextlib, numpy as np, warnings
from statsmodels.tsa.stattools import bds
from arch import arch_model

warnings.filterwarnings("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    import regimes3 as m3
r = m3.r.dropna() * 100
rng = np.random.RandomState(0)
print("BDS z (m=2,3,4,5) on GARCH(1,1)-t standardised residuals (per calendar year, eps=1 sd)")
for y in [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]:
    x = r[r.index.year == y]
    res = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    z = (res.resid / res.conditional_volatility).dropna().values
    s, p = bds(z, max_dim=5, distance=1.0)
    sh = bds(rng.permutation(z), max_dim=5, distance=1.0)[0]
    print(
        y,
        "GARCH-resid z:",
        np.round(s, 1),
        "| shuffled (sanity) z:",
        np.round(sh, 2),
        "| alpha+beta=%.3f" % (res.params["alpha[1]"] + res.params["beta[1]"]),
    )
