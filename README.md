# Do Technical Regimes Carry Information?

Repository: https://github.com/hripsime7/btc-regime-detection

Code, results and paper for *Do Technical Regimes Carry Information? Evidence from Hourly Bitcoin Data, 2018-2026*
(Hripsime Isakhanyan, December 2026).

We test whether practitioner regimes (EMA alignment + ADX), a Gaussian HMM and a rule/HMM hybrid carry
out-of-sample information in hourly BTC/USDT data (2018-01 to 2026-11, 77,464 bars), using six textbook
strategies, a fixed 2018-21 / 2022-26 split, costs, block bootstrap and Holm correction. A behavioural model
of Brownian motion with sentiment feedback locates BTC relative to chaos, and price impact is measured from order flow.

## Main findings
- Raw EMA-crossover trend-following worked in 2018-21 (Sharpe 1.08 vs 0.38 buy-and-hold) but not in 2022-26 (-0.15).
- Regime filters hurt EMA crossovers and tend to help mean-reversion strategies, but **none of the 36 comparisons survives Holm correction**.
- HMM regimes mostly track volatility and reverse out of sample. Textbook parameters are not special.
- Hourly BTC looks like Brownian motion with weak, volatility-dependent feedback, far from the chaotic regime.

## Repository layout
- `paper/` - LaTeX source, figures and PDF
- `code/` - analysis scripts (run from inside `code/`)
- `results/` - output tables used in the paper
- `data/` - instructions for obtaining the (not redistributed) Binance data

## Reproduce
    pip install -r requirements.txt
    export BTC_CSV=/path/to/BTCUSDT_1h_1_Jan_2018.csv
    export OUT_DIR=../results
    cd code
    python verify.py          # headline numbers and look-ahead checks
    python regimes3.py        # strategies x regime filters (Tables 2-3)
    python regimes2.py        # Figures 1-2
    python regimes4_emp.py    # variance ratios, momentum gain (Table 5)
    python regimes4_bds.py    # BDS tests
    python chaos_robust.py    # 1,000-parameter-set chaos robustness
    python make_fig4.py       # Figure 4
    python walkforward_hmm.py 
    python impact.py          # price impact (Table 6)

## Caveats
One asset, one exchange, one split; the HMM state labelling was revised during the analysis; the
Holm correction covers only the 36 reported comparisons. See the Limitations section of the paper.

AI assistance: an AI language model (Claude, Anthropic) was used as a tool for language editing, drafting, and writing and reviewing code. The author directed the work, owns the code and results, and is responsible for the content.

## License
Code: MIT. Paper text: all rights reserved by the author until published elsewhere.
