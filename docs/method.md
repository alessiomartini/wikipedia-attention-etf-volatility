# Method, glossary and mathematics

Back to the [README](../README.md). Derivations and intuition are worked out in notebooks 02 and 03.

## Financial concepts (short glossary; full version in notebook 01)

- **ETF**: exchange-traded fund, a basket of assets traded like a stock (QQQ = Nasdaq-100, SPY = S&P 500, XLE energy, XLF financials, XLK technology, GLD gold). Liquid and diversified, hence a clean volatility signal.
- **Adjusted close**: closing price corrected for dividends/splits, so that price changes equal investor returns.
- **Log return**: r_t = ln(P_t / P_{t-1}); additive over time and approximately stationary.
- **Volatility**: standard deviation of returns; the market's measure of risk (drives option prices, position sizing, VaR).
- **Realized volatility (RV)**: volatility *measured* on past returns (here the std of the last 5 or 22 daily returns). **Implied volatility** is instead the expectation backed out of option prices (not used here, needs option data).
- **Volatility clustering**: volatility is highly persistent (calm follows calm). It makes volatility forecastable and makes the baseline hard to beat.
- **HAR-RV** (Corsi 2009): regression of volatility on its own daily/weekly/monthly past; the standard benchmark.
- **Stationarity / ADF test**: a stationary series has stable moments; regressions on non-stationary (unit-root) series are spurious. ADF tests H0 = unit root.
- **Look-ahead bias**: using information not available at forecast time; the most common reason backtests are too good.
- **Walk-forward validation**: train on the past, test on the next block, move forward; never train on the future.
- **Out-of-sample R²**: 1 - SSE(model)/SSE(benchmark) on unseen data; can be negative.
- **Diebold-Mariano / Clark-West / HAC / Holm**: forecast-comparison tests, nested-model correction, autocorrelation-robust variance, multiple-testing correction. Explained in notebook 03.

## Setup of the daily analysis

- **Target**: y_t = ln RV5_t, log of the std of the 5 daily log returns ending at day t.
- **Baseline (HAR-style, OLS)**: ln RV5, ln RV22 and ln|r| at t-1.
- **Attention model**: baseline + daily log-change of the article's pageviews at t-1 and t-2.
- **Strictly lagged**: nothing dated t or later enters the features (checked by `tests/test_no_lookahead.py`).
- **Walk-forward**: expanding window, 750-day burn-in, refit every 21 trading days.
- **Tests**: Diebold-Mariano and Clark-West on squared-error differences with Newey-West (5 lags) errors, one-sided (H1: attention helps), Holm-corrected over the six pairs; ADF on target and feature.
- **Data**: Yahoo Finance adjusted closes (`yfinance`), Wikimedia pageviews (English Wikipedia, all-access, user agents), 2016-01-01 to 2026-10-31, 1950 out-of-sample days per pair.

## Mathematics in brief

- Log return r_t = ln(P_t/P_{t-1}); RV5_t = sqrt( (1/4) sum_{i=0..4} (r_{t-i} - mean)^2 ).
- HAR: y_t = b0 + b1 ln RV5_{t-1} + b2 ln RV22_{t-1} + b3 ln|r_{t-1}| + e_t, estimated by OLS on the training window only.
- Loss differential d_t = e_base,t^2 - e_alt,t^2. DM statistic: dbar / sqrt(Var_HAC(dbar)), Newey-West variance
  (1/n)(g0 + 2 sum_{k=1..L} (1 - k/(L+1)) g_k). Clark-West replaces d_t by e_base^2 - (e_alt^2 - (yhat_base - yhat_alt)^2) because the models are nested.
- Holm: sort the m p-values, reject the k-th smallest if p_(k) <= alpha/(m-k+1) (and all smaller ones were rejected).

## Error bars in the figures

Bars are 95% intervals for the OOS R² gain: Newey-West (HAC, 5 lags) standard error of the mean squared-error difference, divided by the baseline's mean squared error (`r2_gain_se` in the CSVs). They are **Diebold-Mariano-type intervals, i.e. conservative for nested models** (the same reason DM rejects too rarely, notebook 03): an interval that includes zero does not contradict a small Clark-West p-value. What they show clearly is the *size* of the uncertainty: in the six-pair daily analysis, SIP intraday analysis, 15-pair panel and 20-stock panel **no interval excludes zero** (the only exception is one stock's earnings-day gain in the raw-attention version, 1 of 20), and the intervals are typically as wide as the gains themselves (about +/-0.3 percentage points on the daily target). Earlier versions of the figures showed point estimates only; this was an omission.
