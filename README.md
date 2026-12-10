# Does Wikipedia attention predict ETF volatility?

When more people read the Wikipedia article about Nvidia, the Fed or oil, does the volatility of the related
ETF or stock become more predictable?

> **Short answer: no, not out-of-sample.** Adding lagged pageview changes to a standard volatility forecast
> gives no statistically significant gain on six ETF/article pairs (2016-2026), with linear models or
> gradient boosting. Every apparent signal found along the way (weekday cycles, market-wide Wikipedia
> traffic) disappears once the right control is added. A null result is reported as a null result.

## Intuition

Volatility is very persistent: a calm week follows a calm week, a turbulent one follows a turbulent one.
So yesterday's volatility already predicts about 75% of the variation in today's. Attention can only help if
it carries news that past volatility has not yet absorbed. The question is therefore not "does attention
correlate with volatility?" (it does: both rise in a crisis) but **"does it improve a strong volatility-only
forecast, on days the model has never seen?"**. Most of the work is making sure that a small improvement is
not noise, luck across many tries, or a calendar effect in disguise.

## Method

- **Target**: log realized volatility. Daily design: std of the last 5 daily returns. Intraday design:
  sum of squared 5-minute returns of one day (much less noisy).
- **Baseline**: HAR (Corsi 2009), a regression of volatility on its own past day, week and month.
- **Attention model**: baseline + the log-change of article pageviews on the two previous days.
- **Honest validation**: everything lagged (tested), walk-forward (train on the past, predict the next
  month, repeat), out-of-sample R² gain over the baseline.
- **Inference**: Diebold-Mariano and Clark-West tests (the latter corrects for nested models) with
  Newey-West errors for autocorrelation; Holm correction for testing many pairs.

Glossary, exact setup and formulas: [`docs/method.md`](docs/method.md).

## Results

| ETF | Wikipedia article | Baseline R² (vs mean) | Attention gain (OOS R²) | DM p | Clark-West p | CW p (Holm) |
|---|---|---|---|---|---|---|
| QQQ | Nvidia | 0.757 | -0.42 % | 0.961 | 0.843 | 1.00 |
| SPY | Federal Reserve | 0.778 | +0.04 % | 0.421 | 0.099 | 0.49 |
| XLE | Petroleum | 0.730 | -0.14 % | 0.948 | 0.921 | 1.00 |
| XLF | JPMorgan Chase | 0.744 | -0.12 % | 0.801 | 0.430 | 1.00 |
| XLK | Apple Inc. | 0.740 | +0.17 % | 0.140 | 0.019 | 0.11 |
| GLD | Gold | 0.728 | -0.12 % | 0.922 | 0.835 | 1.00 |

![OOS gain](figures/oos_gain.png)

- **Persistence explains almost everything** (baseline R² 0.73-0.78). Attention moves the error by less than
  half a percent either way, and four of six pairs get *worse*. The one hint (XLK/Apple, p = 0.019) does
  not survive the correction for six tries (p = 0.11).
- **The null is not a timid test**: a simulation shows Clark-West has its nominal size (4.7% false
  rejections at 5%), while Diebold-Mariano is too conservative for nested models (0.7%).
- **Traps that look like discoveries** ([details](docs/extensions.md)): with intraday data, two pairs look
  significant until weekday dummies are added (views and volatility share a weekly cycle). On 20 single
  stocks, raw attention gives p = 2e-5 until the market-wide traffic component is removed; then the mean
  gain is -0.10%, negative for 19 of 20 stocks.
- **What remains**: a small hint on earnings reaction days (+0.49% R², p = 0.064 after clustering by
  week). Worth a replication, not a result: the replication is pre-registered in
  [`preregistration/`](preregistration/earnings-reaction-replication.md) (fixed sample and single primary
  test, run on new data only).

Assumptions, alternatives, limits and ML ideas: [`docs/critical-review.md`](docs/critical-review.md).

## Files

| file | what it does |
|---|---|
| `src/model_pipeline.py` | Daily design: data download (cached), features, walk-forward, DM / Clark-West / HAC tests, six pairs |
| `src/intraday.py` | Realized variance from intraday bars (Alpaca IEX or SIP), HAR-RV, weekday controls |
| `src/panel.py` | 15 pre-specified pairs, pooled test, earnings reaction days |
| `src/stocks.py` | 20 single stocks, idiosyncratic attention, earnings events clustered by week |
| `src/replicate_earnings.py` | Pre-registered replication of the earnings-day effect (frozen: see `preregistration/`) |
| `tests/` | No look-ahead, realized-variance arithmetic, earnings-day mapping |
| `notebooks/01-07` | The story step by step, with figures and explanations (start here) |
| `results/`, `figures/` | Committed result tables and figures |

Notebooks: 01 data and concepts, 02 baseline vs attention, 03 significance tests, 04 gradient boosting,
05 intraday, 06 SIP panel and earnings, 07 single stocks.

## How to run

```bash
python -m venv venv && venv\Scripts\activate    # Windows; venv/bin/activate on Linux/macOS
pip install -r requirements.txt
python -m src.model_pipeline     # daily design, six pairs: results/results.csv, figures/
python -m src.intraday           # SIP 5-min (needs ALPACA_KEY / ALPACA_SECRET, ~25 min first run)
python -m src.panel              # 15-pair panel + earnings windows
python -m src.stocks             # 20 single stocks
python -m src.replicate_earnings --sample new   # pre-registered replication (refuses to run before 2026-12-01)
python -m pytest tests
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

Downloads are cached in `data/` (git-ignored), so reruns are offline.

## References

Corsi (2009) *A simple approximate long-memory model of realized volatility*, J. Financial Econometrics. Diebold & Mariano (1995) *Comparing predictive accuracy*, JBES. Clark & West (2007) *Approximately normal tests for equal predictive accuracy in nested models*, J. Econometrics. Newey & West (1987), Econometrica. Holm (1979), Scand. J. Statistics. Campbell & Thompson (2008), RFS. Moat et al. (2013) *Quantifying Wikipedia usage patterns before stock market moves*, Sci. Rep. Preis, Moat & Stanley (2013) *Quantifying trading behavior in financial markets using Google Trends*, Sci. Rep. Mandelbrot (1963); Engle (1982). Andersen & Bollerslev (1998) *Answering the skeptics: yes, standard volatility models do provide accurate forecasts*, Int. Economic Review. Barndorff-Nielsen & Shephard (2002), JRSS-B. Zhang, Mykland & Ait-Sahalia (2005) *A tale of two time scales*, JASA.
