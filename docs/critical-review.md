# Critical review: assumptions, alternatives, difficulty, ML

Back to the [README](../README.md).

## Initial assumptions and how solid they are

1. **Wikipedia pageviews proxy attention.** Plausible (Moat et al. 2013, Preis et al. 2013) but noisy: bot traffic, news unrelated to the asset, article renames. A company article is also an indirect proxy for an index ETF where the company is one holding among many (Nvidia is only one holding of QQQ).
2. **One article per ETF, picked by hand.** Arbitrary; reading the answer off six pairs is already a multiple-testing situation (hence Holm).
3. **Daily close-to-close volatility is a good volatility measure.** It is noisy. The standard now is *intraday realized volatility* from 5-minute returns, which is much more precise.
4. **Target = RV5 ending at t, features at t-1.** Four of five returns in the target window are already in the feature `ln RV5_{t-1}`; this is a forecast of the *next window*, not strictly of "tomorrow's return". It is legitimate (no look-ahead) but it means the target is smooth and easy to predict, which inflates the baseline R² and leaves little room for any extra feature.
5. **Linear, stable relationship; expanding window.** Assumes the relationship does not change over 10 years (it probably does: attention regimes differ between 2016 and 2024).
6. **Log-change of views as the feature.** Removes the popularity trend but is very noisy at low view counts (large percentage swings from tiny absolute numbers).
7. **Statistical assumption:** DM/CW need stationary loss differentials with short memory; HAC with 5 lags is a convention (the 5-day overlap), not a derived optimum.

## What we could have done differently

- **Intraday data** for the target: done in the [extensions](extensions.md) (15-minute IEX, then 5-minute SIP bars).
- **Forecast a clean horizon** (next-day or next-5-days-ahead volatility with non-overlapping targets) instead of a rolling window ending today.
- **Pooled panel over many ETF/article pairs** with a pre-registered pair list; tests the average effect with far more data and removes the "which pair" freedom (done in the extensions).
- **Event-based design**: attention matters mostly around earnings, launches, scandals; condition on spikes (z-score of views) rather than on all days.
- **Better attention data**: Google Trends, news counts, edit activity, or Wikipedia views of *several* related articles.
- **Implied volatility (VIX/option data) as benchmark**: if implied volatility already prices in the news, attention adds nothing by construction.
- **Other baselines**: GARCH-family models, HAR with leverage/jump terms, realized-kernel estimators.
- **Rolling instead of expanding window**, and a check for structural breaks.

## What is hardest

1. **Beating the benchmark, not building the model.** The hard part is the honest comparison: volatility is so persistent that any feature must add information *beyond* past volatility, and the expected effect size is tiny compared with the noise.
2. **Inference, not prediction.** Overlapping targets, nested models and several pairs each break the textbook t-test. DM, HAC, Clark-West and Holm are all needed to avoid fooling ourselves; getting each right (and showing by simulation that the tests behave) was the most delicate part.
3. **Avoiding look-ahead subtly.** Calendar alignment (Wikipedia has weekend views, ETFs do not), lags, scaling inside the training window, and not tuning hyper-parameters on the test period all matter.
4. **Data fragility.** `yfinance` changes defaults (auto-adjusted prices, MultiIndex columns) and APIs rate-limit; data are cached in `data/` for reproducibility.

## How machine learning / deep learning could be used

Already implemented (notebook 04): **gradient-boosted trees** on baseline + richer attention features (5-day mean of views changes, 60-day z-score of log views). Result: worse than HAR, no gain from attention. Why ML underperforms here: ~2,000 daily points, near-linear persistent dynamics.

Natural extensions, in order of expected value:

1. **Better target first** (intraday realized volatility), then richer models.
2. **Pooled panel model** over many ETF/article pairs with ticker embeddings (gradient boosting or a small neural net): gives the sample size ML needs and tests the average attention effect.
3. **Sequence models (LSTM/GRU/temporal CNN)** on raw return and view sequences. Published gains over HAR are small and fragile; they require the pooled panel and nested validation for hyper-parameters (never tune on the test period).
4. **NLP on article edit text or news** (transformer embeddings) to capture *what* is being discussed, not just how many visits.
5. **Quantile / probabilistic forecasts** (e.g. quantile gradient boosting) to predict tail-volatility events where attention may matter more than for the mean.

Caveat for all of them: more flexible models increase the risk of overfitting and of look-ahead leaks; the same walk-forward + Holm discipline applies.

## Limitations

- Six hand-picked pairs, linear and tree models without tuning; a null here does not rule out effects around specific events.
- The daily analysis uses close-to-close volatility (noisy); the intraday extensions fix this.
- No trading rule or transaction costs: this is a forecasting test, not a strategy.
- The earlier prototype (QQQ/Nvidia 2025-2026, Ridge, no baseline) is superseded; its fold R² could not separate attention from volatility persistence.
