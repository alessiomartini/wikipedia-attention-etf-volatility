# Extensions: intraday target, panel, single stocks

Back to the [README](../README.md). Each extension fixes a weakness of the daily design; none finds a usable effect.

## Intraday realized variance (15-minute bars, IEX)

To address the main weakness of the daily design (noisy, overlapping target), `src/intraday.py` builds the **daily realized variance** RV_t = sum of squared 15-minute log returns in the 09:30-16:00 session (Andersen-Bollerslev 1998), from Alpaca's free IEX feed (history from 2020-07-27, about 800 test days). Target = ln RV_t, one day, non-overlapping; baseline = HAR-RV (day, 5-day and 22-day averages of past RV).

**Finding.** Without further controls, Clark-West + Holm flags QQQ/Nvidia (p = 0.011) and XLE/Petroleum (p = 0.013): it would look like a discovery. But Wikipedia traffic and volatility both have weekday seasonality, so a "views change" feature can predict volatility just by encoding the weekday. Adding weekday dummies to *both* models cuts the gains by more than half (QQQ: 0.61% to 0.26%) and **no pair survives Holm** (best adjusted p = 0.149). Gradient boosting shows no significant gain either. What remains is a small, positive, non-significant hint on tech pairs, with low power (~800 test days, IEX is only 2-3% of volume). Details in notebook 05 and [`results/intraday_results.csv`](../results/intraday_results.csv). Re-downloading the bars needs a free Alpaca account (`ALPACA_KEY`, `ALPACA_SECRET` environment variables); the bars are cached in `data/` (not committed).

## Consolidated tape, panel and earnings windows (all free data)

A free Alpaca key also serves the **SIP** feed (consolidated tape of all US exchanges): 5-minute bars from 2016, i.e. **1951 test days** instead of 800 (`src/intraday.py`, `results/intraday_sip_results.csv`). `src/panel.py` adds a **panel of 15 pre-specified pairs** (14 company/ETF pairs plus macro; list fixed before any result; Amazon and Meta articles excluded for broken histories after Wikipedia renames), weekday and earnings-day controls in both models, a **pooled test** and an **earnings-window test** (earnings dates from `yfinance`, unofficial). Results: [`results/panel_results.csv`](../results/panel_results.csv), notebook 06.

- Per pair: none significant after Holm once weekday effects are controlled (without that control, four of the original six look "significant": the same calendar artifact as above).
- Pooled Clark-West over 15 pairs: p = 0.025 (one-sided), but the **mean OOS R² gain is -0.06%** and negative for 11 of 15 pairs: a statistically faint signal with no practical forecasting value.
- Earnings reaction days (~31 per company): gains up to +5% for Nvidia (raw p = 0.015 and 0.022), but p = 0.18 / 0.24 after Holm over 12 tests. Suggestive, not significant.

## Single stocks, idiosyncratic attention, earnings events

`src/stocks.py` tests attention to a company against the realized variance of **that company's own stock** (20 large caps, SIP 5-min, list fixed in advance), with weekday and own-earnings controls ([`results/stocks_results_raw.csv`](../results/stocks_results_raw.csv), [`results/stocks_results_idio.csv`](../results/stocks_results_idio.csv), pooled tests in `results/stocks_pooled_*.csv`, notebook 07).

- **Common-factor trap.** With raw attention the pooled Clark-West test is "hugely significant" (p = 2e-5) and Nvidia survives Holm (p = 0.013). Subtracting the cross-stock average attention change (idiosyncratic attention, which removes market-wide Wikipedia traffic movements such as holidays and summer lulls) the pooled test falls to p = 0.097, Nvidia to 0.082 after Holm, and the mean OOS R² gain is **-0.10%, negative for 19 of 20 stocks**. The raw "signal" was market-wide traffic tracking market-wide volatility.
- **Earnings dates checked**: realized variance on reaction days is 2.4-4.1x normal for all 20 stocks, so the unofficial `yfinance` dates are reliable (SEC EDGAR was not used: it needs a personal contact e-mail in every request).
- **Earnings reaction day** (627 stock-events): idiosyncratic attention gives +0.49% OOS R² on average (positive for 14 of 20), pooled p = 0.023 treating events as independent, **p = 0.064 after averaging within calendar weeks**; 3-day window p = 0.24-0.28. A hint that deserves a pre-registered replication, not a result (several tests were run).
- **Microstructure noise**: signature plot shows ~20% higher mean RV at 5 than at 60 minutes. A subsampled 10-minute RV (2 offsets) leaves the conclusion unchanged; SPY/Fed stays a borderline hint (Holm p = 0.06 at 5 min, 0.04 subsampled, 0.145 in the 15-pair panel).
