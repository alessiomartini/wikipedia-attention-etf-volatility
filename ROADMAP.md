# Roadmap

<!--
Read automatically by Projects Overview (https://alessiomartini.github.io/projects-overview/):
every "##" heading is a phase, the checkboxes "- [ ]" / "- [x]" give the progress percentage,
"## Log" is the diary (one line per day, newest first).
-->

## Done
- [x] Data: Wikipedia pageviews and ETF realized volatility
- [x] Prototype analysis and results

## Finishing
- [x] Reproducible pipeline (yfinance fix, UTF-8 requirements, data cache)
- [x] HAR-RV baseline vs model with attention, walk-forward
- [x] Diebold-Mariano HAC + Holm tests on 6 pairs, ADF
- [x] README in English with figures and the null result
- [x] Mathematics section (written by Claude at Alessio's request, to be reread), now in `docs/method.md`
- [x] Clark-West test (nested models) and simulation of the test size
- [x] Notebooks 01-04 with financial glossary, visualisations, mathematics
- [x] ML extension (gradient boosting, rich attention features): worse than HAR, no gain
- [x] Critical review: assumptions, alternatives, hardest part, ML/DL ideas (now `docs/critical-review.md`)
- [x] Intraday extension (Alpaca IEX 15 min, daily RV, HAR-RV) + notebook 05
- [x] Consolidated SIP 5-min data (free with an Alpaca key), panel of 15 pre-specified pairs with pooled test, earnings windows + notebook 06
- [x] Panel of 20 single stocks, idiosyncratic attention, 1- and 3-day earnings windows, week-clustered test, signature plot and subsampled RV + notebook 07
- [ ] Pre-registered replication of the earnings reaction-day effect (other stocks or the next quarters)
  - [x] Written pre-registration (preregistration/earnings-reaction-replication.md) and replication script
  - [x] New sample (B) run once on 2026-12-24, plan unchanged: primary p = 0.384, rule not met ([numbers](docs/replication-sample-b.md))
  - [ ] Alessio writes the interpretation of sample B and updates the README (pre-registration, section 7)
  - [ ] Original sample (A), new quarters: run no earlier than 2027-07-01

## Quality pass (2026-12-10)
- [x] Code simplified (shared helpers `attention_features`, `r2_vs_mean`, `cw_diff`) and commented with the intuition; results unchanged
- [x] Common layout: `src/ notebooks/ tests/ figures/ results/ docs/`; README shortened, long texts moved to `docs/`
- [x] Intuition paragraph at the top of notebooks 02-07
- [ ] Alessio answers the explain-back questions below
- [ ] Notebook 01: same intuition paragraph once Alessio has finished his own edits

## Explain-back questions (for Alessio, answer without looking)
- [ ] Why is "attention correlates with volatility" not the question, and what is the question instead?
- [ ] Why log volatility, and why must every feature be lagged? Give one subtle way look-ahead could creep in.
- [ ] What does walk-forward protect against that k-fold cross-validation does not?
- [ ] Out-of-sample R² can be negative: why, if in-sample R² never decreases when adding a variable?
- [ ] Why does Diebold-Mariano reject too rarely for nested models, and what does the Clark-West term fix?
- [ ] Why Newey-West errors here, and why 5 lags?
- [ ] Explain the weekday trap and the common-factor trap: how each produced a false discovery and how each was removed.
- [ ] Why does averaging earnings events within calendar weeks change p = 0.023 into p = 0.064?

## Decisions and things tried
- On 2026-11-14 an automated session had added (without real data, API returning 429) a class with Ridge, hand-written ADF/DM, a CLI and synthetic tests. On 2026-11-19, with the real data downloadable, everything was replaced with a single pipeline based on statsmodels (HAR OLS, DM-HAC, Holm, ADF with p-values); removed `main.py`, `src/stats_tests.py`, the old tests and `requirements-dev.txt`. New test: `tests/test_no_lookahead.py` (pytest).
- Result: null on all 6 pairs (no significant OOS gain from attention over the HAR baseline). Clark-West added because DM is too conservative for nested models (simulation: 0.7% vs 4.7% rejections under H0). CW is not used with GBM (not valid for trees). Intraday: IEX covers only 2-3% of volume and starts in July 2020 (~800 test days, low power); 15 min instead of 5 because IEX is thin on XLE/XLF/GLD. Panel: Amazon and Meta excluded (renamed Wikipedia pages, broken history), filter applied before the results; earnings dates from yfinance (unofficial). Single stocks: 20 large caps chosen in advance (bias towards famous companies). Limits: 6 hand-picked pairs, linear model, close-to-close volatility.
- 2026-12-10 quality pass: method and numbers unchanged on purpose (every results CSV regenerated from the cache and compared with the previous one). Notebook 01 left untouched because Alessio is editing it.

## Log
- 2026-12-24: pre-registered replication on 20 new stocks run once (6 candidates excluded by rule 1, sample frozen before any result): primary p = 0.384, mean reaction-day R2 gain -0.06%, replication fails the registered rule; interpretation to be written by Alessio (PR 15)
- 2026-12-10: quality pass: simpler commented code, README rewritten around the intuition (~80 lines), glossary/maths/extensions/critical review moved to `docs/`, figures to `figures/`, intuition paragraph in notebooks 02-07, roadmap in English with explain-back questions; results identical; `src/replicate_earnings.py` left unchanged (pre-registered)
- 2026-11-21: 🤖 ROADMAP translated to English. 🤖 pre-registration of the replication on the earnings reaction day (20 new stocks from a fixed list, single primary test, run from 2026-12-01) and script `src/replicate_earnings.py` with synthetic tests; no new data analyzed
- 2026-11-20: 95% error bars (HAC SE of the R2 gain) in all bar charts; results regenerated, p-values unchanged. No interval excludes zero (except 1 stock of 20 on the earnings day with raw attention)
- 2026-11-20: User-Agent of the Wikimedia requests = repo URL (no personal contact in tracked code)
- 2026-11-19: panel of 20 stocks: with raw attention p=2e-5 (false signal from common Wikipedia traffic), with idiosyncratic attention mean gain -0.10% and 19/20 negative; earnings reaction day +0.49% R2, p=0.064 with weekly clusters (a hint); earnings dates verified; subsampling changes nothing. SEC EDGAR discarded (needs an email in the User-Agent)
- 2026-11-19: SIP 5 min from 2016 (1951 test days), panel of 15 pairs, pooled test (p=0.025 but mean R2 gain -0.06%), earnings window (Nvidia p=0.18 after Holm): still no usable effect
- 2026-11-19: intraday extension: without the weekday control Clark-West+Holm would make QQQ/Nvidia and XLE/Petroleum significant; with weekday dummies no pair survives (best Holm p 0.149): weekly seasonality of views and volatility = false signal
- 2026-11-19: notebooks 01-04, Clark-West + simulation, GBM extension, financial glossary and critical review in the README; XLK/Apple CW p=0.019 raw but 0.11 after Holm
- 2026-11-19: project finished: HAR baseline, DM-HAC+Holm on 6 pairs 2016-2026, null result, README with figures; email removed from the User-Agent
- 2026-10-18: added the ideas from IDEE.md (single protocol)
- 2026-10-15: roadmap created for Projects Overview
