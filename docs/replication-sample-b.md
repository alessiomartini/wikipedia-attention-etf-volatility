# Pre-registered replication, sample B: numbers

Run once on 2026-12-24, following [the pre-registration](../preregistration/earnings-reaction-replication.md).
This page reports the output only. The interpretation is left to the author.

## Primary test

Idiosyncratic attention, Clark-West loss differential on earnings reaction days, weekly means, one-sided HAC(0).

| Quantity | Value |
|---|---|
| Stocks | 20 |
| Reaction-day events / calendar weeks | 625 / 181 |
| t-statistic | 0.30 |
| p (one-sided) | **0.384** |
| Mean over stocks of the reaction-day OOS R2 gain | -0.06% |
| Stocks with a positive reaction-day gain | 10 of 20 |
| Decision rule (p < 0.05 and mean gain > 0) | **not met: the replication fails** |

File: `results/replication_new_primary.csv`; per stock: `results/replication_new_stocks.csv`.

## Secondary (descriptive)

Pooled Clark-West p-values (one-sided):

| Test | Idiosyncratic | Raw |
|---|---|---|
| All days (1951) | 0.969 | 0.732 |
| Reaction days, events independent (625) | 0.403 | 0.814 |
| Reaction days, week-clustered (181) | 0.384 | 0.872 |
| 3-day window, events independent (1873) | 0.539 | 0.756 |
| 3-day window, week-clustered (236) | 0.506 | 0.596 |

Per stock:

| Window | Mean OOS R2 gain (stocks positive), idiosyncratic | Raw | Smallest Holm p, idiosyncratic | Raw |
|---|---|---|---|---|
| All days | -0.18% (3/20) | -0.16% (3/20) | 1.00 | 0.20 |
| Reaction days | -0.06% (10/20) | -0.45% (7/20) | 0.63 | 1.00 |
| 3-day window | -0.20% (6/20) | -0.31% (7/20) | 1.00 | 0.52 |

Files: `results/replication_new_secondary_{stocks,pooled}_{idio,raw}.csv`.

## Sample and exclusions

ORCL, V, LLY, PG, COST, UNH, MRK, IBM, QCOM, TXN, CAT, HON, LMT, AMGN, SBUX, CMCSA, WFC, C, MS, AXP.

| Excluded | Rule | Page moves since 2016 (MediaWiki) |
|---|---|---|
| MA | 1 | 2017-05-21 (`Mastercard` to temporary titles), 2018-05-07 (`MasterCard` to `Mastercard`) |
| HD | 1 | 2024-04-23 and 2024-10-06 (`Home Depot` / `The Home Depot`) |
| ABBV | 1 | 2016-02-08 and 2020-06-07 (`AbbVie` / `AbbVie Inc.`) |
| NKE | 1 | 2023-01-19 and 2023-02-11 (`Nike, Inc.` / `Nike (company)`) |
| VZ | 1 | 2024-03-09 (`Verizon Communications` to `Verizon`, the listed title is now a redirect) |
| T | 1 | 2019-01-28 (`AT&T` / `AT&T Inc. (2005)`) |

The 20th survivor was AXP, so LOW, UPS, ABT and UNP were not screened. All survivors have no zero-view days,
31-32 out-of-sample reaction days, `earn_rv_ratio` 2.8-5.0 and no missing trading days
(`results/replication_new_screening.csv`).

## Implementation notes

- `src/replicate_earnings.py`, `src/stocks.py` and `src/intraday.py` are unchanged.
- The registered script does not apply section 5 itself. `src/screen_candidates.py` does, and its output was
  committed before any result was computed ([commit 1386cd6, kept in PR 15](https://github.com/alessiomartini/wikipedia-attention-etf-volatility/pull/15/commits/1386cd6)).
- Rule 1 was applied literally: a page that was moved and later moved back is excluded. Moves were read from the
  move log of the listed title and from the "moved page" entries of the page history.
- Rule 4 does not define "missing": counted as SPY session days on which the stock has no realized variance.
- `src/replication_secondary.py` (written after registration, before any result) produces the section 3
  secondaries by running `stocks.run` on the frozen sample.
- Data downloaded on 2026-12-24. Python 3.14.4, numpy 2.5.3, pandas 3.0.5, statsmodels 0.15.0, yfinance 1.7.0
  (`requirements.txt` does not pin versions).
