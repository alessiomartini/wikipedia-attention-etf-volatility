"""Does Wikipedia attention add out-of-sample information about ETF realized volatility?

Intuition: volatility is very persistent (a calm week follows a calm week), so yesterday's volatility already
predicts most of today's. Attention can only matter if it carries news that past volatility has not yet
priced in. So we never ask "does attention correlate with volatility?" but "does it improve a strong
volatility-only forecast, on days the model has never seen?".

  target   y_t = ln RV5_t, log of the std of the 5 daily log returns ending at day t
  baseline (HAR-style): ln RV5_{t-1}, ln RV22_{t-1}, ln|r_{t-1}|          (Corsi 2009)
  + attention         : dlog(views)_{t-1}, dlog(views)_{t-2}
Everything on the right-hand side is known at t-1 (strictly lagged, see tests/test_no_lookahead.py).
Validation: expanding-window walk-forward, OLS refit every REFIT days.
Tests: Diebold-Mariano and Clark-West with Newey-West (HAC) errors, Holm over the pairs.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
import yfinance as yf
from statsmodels.tsa.stattools import adfuller

CACHE = Path("data")  # every download is cached here (git-ignored), so reruns are offline and reproducible
UA = {"User-Agent": "wikipedia-attention-etf-volatility/1.0 (+https://github.com/alessiomartini/wikipedia-attention-etf-volatility)"}
MIN_TRAIN, REFIT = 750, 21  # ~3 years of burn-in before the first forecast, then refit monthly
BASE = ["rv5_l1", "rv22_l1", "absret_l1"]  # HAR: volatility over a week, a month, and yesterday's shock
ATTN = ["views_l1", "views_l2"]
RICH = ["views_ma5_l1", "views_z_l1"]  # extra attention features, only for the gradient-boosting extension
PAIRS = [("QQQ", "Nvidia"), ("SPY", "Federal_Reserve"), ("XLE", "Petroleum"),
         ("XLF", "JPMorgan_Chase"), ("XLK", "Apple_Inc."), ("GLD", "Gold")]


# ---------------------------------------------------------------- data

def fetch_prices(ticker, start, end):
    """Daily adjusted close (dividends and splits removed, so price changes = investor returns)."""
    f = CACHE / f"{ticker}_{start}_{end}.csv"
    if not f.exists():
        CACHE.mkdir(exist_ok=True)
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        df.columns = df.columns.get_level_values(0)  # newer yfinance returns (field, ticker) MultiIndex columns
        df[["Close"]].to_csv(f)
    return pd.read_csv(f, index_col=0, parse_dates=True)["Close"]


def fetch_views(page, start, end):
    """Daily pageviews of an English Wikipedia article (all devices, human users only)."""
    f = CACHE / f"wiki_{page}_{start}_{end}.csv"
    if not f.exists():
        CACHE.mkdir(exist_ok=True)
        s, e = start.replace("-", ""), end.replace("-", "")
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
               f"en.wikipedia/all-access/user/{page}/daily/{s}/{e}")
        for wait in (0, 5, 15, 40, 90):  # Wikimedia answers 429 when rate-limited: retry with growing pauses
            time.sleep(wait)
            r = requests.get(url, headers=UA, timeout=30)
            if r.status_code != 429:
                break
        r.raise_for_status()
        recs = [(i["timestamp"][:8], i["views"]) for i in r.json()["items"]]
        df = pd.DataFrame(recs, columns=["date", "views"])
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
        df.set_index("date").to_csv(f)
    return pd.read_csv(f, index_col=0, parse_dates=True)["views"]


def attention_features(views, index, rich=False):
    """Lagged attention features on the trading days `index`.

    Wikipedia has weekend views, markets do not: `reindex` keeps trading days only, so Monday's change is
    measured against Friday. We use the log-change of views, not the level: the level has a slow popularity
    trend (non-stationary), the change is the *surprise* in attention.
    rich=True adds a 5-day mean of the changes and a 60-day z-score of the log level (an attention spike)."""
    lv = np.log(views.reindex(index))
    dv = lv.diff()
    X = pd.DataFrame({"views_l1": dv.shift(1), "views_l2": dv.shift(2)})  # shift(k): the value of k days ago
    if rich:
        X["views_ma5_l1"] = dv.rolling(5).mean().shift(1)
        X["views_z_l1"] = ((lv - lv.rolling(60).mean()) / lv.rolling(60).std()).shift(1)
    return X


def build(ticker, page, start, end, rich=False):
    """(X, y) for the daily design: target ln RV5_t, every feature lagged by at least one trading day."""
    r = np.log(fetch_prices(ticker, start, end)).diff()  # log returns r_t = ln(P_t / P_{t-1})
    rv5 = np.log(r.rolling(5).std())
    X = pd.DataFrame({"rv5_l1": rv5,
                      "rv22_l1": np.log(r.rolling(22).std()),
                      "absret_l1": np.log(r.abs() + 1e-6)}).shift(1)  # +1e-6: a zero return would give log(0)
    X = X.join(attention_features(fetch_views(page, start, end), X.index, rich))
    data = pd.concat([rv5.rename("y"), X], axis=1).dropna()
    return data[BASE + ATTN + (RICH if rich else [])], data["y"]


# ---------------------------------------------------------------- forecasting

def walk_forward(X, y, cols, model="ols", min_train=MIN_TRAIN, refit=REFIT):
    """Out-of-sample predictions: fit on days [0, t0), predict [t0, t0 + refit), move t0 forward.

    The model never sees the days it predicts, as in real time. model: "ols" (linear HAR) or "gbm"
    (gradient-boosted trees, non-linear)."""
    pred = pd.Series(np.nan, index=y.index)
    for t0 in range(min_train, len(y), refit):
        te = slice(t0, min(t0 + refit, len(y)))
        if model == "ols":
            m = sm.OLS(y.iloc[:t0], sm.add_constant(X.iloc[:t0][cols])).fit()
            # has_constant="add": a short test block can have a constant column, which add_constant would skip
            pred.iloc[te] = m.predict(sm.add_constant(X.iloc[te][cols], has_constant="add"))
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150,
                                              random_state=0).fit(X.iloc[:t0][cols], y.iloc[:t0])
            pred.iloc[te] = m.predict(X.iloc[te][cols])
    return pred.dropna()


def r2_vs_mean(y, pred):
    """Out-of-sample R^2 of `pred` against the naive forecast "the mean of all past days"."""
    yt = y.loc[pred.index]
    naive = yt.expanding().mean().shift(1).bfill()  # mean up to yesterday (first day: copy of day two)
    return 1 - ((yt - pred) ** 2).sum() / ((yt - naive) ** 2).sum()


# ---------------------------------------------------------------- inference

def hac_mean_test(f, lags=5, with_se=False):
    """One-sided test of E[f] > 0. Returns (t-stat, p-value[, standard error of the mean]).

    Regressing f on a constant estimates its mean; cov_type="HAC" gives Newey-West standard errors, which stay
    valid when f is autocorrelated (here: overlapping 5-day windows make consecutive errors similar)."""
    r = sm.OLS(np.asarray(f), np.ones(len(f))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    t = float(r.tvalues[0])
    p = r.pvalues[0] / 2 if t > 0 else 1 - r.pvalues[0] / 2  # two-sided p -> one-sided (H1: E[f] > 0)
    return (t, float(p), float(r.bse[0])) if with_se else (t, float(p))


def cw_diff(y, p_base, p_alt):
    """Clark-West loss differential, one value per day (> 0 on average if attention helps).

    Intuition: even if attention is useless, the bigger model estimates extra coefficients that are not
    exactly zero, which adds noise to its forecasts. Plain e_b^2 - e_a^2 is then biased against it.
    Adding back (p_b - p_a)^2 removes that estimation noise (Clark & West 2007)."""
    yt = y.loc[p_base.index]
    return (yt - p_base) ** 2 - ((yt - p_alt) ** 2 - (p_base - p_alt) ** 2)


def compare(y, p_base, p_alt):
    """Out-of-sample comparison of an alternative forecast with a baseline that it nests.

    Returns (dict of results, daily squared-error difference e_b^2 - e_a^2).
    DM tests E[e_b^2 - e_a^2] > 0 (alt better); Clark-West is the corrected version for nested models."""
    yt = y.loc[p_base.index]
    eb, ea = (yt - p_base) ** 2, (yt - p_alt) ** 2
    dm_t, dm_p, se = hac_mean_test(eb - ea, with_se=True)
    cw_t, cw_p = hac_mean_test(cw_diff(y, p_base, p_alt))
    # R^2 gain = mean(eb - ea) / mean(eb): its SE is the HAC SE of the numerator over the (fixed) denominator
    return dict(r2_oos_gain=1 - ea.sum() / eb.sum(), r2_gain_se=se / eb.mean(),
                dm_stat=dm_t, p_dm=dm_p, cw_stat=cw_t, p_cw=cw_p), eb - ea


def evaluate(ticker, page, start, end):
    """One ETF/article pair: walk-forward baseline vs baseline + attention, tests and diagnostics."""
    X, y = build(ticker, page, start, end)
    pb, pa = walk_forward(X, y, BASE), walk_forward(X, y, BASE + ATTN)
    res, dl = compare(y, pb, pa)
    # in-sample coefficient of attention on the burn-in period, only to read its sign and size
    m = sm.OLS(y.iloc[:MIN_TRAIN], sm.add_constant(X.iloc[:MIN_TRAIN][BASE + ATTN])).fit()
    return dict(ticker=ticker, page=page, n_oos=len(pb), r2_oos_baseline=r2_vs_mean(y, pb), **res,
                # ADF: H0 = unit root (non-stationary). Small p = stationary, so the regression is not spurious
                adf_p_y=adfuller(y, result_object=True).pvalue,
                adf_p_views=adfuller(X["views_l1"], result_object=True).pvalue,
                coef_views_l1=m.params["views_l1"]), dl


# ---------------------------------------------------------------- script

def plot_results(df, diffs):
    import matplotlib
    matplotlib.use("Agg")  # no window: only write the files
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    # 196 = 100 (to %) x 1.96 (95% normal interval)
    ax.bar(df["ticker"] + " " + df["page"].str[:8], 100 * df["r2_oos_gain"], yerr=196 * df["r2_gain_se"], capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("OOS R$^2$ gain over HAR baseline (%)")
    ax.set_title("Adding Wikipedia attention: OOS gain (bars: 95% HAC CI)")
    fig.tight_layout(); fig.savefig("figures/oos_gain.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for k, dl in diffs.items():
        dl.cumsum().plot(ax=ax, label=k, lw=1)  # a line that keeps rising = attention keeps helping
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("cum. squared-error diff (>0: attention better)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig("figures/cum_error_diff.png", dpi=150)


def main(start="2016-01-01", end="2026-10-31"):
    from statsmodels.stats.multitest import multipletests
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    rows, diffs = [], {}
    for t, p in PAIRS:
        row, diffs[f"{t}/{p}"] = evaluate(t, p, start, end)
        rows.append(row)
    df = pd.DataFrame(rows)
    # six pairs = six chances of a false positive: Holm raises each p-value to control the family-wise error
    df["p_dm_holm"] = multipletests(df["p_dm"], method="holm")[1]
    df["p_cw_holm"] = multipletests(df["p_cw"], method="holm")[1]
    df.round(5).to_csv("results/results.csv", index=False)
    print(df.round(4).to_string(index=False))
    plot_results(df, diffs)


if __name__ == "__main__":
    main()
