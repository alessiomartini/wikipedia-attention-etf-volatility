"""Intraday extension: does attention predict tomorrow's realized variance measured from intraday bars?

Intuition: the daily design measures volatility with the std of only 5 daily returns, a very noisy ruler.
Summing squared 5- or 15-minute returns over one day measures that day's variance far more precisely
(Andersen-Bollerslev 1998), and the target becomes ONE day, so consecutive targets no longer overlap.
A sharper target gives a weak signal more chance to show up.

  RV_t = sum_i r_{t,i}^2 over the intraday log returns of the regular session (09:30-16:00 New York)
  baseline HAR-RV: ln RV of yesterday, ln mean RV of the last 5 and 22 days (+ weekday dummies)
Bars come from Alpaca: "iex" feed (one exchange, from 2020-07) or "sip" (all US exchanges, from 2016).
Keys are read from the environment (ALPACA_KEY, ALPACA_SECRET); bars are cached in data/.
"""
import os

import numpy as np
import pandas as pd
import requests
from statsmodels.stats.multitest import multipletests

from . import model_pipeline as mp

BAR = "15Min"  # IEX is thin for some ETFs (XLE, XLF, GLD): 15-min bars are more robust than 5-min there
URL = "https://data.alpaca.markets/v2/stocks/{}/bars"
BASE_I = ["rv_d_l1", "rv_w_l1", "rv_m_l1"]  # HAR-RV: day / week / month averages of past daily RV
ATTN_I = mp.ATTN
DOW = ["dow_1", "dow_2", "dow_3", "dow_4"]  # weekday dummies (Monday = reference), see build_intraday


def fetch_bars(ticker, start, end, bar=BAR, feed="iex"):
    """Intraday close prices from Alpaca, one row per bar. Follows `next_page_token` until all pages are read."""
    tag = "alpaca" if feed == "iex" else f"alpaca_{feed}"  # file names kept from the first (IEX-only) version
    f = mp.CACHE / f"{tag}_{ticker}_{bar}_{start}_{end}.csv"
    if not f.exists():
        key, sec = os.environ.get("ALPACA_KEY"), os.environ.get("ALPACA_SECRET")
        if not (key and sec):
            raise RuntimeError("Set ALPACA_KEY and ALPACA_SECRET (free Alpaca account) in the environment.")
        hdr = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec}
        params = dict(timeframe=bar, start=f"{start}T00:00:00Z", end=f"{end}T00:00:00Z",
                      feed=feed, adjustment="all", limit=10000)
        rows, token = [], None
        while True:
            page = {**params, "page_token": token} if token else params
            r = requests.get(URL.format(ticker), headers=hdr, params=page, timeout=60)
            r.raise_for_status()
            j = r.json()
            rows += [(b["t"], b["c"]) for b in (j.get("bars") or [])]
            token = j.get("next_page_token")
            if not token:
                break
        mp.CACHE.mkdir(exist_ok=True)
        pd.DataFrame(rows, columns=["t", "close"]).to_csv(f, index=False)
    return pd.read_csv(f, parse_dates=["t"]).set_index("t")["close"]


def daily_rv(close, k=1):
    """Daily realized variance from intraday closes (regular session only).

    - Times are converted to New York, then `between_time` keeps 09:30-15:59: pre- and after-market bars are
      thin and noisy.
    - Returns are differenced *within* each day (groupby date), so the overnight gap is not counted:
      we measure how much the price moves while the market is open.
    - k > 1: subsampled estimator (Zhang-Mykland-Ait-Sahalia 2005). Very short returns are dominated by
      bid-ask bounce (microstructure noise); sampling every k-th bar reduces it, and averaging over the k
      possible starting offsets recovers the data that subsampling throws away.
    Days with fewer than 10 returns (half-days, missing data) are dropped."""
    c = close.copy()
    c.index = c.index.tz_convert("America/New_York") if c.index.tz is not None else c.index
    c = c.between_time("09:30", "15:59")
    lc = np.log(c)
    rvs, n = [], None
    for off in range(k):
        # keep bars off, off+k, off+2k, ... of each day
        sub = lc.groupby(lc.index.date).apply(lambda x, o=off: x.iloc[o::k]).droplevel(0) if k > 1 else lc
        r = sub.groupby(sub.index.date).diff()
        rvs.append((r ** 2).groupby(sub.index.date).sum(min_count=1))
        if n is None:
            n = r.groupby(sub.index.date).count()  # number of returns per day (first offset)
    rv = pd.concat(rvs, axis=1).mean(axis=1)
    rv = rv[n.reindex(rv.index) >= 10]
    rv.index = pd.to_datetime(rv.index)
    return rv


def build_intraday(ticker, page, start, end, close=None, views=None, rich=False, bar=BAR, feed="iex", sub=1):
    """(X, y): HAR-RV and attention features at t-1, target ln RV_t (one day, non-overlapping).

    Weekday dummies are always built; whether a model uses them is decided by the caller.
    Why they matter: Wikipedia traffic and volatility both have a weekly cycle, so a views feature can
    "predict" volatility just by telling the model which weekday it is."""
    rv = daily_rv(fetch_bars(ticker, start, end, bar, feed) if close is None else close, sub)
    rv = rv[rv > 0]
    lrv = np.log(rv)
    X = pd.DataFrame({"rv_d_l1": lrv,
                      "rv_w_l1": np.log(rv.rolling(5).mean()),
                      "rv_m_l1": np.log(rv.rolling(22).mean())}).shift(1)
    v = mp.fetch_views(page, start, end) if views is None else views
    X = X.join(mp.attention_features(v, X.index, rich))
    for k in range(1, 5):
        X[f"dow_{k}"] = (X.index.dayofweek == k).astype(float)  # 1 on Tuesday (k=1) ... Friday (k=4)
    data = pd.concat([lrv.rename("y"), X], axis=1).dropna()
    cols = BASE_I + ATTN_I + DOW + (mp.RICH if rich else [])
    return data[cols], data["y"]


def evaluate_intraday(ticker, page, start, end, model="ols", dow=False, bar=BAR, feed="iex", sub=1):
    """One pair, intraday target. dow=True adds the weekday dummies to BOTH models, so attention gets
    credit only for what it adds beyond the calendar."""
    X, y = build_intraday(ticker, page, start, end, rich=(model != "ols"), bar=bar, feed=feed, sub=sub)
    base = BASE_I + (DOW if dow else [])
    alt = base + ATTN_I + (mp.RICH if model != "ols" else [])
    refit = mp.REFIT if model == "ols" else 63  # trees are slower to fit: refit quarterly
    pb = mp.walk_forward(X, y, base, model, refit=refit)
    pa = mp.walk_forward(X, y, alt, model, refit=refit)
    res, dl = mp.compare(y, pb, pa)
    return dict(ticker=ticker, page=page, model=model, dow=dow, n_oos=len(pb),
                r2_oos_baseline=mp.r2_vs_mean(y, pb), **res), dl


def main(start="2016-01-01", end="2026-10-31", bar="5Min", feed="sip", out="results/intraday_sip_results.csv", pairs=None):
    rows = [evaluate_intraday(t, p, start, end, model, dow, bar, feed)[0]
            for t, p in (pairs or mp.PAIRS) for model in ("ols", "gbm") for dow in (False, True)]
    df = pd.DataFrame(rows)
    for m in ("ols", "gbm"):
        for dw in (False, True):
            i = (df.model == m) & (df.dow == dw)  # Holm within each family of six pairs
            df.loc[i, "p_dm_holm"] = multipletests(df.loc[i, "p_dm"], method="holm")[1]
            if m == "ols":
                df.loc[i, "p_cw_holm"] = multipletests(df.loc[i, "p_cw"], method="holm")[1]
    # Clark-West assumes nested *linear* models: a tree with extra features does not nest the smaller tree
    df.loc[df.model == "gbm", ["cw_stat", "p_cw"]] = np.nan
    df.round(5).to_csv(out, index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
