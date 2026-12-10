"""Panel of pre-specified ETF/article pairs, pooled test, and an earnings-window test (SIP 5-min bars).

Intuition: with six hand-picked pairs, a "significant" pair may just be the lucky one. Fixing a longer list
*before* looking at results and averaging the evidence over all pairs (pooled test) removes that freedom
and adds data. Earnings days are when company news is most concentrated, so if attention matters anywhere,
it should matter there.

Earnings dates (yfinance, unofficial) are known in advance, so an `earn` dummy (reaction day of the company's
own earnings) is a legitimate control, added to BOTH models like the weekday dummies.
"""
import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.stats.multitest import multipletests

from . import intraday as it
from . import model_pipeline as mp

# (ETF, Wikipedia article, company ticker or None for macro articles). Fixed before computing any result.
# Data-quality filter, also applied before any result: articles renamed during 2016-2026 have broken
# view histories and were excluded (Amazon: zero views until 2018; Meta_Platforms: exists only from 2021).
PANEL = [("QQQ", "Nvidia", "NVDA"), ("QQQ", "Apple_Inc.", "AAPL"), ("QQQ", "Microsoft", "MSFT"),
         ("QQQ", "Alphabet_Inc.", "GOOGL"),
         ("XLK", "Apple_Inc.", "AAPL"), ("XLK", "Microsoft", "MSFT"), ("XLK", "Nvidia", "NVDA"),
         ("XLF", "JPMorgan_Chase", "JPM"), ("XLF", "Bank_of_America", "BAC"), ("XLF", "Goldman_Sachs", "GS"),
         ("XLE", "ExxonMobil", "XOM"), ("XLE", "Chevron_Corporation", "CVX"),
         ("SPY", "Federal_Reserve", None), ("XLE", "Petroleum", None), ("GLD", "Gold", None)]


def earnings_days(ticker, index):
    """Boolean Series on `index` (trading days): True on the earnings *reaction* day.

    Reaction day = the announcement day if released before the 16:00 close, otherwise the next day;
    then the first trading day on or after it (weekends and holidays roll forward)."""
    f = mp.CACHE / f"earnings_{ticker}.csv"
    if not f.exists():
        mp.CACHE.mkdir(exist_ok=True)
        d = yf.Ticker(ticker).get_earnings_dates(limit=100)
        pd.Series(d.index.astype(str)).to_csv(f, index=False)
    ts = pd.to_datetime(pd.read_csv(f).iloc[:, 0].str[:19])  # drop the UTC offset: keep New York local time
    day = ts.dt.normalize() + pd.to_timedelta((ts.dt.hour >= 16).astype(int), unit="D")
    pos = index.searchsorted(day.values)  # position of the first trading day >= each reaction date
    pos = pos[pos < len(index)]  # dates after the sample end
    out = pd.Series(False, index=index)
    out.iloc[np.unique(pos)] = True
    return out


def evaluate_pair(etf, page, comp, start, end, bar="5Min", feed="sip"):
    """One pair with weekday (+ earnings) controls. Returns (row of results, daily Clark-West differential)."""
    X, y = it.build_intraday(etf, page, start, end, bar=bar, feed=feed)
    ctl = it.BASE_I + it.DOW
    if comp:
        X["earn"] = earnings_days(comp, X.index).astype(float)
        ctl = ctl + ["earn"]
    pb = mp.walk_forward(X, y, ctl)
    pa = mp.walk_forward(X, y, ctl + it.ATTN_I)
    res, _ = mp.compare(y, pb, pa)
    row = dict(etf=etf, page=page, company=comp, n_oos=len(pb), r2_oos_baseline=mp.r2_vs_mean(y, pb), **res)
    if comp:  # the same comparison restricted to the company's earnings reaction days
        e = X["earn"].loc[pb.index] == 1
        row["n_earn_days"] = int(e.sum())
        if e.sum() >= 10:
            r_e, _ = mp.compare(y, pb[e], pa[e])
            row.update(earn_r2_gain=r_e["r2_oos_gain"], earn_r2_se=r_e["r2_gain_se"],
                       earn_cw_stat=r_e["cw_stat"], earn_p_cw=r_e["p_cw"])
    return row, mp.cw_diff(y, pb, pa)


def main(start="2016-01-01", end="2026-10-31", out="results/panel_results.csv"):
    rows, cws = [], {}
    for etf, page, comp in PANEL:
        row, cws[f"{etf}/{page}"] = evaluate_pair(etf, page, comp, start, end)
        rows.append(row)
        print(etf, page, round(row["r2_oos_gain"], 4), round(row["p_cw"], 4), flush=True)
    df = pd.DataFrame(rows)
    df["p_cw_holm"] = multipletests(df["p_cw"], method="holm")[1]
    ok = df["earn_p_cw"].notna()
    df.loc[ok, "earn_p_cw_holm"] = multipletests(df.loc[ok, "earn_p_cw"], method="holm")[1]
    # pooled test: average the Clark-West differential across pairs on each date, then one HAC test.
    # Averaging by date (not stacking) counts a shock shared by all pairs on one day once, not 15 times
    # as if the pairs were independent.
    pooled = pd.concat(cws, axis=1).mean(axis=1).dropna()
    t, p = mp.hac_mean_test(pooled)
    df.round(5).to_csv(out, index=False)
    pd.DataFrame([dict(test="pooled_CW_all_pairs", stat=t, p=p, n_pairs=len(PANEL), n_days=len(pooled))]
                 ).round(5).to_csv("results/panel_pooled.csv", index=False)
    print(df.round(4).to_string(index=False))
    print("pooled CW:", round(t, 3), round(p, 4))


if __name__ == "__main__":
    main()
