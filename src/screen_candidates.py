"""Exclusion rules of the pre-registration (section 5) for sample B. Data quality only: no model is fitted.

Goes through replicate_earnings.CANDIDATES in list order, stops at N_SAMPLE survivors and writes
results/replication_new_screening.csv. A candidate that fails rule 1 is not downloaded any further.

Usage: python -m src.screen_candidates
"""
import re
import time

import numpy as np
import pandas as pd
import requests

from . import intraday as it
from . import model_pipeline as mp
from .panel import earnings_days
from .replicate_earnings import CANDIDATES, MIN_EVENTS, MIN_RV_RATIO, N_SAMPLE, SAMPLES

API = "https://en.wikipedia.org/w/api.php"
SINCE = "2016-01-01T00:00:00Z"
MOVED = re.compile(r"moved page \[\[.+?\]\] to \[\[.+?\]\]")
MAX_MISSING = 0.05  # rule 4
MIN_SAMPLE = 15  # section 5: below this the replication is declared not run


def api(**params):
    for wait in (0, 5, 15, 40, 90):
        time.sleep(wait + 0.2)
        r = requests.get(API, params=dict(params, format="json", formatversion=2), headers=mp.UA, timeout=60)
        if r.status_code != 429:
            break
    r.raise_for_status()
    return r.json()


def title_history(page):
    """(is the title a redirect, list of moves of this page on or after 2016-01-01)."""
    title = page.replace("_", " ")
    info = api(action="query", titles=title, prop="info")["query"]["pages"][0]
    redirect = bool(info.get("redirect")) or bool(info.get("missing"))
    moves = []
    # moves away from this title
    for e in api(action="query", list="logevents", letype="move", letitle=title, leend=SINCE,
                 lelimit=500)["query"]["logevents"]:
        moves.append(f"{e['timestamp'][:10]} log: {title} -> {e['params']['target_title']}")
    # the history travels with the page, so a rename *into* this title leaves a "moved page" revision
    cont = {}
    while True:
        j = api(action="query", titles=title, prop="revisions", rvprop="timestamp|comment", rvend=SINCE,
                rvlimit=500, **cont)
        for r in j["query"]["pages"][0].get("revisions", []):
            m = MOVED.search(r.get("comment", ""))
            if m:
                moves.append(f"{r['timestamp'][:10]} history: {m.group(0)}")
        if "continue" not in j:
            return redirect, moves
        cont = j["continue"]


def zero_view_days(page, start, end):
    """Calendar days with no views: the API omits them (or would report 0)."""
    v = mp.fetch_views(page, start, end).reindex(pd.date_range(start, end))
    return int((v.isna() | (v == 0)).sum())


def bars(ticker, start, end):
    for wait in (0, 30, 60, 120):  # Alpaca free plan: 200 requests per minute
        time.sleep(wait)
        try:
            return it.fetch_bars(ticker, start, end, bar="5Min", feed="sip")
        except requests.HTTPError as e:
            if e.response.status_code != 429:
                raise
    return it.fetch_bars(ticker, start, end, bar="5Min", feed="sip")


def session_days(close):
    c = close.copy()
    c.index = c.index.tz_convert("America/New_York")
    return pd.DatetimeIndex(sorted(set(c.between_time("09:30", "15:59").index.date)))


def screen(ticker, page, start, end, calendar):
    redirect, moves = title_history(page)
    row = dict(ticker=ticker, page=page, redirect=redirect, moves=" | ".join(moves),
               zero_view_days=np.nan, n_reaction_oos=np.nan, earn_rv_ratio=np.nan,
               share_days_no_bars=np.nan, share_days_no_rv=np.nan, excluded_by="")
    if redirect or moves:
        row["excluded_by"] = "1"
        return row
    row["zero_view_days"] = zero_view_days(page, start, end)
    if row["zero_view_days"]:
        row["excluded_by"] = "1"
        return row
    close = bars(ticker, start, end)
    X, y = it.build_intraday(ticker, page, start, end, bar="5Min", feed="sip")
    earn = earnings_days(ticker, X.index)
    row["n_reaction_oos"] = int(earn.iloc[mp.MIN_TRAIN:].sum())
    # same formula as src/stocks.py::evaluate_stock
    row["earn_rv_ratio"] = float(np.exp(y.loc[earn[earn].index].mean() - y.loc[~earn].mean()))
    row["share_days_no_bars"] = float((~calendar.isin(session_days(close))).mean())
    row["share_days_no_rv"] = float((~calendar.isin(it.daily_rv(close).index)).mean())
    failed = [rule for rule, bad in (("2", row["n_reaction_oos"] < MIN_EVENTS),
                                     ("3", not row["earn_rv_ratio"] >= MIN_RV_RATIO),
                                     ("4", row["share_days_no_rv"] > MAX_MISSING)) if bad]
    row["excluded_by"] = " ".join(failed)
    return row


def main(out="results/replication_new_screening.csv"):
    _, start, end, _, _, _ = SAMPLES["new"]
    # reference trading calendar: SPY regular sessions (cached by the original analysis)
    calendar = session_days(bars("SPY", start, end))
    rows, kept = [], 0
    for ticker, page in CANDIDATES:
        row = screen(ticker, page, start, end, calendar)
        rows.append(row)
        kept += not row["excluded_by"]
        print(ticker, page, "excluded by rule " + row["excluded_by"] if row["excluded_by"] else "kept",
              f"({kept}/{N_SAMPLE})", flush=True)
        pd.DataFrame(rows).round(5).to_csv(out, index=False)
        if kept == N_SAMPLE:
            break
    excluded = [r["ticker"] for r in rows if r["excluded_by"]]
    print("trading days in reference calendar:", len(calendar))
    print("survivors:", kept, "| excluded:", " ".join(excluded))
    if kept < MIN_SAMPLE:
        raise SystemExit("Fewer than 15 survivors: per section 5 the replication is declared not run.")


if __name__ == "__main__":
    main()
