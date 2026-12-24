"""Secondary, descriptive analyses of the pre-registered replication (section 3): all days, reaction days,
3-day window, per-stock Holm, with idiosyncratic and raw attention. Same code as notebook 07 (src/stocks.py),
applied to the frozen sample B. No claims are made on these numbers.

Usage (after src.replicate_earnings): python -m src.replication_secondary
"""
import pandas as pd

from . import stocks
from .replicate_earnings import CANDIDATES, SAMPLES, select_new_sample


def main():
    screening = pd.read_csv("results/replication_new_screening.csv")
    excluded = screening.loc[screening["excluded_by"].notna(), "ticker"]
    stocks.STOCKS = select_new_sample(CANDIDATES, excluded)  # stocks.py loops over this list
    _, start, end, _, _, _ = SAMPLES["new"]
    D, mean_views = stocks.load_all(start, end)
    for idio, tag in ((True, "idio"), (False, "raw")):
        df, pooled = stocks.run(D, mean_views, idio)
        df.round(5).to_csv(f"results/replication_new_secondary_stocks_{tag}.csv", index=False)
        pooled.round(5).to_csv(f"results/replication_new_secondary_pooled_{tag}.csv", index=False)
        print(tag)
        print(pooled.round(4).to_string(index=False))
        for col in ("r2_oos_gain", "earn1_r2_gain", "earn3_r2_gain"):
            print(f"  {col}: mean {df[col].mean():.5f}, positive for {(df[col] > 0).sum()}/{len(df)} stocks")
        for col in ("p_cw_holm", "earn1_p_cw_holm", "earn3_p_cw_holm"):
            print(f"  min {col}: {df[col].min():.4f}")


if __name__ == "__main__":
    main()
