"""Run the full Concentration Lab pipeline and write charts + tables
to ./output. First run downloads and caches data (needs internet).

Usage:  python run_all.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from case_study_banks import BANKS, run_case_study  # noqa: E402
from concentration import (  # noqa: E402
    effective_n,
    sector_shares,
    summary_table,
    top_n_share,
    weights_from_caps,
)
from crowding import absorption_ratio, mean_pairwise_corr  # noqa: E402
from data import (  # noqa: E402
    approx_historical_caps,
    download_index,
    download_marketcaps,
    download_prices,
    load_universe,
)

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def main():
    universe = load_universe()
    prices = download_prices()
    download_index()  # cached for later benchmark comparisons
    caps_today = download_marketcaps()
    caps = approx_historical_caps(prices, caps_today)
    weights = weights_from_caps(caps)
    returns = prices.pct_change(fill_method=None)

    # --- 1. Concentration ---
    t10 = top_n_share(weights, 10)
    eff = effective_n(weights)
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    t10.plot(ax=ax[0], title="Top-10 weight share of universe")
    eff.plot(ax=ax[1], title="Effective number of stocks (1/HHI)")
    save(fig, "concentration.png")

    sect = sector_shares(weights, universe)
    fig, ax = plt.subplots(figsize=(10, 5))
    sect[["Financials", "Materials"]].plot(ax=ax, title="Sector weight shares")
    save(fig, "sectors.png")

    summary = summary_table(weights, universe)
    summary.to_csv(os.path.join(OUT, "summary_by_year.csv"))
    print(summary)

    # --- 2. Crowding ---
    ar = absorption_ratio(returns)
    bank_corr = mean_pairwise_corr(
        returns, cols=[b for b in BANKS if b in returns.columns]
    )
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ar.plot(ax=ax[0], title="Absorption ratio (top-k PCA variance share)")
    bank_corr.plot(ax=ax[1], title="Mean pairwise correlation - major banks")
    save(fig, "crowding.png")

    # --- 3. Bank underweight case study ---
    res = run_case_study(prices, caps)
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    pd.DataFrame(
        {"benchmark": res["bench"], "bank underweight": res["under"], "equal weight": res["equal"]}
    ).plot(ax=ax[0], title="Cumulative return (net of costs)")
    res["active_under_dd"].plot(
        ax=ax[1], title="Drawdown of the underweight-banks active bet", color="crimson"
    )
    save(fig, "case_study_banks.png")

    print("\nDone. Charts and tables written to ./output")


if __name__ == "__main__":
    main()
