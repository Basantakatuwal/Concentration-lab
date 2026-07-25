"""Concentration metrics for a cap-weighted universe.

The headline claim this module lets you test yourself: roughly half of
every dollar in the ASX 200 sits in the ten largest names. We compute:

- Top-N weight share (N = 5, 10, 20)
- Herfindahl-Hirschman Index (HHI) on weights
- Effective number of stocks = 1 / HHI  (Strongin et al.)
- Sector weight shares (Financials + Materials dominance)

All computed daily from approximated historical market caps, so trends
are meaningful even though levels are approximate (constant-shares
assumption, partial universe).
"""

from __future__ import annotations

import pandas as pd


def weights_from_caps(caps: pd.DataFrame) -> pd.DataFrame:
    """Daily cap weights across whatever universe is supplied."""
    return caps.div(caps.sum(axis=1), axis=0)


def top_n_share(weights: pd.DataFrame, n: int = 10) -> pd.Series:
    """Fraction of total weight held by the n largest names each day."""
    arr = weights.fillna(0.0)
    top = arr.apply(lambda row: row.nlargest(n).sum(), axis=1)
    top.name = f"top_{n}_share"
    return top


def hhi(weights: pd.DataFrame) -> pd.Series:
    """Herfindahl index of daily weights (sum of squared weights)."""
    out = (weights.fillna(0.0) ** 2).sum(axis=1)
    out.name = "hhi"
    return out


def effective_n(weights: pd.DataFrame) -> pd.Series:
    """Effective number of independent-ish positions = 1 / HHI.

    If this is ~25 for a 200-stock index, the index behaves like a
    portfolio of 25 equal-weight stocks: that is the breadth problem
    for systematic strategies in one number.
    """
    out = 1.0 / hhi(weights)
    out.name = "effective_n"
    return out


def sector_shares(weights: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Daily aggregate weight per GICS-ish sector label."""
    sector_map = universe.set_index("ticker")["sector"]
    cols = [c for c in weights.columns if c in sector_map.index]
    grouped = weights[cols].T.groupby(sector_map.loc[cols]).sum().T
    return grouped


def summary_table(weights: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-year summary for the README results table."""
    rows = {}
    eff = effective_n(weights)
    t10 = top_n_share(weights, 10)
    sect = sector_shares(weights, universe)
    fin_mat = sect.get("Financials", 0) + sect.get("Materials", 0)
    for year, idx in weights.groupby(weights.index.year).groups.items():
        rows[year] = {
            "top10_share": t10.loc[idx].mean(),
            "effective_n": eff.loc[idx].mean(),
            "financials_plus_materials": fin_mat.loc[idx].mean(),
        }
    return pd.DataFrame(rows).T.round(3)
