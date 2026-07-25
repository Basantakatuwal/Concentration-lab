"""Crowding and fragility diagnostics from the return correlation
structure. These need returns only - no market caps - so they are the
most robust part of the project.

Metrics:
- Absorption ratio (Kritzman et al., 2011): fraction of total return
  variance explained by the first k principal components of a rolling
  window. High absorption = returns compressed into few factors =
  fragile, crowded market.
- Mean pairwise correlation, overall and within a named group (e.g.
  the banks) - the simplest crowding thermometer.

The interview-ready question this answers: did systemic crowding
measures flag the period when 'underweight CBA' became the most
consensus - and most painful - trade in Australian equities?
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def absorption_ratio(
    returns: pd.DataFrame,
    window: int = 252,
    k: int | None = None,
    step: int = 5,
) -> pd.Series:
    """Rolling fraction of variance absorbed by the top-k eigenvectors.

    k defaults to ~1/5 of the number of assets (the original paper's
    choice). Computed every `step` days for speed.
    """
    rets = returns.dropna(axis=1, thresh=int(len(returns) * 0.8)).fillna(0.0)
    n_assets = rets.shape[1]
    if k is None:
        k = max(1, n_assets // 5)

    dates, values = [], []
    for end in range(window, len(rets), step):
        chunk = rets.iloc[end - window : end]
        cov = np.cov(chunk.values, rowvar=False)
        eigvals = np.linalg.eigvalsh(cov)[::-1]
        values.append(eigvals[:k].sum() / eigvals.sum())
        dates.append(rets.index[end])
    return pd.Series(values, index=pd.DatetimeIndex(dates), name="absorption_ratio")


def mean_pairwise_corr(
    returns: pd.DataFrame, window: int = 126, cols: list[str] | None = None
) -> pd.Series:
    """Rolling average off-diagonal correlation (optionally within a
    subgroup such as the major banks)."""
    rets = returns[cols] if cols else returns
    rets = rets.dropna(axis=1, thresh=int(len(rets) * 0.8))
    n = rets.shape[1]
    mask = ~np.eye(n, dtype=bool)

    out, dates = [], []
    for end in range(window, len(rets), 5):
        c = rets.iloc[end - window : end].corr().values
        out.append(c[mask].mean())
        dates.append(rets.index[end])
    return pd.Series(out, index=pd.DatetimeIndex(dates), name="mean_pairwise_corr")
