"""Case study: the consensus bank underweight, reconstructed.

Active Australian managers ran their deepest-ever underweight of the
major banks (CBA above all) into 2024-25 - and were run over as those
stocks led the market. This module reconstructs a stylised version of
that trade so you can quantify the pain and relate it to the crowding
diagnostics.

Portfolios (long-only weights, rebalanced monthly, in basis points of
tracking deviation from a cap-weight benchmark built from our universe):

- BENCH   : cap-weighted universe portfolio (our proxy benchmark)
- UNDER   : benchmark with bank weights scaled to 50% of cap weight,
            shortfall redistributed pro-rata to non-banks
- EQUAL   : equal-weight portfolio (the maximal anti-concentration bet)

Outputs cumulative returns, active return of UNDER vs BENCH, drawdown
of the active bet, and simple stats. Transaction costs applied per
side in bps on turnover.
"""

from __future__ import annotations

import pandas as pd

BANKS = ["CBA.AX", "NAB.AX", "WBC.AX", "ANZ.AX", "MQG.AX", "BEN.AX", "BOQ.AX"]
COST_BPS = 10  # per side, generous for large-cap ASX


def _monthly_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.to_series().groupby([index.year, index.month]).tail(1).index


def build_weights(caps: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Month-end target weights under a given scheme."""
    w = caps.div(caps.sum(axis=1), axis=0)
    ends = _monthly_ends(w.index)
    w = w.loc[ends]

    if scheme == "bench":
        pass
    elif scheme == "under":
        banks = [b for b in BANKS if b in w.columns]
        w[banks] *= 0.5
        w = w.div(w.sum(axis=1), axis=0)
    elif scheme == "equal":
        w = w.notna().astype(float)
        w = w.div(w.sum(axis=1), axis=0)
    else:
        raise ValueError(scheme)
    return w


def backtest(prices: pd.DataFrame, weights_m: pd.DataFrame) -> pd.Series:
    """Daily portfolio returns with monthly rebalance + turnover costs."""
    rets = prices.pct_change(fill_method=None)
    out = []
    dates = []
    current_w = None
    prev_target = None
    for i, day in enumerate(rets.index[1:], start=1):
        # rebalance on the day after each month-end snapshot
        snap_days = weights_m.index[weights_m.index < day]
        if len(snap_days) == 0:
            continue
        target = weights_m.loc[snap_days[-1]].fillna(0.0)
        cost = 0.0
        if prev_target is None or not snap_days[-1] == prev_target:
            if current_w is not None:
                turnover = (target - current_w).abs().sum() / 2
                cost = turnover * COST_BPS / 1e4
            current_w = target
            prev_target = snap_days[-1]
        day_ret = (rets.loc[day].fillna(0.0) * current_w).sum() - cost
        # drift weights with returns
        drifted = current_w * (1 + rets.loc[day].fillna(0.0))
        current_w = drifted / drifted.sum()
        out.append(day_ret)
        dates.append(day)
    return pd.Series(out, index=pd.DatetimeIndex(dates))


def drawdown(cum: pd.Series) -> pd.Series:
    return cum / cum.cummax() - 1


def run_case_study(prices: pd.DataFrame, caps: pd.DataFrame) -> dict[str, pd.Series]:
    results = {}
    for scheme in ["bench", "under", "equal"]:
        w = build_weights(caps, scheme)
        r = backtest(prices, w)
        results[scheme] = (1 + r).cumprod()
    active = results["under"].pct_change(fill_method=None) - results[
        "bench"
    ].pct_change(fill_method=None)
    results["active_under_cum"] = (1 + active.fillna(0.0)).cumprod()
    results["active_under_dd"] = drawdown(results["active_under_cum"])
    return results
