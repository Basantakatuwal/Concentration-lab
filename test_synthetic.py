"""Offline smoke test: runs every module on synthetic data.
If this passes, the pipeline is structurally sound and run_all.py
should work once real data is downloaded."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from case_study_banks import run_case_study
from concentration import effective_n, summary_table, top_n_share, weights_from_caps
from crowding import absorption_ratio, mean_pairwise_corr
from data import approx_historical_caps, load_universe

rng = np.random.default_rng(42)
universe = load_universe()
tickers = universe["ticker"].tolist()
dates = pd.bdate_range("2019-01-01", "2025-12-31")

# Synthetic prices: geometric random walks with a common factor
common = rng.normal(0, 0.008, len(dates))
prices = {}
for t in tickers:
    idio = rng.normal(0.0002, 0.015, len(dates))
    beta = rng.uniform(0.6, 1.4)
    prices[t] = 100 * np.exp(np.cumsum(beta * common + idio))
prices = pd.DataFrame(prices, index=dates)

# Synthetic 'today' market caps: log-normal, CBA forced largest
caps_today = pd.Series(np.exp(rng.normal(23, 1.2, len(tickers))), index=tickers)
caps_today["CBA.AX"] = caps_today.max() * 3

caps = approx_historical_caps(prices, caps_today)
weights = weights_from_caps(caps)
returns = prices.pct_change(fill_method=None)

t10 = top_n_share(weights, 10)
eff = effective_n(weights)
assert 0 < t10.iloc[-1] < 1 and eff.iloc[-1] > 1
print(f"top-10 share (last): {t10.iloc[-1]:.3f} | effective N: {eff.iloc[-1]:.1f}")

summary = summary_table(weights, universe)
print(summary.tail(3))

ar = absorption_ratio(returns.iloc[-800:], window=252)
mc = mean_pairwise_corr(returns.iloc[-500:], window=126)
assert ar.between(0, 1).all() and mc.between(-1, 1).all()
print(f"absorption ratio (last): {ar.iloc[-1]:.3f} | bank-ish corr: {mc.iloc[-1]:.3f}")

res = run_case_study(prices.iloc[-700:], caps.iloc[-700:])
print(
    f"bench: {res['bench'].iloc[-1]:.3f}  under: {res['under'].iloc[-1]:.3f}  "
    f"equal: {res['equal'].iloc[-1]:.3f}  active dd min: {res['active_under_dd'].min():.3%}"
)
print("\nALL MODULES PASS")
