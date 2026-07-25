"""Data acquisition for Concentration Lab.

Downloads daily adjusted prices for the ASX universe plus the ASX 200
index (^AXJO) via yfinance, and current market caps as a snapshot.
Everything is cached to CSV so you only hit the network once.

Honest limitations (also documented in the README):
- The universe CSV is a static list of current large-cap constituents,
  so all point-in-time analyses carry survivorship bias. Say so in the
  writeup; quantify it if you can get historical constituent lists.
- Historical market caps are approximated by scaling today's market cap
  by the price ratio, i.e. shares outstanding are assumed constant.
  This ignores buybacks and issuance. Fine for concentration *trends*,
  not for precise index replication.
"""

from __future__ import annotations

import os
import time

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PRICES_CSV = os.path.join(DATA_DIR, "prices.csv")
INDEX_CSV = os.path.join(DATA_DIR, "index.csv")
MCAP_CSV = os.path.join(DATA_DIR, "marketcaps.csv")

START = "2015-01-01"


def load_universe() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, "asx_tickers.csv"))


def download_prices(force: bool = False) -> pd.DataFrame:
    """Daily adjusted close for every ticker in the universe."""
    if os.path.exists(PRICES_CSV) and not force:
        return pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)

    import yfinance as yf

    tickers = load_universe()["ticker"].tolist()
    raw = yf.download(tickers, start=START, auto_adjust=True, progress=True)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    # Drop tickers with essentially no history (delisted / bad symbols).
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.5))
    prices.to_csv(PRICES_CSV)
    return prices


def download_index(force: bool = False) -> pd.Series:
    """S&P/ASX 200 price index (^AXJO). Note: price index, not
    accumulation index, so it understates total return by dividends
    (~4%/yr). Flag this in any benchmark comparison."""
    if os.path.exists(INDEX_CSV) and not force:
        return pd.read_csv(INDEX_CSV, index_col=0, parse_dates=True).iloc[:, 0]

    import yfinance as yf

    idx = yf.download("^AXJO", start=START, auto_adjust=True, progress=False)
    s = idx["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s.name = "AXJO"
    s.to_csv(INDEX_CSV)
    return s


def download_marketcaps(force: bool = False) -> pd.Series:
    """Snapshot of current market caps (AUD). Slow: one request per
    ticker. Cached after the first run."""
    if os.path.exists(MCAP_CSV) and not force:
        return pd.read_csv(MCAP_CSV, index_col=0).iloc[:, 0]

    import yfinance as yf

    caps = {}
    for t in load_universe()["ticker"]:
        try:
            info = yf.Ticker(t).fast_info
            caps[t] = float(info["market_cap"])
        except Exception:
            caps[t] = float("nan")
        time.sleep(0.3)  # be polite to the API
    s = pd.Series(caps, name="market_cap").dropna()
    s.to_csv(MCAP_CSV)
    return s


def approx_historical_caps(prices: pd.DataFrame, caps_today: pd.Series) -> pd.DataFrame:
    """Market cap through time under the constant-shares approximation:
    cap_t = cap_today * price_t / price_today."""
    common = [c for c in prices.columns if c in caps_today.index]
    p = prices[common].ffill()
    last = p.iloc[-1]
    return p.div(last, axis=1).mul(caps_today[common], axis=1)


if __name__ == "__main__":
    prices = download_prices()
    index = download_index()
    caps = download_marketcaps()
    print(f"Prices: {prices.shape[0]} days x {prices.shape[1]} tickers")
    print(f"Index:  {index.index.min().date()} to {index.index.max().date()}")
    print(f"Caps:   {len(caps)} tickers, top = {caps.idxmax()}")
