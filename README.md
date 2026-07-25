# Concentration Lab

**Measuring breadth, concentration, and crowding on the Australian equity market — and reconstructing the trade that hurt everyone.**

Roughly half of every dollar in the S&P/ASX 200 sits in its ten largest names, and Financials plus Materials make up over half the index. This repo quantifies what that means for anyone trying to run active or systematic strategies in Australian equities, and reconstructs the consensus "underweight the banks" position that active managers were run over by in 2024–25.

## What's inside

| Module | Question it answers |
|---|---|
| `src/concentration.py` | How concentrated is the market? (top-10 share, HHI, effective N, sector shares) |
| `src/crowding.py` | How compressed is the return structure? (PCA absorption ratio, rolling pairwise correlations) |
| `src/case_study_banks.py` | What did the consensus bank underweight actually cost, net of transaction costs? |
| `run_all.py` | Runs everything, writes charts + tables to `./output` |

## Results

*(populated after running on real data — placeholders below)*

| Year | Top-10 share | Effective N | Fin + Materials share |
|---|---|---|---|
| 2022 | – | – | – |
| 2023 | – | – | – |
| 2024 | – | – | – |
| 2025 | – | – | – |

Key charts: `output/concentration.png`, `output/crowding.png`, `output/case_study_banks.png`

## Quickstart

```bash
pip install -r requirements.txt
python run_all.py          # first run downloads ~10y of daily data
python test_synthetic.py   # offline smoke test, no network needed
```

## Method notes

- **Effective N = 1/HHI**: if a 200-stock index has an effective N of ~25, it diversifies like 25 equal-weight stocks. That is the breadth constraint for any systematic strategy here, stated in one number.
- **Absorption ratio** (Kritzman, Li, Page & Rigobon, 2011): share of total return variance absorbed by the top ~n/5 principal components over a rolling year. Rising absorption = returns compressing into fewer factors = fragile, crowded market.
- **Bank underweight backtest**: benchmark = cap-weighted universe; underweight = bank weights halved, redistributed pro-rata; monthly rebalance; 10bps per-side costs on turnover.

## Honest limitations

1. **Survivorship bias.** The universe is a static list of ~75 current large caps. Delisted names (and the pre-index history of new entrants) are missing, which flatters historical breadth and understates concentration drift. Fixing this requires historical constituent data (e.g., via a university SIRCA/Refinitiv subscription).
2. **Constant-shares market caps.** Historical caps are scaled from today's cap by the price ratio, ignoring buybacks and issuance. Trends are meaningful; precise levels are not.
3. **Price index benchmark.** `^AXJO` excludes dividends (~4%/yr on the ASX); the internal cap-weight benchmark is used for like-for-like comparisons instead.
4. **Stylised underweight.** Real managers' bank underweights varied in size and implementation; halving bank weights is a transparent, reproducible proxy for the consensus position, not a replication of any fund.

## Why this exists

Built as part of a research portfolio on anomaly detection and market structure in Australian markets. The companion writeup is in `writeup/`.
