# Portfolio Risk Analyzer

A personal project to analyze portfolio risk: where risk comes from, how it compares
to a benchmark, and how it would change under different scenarios.

## Goal

Build a tool that shows, for my own portfolio:
- How much of my total risk comes from each individual stock
- How my portfolio compares to a benchmark (S&P 500)
- What happens to my portfolio if a specific stock moves up or down
- How much of my total risk comes from each sector
- How much each stock contributed to total portfolio gain/loss
- Value at Risk — how much the portfolio could lose over 1 day at a given confidence level
- Drawdown — peak-to-trough decline per stock and for the portfolio as a whole
- Risk spikes — flag dates where a stock's volatility jumps well above its own recent norm
- (Later) risk tolerance/optimization, multi-portfolio linking

This is primarily a **learning project** — the priority is understanding the
finance/math concepts as much as building the tool itself.

## Program Flow (v1)

1. **Input** — Read holdings (ticker + shares) from `data/holdings.csv`
2. **Fetch data** — Pull historical daily prices for each holding + S&P 500 via yfinance,
   cache to `data/prices_cache.csv`
3. **Compute returns** — Convert prices to daily returns
4. **Compute risk** — Build covariance matrix → portfolio variance → per-stock risk
   contribution (% of total risk from each stock)
5. **Value at Risk** — Parametric (variance-covariance) and historical 1-day VaR,
   plus per-stock component VaR
6. **Compare to benchmark** — Beta and correlation vs. S&P 500
7. **Shock test** — Simulate "what if stock X moves by Y%" and show impact on
   portfolio value and risk
8. **Display** — Streamlit dashboard (`app.py`): holdings table, risk contribution
   chart, VaR, benchmark comparison, shock-test slider

## Folder Structure

```
portfolio-risk/
├── venv/                      # virtual environment (not committed/edited directly)
├── data/
│   ├── holdings.csv           # tickers + shares (manual entry)
│   ├── prices_cache.csv       # cached historical prices
│   └── sectors_cache.csv      # cached per-ticker sector classification
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # pulls holdings + price history (yfinance)
│   ├── returns.py             # computes daily returns from prices
│   ├── risk.py                # covariance matrix, portfolio variance, risk contribution, VaR
│   ├── benchmark.py           # beta vs S&P 500, correlation, tracking error
│   ├── shock.py               # "what if this stock moves X%" simulation
│   ├── sector.py              # sector classification, sector weight & risk rollups
│   ├── attribution.py         # per-stock P&L vs. cost basis, gain/loss attribution
│   ├── drawdown.py            # peak-to-trough decline, per stock and portfolio-wide
│   └── risk_spikes.py         # rolling volatility, spikes vs. trailing 90-day average
├── notebooks/
│   └── explore.ipynb          # scratch space — prototype formulas here first,
│                               #   then move working code into src/
├── app.py                     # Streamlit dashboard, imports from src/
├── requirements.txt           # pinned package list
└── README.md                  # this file
```

**Workflow convention:** prototype and sanity-check logic in `notebooks/explore.ipynb`
first. Once a function works and the numbers make sense, move the clean version into
the matching `src/*.py` file. `app.py` only imports finished functions from `src/` —
it doesn't contain analysis logic itself.

## Core Math (in build order)

1. **Returns** — `log_return = ln(P_today / P_yesterday)` (used over simple returns
   because log returns are additive across time periods)

2. **Volatility** — standard deviation of a return series; annualize by multiplying
   by `sqrt(252)` (252 trading days/year)

3. **Covariance & correlation** — how two stocks move relative to each other. This is
   the concept the whole risk-contribution feature depends on: uncorrelated holdings
   reduce total portfolio risk even if individually volatile.

4. **Portfolio variance** — the core formula:
   ```
   Portfolio Variance = w^T · Σ · w
   ```
   where `w` = vector of portfolio weights, `Σ` = covariance matrix of all holdings'
   returns. In numpy this is direct matrix multiplication.

5. **Risk contribution per stock** — derived from portfolio variance via:
   ```
   RiskContribution_i = w_i * (Σ · w)_i / PortfolioVariance
   ```
   This produces the "% of total risk from stock i" number — the headline feature.

6. **Beta** — `Cov(stock, market) / Var(market)`. Measures sensitivity to the
   benchmark (S&P 500 / SPY).

7. **Value at Risk (VaR)** — the estimated loss over a given horizon (1 day here)
   that won't be exceeded at some confidence level (95%/99%). Two estimates:
   - **Parametric (variance-covariance)** — assumes normally distributed returns:
     `VaR = z * portfolio_daily_std * portfolio_value`, using the same portfolio
     variance machinery as risk contribution, just with a non-annualized covariance
     matrix.
   - **Historical** — the empirical quantile of the portfolio's own historical daily
     returns, no distributional assumption.
   - **Component VaR** — splits total parametric VaR across holdings using the same
     proportions as risk contribution (valid because both are Euler decompositions
     of a function homogeneous of degree 1 in the weights).

8. **Drawdown** — peak-to-trough decline in cumulative value:
   ```
   Drawdown_t = (Cumulative_t - RunningMax_t) / RunningMax_t
   ```
   where `Cumulative_t = Price_t / Price_0` and `RunningMax_t` is its running max
   up to `t`. Max drawdown is the minimum (most negative) of this series. Computed
   per stock, and for the portfolio as a whole using the weighted combined value
   (static weights, no rebalancing) rather than averaging individual drawdowns.

9. **Risk spikes** — rolling (30-day) annualized volatility per stock, flagged as a
   spike wherever it exceeds `threshold × trailing 90-day average` of its own rolling
   volatility (default `threshold = 1.5`). Surfaces stocks whose risk has jumped
   relative to their own recent history, not an absolute cutoff.

**Deliberately out of scope for v1:** Sharpe ratio, factor models (Fama-French),
mean-variance optimization. Add these later once the above feels intuitive.

## Tech Stack

- **Python** — pandas, numpy for the math; yfinance for market data
- **Streamlit** — dashboard/UI, no separate HTML/CSS/JS needed for v1
- **SQLite** — not used yet; CSV files are sufficient until historical data grows large

## How to Run

```bash
source venv/bin/activate
streamlit run app.py
```

This opens the dashboard at `http://localhost:8501`. First run fetches ~2 years of
daily prices from yfinance for everything in `holdings.csv` + the S&P 500 benchmark
and writes `data/prices_cache.csv`; later runs reuse that cache. To force a refresh,
delete `data/prices_cache.csv` (or call `get_prices(refresh=True)`).

**In VS Code:** `app.py` is a Streamlit app, not a plain script — running it directly
(the top-right ▶ button, `Ctrl+F5`) just executes it with plain `python` and does
nothing (you'll see a `missing ScriptRunContext` warning). Use the **Run and Debug**
panel instead (`Cmd+Shift+D`) → select **"Streamlit: app.py"** → press ▶ / `F5`.
That config lives in `.vscode/launch.json` and runs it as `streamlit run app.py`.

Individual modules can also be run standalone for a quick sanity check, e.g.:
```bash
python -m src.risk
python -m src.shock
```

## Status

- [x] Environment set up (venv, packages installed, folder structure created)
- [x] `data_loader.py` — pull holdings + prices
- [x] `holdings.csv` — populate with real/practice holdings
- [x] `returns.py` — compute daily returns
- [x] `risk.py` — covariance matrix, portfolio variance, risk contribution, VaR
- [x] `benchmark.py` — beta, correlation vs S&P 500
- [x] `shock.py` — price shock simulation
- [x] `sector.py` — sector classification, sector weight & risk contribution
- [x] `attribution.py` — per-stock gain/loss attribution
- [x] `drawdown.py` — peak-to-trough decline, per stock and portfolio-wide
- [x] `risk_spikes.py` — rolling volatility, spike detection vs. trailing average
- [x] `app.py` — Streamlit dashboard wiring it all together
