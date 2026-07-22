"""Sector classification and sector-level weight / risk-contribution rollups."""

from pathlib import Path

import pandas as pd
import yfinance as yf

from src.data_loader import BENCHMARK_TICKER, DATA_DIR, get_prices, load_holdings
from src.returns import log_returns
from src.risk import covariance_matrix, portfolio_weights, risk_contribution

SECTORS_CACHE_PATH = DATA_DIR / "sectors_cache.csv"
UNKNOWN_SECTOR = "Unknown"


def fetch_sectors(tickers: list[str]) -> pd.Series:
    sectors = {t: yf.Ticker(t).info.get("sector") or UNKNOWN_SECTOR for t in tickers}
    return pd.Series(sectors, name="sector")


def get_sectors(
    tickers: list[str],
    cache_path: Path = SECTORS_CACHE_PATH,
    refresh: bool = False,
) -> pd.Series:
    cached = pd.Series(dtype=object)
    if cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path, index_col=0)["sector"]

    missing = [t for t in tickers if t not in cached.index]
    if missing:
        cached = pd.concat([cached, fetch_sectors(missing)])
        cached.name = "sector"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cached.to_csv(cache_path, index_label="ticker")

    return cached.reindex(tickers)


def sector_weights(weights: pd.Series, sectors: pd.Series) -> pd.Series:
    grouped = weights.groupby(sectors.reindex(weights.index)).sum()
    return grouped.sort_values(ascending=False)


def sector_risk_contribution(contributions: pd.Series, sectors: pd.Series) -> pd.Series:
    grouped = contributions.groupby(sectors.reindex(contributions.index)).sum()
    return grouped.sort_values(ascending=False)


if __name__ == "__main__":
    holdings = load_holdings()
    prices = get_prices()
    portfolio_prices = prices.drop(columns=[BENCHMARK_TICKER])
    returns = log_returns(portfolio_prices)

    weights = portfolio_weights(holdings, prices)
    cov = covariance_matrix(returns)
    contributions = risk_contribution(weights, cov)

    sectors = get_sectors(holdings["ticker"].tolist())

    print("Sectors:\n", sectors)
    print("\nSector weights:\n", sector_weights(weights, sectors))
    print("\nSector risk contribution:\n", sector_risk_contribution(contributions, sectors))
