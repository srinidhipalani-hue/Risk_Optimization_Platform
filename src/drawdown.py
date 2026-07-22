"""Drawdown: peak-to-trough decline in cumulative value, per stock and portfolio-wide."""

import pandas as pd

from src.data_loader import BENCHMARK_TICKER, get_prices, load_holdings
from src.risk import portfolio_weights


def drawdown_series(prices: pd.DataFrame) -> pd.DataFrame:
    cumulative = prices / prices.iloc[0]
    running_max = cumulative.cummax()
    return (cumulative - running_max) / running_max


def max_drawdown(prices: pd.DataFrame) -> pd.Series:
    return drawdown_series(prices).min()


def portfolio_drawdown(holdings: pd.DataFrame, prices: pd.DataFrame) -> pd.Series:
    """Drawdown of the portfolio's weighted combined value (static weights, no
    rebalancing), not just an average of the individual stocks' drawdowns."""
    weights = portfolio_weights(holdings, prices)
    normalized = prices / prices.iloc[0]
    portfolio_value = (normalized * weights.reindex(prices.columns)).sum(axis=1).to_frame("portfolio")
    return drawdown_series(portfolio_value)["portfolio"]


if __name__ == "__main__":
    holdings = load_holdings()
    prices = get_prices()
    portfolio_prices = prices.drop(columns=[BENCHMARK_TICKER])

    dd = drawdown_series(portfolio_prices)
    max_dd = max_drawdown(portfolio_prices)

    print("Max drawdown per stock:\n", max_dd)
    print("\nDrawdown (tail):\n", dd.tail())

    portfolio_dd = portfolio_drawdown(holdings, portfolio_prices)

    print("\nPortfolio max drawdown:", portfolio_dd.min())
    print("\nPortfolio drawdown (tail):\n", portfolio_dd.tail())
