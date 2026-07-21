"""Covariance matrix, portfolio variance, and per-stock risk contribution."""

import pandas as pd

from src.data_loader import BENCHMARK_TICKER, get_prices, load_holdings
from src.returns import log_returns

TRADING_DAYS = 252


def portfolio_weights(holdings: pd.DataFrame, prices: pd.DataFrame) -> pd.Series:
    latest_prices = prices.iloc[-1]
    holdings = holdings.set_index("ticker")
    values = holdings["shares"] * latest_prices.reindex(holdings.index)
    return values / values.sum()


def covariance_matrix(returns: pd.DataFrame, annualize: bool = True) -> pd.DataFrame:
    cov = returns.cov()
    return cov * TRADING_DAYS if annualize else cov


def portfolio_variance(weights: pd.Series, cov_matrix: pd.DataFrame) -> float:
    w = weights.reindex(cov_matrix.columns).values
    return w @ cov_matrix.values @ w


def risk_contribution(weights: pd.Series, cov_matrix: pd.DataFrame) -> pd.Series:
    w = weights.reindex(cov_matrix.columns)
    marginal = cov_matrix.values @ w.values
    variance = w.values @ marginal
    return pd.Series(w.values * marginal / variance, index=w.index)


if __name__ == "__main__":
    holdings = load_holdings()
    prices = get_prices()
    portfolio_prices = prices.drop(columns=[BENCHMARK_TICKER])
    returns = log_returns(portfolio_prices)

    weights = portfolio_weights(holdings, prices)
    cov = covariance_matrix(returns)

    variance = portfolio_variance(weights, cov)
    contributions = risk_contribution(weights, cov)

    print("Weights:\n", weights)
    print("\nAnnualized portfolio variance:", variance)
    print("\nRisk contribution:\n", contributions)
