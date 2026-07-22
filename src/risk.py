"""Covariance matrix, portfolio variance, and per-stock risk contribution."""

import pandas as pd

from src.data_loader import BENCHMARK_TICKER, get_prices, load_holdings
from src.returns import log_returns

TRADING_DAYS = 252

# One-tailed z-scores for the standard VaR confidence levels (normal distribution).
VAR_Z_SCORES = {0.95: 1.645, 0.99: 2.326}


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


def parametric_var(
    weights: pd.Series, daily_cov_matrix: pd.DataFrame, portfolio_value: float, confidence: float = 0.95
) -> float:
    """1-day VaR assuming normally distributed returns. `daily_cov_matrix` must be
    non-annualized (covariance_matrix(returns, annualize=False)) since VaR here is a
    1-day figure."""
    daily_std = portfolio_variance(weights, daily_cov_matrix) ** 0.5
    return VAR_Z_SCORES[confidence] * daily_std * portfolio_value


def historical_var(port_returns: pd.Series, portfolio_value: float, confidence: float = 0.95) -> float:
    """1-day VaR from the empirical distribution of historical portfolio returns."""
    return -port_returns.quantile(1 - confidence) * portfolio_value


def component_var(
    weights: pd.Series, daily_cov_matrix: pd.DataFrame, portfolio_value: float, confidence: float = 0.95
) -> pd.Series:
    """Per-stock share of total parametric VaR, split the same way as risk_contribution."""
    total_var = parametric_var(weights, daily_cov_matrix, portfolio_value, confidence)
    return risk_contribution(weights, daily_cov_matrix) * total_var


if __name__ == "__main__":
    holdings = load_holdings()
    prices = get_prices()
    portfolio_prices = prices.drop(columns=[BENCHMARK_TICKER])
    returns = log_returns(portfolio_prices)

    weights = portfolio_weights(holdings, prices)
    cov = covariance_matrix(returns)
    daily_cov = covariance_matrix(returns, annualize=False)

    variance = portfolio_variance(weights, cov)
    contributions = risk_contribution(weights, cov)

    print("Weights:\n", weights)
    print("\nAnnualized portfolio variance:", variance)
    print("\nRisk contribution:\n", contributions)

    portfolio_value = (holdings.set_index("ticker")["shares"] * prices.iloc[-1]).sum()
    port_returns = returns.reindex(columns=weights.index) @ weights

    for confidence in (0.95, 0.99):
        p_var = parametric_var(weights, daily_cov, portfolio_value, confidence)
        h_var = historical_var(port_returns, portfolio_value, confidence)
        print(f"\n{confidence:.0%} 1-day VaR — parametric: ${p_var:,.2f}, historical: ${h_var:,.2f}")

    print("\nComponent VaR (parametric, 95%):\n", component_var(weights, daily_cov, portfolio_value, 0.95))
