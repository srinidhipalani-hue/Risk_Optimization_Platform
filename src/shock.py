"""Simulates 'what if stock X moves by Y%' impact on portfolio value and risk."""

import pandas as pd

from src.data_loader import BENCHMARK_TICKER, get_prices, load_holdings
from src.returns import log_returns
from src.risk import covariance_matrix, portfolio_variance, portfolio_weights, risk_contribution


def apply_shock(prices: pd.DataFrame, ticker: str, pct_change: float) -> pd.DataFrame:
    shocked = prices.copy()
    shocked.iloc[-1, shocked.columns.get_loc(ticker)] *= 1 + pct_change
    return shocked


def value_impact(holdings: pd.DataFrame, prices: pd.DataFrame, ticker: str, pct_change: float) -> dict:
    holdings_indexed = holdings.set_index("ticker")
    shocked = apply_shock(prices, ticker, pct_change)

    original_value = (holdings_indexed["shares"] * prices.iloc[-1].reindex(holdings_indexed.index)).sum()
    shocked_value = (holdings_indexed["shares"] * shocked.iloc[-1].reindex(holdings_indexed.index)).sum()

    return {
        "original_value": original_value,
        "shocked_value": shocked_value,
        "dollar_change": shocked_value - original_value,
        "pct_portfolio_change": (shocked_value - original_value) / original_value,
    }


def risk_impact(
    holdings: pd.DataFrame,
    prices: pd.DataFrame,
    cov_matrix: pd.DataFrame,
    ticker: str,
    pct_change: float,
) -> dict:
    shocked = apply_shock(prices, ticker, pct_change)

    original_weights = portfolio_weights(holdings, prices)
    shocked_weights = portfolio_weights(holdings, shocked)

    return {
        "original_variance": portfolio_variance(original_weights, cov_matrix),
        "shocked_variance": portfolio_variance(shocked_weights, cov_matrix),
        "original_contribution": risk_contribution(original_weights, cov_matrix),
        "shocked_contribution": risk_contribution(shocked_weights, cov_matrix),
    }


if __name__ == "__main__":
    holdings = load_holdings()
    prices = get_prices()
    portfolio_prices = prices.drop(columns=[BENCHMARK_TICKER])
    returns = log_returns(portfolio_prices)
    cov = covariance_matrix(returns)

    ticker, pct_change = "NVDA", -0.10

    value = value_impact(holdings, prices, ticker, pct_change)
    risk = risk_impact(holdings, prices, cov, ticker, pct_change)

    print(f"Shock: {ticker} {pct_change:+.0%}\n")
    print("Value impact:")
    for key, val in value.items():
        print(f"  {key}: {val:,.2f}")

    print("\nVariance: original={:.4f} -> shocked={:.4f}".format(
        risk["original_variance"], risk["shocked_variance"]
    ))
    print("\nRisk contribution (original vs shocked):")
    print(pd.DataFrame({
        "original": risk["original_contribution"],
        "shocked": risk["shocked_contribution"],
    }))
