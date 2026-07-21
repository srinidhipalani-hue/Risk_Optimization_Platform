"""Beta, correlation, and tracking error vs. the S&P 500."""

import numpy as np
import pandas as pd

from src.data_loader import BENCHMARK_TICKER, get_prices, load_holdings
from src.returns import log_returns
from src.risk import TRADING_DAYS, portfolio_weights


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    return returns.reindex(columns=weights.index) @ weights


def beta(portfolio: pd.Series, benchmark: pd.Series) -> float:
    return portfolio.cov(benchmark) / benchmark.var()


def correlation(portfolio: pd.Series, benchmark: pd.Series) -> float:
    return portfolio.corr(benchmark)


def tracking_error(portfolio: pd.Series, benchmark: pd.Series, annualize: bool = True) -> float:
    diff = portfolio - benchmark
    std = diff.std()
    return std * np.sqrt(TRADING_DAYS) if annualize else std


if __name__ == "__main__":
    holdings = load_holdings()
    prices = get_prices()
    returns = log_returns(prices)

    weights = portfolio_weights(holdings, prices)
    port_returns = portfolio_returns(returns.drop(columns=[BENCHMARK_TICKER]), weights)
    bench_returns = returns[BENCHMARK_TICKER]

    print("Beta:", beta(port_returns, bench_returns))
    print("Correlation:", correlation(port_returns, bench_returns))
    print("Annualized tracking error:", tracking_error(port_returns, bench_returns))
