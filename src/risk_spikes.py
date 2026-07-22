"""Rolling volatility and spike detection: dates where a ticker's risk jumps well above its own trailing norm."""

import pandas as pd

from src.data_loader import BENCHMARK_TICKER, get_prices, load_holdings
from src.returns import log_returns
from src.risk import TRADING_DAYS

TRAILING_WINDOW = 90


def rolling_volatility(returns: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    return returns.rolling(window).std() * (TRADING_DAYS ** 0.5)


def detect_spikes(rolling_vol: pd.DataFrame, threshold: float = 1.5) -> pd.DataFrame:
    trailing_avg = rolling_vol.rolling(TRAILING_WINDOW).mean()
    return rolling_vol > threshold * trailing_avg


if __name__ == "__main__":
    holdings = load_holdings()
    prices = get_prices()
    portfolio_prices = prices.drop(columns=[BENCHMARK_TICKER])
    returns = log_returns(portfolio_prices)

    vol = rolling_volatility(returns)
    spikes = detect_spikes(vol)

    print("Rolling volatility (tail):\n", vol.tail())
    print("\nMost recent spike flags:\n", spikes.tail())
