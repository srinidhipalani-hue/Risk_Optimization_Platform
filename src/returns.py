"""Computes daily returns from prices."""

import numpy as np
import pandas as pd

from src.data_loader import get_prices


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna(how="all")


if __name__ == "__main__":
    prices = get_prices()
    returns = log_returns(prices)
    print(returns.tail())
