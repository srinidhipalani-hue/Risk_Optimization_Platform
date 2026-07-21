"""Loads portfolio holdings and historical price data."""

from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HOLDINGS_PATH = DATA_DIR / "holdings.csv"
CACHE_PATH = DATA_DIR / "prices_cache.csv"
BENCHMARK_TICKER = "^GSPC"


def load_holdings(path: Path = HOLDINGS_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def fetch_prices(tickers: list[str], period: str = "2y") -> pd.DataFrame:
    data = yf.download(tickers, period=period, auto_adjust=True)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(name=tickers[0])
    return data.dropna(how="all")


def get_prices(
    holdings_path: Path = HOLDINGS_PATH,
    cache_path: Path = CACHE_PATH,
    benchmark: str = BENCHMARK_TICKER,
    period: str = "2y",
    refresh: bool = False,
) -> pd.DataFrame:
    if cache_path.exists() and not refresh:
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    holdings = load_holdings(holdings_path)
    tickers = holdings["ticker"].tolist() + [benchmark]
    prices = fetch_prices(tickers, period=period)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path)
    return prices


if __name__ == "__main__":
    prices = get_prices(refresh=True)
    print(prices.tail())
    