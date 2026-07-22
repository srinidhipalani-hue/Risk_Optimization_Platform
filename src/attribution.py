"""Attribution of total portfolio gain/loss to individual holdings."""

import pandas as pd

from src.data_loader import get_prices, load_holdings


def position_pnl(holdings: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    holdings = holdings.set_index("ticker")
    latest_prices = prices.iloc[-1].reindex(holdings.index)
    market_value = holdings["shares"] * latest_prices
    dollar_gain = market_value - holdings["cost_basis"]
    pct_return = dollar_gain / holdings["cost_basis"]
    return pd.DataFrame(
        {
            "market_value": market_value,
            "cost_basis": holdings["cost_basis"],
            "dollar_gain": dollar_gain,
            "pct_return": pct_return,
        }
    )


def gain_contribution(pnl: pd.DataFrame) -> pd.Series:
    # Normalized against the sum of absolute values (not net total) so a stock's
    # share always carries the same sign as its own gain/loss, even when gains
    # and losses offset and the portfolio net is small or negative.
    total_abs_gain = pnl["dollar_gain"].abs().sum()
    return (pnl["dollar_gain"] / total_abs_gain).sort_values(ascending=False)


if __name__ == "__main__":
    holdings = load_holdings()
    prices = get_prices()

    pnl = position_pnl(holdings, prices)
    contribution = gain_contribution(pnl)

    print("Position P&L:\n", pnl)
    print("\nTotal portfolio gain/loss: ${:,.2f}".format(pnl["dollar_gain"].sum()))
    print("\nGain contribution (share of total):\n", contribution)
