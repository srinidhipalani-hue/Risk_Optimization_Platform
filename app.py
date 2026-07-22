"""Streamlit dashboard for portfolio risk analysis."""

import pandas as pd
import streamlit as st

from src.attribution import gain_contribution, position_pnl
from src.benchmark import beta, correlation, portfolio_returns, tracking_error
from src.data_loader import BENCHMARK_TICKER, get_prices, load_holdings
from src.drawdown import max_drawdown, portfolio_drawdown
from src.returns import log_returns
from src.risk import (
    component_var,
    covariance_matrix,
    historical_var,
    parametric_var,
    portfolio_variance,
    portfolio_weights,
    risk_contribution,
)
from src.risk_spikes import detect_spikes, rolling_volatility
from src.sector import get_sectors, sector_risk_contribution, sector_weights
from src.shock import risk_impact, value_impact

st.set_page_config(page_title="Portfolio Risk Analyzer", layout="wide")
st.title("Portfolio Risk Analyzer")


@st.cache_data
def load_data():
    return load_holdings(), get_prices()


@st.cache_data
def load_sectors(tickers: tuple[str, ...]):
    return get_sectors(list(tickers))


holdings, prices = load_data()
portfolio_prices = prices.drop(columns=[BENCHMARK_TICKER])
returns = log_returns(prices)
port_returns_df = returns.drop(columns=[BENCHMARK_TICKER])

weights = portfolio_weights(holdings, prices)
cov = covariance_matrix(port_returns_df)
daily_cov = covariance_matrix(port_returns_df, annualize=False)
variance = portfolio_variance(weights, cov)
contributions = risk_contribution(weights, cov)

port_returns = portfolio_returns(port_returns_df, weights)
bench_returns = returns[BENCHMARK_TICKER]

sectors = load_sectors(tuple(holdings["ticker"]))

pnl = position_pnl(holdings, prices)
contribution = gain_contribution(pnl)

# --- Holdings table ---
st.header("Holdings")
holdings_display = holdings.set_index("ticker").copy()
holdings_display["price"] = prices.iloc[-1].reindex(holdings_display.index)
holdings_display["market_value"] = pnl["market_value"]
holdings_display["weight"] = weights
holdings_display["gain_loss"] = pnl["dollar_gain"]
holdings_display["return_pct"] = pnl["pct_return"]
st.dataframe(
    holdings_display.style.format(
        {
            "price": "${:,.2f}",
            "cost_basis": "${:,.2f}",
            "market_value": "${:,.2f}",
            "weight": "{:.1%}",
            "gain_loss": "${:,.2f}",
            "return_pct": "{:+.1%}",
        }
    )
)

col1, col2 = st.columns(2)
col1.metric("Total portfolio value", f"${holdings_display['market_value'].sum():,.2f}")
col2.metric("Annualized volatility", f"{variance ** 0.5:.1%}")

# --- Gain/loss attribution ---
st.header("Gain / Loss Attribution")
total_gain = pnl["dollar_gain"].sum()
st.metric(
    "Total gain/loss (vs. cost basis)",
    f"${total_gain:,.2f}",
    delta=f"{total_gain / pnl['cost_basis'].sum():+.1%}",
)

a1, a2 = st.columns(2)
with a1:
    st.subheader("Dollar gain/loss by stock")
    st.bar_chart(pnl["dollar_gain"].sort_values(ascending=False))
with a2:
    st.subheader("Relative contribution to gain/loss")
    st.bar_chart(contribution)

# --- Risk contribution chart ---
st.header("Risk Contribution")
st.bar_chart(contributions)

# --- Value at Risk ---
st.header("Value at Risk (1-day)")
confidence = st.radio("Confidence level", [0.95, 0.99], format_func=lambda c: f"{c:.0%}", horizontal=True)

portfolio_value = holdings_display["market_value"].sum()
p_var = parametric_var(weights, daily_cov, portfolio_value, confidence)
h_var = historical_var(port_returns, portfolio_value, confidence)

v1, v2 = st.columns(2)
v1.metric("Parametric VaR", f"${p_var:,.2f}")
v1.caption(f"{p_var / portfolio_value:.1%} of portfolio value")
v2.metric("Historical VaR", f"${h_var:,.2f}")
v2.caption(f"{h_var / portfolio_value:.1%} of portfolio value")

st.subheader("Component VaR by stock (parametric)")
st.bar_chart(component_var(weights, daily_cov, portfolio_value, confidence))

# --- Drawdown ---
st.header("Drawdown")
port_dd = portfolio_drawdown(holdings, portfolio_prices)
st.metric("Portfolio max drawdown", f"{port_dd.min():.1%}")

st.subheader("Portfolio drawdown over time")
st.line_chart(port_dd)

st.subheader("Max drawdown by stock")
st.bar_chart(max_drawdown(portfolio_prices))

# --- Risk spikes ---
st.header("Risk Spikes")
rolling_vol = rolling_volatility(port_returns_df)
spikes = detect_spikes(rolling_vol)

latest_spikes = spikes.iloc[-1]
flagged = latest_spikes[latest_spikes].index.tolist()
if flagged:
    st.warning(f"Volatility spike detected: {', '.join(flagged)}")
else:
    st.success("No volatility spikes currently detected.")

st.subheader("Rolling 30-day annualized volatility")
st.line_chart(rolling_vol)

# --- Sector allocation ---
st.header("Sector Allocation")
sec1, sec2 = st.columns(2)
with sec1:
    st.subheader("Weight by sector")
    st.bar_chart(sector_weights(weights, sectors))
with sec2:
    st.subheader("Risk contribution by sector")
    st.bar_chart(sector_risk_contribution(contributions, sectors))

# --- Benchmark comparison ---
st.header("Benchmark Comparison (vs S&P 500)")
b1, b2, b3 = st.columns(3)
b1.metric("Beta", f"{beta(port_returns, bench_returns):.2f}")
b2.metric("Correlation", f"{correlation(port_returns, bench_returns):.2f}")
b3.metric("Tracking error (annualized)", f"{tracking_error(port_returns, bench_returns):.1%}")

# --- Shock test ---
st.header("Shock Test")
shock_ticker = st.selectbox("Ticker", holdings["ticker"])
shock_pct = st.slider("Price change (%)", -50, 50, -10, step=1) / 100

value = value_impact(holdings, prices, shock_ticker, shock_pct)
risk = risk_impact(holdings, prices, cov, shock_ticker, shock_pct)

s1, s2 = st.columns(2)
s1.metric(
    "Portfolio value",
    f"${value['shocked_value']:,.2f}",
    delta=f"${value['dollar_change']:,.2f} ({value['pct_portfolio_change']:+.1%})",
)
s2.metric(
    "Annualized volatility",
    f"{risk['shocked_variance'] ** 0.5:.1%}",
    delta=f"{(risk['shocked_variance'] ** 0.5) - (risk['original_variance'] ** 0.5):+.1%}",
)

st.subheader("Risk contribution: before vs after shock")
st.bar_chart(
    pd.DataFrame(
        {
            "original": risk["original_contribution"],
            "shocked": risk["shocked_contribution"],
        }
    ),
    stack=False,
)
