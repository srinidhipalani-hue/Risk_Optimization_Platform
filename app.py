"""Streamlit dashboard for portfolio risk analysis."""

import pandas as pd
import streamlit as st

from src.benchmark import beta, correlation, portfolio_returns, tracking_error
from src.data_loader import BENCHMARK_TICKER, get_prices, load_holdings
from src.returns import log_returns
from src.risk import covariance_matrix, portfolio_variance, portfolio_weights, risk_contribution
from src.shock import risk_impact, value_impact

st.set_page_config(page_title="Portfolio Risk Analyzer", layout="wide")
st.title("Portfolio Risk Analyzer")


@st.cache_data
def load_data():
    return load_holdings(), get_prices()


holdings, prices = load_data()
returns = log_returns(prices)
port_returns_df = returns.drop(columns=[BENCHMARK_TICKER])

weights = portfolio_weights(holdings, prices)
cov = covariance_matrix(port_returns_df)
variance = portfolio_variance(weights, cov)
contributions = risk_contribution(weights, cov)

port_returns = portfolio_returns(port_returns_df, weights)
bench_returns = returns[BENCHMARK_TICKER]

# --- Holdings table ---
st.header("Holdings")
holdings_display = holdings.set_index("ticker").copy()
holdings_display["price"] = prices.iloc[-1].reindex(holdings_display.index)
holdings_display["market_value"] = holdings_display["shares"] * holdings_display["price"]
holdings_display["weight"] = weights
st.dataframe(
    holdings_display.style.format(
        {
            "price": "${:,.2f}",
            "cost_basis": "${:,.2f}",
            "market_value": "${:,.2f}",
            "weight": "{:.1%}",
        }
    )
)

col1, col2 = st.columns(2)
col1.metric("Total portfolio value", f"${holdings_display['market_value'].sum():,.2f}")
col2.metric("Annualized volatility", f"{variance ** 0.5:.1%}")

# --- Risk contribution chart ---
st.header("Risk Contribution")
st.bar_chart(contributions)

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
    )
)
