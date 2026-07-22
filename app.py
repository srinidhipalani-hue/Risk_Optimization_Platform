"""Streamlit dashboard for portfolio risk analysis."""

import altair as alt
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

st.set_page_config(page_title="Portfolio Risk Analyzer", page_icon="📊", layout="wide")
st.title("📊 Portfolio Risk Analyzer")
st.caption("Personal portfolio risk, return, and scenario analysis — data via yfinance.")

# --- Fixed categorical palette: color always follows the entity, never chart rank ---
CATEGORICAL_PALETTE = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
]
SECTOR_ORDER = [
    "Technology",
    "Healthcare",
    "Financial Services",
    "Consumer Cyclical",
    "Communication Services",
    "Industrials",
    "Consumer Defensive",
    "Energy",
    "Basic Materials",
    "Real Estate",
    "Utilities",
    "Unknown",
]


def _entity_colors(entities: list[str], canonical_order: list[str] | None = None) -> dict[str, str]:
    """Assign each entity a fixed palette slot so it keeps the same color on every chart."""
    order = canonical_order if canonical_order is not None else entities
    ordered = [e for e in order if e in entities] + [e for e in entities if e not in order]
    return {entity: CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)] for i, entity in enumerate(ordered)}


AXIS_STYLE = alt.Axis(gridColor="#e1e0d9", domainColor="#c3c2b7", labelColor="#898781", titleColor="#52514e")


def _entity_bar_chart(
    values: pd.Series, colors: dict[str, str], index_name: str, y_label: str, sort_by_value: bool = False
) -> alt.Chart:
    """Bar chart with one bar per entity, colored from a fixed entity->hex mapping
    (not Altair's own auto-assigned categorical scale, which sorts by field value
    and would silently scramble the entity/color pairing)."""
    df = values.rename("value").rename_axis(index_name).reset_index()
    domain = list(colors.keys())
    x_sort = alt.EncodingSortField(field="value", order="descending") if sort_by_value else domain
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X(f"{index_name}:N", sort=x_sort, title=index_name, axis=AXIS_STYLE),
            y=alt.Y("value:Q", title=y_label, axis=AXIS_STYLE),
            color=alt.Color(
                f"{index_name}:N", scale=alt.Scale(domain=domain, range=list(colors.values())), legend=None
            ),
            tooltip=[alt.Tooltip(f"{index_name}:N"), alt.Tooltip("value:Q", format=",.4f")],
        )
        .properties(height=320)
    )


def _entity_line_chart(wide_df: pd.DataFrame, colors: dict[str, str], y_label: str) -> alt.Chart:
    """Multi-series line chart colored from a fixed entity->hex mapping."""
    date_col = wide_df.index.name or "index"
    long_df = wide_df.rename_axis(date_col).reset_index().melt(id_vars=date_col, var_name="Ticker", value_name="value")
    domain = list(colors.keys())
    return (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(f"{date_col}:T", title=None, axis=AXIS_STYLE),
            y=alt.Y("value:Q", title=y_label, axis=AXIS_STYLE),
            color=alt.Color(
                "Ticker:N",
                scale=alt.Scale(domain=domain, range=list(colors.values())),
                legend=alt.Legend(title=None),
            ),
            tooltip=[alt.Tooltip(f"{date_col}:T"), alt.Tooltip("Ticker:N"), alt.Tooltip("value:Q", format=".2%")],
        )
        .properties(height=340)
    )


def _grouped_bar_chart(df: pd.DataFrame, colors_by_col: dict[str, str], index_name: str, y_label: str) -> alt.Chart:
    """Side-by-side (not stacked) grouped bars, one color per named column/scenario."""
    long_df = df.rename_axis(index_name).reset_index().melt(id_vars=index_name, var_name="Scenario", value_name="value")
    domain = list(colors_by_col.keys())
    return (
        alt.Chart(long_df)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X(f"{index_name}:N", title=index_name, axis=AXIS_STYLE),
            xOffset="Scenario:N",
            y=alt.Y("value:Q", title=y_label, axis=AXIS_STYLE),
            color=alt.Color(
                "Scenario:N",
                scale=alt.Scale(domain=domain, range=list(colors_by_col.values())),
                legend=alt.Legend(title=None),
            ),
            tooltip=[alt.Tooltip(f"{index_name}:N"), alt.Tooltip("Scenario:N"), alt.Tooltip("value:Q", format=",.4f")],
        )
        .properties(height=320)
    )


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

holdings_display = holdings.set_index("ticker").copy()
holdings_display["price"] = prices.iloc[-1].reindex(holdings_display.index)
holdings_display["market_value"] = pnl["market_value"]
holdings_display["weight"] = weights
holdings_display["gain_loss"] = pnl["dollar_gain"]
holdings_display["return_pct"] = pnl["pct_return"]

portfolio_value = holdings_display["market_value"].sum()
total_gain = pnl["dollar_gain"].sum()

TICKER_COLORS = _entity_colors(list(holdings["ticker"]))
SECTOR_COLORS = _entity_colors(sectors.unique().tolist(), canonical_order=SECTOR_ORDER)

# --- Sidebar (visible from every tab) ---
st.sidebar.header("Portfolio Summary")
with st.sidebar.container(border=True):
    st.metric("Total portfolio value", f"${portfolio_value:,.2f}")
    st.metric(
        "Total gain/loss (vs. cost basis)",
        f"${total_gain:,.2f}",
        delta=f"{total_gain / pnl['cost_basis'].sum():+.1%}",
    )

overview_tab, risk_tab, performance_tab, scenarios_tab = st.tabs(
    ["📊 Overview", "⚠️ Risk", "📈 Performance", "🧪 Scenarios"]
)

with overview_tab:
    # --- Holdings table ---
    st.header("Holdings")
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

with risk_tab:
    # --- Risk contribution chart ---
    st.header("Risk Contribution")
    with st.container(border=True):
        st.metric("Annualized volatility", f"{variance ** 0.5:.1%}")
    st.altair_chart(
        _entity_bar_chart(contributions, TICKER_COLORS, "Ticker", "Risk contribution"), width="stretch"
    )

    st.divider()

    # --- Value at Risk ---
    st.header("Value at Risk (1-day)")
    confidence = st.radio("Confidence level", [0.95, 0.99], format_func=lambda c: f"{c:.0%}", horizontal=True)

    p_var = parametric_var(weights, daily_cov, portfolio_value, confidence)
    h_var = historical_var(port_returns, portfolio_value, confidence)

    with st.container(border=True):
        v1, v2 = st.columns(2)
        v1.metric("Parametric VaR", f"${p_var:,.2f}")
        v1.caption(f"{p_var / portfolio_value:.1%} of portfolio value")
        v2.metric("Historical VaR", f"${h_var:,.2f}")
        v2.caption(f"{h_var / portfolio_value:.1%} of portfolio value")

    st.subheader("Component VaR by stock (parametric)")
    st.altair_chart(
        _entity_bar_chart(
            component_var(weights, daily_cov, portfolio_value, confidence), TICKER_COLORS, "Ticker", "Component VaR ($)"
        ),
        width="stretch",
    )

    st.divider()

    # --- Sector allocation ---
    st.header("Sector Allocation")
    sec1, sec2 = st.columns(2)
    with sec1:
        st.subheader("Weight by sector")
        st.altair_chart(
            _entity_bar_chart(sector_weights(weights, sectors), SECTOR_COLORS, "Sector", "Weight"), width="stretch"
        )
    with sec2:
        st.subheader("Risk contribution by sector")
        st.altair_chart(
            _entity_bar_chart(
                sector_risk_contribution(contributions, sectors), SECTOR_COLORS, "Sector", "Risk contribution"
            ),
            width="stretch",
        )

    st.divider()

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
    st.altair_chart(_entity_line_chart(rolling_vol, TICKER_COLORS, "Annualized volatility"), width="stretch")

    st.divider()

    # --- Benchmark comparison ---
    st.header("Benchmark Comparison (vs S&P 500)")
    with st.container(border=True):
        b1, b2, b3 = st.columns(3)
        b1.metric("Beta", f"{beta(port_returns, bench_returns):.2f}")
        b2.metric("Correlation", f"{correlation(port_returns, bench_returns):.2f}")
        b3.metric("Tracking error (annualized)", f"{tracking_error(port_returns, bench_returns):.1%}")

with performance_tab:
    # --- Gain/loss attribution ---
    st.header("Gain / Loss Attribution")
    a1, a2 = st.columns(2)
    with a1:
        st.subheader("Dollar gain/loss by stock")
        st.altair_chart(
            _entity_bar_chart(pnl["dollar_gain"], TICKER_COLORS, "Ticker", "Gain / loss ($)", sort_by_value=True),
            width="stretch",
        )
    with a2:
        st.subheader("Relative contribution to gain/loss")
        st.altair_chart(
            _entity_bar_chart(contribution, TICKER_COLORS, "Ticker", "Relative contribution"), width="stretch"
        )

    st.divider()

    # --- Drawdown ---
    st.header("Drawdown")
    port_dd = portfolio_drawdown(holdings, portfolio_prices)
    with st.container(border=True):
        st.metric("Portfolio max drawdown", f"{port_dd.min():.1%}")

    st.subheader("Portfolio drawdown over time")
    st.line_chart(port_dd, color=CATEGORICAL_PALETTE[0], y_label="Drawdown")

    st.subheader("Max drawdown by stock")
    st.altair_chart(
        _entity_bar_chart(max_drawdown(portfolio_prices), TICKER_COLORS, "Ticker", "Max drawdown"), width="stretch"
    )

with scenarios_tab:
    # --- Shock test ---
    st.header("Shock Test")
    shock_ticker = st.selectbox("Ticker", holdings["ticker"])
    shock_pct = st.slider("Price change (%)", -50, 50, -10, step=1) / 100

    value = value_impact(holdings, prices, shock_ticker, shock_pct)
    risk = risk_impact(holdings, prices, cov, shock_ticker, shock_pct)

    with st.container(border=True):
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
    shock_df = pd.DataFrame(
        {
            "original": risk["original_contribution"],
            "shocked": risk["shocked_contribution"],
        }
    )
    st.altair_chart(
        _grouped_bar_chart(
            shock_df,
            {"original": CATEGORICAL_PALETTE[0], "shocked": CATEGORICAL_PALETTE[1]},
            "Ticker",
            "Risk contribution",
        ),
        width="stretch",
    )
