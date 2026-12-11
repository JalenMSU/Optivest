
# ============================================================
# OPTIVEST
# A Data-Driven Portfolio Optimization and Risk Forecasting System
# Mississippi State University - Data Science Capstone
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

from dashboard_engine import (
    optimize_portfolios,
    calculate_efficient_frontier,
    calculate_capm,
    monte_carlo_forecast
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="Optivest | Financial Intelligence",

    page_icon="📈",

    layout="wide",

    initial_sidebar_state="expanded"

)


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"

RESULTS_DIR = ROOT / "results"

TICKERS = ["AAPL", "MSFT", "GOOGL", "SPY"]

STRATEGIES = [

    "Equal Weight",

    "Minimum Volatility",

    "Maximum Sharpe"

]

COLORS = [

    "#2DD4BF",

    "#60A5FA",

    "#A78BFA",

    "#FBBF24"

]


# ============================================================
# PROFESSIONAL USER INTERFACE
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    [data-testid="stMetric"] {
        background-color: #172438;
        border: 1px solid #2B3D55;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        font-weight: 650;
        color: #E2E8F0;
    }

    [data-testid="stMetricLabel"] {
        color: #94A3B8;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #26364B;
    }

    .optivest-brand {
        font-size: 30px;
        font-weight: 750;
        color: #2DD4BF;
        letter-spacing: -1px;
    }

    .optivest-caption {
        color: #94A3B8;
        font-size: 13px;
        margin-bottom: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def read_csv_file(path, modified_time, index_col=None):

    return pd.read_csv(
        path,
        index_col=index_col
    )


def load_csv(filename, folder=RESULTS_DIR,
             index_col=None):

    path = folder / filename

    if not path.exists():

        st.error(
            f"Required file not found: {filename}"
        )

        st.info(
            "Run the corresponding Optivest notebook "
            "and export its results."
        )

        st.stop()

    return read_csv_file(
        str(path),
        path.stat().st_mtime_ns,
        index_col
    )


prices = load_csv(
    "historical_prices.csv",
    folder=DATA_DIR,
    index_col=0
)

prices.index = pd.to_datetime(
    prices.index,
    errors="raise"
)

prices = prices[TICKERS].sort_index().dropna()

if len(prices) < 30:

    st.error("Insufficient historical price observations.")

    st.stop()

if (prices <= 0).any().any():

    st.error("Invalid historical price data.")

    st.stop()


# ============================================================
# DISPLAY HELPERS
# ============================================================

def money(value):

    return f"${value:,.2f}"


def percent(value):

    return f"{value:.2%}"


def show_figure(fig):

    fig.update_layout(

        template="plotly_dark",

        paper_bgcolor="#0E1726",

        plot_bgcolor="#131F32",

        font=dict(color="#E2E8F0"),

        margin=dict(
            l=30, r=30, t=60, b=40
        ),

        hovermode="closest"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def download_dataframe(df, filename, key):

    st.download_button(

        label="Download CSV",

        data=df.to_csv().encode("utf-8"),

        file_name=filename,

        mime="text/csv",

        key=key

    )


def display_financial_table(df):

    formats = {}

    for col in df.columns:

        if col in [

            "Annual Return",

            "Annual Volatility",

            "CAPM Expected Return",

            "Jensen's Alpha",

            "Probability of Loss",

            "Sentiment Coverage",

            "Market Correlation"

        ]:

            formats[col] = "{:.2%}"

        elif col in [

            "Expected Ending Value",

            "VaR",

            "CVaR"

        ]:

            formats[col] = "${:,.2f}"

        elif col in [

            "Sharpe Ratio",

            "Portfolio Beta",

            "Beta",

            "Portfolio Sentiment Score",

            "Average Sentiment Score"

        ]:

            formats[col] = "{:.4f}"

    st.dataframe(

        df.style.format(
            formats,
            na_rep="Unavailable"
        ),

        use_container_width=True

    )


@st.cache_data
def cached_optimization(prices, risk_free_rate):

    return optimize_portfolios(
        prices,
        risk_free_rate
    )


@st.cache_data
def cached_frontier(prices, minimum_weights):

    return calculate_efficient_frontier(
        prices,
        minimum_weights
    )


@st.cache_data
def cached_forecast(
    prices,
    weights,
    investment,
    days,
    simulations,
    confidence
):

    return monte_carlo_forecast(
        prices=prices,
        weights=weights,
        initial_investment=investment,
        forecast_days=days,
        simulations=simulations,
        confidence=confidence
    )


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="optivest-brand">◈ Optivest</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="optivest-caption">'
        'FINANCIAL INTELLIGENCE PLATFORM'
        '</div>',
        unsafe_allow_html=True
    )

    page = st.radio(

        "Navigation",

        [

            "Overview",

            "Market Analysis",

            "Portfolio Optimization",

            "CAPM Analysis",

            "Risk Forecasting",

            "AI Financial Sentiment",

            "Portfolio Comparison",
	     
	    "Backtesting and Validation"
        ]

    )

    st.divider()

    st.subheader("Portfolio Settings")

    selected_strategy = st.selectbox(

        "Portfolio Strategy",

        STRATEGIES,

        index=2

    )

    investment = st.number_input(

        "Investment Amount ($)",

        min_value=100.0,

        max_value=10000000.0,

        value=10000.0,

        step=1000.0

    )

    st.divider()

    st.caption("Historical Data Window")

    st.write(
        f"{prices.index.min():%b %d, %Y}"
        " — "
        f"{prices.index.max():%b %d, %Y}"
    )

    st.caption(
        "Data Science Capstone\n\n"
        "Mississippi State University"
    )

    st.caption("Optivest | Version 1.0")


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title(page)

st.caption(
    "OPTIVEST  /  DATA-DRIVEN FINANCIAL INTELLIGENCE"
)

st.divider()


# ============================================================
# PAGE 1 - OVERVIEW
# ============================================================

if page == "Overview":

    st.subheader("Executive Portfolio Summary")

    integrated = load_csv(

        "integrated_portfolio_summary.csv",

        index_col=0

    )

    weights = load_csv(

        "optimized_portfolio_weights.csv",

        index_col=0

    )

    row = integrated.loc[selected_strategy]

    st.caption(
        f"Portfolio strategy: {selected_strategy}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(

        "Historical Annual Return",

        percent(row["Annual Return"])

    )

    c2.metric(

        "Annual Volatility",

        percent(row["Annual Volatility"])

    )

    c3.metric(

        "Sharpe Ratio",

        f"{row['Sharpe Ratio']:.4f}"

    )

    c4.metric(

        "Portfolio Beta",

        f"{row['Portfolio Beta']:.4f}"

    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Portfolio Allocation")

        fig = px.pie(

            names=weights.index,

            values=weights[selected_strategy],

            hole=0.60,

            color_discrete_sequence=COLORS

        )

        fig.update_traces(

            textposition="inside",

            textinfo="percent+label"

        )

        show_figure(fig)

    with right:

        st.subheader("Capital Allocation")

        allocation = pd.DataFrame({

            "Weight":
                weights[selected_strategy],

            "Investment ($)":
                weights[selected_strategy] * investment

        })

        st.dataframe(

            allocation.style.format({

                "Weight": "{:.2%}",

                "Investment ($)": "${:,.2f}"

            }),

            use_container_width=True

        )

    st.subheader("Risk Forecast Summary")

    mc_config = load_csv(

        "monte_carlo_configuration.csv"

    ).iloc[0]

    original_investment = float(

        mc_config["Initial Investment"]

    )

    scale = investment / original_investment

    confidence = float(
        mc_config["Confidence Level"]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(

        "Expected Ending Value",

        money(
            row["Expected Ending Value"] * scale
        )

    )

    c2.metric(

        "Probability of Loss",

        percent(row["Probability of Loss"])

    )

    c3.metric(

        f"{confidence:.0%} VaR",

        money(row["VaR"] * scale)

    )

    c4.metric(

        f"{confidence:.0%} CVaR",

        money(row["CVaR"] * scale)

    )

    st.caption(

        f"Saved Monte Carlo forecast: "
        f"{int(mc_config['Forecast Days'])} trading days. "
        "Dollar estimates are scaled to your investment amount."

    )

    st.divider()

    st.subheader("AI Financial Sentiment")

    c1, c2, c3 = st.columns(3)

    sentiment = row["Portfolio Sentiment Score"]

    c1.metric(

        "Sentiment Score",

        f"{sentiment:+.4f}"

        if pd.notna(sentiment)

        else "Unavailable"

    )

    c2.metric(

        "Sentiment Outlook",

        str(row["Sentiment Outlook"])

    )

    c3.metric(

        "Sentiment Coverage",

        percent(row["Sentiment Coverage"])

    )

    sentiment_config = load_csv(

        "finbert_configuration.csv"

    ).iloc[0]

    st.caption(

        "News collected: "

        + str(sentiment_config["Collection Time"])

    )

    st.info(

        "Optivest combines quantitative financial modeling "
        "with AI-powered news sentiment. Sentiment is "
        "presented as supplementary information rather "
        "than a guaranteed predictor of future returns."

    )


# ============================================================
# PAGE 2 - MARKET ANALYSIS
# ============================================================

elif page == "Market Analysis":

    st.subheader("Historical Market Performance")

    selected_assets = st.multiselect(

        "Select Financial Assets",

        TICKERS,

        default=TICKERS,

        key="market_assets"

    )

    if not selected_assets:

        st.warning("Select at least one financial asset.")

        st.stop()

    date_range = st.date_input(

        "Historical Date Range",

        value=(

            prices.index.min().date(),

            prices.index.max().date()

        ),

        min_value=prices.index.min().date(),

        max_value=prices.index.max().date()

    )

    if len(date_range) != 2:

        st.info("Select a start date and an end date.")

        st.stop()

    start, end = date_range

    market_prices = prices.loc[

        str(start):str(end),

        selected_assets

    ]

    if len(market_prices) < 2:

        st.warning("Select a longer date range.")

        st.stop()

    chart_type = st.radio(

        "Price Visualization",

        ["Adjusted Prices", "Normalized Performance"],

        horizontal=True

    )

    if chart_type == "Normalized Performance":

        chart_data = (

            market_prices

            / market_prices.iloc[0]

        ) * 100

        y_label = "Growth of $100"

    else:

        chart_data = market_prices

        y_label = "Adjusted Price ($)"

    fig = px.line(

        chart_data,

        title="Historical Asset Performance",

        color_discrete_sequence=COLORS

    )

    fig.update_layout(

        xaxis_title="Date",

        yaxis_title=y_label,

        legend_title="Asset"

    )

    show_figure(fig)

    daily_returns = market_prices.pct_change().dropna()

    market_summary = pd.DataFrame({

        "Annual Return":

            daily_returns.mean() * 252,

        "Annual Volatility":

            daily_returns.std() * np.sqrt(252),

        "Cumulative Return":

            market_prices.iloc[-1]

            / market_prices.iloc[0] - 1

    })

    st.subheader("Historical Risk and Return")

    st.dataframe(

        market_summary.style.format("{:.2%}"),

        use_container_width=True

    )

    st.subheader("Asset Return Correlations")

    if len(daily_returns) > 1:

        fig = px.imshow(

            daily_returns.corr(),

            text_auto=".3f",

            color_continuous_scale="RdBu_r",

            zmin=-1,

            zmax=1,

            aspect="auto"

        )

        show_figure(fig)

    st.subheader("Daily Return Distribution")

    asset = st.selectbox(

        "Select Asset",

        selected_assets,

        key="distribution_asset"

    )

    fig = px.histogram(

        daily_returns,

        x=asset,

        nbins=60,

        color_discrete_sequence=["#2DD4BF"]

    )

    fig.update_xaxes(tickformat=".1%")

    fig.update_layout(

        xaxis_title="Daily Return",

        yaxis_title="Frequency"

    )

    show_figure(fig)

    download_dataframe(

        market_summary,

        "optivest_market_analysis.csv",

        "market_download"

    )


# ============================================================
# PAGE 3 - PORTFOLIO OPTIMIZATION
# ============================================================

elif page == "Portfolio Optimization":

    st.subheader("Modern Portfolio Theory")

    st.write(

        "Construct portfolios that minimize volatility "

        "or maximize historical risk-adjusted return."

    )

    selected_assets = st.multiselect(

        "Investment Universe",

        TICKERS,

        default=TICKERS,

        key="optimization_assets"

    )

    risk_free_rate = st.slider(

        "Annual Risk-Free Rate (%)",

        min_value=0.0,

        max_value=10.0,

        value=3.0,

        step=0.25

    ) / 100

    if len(selected_assets) < 2:

        st.warning("Select at least two assets.")

        st.stop()

    optimization_prices = prices[selected_assets]

    with st.spinner("Optimizing portfolio allocations..."):

        try:

            weights, comparison = cached_optimization(

                optimization_prices,

                risk_free_rate

            )

            frontier = cached_frontier(

                optimization_prices,

                weights["Minimum Volatility"].values

            )

        except (ValueError, RuntimeError) as error:

            st.error(str(error))

            st.stop()

    st.subheader("Efficient Frontier")

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=frontier["Annual Volatility"],

            y=frontier["Annual Return"],

            mode="lines",

            name="Efficient Frontier",

            line=dict(

                color="#2DD4BF",

                width=3

            )

        )

    )

    for strategy, color in zip(

        STRATEGIES,

        ["#60A5FA", "#22C55E", "#F59E0B"]

    ):

        row = comparison.loc[strategy]

        fig.add_trace(

            go.Scatter(

                x=[row["Annual Volatility"]],

                y=[row["Annual Return"]],

                mode="markers",

                name=strategy,

                marker=dict(

                    size=15,

                    symbol="star",

                    color=color

                )

            )

        )

    fig.update_layout(

        xaxis_title="Annual Volatility",

        yaxis_title="Expected Annual Return",

        height=500

    )

    fig.update_xaxes(tickformat=".0%")

    fig.update_yaxes(tickformat=".0%")

    show_figure(fig)

    st.subheader("Optimized Portfolio Comparison")

    display_financial_table(comparison)

    st.subheader("Portfolio Allocations")

    fig = px.bar(

        weights.T,

        barmode="stack",

        color_discrete_sequence=COLORS

    )

    fig.update_yaxes(tickformat=".0%")

    fig.update_layout(

        xaxis_title="Portfolio Strategy",

        yaxis_title="Asset Allocation",

        legend_title="Financial Asset"

    )

    show_figure(fig)

    st.dataframe(

        weights.style.format("{:.2%}"),

        use_container_width=True

    )

    st.subheader("Customized Investment Allocation")

    strategy = st.selectbox(

        "Select Optimized Strategy",

        STRATEGIES,

        index=STRATEGIES.index(selected_strategy),

        key="optimization_strategy"

    )

    allocation = pd.DataFrame({

        "Allocation Weight":

            weights[strategy],

        "Investment ($)":

            weights[strategy] * investment

    })

    st.dataframe(

        allocation.style.format({

            "Allocation Weight": "{:.2%}",

            "Investment ($)": "${:,.2f}"

        }),

        use_container_width=True

    )

    download_dataframe(

        weights,

        "optivest_custom_portfolio_weights.csv",

        "optimization_download"

    )

    st.caption(

        "Optimization assumes long-only, fully invested "

        "portfolios without transaction costs. Custom "

        "allocations on this page do not overwrite the "

        "saved notebook results."

    )


# ============================================================
# PAGE 4 - CAPM ANALYSIS
# ============================================================

elif page == "CAPM Analysis":

    st.subheader("Capital Asset Pricing Model")

    risk_free_rate = st.slider(

        "Risk-Free Rate (%)",

        min_value=0.0,

        max_value=10.0,

        value=3.0,

        step=0.25,

        key="capm_risk_free_rate"

    ) / 100

    benchmark = "SPY"

    capm, market_return = calculate_capm(

        prices,

        benchmark=benchmark,

        risk_free_rate=risk_free_rate

    )

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Market Benchmark",

        benchmark

    )

    c2.metric(

        "Historical Market Return",

        percent(market_return)

    )

    c3.metric(

        "Market Risk Premium",

        percent(

            market_return - risk_free_rate

        )

    )

    st.subheader("Asset Beta Comparison")

    beta_data = capm.reset_index()

    beta_data.columns = [

        "Asset",

        *capm.columns

    ]

    fig = px.bar(

        beta_data,

        x="Asset",

        y="Beta",

        color="Asset",

        color_discrete_sequence=COLORS

    )

    fig.add_hline(

        y=1,

        line_dash="dash",

        annotation_text="Market Beta = 1"

    )

    show_figure(fig)

    st.subheader("Security Market Line")

    beta_range = np.linspace(

        min(0, capm["Beta"].min()),

        max(2, capm["Beta"].max() + 0.2),

        100

    )

    sml_returns = (

        risk_free_rate

        + beta_range

        * (market_return - risk_free_rate)

    )

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=beta_range,

            y=sml_returns,

            mode="lines",

            name="Security Market Line",

            line=dict(

                color="#2DD4BF",

                width=3

            )

        )

    )

    fig.add_trace(

        go.Scatter(

            x=capm["Beta"],

            y=capm["Annual Return"],

            text=capm.index,

            mode="markers+text",

            textposition="top center",

            name="Historical Asset Returns",

            marker=dict(

                size=12,

                color="#FBBF24"

            )

        )

    )

    fig.update_layout(

        xaxis_title="Systematic Risk (Beta)",

        yaxis_title="Annual Return"

    )

    fig.update_yaxes(tickformat=".0%")

    show_figure(fig)

    st.subheader("Asset CAPM Results")

    display_financial_table(capm)

    st.subheader("Portfolio-Level CAPM Analysis")

    weights = load_csv(

        "optimized_portfolio_weights.csv",

        index_col=0

    ).reindex(TICKERS)

    portfolio_rows = []

    for strategy in STRATEGIES:

        w = weights[strategy]

        beta = w @ capm["Beta"]

        actual_return = w @ capm["Annual Return"]

        expected_return = (

            risk_free_rate

            + beta

            * (market_return - risk_free_rate)

        )

        portfolio_rows.append({

            "Portfolio": strategy,

            "Portfolio Beta": beta,

            "Annual Return": actual_return,

            "CAPM Expected Return": expected_return,

            "Jensen's Alpha":

                actual_return - expected_return

        })

    portfolio_capm = pd.DataFrame(

        portfolio_rows

    ).set_index("Portfolio")

    display_financial_table(portfolio_capm)

    download_dataframe(

        portfolio_capm,

        "optivest_capm_analysis.csv",

        "capm_download"

    )

    st.info(

        "Beta measures systematic market sensitivity. "

        "Positive historical alpha does not establish "

        "persistent future outperformance."

    )


# ============================================================
# PAGE 5 - MONTE CARLO RISK FORECASTING
# ============================================================

elif page == "Risk Forecasting":

    st.subheader("Monte Carlo Portfolio Forecast")

    st.write(

        "Generate probabilistic future investment "

        "outcomes and estimate downside financial risk."

    )

    saved_weights = load_csv(

        "optimized_portfolio_weights.csv",

        index_col=0

    ).reindex(TICKERS)

    c1, c2, c3 = st.columns(3)

    forecast_days = c1.selectbox(

        "Forecast Horizon",

        [21, 63, 126, 252, 504],

        index=3,

        format_func=lambda x: {

            21: "1 Month",

            63: "3 Months",

            126: "6 Months",

            252: "1 Year",

            504: "2 Years"

        }[x]

    )

    simulations = c2.selectbox(

        "Number of Simulations",

        [1000, 5000, 10000],

        index=2

    )

    confidence = c3.selectbox(

        "Confidence Level",

        [0.90, 0.95, 0.99],

        index=1,

        format_func=lambda x: f"{x:.0%}"

    )

    st.caption(

        f"Portfolio: {selected_strategy} | "

        f"Investment: {money(investment)}"

    )

    settings_key = (

        selected_strategy,

        investment,

        forecast_days,

        simulations,

        confidence,

        prices.index.max(),

        (DATA_DIR / "historical_prices.csv")

        .stat().st_mtime_ns,

        (RESULTS_DIR / "optimized_portfolio_weights.csv")

        .stat().st_mtime_ns

    )

    if st.button(

        "Run Monte Carlo Simulation",

        type="primary",

        use_container_width=True

    ):

        with st.spinner(

            "Generating simulated financial market scenarios..."

        ):

            try:

                metrics, forecast, terminal = cached_forecast(

                    prices,

                    saved_weights[selected_strategy].values,

                    investment,

                    forecast_days,

                    simulations,

                    confidence

                )

                st.session_state["risk_output"] = (

                    settings_key,

                    metrics,

                    forecast,

                    terminal

                )

            except (ValueError, RuntimeError,

                    AssertionError) as error:

                st.error(

                    f"Simulation failed: {error}"

                )

    saved_output = st.session_state.get(

        "risk_output"

    )

    if (

        saved_output is not None

        and saved_output[0] == settings_key

    ):

        _, metrics, forecast, terminal = saved_output

        st.success("Monte Carlo simulation completed.")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(

            "Expected Ending Value",

            money(metrics["Expected Ending Value"])

        )

        c2.metric(

            "Expected Holding-Period Return",

            percent(metrics["Expected Return"])

        )

        c3.metric(

            "Probability of Loss",

            percent(metrics["Probability of Loss"])

        )

        c4.metric(

            "Average Maximum Drawdown",

            percent(

                metrics["Average Maximum Drawdown"]

            )

        )

        c1, c2, c3 = st.columns(3)

        c1.metric(

            f"{confidence:.0%} Value at Risk",

            money(metrics["VaR"])

        )

        c2.metric(

            f"{confidence:.0%} Conditional VaR",

            money(metrics["CVaR"])

        )

        c3.metric(

            "Median Ending Value",

            money(metrics["Median Ending Value"])

        )

        st.subheader("Portfolio Forecast Intervals")

        fig = go.Figure()

        fig.add_trace(

            go.Scatter(

                x=forecast["Trading Day"],

                y=forecast["P95"],

                mode="lines",

                line=dict(width=0),

                showlegend=False

            )

        )

        fig.add_trace(

            go.Scatter(

                x=forecast["Trading Day"],

                y=forecast["P5"],

                mode="lines",

                line=dict(width=0),

                fill="tonexty",

                fillcolor="rgba(45,212,191,0.15)",

                name="90% Simulation Interval"

            )

        )

        fig.add_trace(

            go.Scatter(

                x=forecast["Trading Day"],

                y=forecast["P75"],

                mode="lines",

                line=dict(width=0),

                showlegend=False

            )

        )

        fig.add_trace(

            go.Scatter(

                x=forecast["Trading Day"],

                y=forecast["P25"],

                mode="lines",

                line=dict(width=0),

                fill="tonexty",

                fillcolor="rgba(45,212,191,0.35)",

                name="50% Simulation Interval"

            )

        )

        fig.add_trace(

            go.Scatter(

                x=forecast["Trading Day"],

                y=forecast["Median"],

                mode="lines",

                name="Median Forecast",

                line=dict(

                    color="#2DD4BF",

                    width=3

                )

            )

        )

        fig.add_hline(

            y=investment,

            line_dash="dash",

            annotation_text="Initial Investment"

        )

        fig.update_layout(

            xaxis_title="Trading Days",

            yaxis_title="Portfolio Value ($)",

            height=500

        )

        fig.update_yaxes(

            tickprefix="$",

            tickformat=",.0f"

        )

        show_figure(fig)

        st.caption(

            "Forecast bands show fixed pointwise 50% "

            "and 90% simulation intervals. The selected "

            "confidence level applies to VaR and CVaR."

        )

        st.subheader("Terminal Value Distribution")

        fig = px.histogram(

            x=terminal,

            nbins=70,

            color_discrete_sequence=["#60A5FA"]

        )

        fig.add_vline(

            x=investment - metrics["VaR"],

            line_color="#EF4444",

            line_width=3,

            annotation_text="VaR threshold"

        )

        fig.add_vline(

            x=investment - metrics["CVaR"],

            line_color="#F59E0B",

            line_width=3,

            annotation_text="Average tail value"

        )

        fig.add_vline(

            x=investment,

            line_dash="dash",

            annotation_text="Initial investment"

        )

        fig.update_layout(

            xaxis_title="Terminal Portfolio Value ($)",

            yaxis_title="Simulation Frequency"

        )

        show_figure(fig)

        st.subheader("Understanding Your Risk")

        st.write(

            f"At the selected {confidence:.0%} confidence "

            f"level, the estimated loss threshold is "

            f"{money(metrics['VaR'])}. The average loss "

            f"among the worst {1-confidence:.0%} of "

            f"simulated outcomes is "

            f"{money(metrics['CVaR'])}."

        )

        if metrics["VaR"] < 0:

            st.caption(

                "Negative VaR indicates that the selected "

                "quantile corresponds to a gain rather "

                "than a loss under the simulated distribution."

            )

        forecast_summary = pd.DataFrame(

            [metrics]

        )

        download_dataframe(

            forecast_summary,

            "optivest_custom_risk_metrics.csv",

            "risk_metrics_download"

        )

        download_dataframe(

            forecast,

            "optivest_custom_forecast.csv",

            "risk_forecast_download"

        )

    else:

        st.info(

            "Choose your forecasting parameters and "

            "click Run Monte Carlo Simulation."

        )

    st.caption(

        "Simulations use historical correlated log-return "

        "estimates, constant parameters, daily rebalancing "

        "and a fixed random seed. Future results are "

        "uncertain and are not guaranteed."

    )


# ============================================================
# PAGE 6 - AI FINANCIAL SENTIMENT
# ============================================================

elif page == "AI Financial Sentiment":

    st.subheader("FinBERT Financial News Intelligence")

    st.caption(

        "Powered by ProsusAI/finbert, a pretrained "

        "financial sentiment classification model."

    )

    news = load_csv(

        "finbert_news_sentiment.csv"

    )

    asset_sentiment = load_csv(

        "finbert_asset_sentiment.csv",

        index_col=0

    )

    portfolio_sentiment = load_csv(

        "finbert_portfolio_sentiment.csv",

        index_col=0

    )

    config = load_csv(

        "finbert_configuration.csv"

    ).iloc[0]

    st.info(

        "News snapshot collected: "

        + str(config["Collection Time"])

        + ". Rerun Notebook 05 to refresh the news."

    )

    unique_news = news.drop_duplicates(

        subset="Clean Headline"

    )

    counts = unique_news["Sentiment"].value_counts()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(

        "Unique Headlines",

        len(unique_news)

    )

    c2.metric(

        "Positive",

        int(counts.get("Positive", 0))

    )

    c3.metric(

        "Neutral",

        int(counts.get("Neutral", 0))

    )

    c4.metric(

        "Negative",

        int(counts.get("Negative", 0))

    )

    left, right = st.columns(2)

    with left:

        st.subheader("Overall News Sentiment")

        fig = px.pie(

            names=counts.index,

            values=counts.values,

            hole=0.55,

            color=counts.index,

            color_discrete_map={

                "Positive": "#22C55E",

                "Neutral": "#94A3B8",

                "Negative": "#EF4444"

            }

        )

        show_figure(fig)

    with right:

        st.subheader("Average Asset Sentiment")

        scores = asset_sentiment.reset_index()

        scores = scores.rename(

            columns={scores.columns[0]: "Asset"}

        )

        scores["Classification"] = np.where(

            scores["Average Sentiment Score"] >= 0,

            "Positive Score",

            "Negative Score"

        )

        fig = px.bar(

            scores,

            x="Asset",

            y="Average Sentiment Score",

            color="Classification",

            color_discrete_map={

                "Positive Score": "#22C55E",

                "Negative Score": "#EF4444"

            }

        )

        fig.add_hline(y=0)

        fig.update_yaxes(range=[-1, 1])

        show_figure(fig)

    st.subheader("Asset Sentiment Distribution")

    distribution = asset_sentiment[[

        "Positive Percentage",

        "Neutral Percentage",

        "Negative Percentage"

    ]]

    fig = px.bar(

        distribution,

        barmode="stack",

        color_discrete_sequence=[

            "#22C55E",

            "#94A3B8",

            "#EF4444"

        ]

    )

    fig.update_yaxes(tickformat=".0%")

    fig.update_layout(

        xaxis_title="Asset",

        yaxis_title="Headline Percentage"

    )

    show_figure(fig)

    st.subheader("Portfolio-Level Sentiment")

    display_financial_table(

        portfolio_sentiment

    )

    st.subheader("Financial News Explorer")

    c1, c2, c3 = st.columns(3)

    asset_filter = c1.selectbox(

        "Financial Asset",

        ["All Assets"] + TICKERS

    )

    sentiment_filter = c2.selectbox(

        "Sentiment",

        [

            "All Sentiments",

            "Positive",

            "Neutral",

            "Negative"

        ]

    )

    confidence_filter = c3.slider(

        "Minimum Model Confidence",

        0.0,

        1.0,

        0.0,

        step=0.05

    )

    search = st.text_input(

        "Search financial headlines"

    )

    filtered_news = news.copy()

    if asset_filter != "All Assets":

        filtered_news = filtered_news[

            filtered_news["Ticker"] == asset_filter

        ]

    if sentiment_filter != "All Sentiments":

        filtered_news = filtered_news[

            filtered_news["Sentiment"]

            == sentiment_filter

        ]

    filtered_news = filtered_news[

        filtered_news["Confidence"]

        >= confidence_filter

    ]

    if search:

        filtered_news = filtered_news[

            filtered_news["Clean Headline"]

            .str.contains(

                search,

                case=False,

                regex=False,

                na=False

            )

        ]

    st.caption(

        f"{len(filtered_news)} matching asset-headline records"

    )

    display_columns = [

        "Ticker",

        "Clean Headline",

        "Publisher",

        "Published",

        "Sentiment",

        "Confidence",

        "Sentiment Score",

        "URL"

    ]

    st.dataframe(

        filtered_news[display_columns],

        column_config={

            "Clean Headline":

                st.column_config.TextColumn(

                    "Financial Headline",

                    width="large"

                ),

            "Confidence":

                st.column_config.ProgressColumn(

                    "Model Confidence",

                    min_value=0,

                    max_value=1,

                    format="%.2f"

                ),

            "Sentiment Score":

                st.column_config.NumberColumn(

                    format="%.4f"

                ),

            "URL":

                st.column_config.LinkColumn(

                    "Article"

                )

        },

        hide_index=True,

        use_container_width=True

    )

    download_dataframe(

        filtered_news,

        "optivest_filtered_news.csv",

        "news_download"

    )

    st.caption(

        "FinBERT confidence represents classification "

        "probability, not independently measured accuracy. "

        "Sentiment describes collected news rather than "

        "guaranteeing future market performance."

    )


# ============================================================
# PAGE 7 - INTEGRATED PORTFOLIO COMPARISON
# ============================================================

elif page == "Portfolio Comparison":

    st.subheader("Integrated Financial Analytics")

    integrated = load_csv(

        "integrated_portfolio_summary.csv",

        index_col=0

    )

    config = load_csv(

        "monte_carlo_configuration.csv"

    ).iloc[0]

    scale = investment / float(

        config["Initial Investment"]

    )

    comparison = integrated.copy()

    monetary_columns = [

        "Expected Ending Value",

        "VaR",

        "CVaR"

    ]

    comparison[monetary_columns] *= scale

    st.caption(

        "Saved notebook analytics using an investment "

        f"amount of {money(investment)}."

    )

    selected_portfolios = st.multiselect(

        "Compare Portfolio Strategies",

        STRATEGIES,

        default=STRATEGIES

    )

    if not selected_portfolios:

        st.warning("Select at least one portfolio.")

        st.stop()

    comparison = comparison.loc[

        selected_portfolios

    ]

    st.subheader("Portfolio Performance")

    fig = px.bar(

        comparison[[

            "Annual Return",

            "Annual Volatility"

        ]],

        barmode="group",

        color_discrete_sequence=[

            "#2DD4BF",

            "#60A5FA"

        ]

    )

    fig.update_yaxes(tickformat=".0%")

    fig.update_layout(

        xaxis_title="Portfolio",

        yaxis_title="Annualized Metric"

    )

    show_figure(fig)

    st.subheader("Downside Risk Comparison")

    fig = px.bar(

        comparison[["VaR", "CVaR"]],

        barmode="group",

        color_discrete_sequence=[

            "#F59E0B",

            "#EF4444"

        ]

    )

    fig.update_layout(

        xaxis_title="Portfolio",

        yaxis_title="Potential Loss ($)"

    )

    show_figure(fig)

    st.subheader("Full Financial Comparison")

    display_financial_table(comparison)

    tab1, tab2, tab3 = st.tabs([

        "Risk-Adjusted Performance",

        "Downside Risk",

        "Financial Sentiment"

    ])

    with tab1:

        best_strategy = comparison[

            "Sharpe Ratio"

        ].idxmax()

        st.metric(

            "Highest Historical Sharpe Ratio",

            best_strategy

        )

        st.write(

            "Sharpe ratio: "

            f"{comparison.loc[best_strategy, 'Sharpe Ratio']:.4f}"

        )

    with tab2:

        lowest_risk = comparison[

            "CVaR"

        ].idxmin()

        st.metric(

            "Lowest Simulated Tail Loss",

            lowest_risk

        )

        st.write(

            "Conditional Value at Risk: "

            + money(

                comparison.loc[lowest_risk, "CVaR"]

            )

        )

    with tab3:

        available_sentiment = comparison[

            "Portfolio Sentiment Score"

        ].dropna()

        if not available_sentiment.empty:

            highest_sentiment = (

                available_sentiment.idxmax()

            )

            st.metric(

                "Highest News Sentiment Score",

                highest_sentiment

            )

            st.write(

                "Sentiment score: "

                f"{available_sentiment.max():+.4f}"

            )

        else:

            st.info("Sentiment data unavailable.")

    download_dataframe(

        comparison,

        "optivest_portfolio_comparison.csv",

        "integrated_download"

    )

    st.info(

        "Portfolio selection involves trade-offs among "

        "historical returns, volatility, market exposure, "

        "simulated downside risk and qualitative sentiment. "

        "No single metric determines the best investment "

        "for every investor."

    )


# ============================================================
# PAGE 8 - BACKTESTING AND VALIDATION
# ============================================================

elif page == "Backtesting and Validation":

    st.subheader("Out-of-Sample Model Evaluation")

    st.caption(

        "Historical backtesting, financial risk "

        "calibration and AI model validation."

    )

    config = load_csv(

        "backtest_configuration.csv"

    ).iloc[0]

    st.info(

        f"Training: {str(config['Training Start'])[:10]} "

        f"to {str(config['Training End'])[:10]} | "

        f"Testing: {str(config['Testing Start'])[:10]} "

        f"to {str(config['Testing End'])[:10]}"

    )

    tab1, tab2, tab3, tab4 = st.tabs([

        "Portfolio Backtesting",

        "Risk Validation",

        "FinBERT Evaluation",

        "System Testing"

    ])

    # ========================================================
    # HISTORICAL BACKTESTING
    # ========================================================

    with tab1:

        summary = load_csv(

            "backtest_summary.csv",

            index_col=0

        )

        wealth = load_csv(

            "backtest_wealth_curves.csv",

            index_col=0

        )

        wealth.index = pd.to_datetime(

            wealth.index

        )

        drawdowns = load_csv(

            "backtest_drawdowns.csv",

            index_col=0

        )

        drawdowns.index = pd.to_datetime(

            drawdowns.index

        )

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Best Historical Return",

            percent(

                summary["Cumulative Return"].max()

            )

        )

        c2.metric(

            "Highest Sharpe Ratio",

            f"{summary['Sharpe Ratio'].max():.4f}"

        )

        c3.metric(

            "Lowest Maximum Drawdown",

            percent(

                summary["Maximum Drawdown"].min()

            )

        )

        selected = st.multiselect(

            "Select Backtest Strategies",

            list(summary.index),

            default=list(summary.index),

            key="backtest_strategies"

        )

        if selected:

            fig = px.line(

                wealth[selected],

                title="Out-of-Sample Cumulative Wealth",

                color_discrete_sequence=COLORS

            )

            fig.update_layout(

                xaxis_title="Date",

                yaxis_title="Portfolio Value ($)"

            )

            show_figure(fig)

            fig = px.line(

                drawdowns[selected],

                title="Historical Portfolio Drawdowns"

            )

            fig.update_yaxes(

                tickformat=".0%"

            )

            show_figure(fig)

            st.subheader("Performance Metrics")

            st.dataframe(

                summary.loc[selected].style.format({

                    "Ending Value": "${:,.2f}",

                    "Cumulative Return": "{:.2%}",

                    "CAGR": "{:.2%}",

                    "Annual Return": "{:.2%}",

                    "Annual Volatility": "{:.2%}",

                    "Sharpe Ratio": "{:.4f}",

                    "Sortino Ratio": "{:.4f}",

                    "Maximum Drawdown": "{:.2%}",

                    "Calmar Ratio": "{:.4f}",

                    "Transaction Costs": "${:,.2f}"

                }),

                use_container_width=True

            )

        else:

            st.warning("Select a portfolio strategy.")

        st.subheader("Benchmark Comparison")

        benchmark_results = load_csv(

            "backtest_benchmark_comparison.csv",

            index_col=0

        )

        st.dataframe(

            benchmark_results.style.format({

                "Excess Cumulative Return": "{:.2%}",

                "Annual Active Return": "{:.2%}",

                "Tracking Error": "{:.2%}",

                "Information Ratio": "{:.4f}",

                "Realized Beta": "{:.4f}",

                "Jensen's Alpha": "{:.2%}"

            }),

            use_container_width=True

        )

        download_dataframe(

            summary,

            "optivest_backtesting_results.csv",

            "backtesting_export"

        )

        st.caption(

            "Backtests use training-only allocations, "

            "monthly rebalancing and a fixed $10,000 "

            "initial investment. The sidebar investment "

            "amount does not alter these research results."

        )

    # ========================================================
    # RISK MODEL VALIDATION
    # ========================================================

    with tab2:

        risk_results = load_csv(

            "risk_validation_summary.csv"

        )

        risk_daily = load_csv(

            "risk_validation_daily.csv"

        )

        risk_strategy = st.selectbox(

            "Risk Validation Portfolio",

            STRATEGIES,

            key="validation_risk_strategy"

        )

        risk_confidence = st.selectbox(

            "VaR Confidence Level",

            [0.90, 0.95, 0.99],

            index=1,

            format_func=lambda x: f"{x:.0%}",

            key="validation_confidence"

        )

        selected_risk = risk_results.loc[

            (risk_results["Portfolio"] == risk_strategy)

            & np.isclose(

                risk_results["Confidence Level"],

                risk_confidence

            )

        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Expected Exceedance Rate",

            percent(

                selected_risk[

                    "Expected Exceedance Rate"

                ]

            )

        )

        c2.metric(

            "Observed Exceedance Rate",

            percent(

                selected_risk[

                    "Observed Exceedance Rate"

                ]

            )

        )

        c3.metric(

            "Coverage Test P-Value",

            f"{selected_risk['P-Value']:.4f}"

        )

        subset = risk_daily.loc[

            (risk_daily["Portfolio"] == risk_strategy)

            & np.isclose(

                risk_daily["Confidence Level"],

                risk_confidence

            )

        ].copy()

        subset["Date"] = pd.to_datetime(

            subset["Date"]

        )

        subset = subset.sort_values("Date")

        fig = px.line(

            subset,

            x="Date",

            y=["Actual Loss", "VaR", "CVaR"],

            title="Rolling One-Day Risk Forecasts"

        )

        breaches = subset.loc[

            subset["Exceedance"] == 1

        ]

        fig.add_trace(

            go.Scatter(

                x=breaches["Date"],

                y=breaches["Actual Loss"],

                mode="markers",

                name="VaR Exceedance",

                marker=dict(

                    color="#EF4444",

                    size=8

                )

            )

        )

        show_figure(fig)

        st.subheader("Risk Calibration Results")

        st.dataframe(

            risk_results.style.format({

                "Confidence Level": "{:.0%}",

                "Expected Exceedance Rate": "{:.2%}",

                "Observed Exceedance Rate": "{:.2%}",

                "Rate CI Lower": "{:.2%}",

                "Rate CI Upper": "{:.2%}",

                "P-Value": "{:.4f}",

                "Realized Tail Loss": "${:,.2f}",

                "Predicted Tail Loss": "${:,.2f}",

                "Tail Loss Difference": "${:,.2f}"

            }),

            use_container_width=True

        )

        st.caption(

            "Risk validation uses rolling one-day "

            "forecasts. These tests do not independently "

            "validate the dashboard's one-year forecasts."

        )

    # ========================================================
    # FINBERT EVALUATION
    # ========================================================

    with tab3:

        evaluation = load_csv(

            "finbert_evaluation_metrics.csv",

            index_col=0

        )

        confusion = load_csv(

            "finbert_confusion_matrix.csv",

            index_col=0

        )

        model = evaluation.loc["FinBERT"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(

            "Accuracy",

            percent(model["Accuracy"])

        )

        c2.metric(

            "Balanced Accuracy",

            percent(model["Balanced Accuracy"])

        )

        c3.metric(

            "Macro F1",

            f"{model['Macro F1']:.4f}"

        )

        kappa = model["Cohen's Kappa"]

        c4.metric(

            "Cohen's Kappa",

            f"{kappa:.4f}"

        )

        fig = px.imshow(

            confusion,

            text_auto=True,

            color_continuous_scale="Blues",

            aspect="equal",

            title="FinBERT Confusion Matrix"

        )

        fig.update_layout(

            xaxis_title="Predicted Sentiment",

            yaxis_title="Manual Reference Sentiment"

        )

        show_figure(fig)

        st.subheader("Baseline Comparison")

        fig = px.bar(

            evaluation[[

                "Accuracy",

                "Balanced Accuracy",

                "Macro F1"

            ]].T,

            barmode="group"

        )

        fig.update_yaxes(

            range=[0, 1],

            tickformat=".0%"

        )

        show_figure(fig)

        st.dataframe(

            evaluation.style.format("{:.4f}"),

            use_container_width=True

        )

        st.caption(

            "Evaluation is based on manually labeled "

            "financial headlines and does not measure "

            "future stock-price prediction accuracy."

        )

    # ========================================================
    # SOFTWARE VALIDATION
    # ========================================================

    with tab4:

        tests = load_csv(

            "system_validation_results.csv"

        )

        passed = (

            tests["Status"] == "Passed"

        ).sum()

        total = len(tests)

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Total Tests",

            total

        )

        c2.metric(

            "Passed Tests",

            int(passed)

        )

        c3.metric(

            "Validation Rate",

            percent(

                passed / total

            )

        )

        st.progress(

            float(passed / total)

        )

        if passed == total:

            st.success(

                "All automated implementation "

                "tests passed."

            )

        else:

            st.warning(

                "Some validation tests require review."

            )

        st.dataframe(

            tests,

            hide_index=True,

            use_container_width=True

        )

        download_dataframe(

            tests,

            "optivest_system_validation.csv",

            "validation_export"

        )


# ============================================================
# APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(

    "OPTIVEST | A Data-Driven Portfolio Optimization "

    "and Risk Forecasting System"

)

st.caption(

    "Mississippi State University | "

    "Data Science Capstone | 2026"

)

st.caption(

    "For educational and research purposes only. "

    "Optivest does not provide personalized investment advice."

)
