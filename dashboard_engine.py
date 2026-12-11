
# ============================================================
# OPTIVEST - FINANCIAL ANALYTICS ENGINE
# Phase 8: Streamlit Dashboard Integration
# ============================================================

import numpy as np
import pandas as pd

from scipy.optimize import minimize


TRADING_DAYS = 252


# ============================================================
# PORTFOLIO PERFORMANCE
# ============================================================

def portfolio_metrics(weights, annual_returns, covariance,
                      risk_free_rate=0.03):

    weights = np.asarray(weights, dtype=float)

    expected_return = float(
        weights @ annual_returns
    )

    volatility = float(
        np.sqrt(max(
            weights @ covariance @ weights,
            0.0
        ))
    )

    sharpe = (
        (expected_return - risk_free_rate) / volatility
        if volatility > 0 else np.nan
    )

    return expected_return, volatility, sharpe


# ============================================================
# PORTFOLIO OPTIMIZATION
# ============================================================

def optimize_portfolios(prices, risk_free_rate=0.03):

    returns = prices.pct_change().dropna()

    annual_returns = (
        returns.mean() * TRADING_DAYS
    ).values

    covariance = (
        returns.cov() * TRADING_DAYS
    ).values

    n = len(prices.columns)

    initial_weights = np.ones(n) / n

    bounds = [(0.0, 1.0)] * n

    constraints = [{
        "type": "eq",
        "fun": lambda w: w.sum() - 1
    }]

    def volatility(w):

        return portfolio_metrics(
            w,
            annual_returns,
            covariance,
            risk_free_rate
        )[1]

    def negative_sharpe(w):

        sharpe = portfolio_metrics(
            w,
            annual_returns,
            covariance,
            risk_free_rate
        )[2]

        return -sharpe if np.isfinite(sharpe) else 1e6

    min_result = minimize(
        volatility,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 1000}
    )

    max_result = minimize(
        negative_sharpe,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 1000}
    )

    if not min_result.success:
        raise RuntimeError(
            "Minimum-volatility optimization failed."
        )

    if not max_result.success:
        raise RuntimeError(
            "Maximum-Sharpe optimization failed."
        )

    weights = pd.DataFrame({

        "Equal Weight": initial_weights,

        "Minimum Volatility": min_result.x,

        "Maximum Sharpe": max_result.x

    }, index=prices.columns)

    if not np.allclose(weights.sum(), 1.0):
        raise ValueError("Invalid portfolio allocations.")

    if (weights < -1e-8).any().any():
        raise ValueError("Negative portfolio allocation.")

    records = []

    for strategy in weights.columns:

        ret, vol, sharpe = portfolio_metrics(
            weights[strategy].values,
            annual_returns,
            covariance,
            risk_free_rate
        )

        records.append({

            "Portfolio": strategy,

            "Annual Return": ret,

            "Annual Volatility": vol,

            "Sharpe Ratio": sharpe

        })

    summary = pd.DataFrame(
        records
    ).set_index("Portfolio")

    return weights, summary


# ============================================================
# EFFICIENT FRONTIER
# ============================================================

def calculate_efficient_frontier(
    prices,
    minimum_weights,
    points=60
):

    returns = prices.pct_change().dropna()

    annual_returns = (
        returns.mean() * TRADING_DAYS
    ).values

    covariance = (
        returns.cov() * TRADING_DAYS
    ).values

    n = len(annual_returns)

    minimum_return = (
        minimum_weights @ annual_returns
    )

    targets = np.linspace(
        minimum_return,
        annual_returns.max(),
        points
    )

    def objective(w):

        return float(
            np.sqrt(max(
                w @ covariance @ w, 0
            ))
        )

    records = []

    for target in targets:

        constraints = [

            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1
            },

            {
                "type": "eq",
                "fun": lambda w, t=target:
                    w @ annual_returns - t
            }

        ]

        result = minimize(
            objective,
            np.ones(n) / n,
            method="SLSQP",
            bounds=[(0, 1)] * n,
            constraints=constraints,
            options={
                "ftol": 1e-10,
                "maxiter": 1000
            }
        )

        if (
            result.success
            and abs(result.x.sum() - 1) < 1e-6
            and abs(
                result.x @ annual_returns - target
            ) < 1e-6
        ):

            records.append({

                "Annual Return": (
                    result.x @ annual_returns
                ),

                "Annual Volatility": (
                    objective(result.x)
                )

            })

    frontier = pd.DataFrame(records)

    if frontier.empty:
        raise RuntimeError(
            "Efficient Frontier calculation failed."
        )

    return frontier


# ============================================================
# CAPM ANALYSIS
# ============================================================

def calculate_capm(
    prices,
    benchmark="SPY",
    risk_free_rate=0.03
):

    returns = prices.pct_change().dropna()

    market = returns[benchmark]

    market_variance = market.var()

    if market_variance <= 0:
        raise ValueError("Invalid market variance.")

    market_return = (
        market.mean() * TRADING_DAYS
    )

    betas = returns.apply(
        lambda asset:
            asset.cov(market) / market_variance
    )

    annual_returns = (
        returns.mean() * TRADING_DAYS
    )

    expected_returns = (
        risk_free_rate
        + betas * (
            market_return - risk_free_rate
        )
    )

    summary = pd.DataFrame({

        "Annual Return": annual_returns,

        "Beta": betas,

        "CAPM Expected Return": expected_returns,

        "Jensen's Alpha": (
            annual_returns - expected_returns
        ),

        "Market Correlation": (
            returns.corr()[benchmark]
        )

    })

    return summary, market_return


# ============================================================
# MONTE CARLO RISK FORECASTING
# ============================================================

def monte_carlo_forecast(
    prices,
    weights,
    initial_investment=10000,
    forecast_days=252,
    simulations=10000,
    confidence=0.95,
    seed=42
):

    if initial_investment <= 0:
        raise ValueError("Investment must be positive.")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level.")

    weights = np.asarray(weights, dtype=float)

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must sum to one.")

    if (weights < -1e-8).any():
        raise ValueError("Negative weights not supported.")

    log_returns = np.log(
        prices / prices.shift(1)
    ).dropna()

    mean_returns = log_returns.mean().values

    covariance = log_returns.cov().values

    rng = np.random.default_rng(seed)

    # Generate paths one day at a time to limit memory usage.

    values = np.empty(
        (forecast_days + 1, simulations),
        dtype=float
    )

    values[0] = initial_investment

    for day in range(1, forecast_days + 1):

        simulated_log_returns = (
            rng.multivariate_normal(
                mean_returns,
                covariance,
                size=simulations,
                check_valid="raise"
            )
        )

        simulated_returns = np.expm1(
            simulated_log_returns
        )

        portfolio_returns = (
            simulated_returns @ weights
        )

        values[day] = (
            values[day - 1]
            * (1 + portfolio_returns)
        )

    terminal_values = values[-1]

    losses = initial_investment - terminal_values

    var = np.quantile(
        losses,
        confidence
    )

    tail_count = max(
        1,
        int(np.ceil(round(
            (1 - confidence) * simulations,
            10
        )))
    )

    cvar = np.sort(
        losses
    )[-tail_count:].mean()

    peaks = np.maximum.accumulate(
        values,
        axis=0
    )

    drawdowns = 1 - values / peaks

    max_drawdown = (
        drawdowns.max(axis=0).mean()
    )

    metrics = {

        "Expected Ending Value":
            terminal_values.mean(),

        "Median Ending Value":
            np.median(terminal_values),

        "Expected Return":
            terminal_values.mean()
            / initial_investment - 1,

        "Probability of Loss":
            np.mean(
                terminal_values < initial_investment
            ),

        "VaR": var,

        "CVaR": cvar,

        "Average Maximum Drawdown":
            max_drawdown

    }

    quantiles = np.percentile(
        values,
        [5, 25, 50, 75, 95],
        axis=1
    )

    forecast = pd.DataFrame({

        "Trading Day":
            np.arange(forecast_days + 1),

        "P5": quantiles[0],

        "P25": quantiles[1],

        "Median": quantiles[2],

        "P75": quantiles[3],

        "P95": quantiles[4]

    })

    assert np.isfinite(values).all()

    assert (values > 0).all()

    assert cvar >= var - 1e-8

    assert 0 <= metrics["Probability of Loss"] <= 1

    return metrics, forecast, terminal_values
