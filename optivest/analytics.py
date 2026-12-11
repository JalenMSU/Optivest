"""Core return and risk metrics for adjusted price histories."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252

def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    if prices.empty or len(prices) < 2:
        raise ValueError("At least two dates of price history are required.")
    return prices.pct_change(fill_method=None).dropna(how="any")

def portfolio_metrics(returns: pd.DataFrame, weights: np.ndarray, risk_free_rate: float = 0.03) -> dict:
    weights = np.asarray(weights, dtype=float)
    if len(weights) != returns.shape[1] or not np.isclose(weights.sum(), 1) or np.any(weights < 0):
        raise ValueError("Weights must be nonnegative, match assets, and sum to 1.")
    mean_annual = returns.mean().to_numpy() * TRADING_DAYS
    covariance_annual = returns.cov().to_numpy() * TRADING_DAYS
    expected_return = float(weights @ mean_annual)
    volatility = float(np.sqrt(weights @ covariance_annual @ weights))
    sharpe = (expected_return - risk_free_rate) / volatility if volatility > 0 else float("nan")
    return {"expected_return": expected_return, "volatility": volatility, "sharpe_ratio": sharpe}
