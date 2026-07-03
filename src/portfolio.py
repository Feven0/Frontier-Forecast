"""Modern Portfolio Theory helpers: expected returns, covariance, and the Efficient Frontier."""

import numpy as np
import pandas as pd


def annualized_historical_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized mean return from a daily returns series."""
    return returns.mean() * periods_per_year


def build_covariance_matrix(
    returns_df: pd.DataFrame, periods_per_year: int = 252
) -> pd.DataFrame:
    """Annualized covariance matrix from a wide DataFrame of daily returns (columns = tickers)."""
    return returns_df.cov() * periods_per_year


def portfolio_performance(
    weights: np.ndarray, expected_returns: pd.Series, cov_matrix: pd.DataFrame
) -> tuple[float, float, float]:
    """Return (expected annual return, annual volatility, Sharpe ratio) for given weights."""
    weights = np.asarray(weights)
    ret = float(np.dot(weights, expected_returns))
    vol = float(np.sqrt(weights @ cov_matrix.values @ weights))
    sharpe = ret / vol if vol > 0 else np.nan
    return ret, vol, sharpe


def simulate_random_portfolios(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    n_portfolios: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Monte Carlo simulation of random long-only portfolios for an Efficient Frontier scatter."""
    rng = np.random.default_rng(seed)
    n_assets = len(expected_returns)
    records = []
    for _ in range(n_portfolios):
        w = rng.random(n_assets)
        w /= w.sum()
        ret, vol, sharpe = portfolio_performance(w, expected_returns, cov_matrix)
        records.append({"return": ret, "volatility": vol, "sharpe": sharpe, "weights": w})
    return pd.DataFrame(records)
