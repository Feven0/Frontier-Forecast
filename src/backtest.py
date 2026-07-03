"""Backtesting helpers: cumulative returns, drawdown, and performance summaries."""

import numpy as np
import pandas as pd


def cumulative_returns(returns: pd.Series) -> pd.Series:
    """Cumulative growth of $1 from a daily returns series."""
    return (1 + returns).cumprod()


def max_drawdown(cum_returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (as a negative fraction) of a cumulative-return series."""
    running_max = cum_returns.cummax()
    drawdown = cum_returns / running_max - 1
    return drawdown.min()


def backtest_fixed_weights(
    returns_df: pd.DataFrame, weights: dict, rebalance: str | None = None
) -> pd.Series:
    """Simulate a portfolio's daily returns given fixed target weights.

    rebalance=None holds initial weights for the full period (drift allowed).
    rebalance='M' rebalances back to target weights at each calendar month start.
    """
    tickers = list(weights.keys())
    w = np.array([weights[t] for t in tickers])
    rets = returns_df[tickers].copy()

    if rebalance is None:
        holdings = w * (1 + rets).cumprod()
        portfolio_value = holdings.sum(axis=1)
        portfolio_returns = portfolio_value.pct_change().fillna(0.0)
        portfolio_returns.iloc[0] = (w * rets.iloc[0]).sum()
        return portfolio_returns

    period = rets.index.to_period(rebalance)
    portfolio_returns = pd.Series(index=rets.index, dtype=float)
    current_weights = w.copy()
    prev_period = None
    for date, period_key in zip(rets.index, period):
        if prev_period is not None and period_key != prev_period:
            current_weights = w.copy()
        day_ret = float(np.dot(current_weights, rets.loc[date]))
        portfolio_returns.loc[date] = day_ret
        current_weights = current_weights * (1 + rets.loc[date].values)
        current_weights /= current_weights.sum()
        prev_period = period_key
    return portfolio_returns


def performance_summary(
    returns: pd.Series, periods_per_year: int = 252
) -> dict:
    """Total return, annualized return, Sharpe ratio, and max drawdown for a returns series."""
    cum = cumulative_returns(returns)
    total_return = cum.iloc[-1] - 1
    n_years = len(returns) / periods_per_year
    annualized_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else np.nan
    sharpe = (
        (returns.mean() / returns.std()) * np.sqrt(periods_per_year)
        if returns.std() > 0
        else np.nan
    )
    mdd = max_drawdown(cum)
    return {
        "Total Return": total_return,
        "Annualized Return": annualized_return,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": mdd,
    }
