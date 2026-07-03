"""Data cleaning, EDA helpers, stationarity testing, and risk metrics."""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Cast dtypes, sort, and fill gaps in the trading calendar per ticker."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    numeric_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    cleaned = []
    for ticker, g in df.groupby("Ticker"):
        g = g.set_index("Date").sort_index()
        full_range = pd.date_range(g.index.min(), g.index.max(), freq="B")
        g = g.reindex(full_range)
        g["Ticker"] = ticker
        g[numeric_cols] = g[numeric_cols].ffill()
        g.index.name = "Date"
        cleaned.append(g.reset_index())

    out = pd.concat(cleaned, ignore_index=True)
    return out.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def add_returns(df: pd.DataFrame, price_col: str = "Adj Close") -> pd.DataFrame:
    """Add daily simple/log returns and rolling volatility per ticker."""
    df = df.copy()
    df["Daily Return"] = df.groupby("Ticker")[price_col].pct_change()
    df["Log Return"] = df.groupby("Ticker")[price_col].apply(
        lambda s: np.log(s / s.shift(1))
    ).reset_index(level=0, drop=True)
    df["Rolling Mean 30D"] = df.groupby("Ticker")["Daily Return"].transform(
        lambda s: s.rolling(30).mean()
    )
    df["Rolling Vol 30D"] = df.groupby("Ticker")["Daily Return"].transform(
        lambda s: s.rolling(30).std()
    )
    return df


def adf_test(series: pd.Series, name: str = "") -> dict:
    """Run the Augmented Dickey-Fuller test and return a summary dict."""
    series = series.dropna()
    result = adfuller(series, autolag="AIC")
    summary = {
        "name": name,
        "adf_statistic": result[0],
        "p_value": result[1],
        "n_lags": result[2],
        "n_obs": result[3],
        "critical_values": result[4],
        "is_stationary": bool(result[1] < 0.05),
    }
    return summary


def detect_outliers(returns: pd.Series, n_std: float = 3.0) -> pd.Series:
    """Flag daily returns beyond n_std standard deviations from the mean."""
    mean, std = returns.mean(), returns.std()
    return (returns - mean).abs() > n_std * std


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical (non-parametric) one-day Value at Risk at the given confidence."""
    returns = returns.dropna()
    return -np.percentile(returns, (1 - confidence) * 100)


def sharpe_ratio(
    returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252
) -> float:
    """Annualized Sharpe ratio from a daily returns series."""
    returns = returns.dropna()
    excess = returns - risk_free_rate / periods_per_year
    if excess.std() == 0:
        return np.nan
    return (excess.mean() / excess.std()) * np.sqrt(periods_per_year)
