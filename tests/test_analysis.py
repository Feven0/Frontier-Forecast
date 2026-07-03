import numpy as np
import pandas as pd

from src.analysis import (
    adf_test,
    add_returns,
    clean_prices,
    detect_outliers,
    historical_var,
    sharpe_ratio,
)


def _sample_df():
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    rng = np.random.default_rng(0)
    frames = []
    for ticker in ["AAA", "BBB"]:
        prices = 100 + np.cumsum(rng.normal(0, 1, size=len(dates)))
        frames.append(
            pd.DataFrame(
                {
                    "Date": dates,
                    "Ticker": ticker,
                    "Open": prices,
                    "High": prices + 1,
                    "Low": prices - 1,
                    "Close": prices,
                    "Adj Close": prices,
                    "Volume": rng.integers(1000, 5000, size=len(dates)),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_clean_prices_no_missing():
    df = _sample_df()
    cleaned = clean_prices(df)
    assert cleaned.isna().sum().sum() == 0
    assert set(cleaned["Ticker"].unique()) == {"AAA", "BBB"}


def test_add_returns_columns_present():
    df = add_returns(clean_prices(_sample_df()))
    for col in ["Daily Return", "Log Return", "Rolling Mean 30D", "Rolling Vol 30D"]:
        assert col in df.columns


def test_adf_test_returns_expected_keys():
    series = pd.Series(np.random.default_rng(1).normal(0, 1, 200))
    result = adf_test(series, "test")
    assert set(result) == {
        "name",
        "adf_statistic",
        "p_value",
        "n_lags",
        "n_obs",
        "critical_values",
        "is_stationary",
    }
    assert result["is_stationary"] is True


def test_detect_outliers_flags_extreme_values():
    series = pd.Series([0.01, -0.01, 0.02, -0.02, 0.5, -0.5])
    flags = detect_outliers(series, n_std=1.0)
    assert flags.iloc[4] and flags.iloc[5]


def test_historical_var_positive_for_typical_returns():
    returns = pd.Series(np.random.default_rng(2).normal(0, 0.02, 1000))
    var95 = historical_var(returns, 0.95)
    assert var95 > 0


def test_sharpe_ratio_finite():
    returns = pd.Series(np.random.default_rng(3).normal(0.001, 0.02, 500))
    ratio = sharpe_ratio(returns)
    assert np.isfinite(ratio)
