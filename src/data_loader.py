"""Fetch and cache historical price data for the portfolio's assets via yfinance."""

from pathlib import Path

import pandas as pd
import yfinance as yf

TICKERS = ["TSLA", "BND", "SPY"]
START_DATE = "2015-01-01"
END_DATE = "2026-06-30"

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def fetch_asset_data(
    tickers: list[str] = TICKERS,
    start: str = START_DATE,
    end: str = END_DATE,
    cache: bool = True,
) -> pd.DataFrame:
    """Download OHLCV data for each ticker and return a single tidy DataFrame
    with columns [Date, Ticker, Open, High, Low, Close, Adj Close, Volume].
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for ticker in tickers:
        cache_path = RAW_DIR / f"{ticker}.csv"
        if cache and cache_path.exists():
            df = pd.read_csv(cache_path, parse_dates=["Date"])
        else:
            raw = yf.download(
                ticker, start=start, end=end, auto_adjust=False, progress=False
            )
            if raw.empty:
                raise ValueError(f"No data returned for {ticker}")
            raw.columns = raw.columns.get_level_values(0)
            df = raw.reset_index()
            df.to_csv(cache_path, index=False)
        df["Ticker"] = ticker
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[
        ["Date", "Ticker", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    ].sort_values(["Ticker", "Date"])
    return combined.reset_index(drop=True)


def save_processed(df: pd.DataFrame, name: str = "combined_prices.csv") -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / name
    df.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    data = fetch_asset_data(cache=False)
    path = save_processed(data)
    print(f"Saved {len(data)} rows to {path}")
