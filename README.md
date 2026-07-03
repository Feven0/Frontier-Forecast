# Frontier Forecast

Time series forecasting and Modern Portfolio Theory applied to a three-asset portfolio —
**TSLA**, **BND**, and **SPY** — covering January 2015 through June 2026. The project takes a
forecast for one high-volatility growth asset, combines it with the historical behavior of a
bond and a broad-market ETF, and turns the result into a concrete portfolio recommendation that
is then validated against a passive benchmark.

## Overview

The analysis proceeds in five stages, each implemented as a notebook that reads from and writes
to a shared `data/processed/` directory:

1. **Data exploration** — acquisition, cleaning, and exploratory analysis of daily prices for the
   three assets, including a stationarity test and baseline risk metrics.
2. **Forecasting models** — an ARIMA/SARIMA model and an LSTM network are trained on TSLA prices
   and compared on a held-out test period.
3. **Future forecast** — the stronger model is used to project TSLA's price twelve months
   forward, with a confidence interval that reflects how forecast reliability degrades over the
   horizon.
4. **Portfolio optimization** — the TSLA forecast, combined with BND and SPY's historical return
   behavior, defines the Efficient Frontier; an optimal allocation is selected from it.
5. **Strategy backtesting** — the recommended allocation is simulated over the trailing twelve
   months and compared against a static 60% SPY / 40% BND benchmark.

See `notebooks/README.md` for a per-notebook breakdown.

## Data

| Asset | Ticker | Role |
|---|---|---|
| Tesla | TSLA | High-growth, high-volatility equity |
| Vanguard Total Bond Market ETF | BND | Low-risk stability and income |
| S&P 500 ETF | SPY | Diversified, moderate-risk market exposure |

Daily OHLCV data is sourced from Yahoo Finance via the `yfinance` library and cached locally in
`data/raw/` on first fetch.

## Repository structure

```
portfolio-optimization/
├── notebooks/              analysis notebooks, run in numeric order
├── src/                     shared, tested pipeline code imported by the notebooks
│   ├── data_loader.py       data acquisition and caching
│   ├── analysis.py          cleaning, returns, stationarity testing, risk metrics
│   ├── modeling.py          train/test splitting, ARIMA and LSTM model helpers, evaluation
│   ├── portfolio.py         expected returns, covariance, Efficient Frontier support
│   └── backtest.py          cumulative returns, drawdown, strategy simulation
├── tests/                   unit tests for src/
├── data/
│   ├── raw/                 cached per-ticker price data (not tracked in git)
│   └── processed/           combined dataset, intermediate results, generated figures (not tracked in git)
├── .github/workflows/       continuous integration (runs the test suite on push/PR)
└── requirements.txt
```

## Key findings

- **Model selection:** an LSTM (60-day input window, two stacked recurrent layers) outperforms an
  ARIMA(3,1,2) model on the test period by a wide margin — 4.1% MAPE versus 17.3% — because
  ARIMA's forecast reverts to a flat long-run drift over a multi-month horizon, while the LSTM's
  one-step evaluation continues to track the true series.
- **Forecast uncertainty:** an initial attempt to quantify long-horizon LSTM uncertainty with
  Monte Carlo Dropout produced a result that compounded unrealistically across the recursive
  forecast. This is documented in the future forecast notebook alongside the fix — a
  deterministic point forecast paired with a confidence interval derived from the model's
  measured one-step error, which behaves sensibly across the full horizon.
- **Recommended allocation:** the Maximum Sharpe Ratio portfolio allocates approximately 17% to
  TSLA, 61% to BND, and 22% to SPY, for an expected annual return of 14.3% at 12.6% volatility
  (Sharpe ratio 1.13).
- **Backtest:** over the trailing twelve months, the recommended allocation, rebalanced monthly,
  returned 12.9% (Sharpe ratio 1.22), against 14.3% (Sharpe ratio 1.67) for the static 60/40
  benchmark. The benchmark outperformed on a risk-adjusted basis over this particular window; the
  backtesting notebook discusses why a single twelve-month window is not sufficient to draw a
  general conclusion.

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

Launch Jupyter and run the notebooks in `notebooks/` in numeric order:

```bash
jupyter notebook notebooks/
```

## Testing

```bash
pytest tests/
```

Continuous integration runs the same suite automatically on every push and pull request
(`.github/workflows/unittests.yml`).

## Limitations

- The forecasting models are trained on a single asset's price history; they do not incorporate
  fundamentals, news, or macroeconomic indicators.
- The backtest covers one twelve-month window without transaction costs or slippage, and is
  intended as an initial validation rather than a production trading evaluation.
- A three-asset universe illustrates Modern Portfolio Theory mechanics; it is not a diversified,
  production-grade allocation.
