# Notebooks

Run in order; each stage builds on artifacts produced by the previous one (cached CSVs in
`../data/processed/`), so earlier notebooks do not need to be re-run to work on a later one.

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | Fetches TSLA, BND, and SPY from yfinance; cleans and validates the data; explores price, return, and volatility patterns; tests for stationarity; computes VaR and Sharpe ratio. |
| `02_forecasting_models.ipynb` | Trains and compares an ARIMA/SARIMA model and an LSTM network on a chronological train/test split of TSLA prices. |
| `03_future_forecast.ipynb` | Projects TSLA prices twelve months forward using the better-performing model, with a confidence interval, and translates the result into an expected return. |
| `04_portfolio_optimization.ipynb` | Combines the TSLA forecast with historical BND/SPY returns to derive the Efficient Frontier and recommend an allocation. |
| `05_strategy_backtesting.ipynb` | Simulates the recommended allocation over the trailing twelve months and compares it against a static 60/40 SPY/BND benchmark. |

All notebooks import shared logic from `../src/` (`data_loader.py`, `analysis.py`, `modeling.py`,
`portfolio.py`, `backtest.py`) rather than duplicating pipeline code inline.
