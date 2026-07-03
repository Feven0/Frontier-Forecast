"""Train/test splitting, ARIMA/SARIMA and LSTM model helpers, and evaluation metrics."""

import numpy as np
import pandas as pd


def chronological_split(
    df: pd.DataFrame, split_date: str, date_col: str = "Date"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame into train/test preserving temporal order.

    Everything strictly before `split_date` goes to train; the rest to test.
    """
    df = df.sort_values(date_col)
    train = df[df[date_col] < split_date].reset_index(drop=True)
    test = df[df[date_col] >= split_date].reset_index(drop=True)
    return train, test


def fit_auto_arima(series: pd.Series, seasonal: bool = False, m: int = 1):
    """Fit an auto_arima model (ARIMA or SARIMA) on a training series."""
    from pmdarima import auto_arima

    model = auto_arima(
        series,
        seasonal=seasonal,
        m=m if seasonal else 1,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        trace=False,
    )
    return model


def create_sequences(series: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) sliding-window sequences for supervised LSTM training."""
    X, y = [], []
    for i in range(window, len(series)):
        X.append(series[i - window : i])
        y.append(series[i])
    return np.array(X), np.array(y)


def build_lstm(window: int, units: int = 50, dropout: float = 0.2):
    """Build a simple stacked-LSTM regressor for next-step price forecasting."""
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.models import Sequential

    model = Sequential(
        [
            Input(shape=(window, 1)),
            LSTM(units, return_sequences=True),
            Dropout(dropout),
            LSTM(units // 2),
            Dropout(dropout),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def mc_dropout_forecast(
    model, seed_sequence: np.ndarray, horizon: int, n_samples: int = 100
) -> np.ndarray:
    """Recursive multi-step forecast with Monte Carlo Dropout uncertainty.

    Runs `n_samples` stochastic forward passes (dropout kept active at inference)
    in parallel as a batch, feeding each path's own prediction back in as the next
    input step. Returns an array of shape (n_samples, horizon) in scaled units.
    """
    import tensorflow as tf

    window = seed_sequence.shape[0]
    batch = np.tile(seed_sequence, (n_samples, 1)).reshape(n_samples, window, 1)
    x = tf.convert_to_tensor(batch.astype("float32"))

    paths = np.zeros((n_samples, horizon), dtype="float32")
    for t in range(horizon):
        preds = model(x, training=True).numpy().flatten()
        paths[:, t] = preds
        next_x = np.concatenate([x.numpy()[:, 1:, :], preds.reshape(n_samples, 1, 1)], axis=1)
        x = tf.convert_to_tensor(next_x.astype("float32"))
    return paths


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute MAE, RMSE, and MAPE for a forecast against ground truth."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}
