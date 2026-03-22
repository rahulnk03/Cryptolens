"""
crypto_predictor/model.py
-------------------------
LSTM model for cryptocurrency price trend prediction.
Compatible with VS Code / local Python environment.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
#  CONFIG  (change these to experiment)
# ─────────────────────────────────────────────
DEFAULT_TICKER   = "BTC-USD"   # BTC-USD, ETH-USD, SOL-USD, BNB-USD …
DEFAULT_START    = "2022-01-01"
DEFAULT_END      = "2024-12-31"
LOOKBACK         = 60          # Days of history used to predict one step
EPOCHS           = 30
BATCH_SIZE       = 32
TRAIN_SPLIT      = 0.80        # 80% train / 20% test
FORECAST_DAYS    = 7           # Days to predict into the future


# ─────────────────────────────────────────────
#  1. DATA
# ─────────────────────────────────────────────
def fetch_data(ticker: str = DEFAULT_TICKER,
               start: str  = DEFAULT_START,
               end: str    = DEFAULT_END) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance and return Close prices."""
    print(f"[data]  Downloading {ticker} from {start} to {end} …")
    df = yf.download(ticker, start=start, end=end, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")

    # Fix for newer yfinance versions that return MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Close"]].copy()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna()
    df = df.ffill()

    print(f"[data]  {len(df)} rows loaded  "
          f"({df.index[0].date()} → {df.index[-1].date()})")
    return df

# ─────────────────────────────────────────────
#  2. PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame, lookback: int = LOOKBACK):
    """
    Scale prices to [0, 1] and build (X, y) sequence arrays.

    Returns
    -------
    X_train, X_test : np.ndarray  shape (samples, lookback, 1)
    y_train, y_test : np.ndarray  shape (samples,)
    scaler          : fitted MinMaxScaler  (needed to invert predictions)
    split_idx       : int  (index where test data starts in the original df)
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(df[["Close"]])

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)

    split = int(len(X) * TRAIN_SPLIT)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # LSTM expects shape: (samples, timesteps, features)
    X_train = X_train.reshape(-1, lookback, 1)
    X_test  = X_test.reshape(-1, lookback, 1)

    print(f"[prep]  train={X_train.shape[0]}  test={X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, scaler, split


# ─────────────────────────────────────────────
#  3. MODEL ARCHITECTURE
# ─────────────────────────────────────────────
def build_model(lookback: int = LOOKBACK) -> Sequential:
    """Stacked LSTM with dropout regularisation."""
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    print("[model] Architecture built.")
    return model


# ─────────────────────────────────────────────
#  4. TRAINING
# ─────────────────────────────────────────────
def train(model: Sequential,
          X_train, y_train,
          epochs: int = EPOCHS,
          batch_size: int = BATCH_SIZE):
    """Train the model with early stopping."""
    early_stop = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    print(f"[train] Starting training  (epochs={epochs}, batch={batch_size}) …")
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1,
    )
    print("[train] Done.")
    return history


# ─────────────────────────────────────────────
#  5. EVALUATION
# ─────────────────────────────────────────────
def evaluate(model, X_test, y_test, scaler):
    """Return predicted vs actual prices (USD) + error metrics."""
    pred_scaled   = model.predict(X_test, verbose=0)
    pred_prices   = scaler.inverse_transform(pred_scaled)
    actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))

    mae  = mean_absolute_error(actual_prices, pred_prices)
    rmse = np.sqrt(mean_squared_error(actual_prices, pred_prices))
    mape = np.mean(np.abs((actual_prices - pred_prices) / actual_prices)) * 100

    metrics = {"mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 2)}
    print(f"[eval]  MAE=${mae:,.0f}  RMSE=${rmse:,.0f}  MAPE={mape:.1f}%")
    return actual_prices.flatten(), pred_prices.flatten(), metrics


# ─────────────────────────────────────────────
#  6. FORECAST
# ─────────────────────────────────────────────
def forecast(model, df: pd.DataFrame, scaler, days: int = FORECAST_DAYS):
    """
    Autoregressively predict `days` steps beyond the last known date.
    Each predicted value is fed back into the sequence window.
    """
    scaled         = scaler.transform(df[["Close"]])
    last_sequence  = scaled[-LOOKBACK:].copy()
    future_scaled  = []

    for _ in range(days):
        inp = last_sequence[-LOOKBACK:].reshape(1, LOOKBACK, 1)
        nxt = model.predict(inp, verbose=0)[0, 0]
        future_scaled.append(nxt)
        last_sequence = np.append(last_sequence, [[nxt]], axis=0)

    future_prices = scaler.inverse_transform(
        np.array(future_scaled).reshape(-1, 1)
    ).flatten()

    last_date    = df.index[-1]
    future_dates = pd.date_range(
        last_date + pd.Timedelta(days=1), periods=days, freq="B"
    )

    result = [
        {"date": d.strftime("%Y-%m-%d"), "price": round(float(p), 2)}
        for d, p in zip(future_dates, future_prices)
    ]
    print(f"[forecast] {days}-day predictions generated.")
    return result


# ─────────────────────────────────────────────
#  QUICK TEST  (run this file directly to smoke-test)
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df                                           = fetch_data()
    X_train, X_test, y_train, y_test, scaler, _ = preprocess(df)
    model                                        = build_model()
    train(model, X_train, y_train)
    actual, predicted, metrics                   = evaluate(model, X_test, y_test, scaler)
    future                                       = forecast(model, df, scaler)

    print("\n=== 7-Day Forecast ===")
    for item in future:
        print(f"  {item['date']}  ${item['price']:>12,.2f}")
