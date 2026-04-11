"""Train and evaluate DAU forecasting models on the real 1,048-day data.

Models:
    1. SeasonalNaive       — predict day = mean of same weekday in last 4 weeks
    2. Ridge               — linear regression with L2 regularization
    3. RandomForest        — 200 trees
    4. GradientBoosting    — sklearn HistGradientBoostingRegressor (fast)
    5. SARIMAX             — statsmodels seasonal ARIMA, order (1,1,1)(1,1,0,7)

Evaluation protocol:
    - Strict temporal split (no leakage): 70% train / 15% val / 15% test
    - Train on train, tune hyperparameters on val (if any), report final
      metrics on test
    - Metrics: MAE, RMSE, MAPE, R²

Saved artifacts (ml/artifacts/):
    forecast_models/<name>.joblib  - trained sklearn models
    forecast_metrics.json          - per-model test metrics
    forecast_predictions.csv       - actual vs predicted on test set for every model
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import (
    FEATURE_COLS, load_daily_frame, make_supervised, temporal_split,
    inverse_target,
)

warnings.filterwarnings("ignore")

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "forecast_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true > 1e-6
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "mape_pct": round(mape(y_true, y_pred), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 3),
    }


def seasonal_naive(train_y, train_dates, target_dates, horizon_lookback: int = 4) -> np.ndarray:
    """For each target date, predict the mean of DAU on the same weekday
    across the last `horizon_lookback` weeks of training data."""

    df = pd.DataFrame({"date": train_dates, "dau": train_y})
    df["dow"] = pd.to_datetime(df["date"]).dt.dayofweek
    # Rolling mean of the last N same-weekday values
    df = df.sort_values("date")
    preds = []
    for t in target_dates:
        dow = pd.Timestamp(t).dayofweek
        recent = df[df["dow"] == dow].tail(horizon_lookback)
        preds.append(float(recent["dau"].mean()) if len(recent) else float(df["dau"].mean()))
    return np.array(preds)


def train_sarimax(y_train: pd.Series):
    """Fit a SARIMAX(1,1,1)(1,1,0,7) model on the daily series."""

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    model = SARIMAX(
        y_train.values,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 0, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def main() -> None:
    df = load_daily_frame()
    X, y, dates = make_supervised(df, log_transform=True, tail_days=365)
    split = temporal_split(X, y, dates, test_days=30, val_days=30)

    # y is log-transformed; convert back for metrics reporting
    y_test_actual = inverse_target(split["y_test"].values)

    results = {}
    predictions = {"date": list(split["dates_test"].dt.strftime("%Y-%m-%d"))}
    predictions["actual"] = list(y_test_actual)

    # Helper: invert log predictions back to raw DAU for metric reporting
    def _inv(preds):
        return inverse_target(np.asarray(preds))

    # ---- 0. Persistence baseline (DAU[t] = DAU[t-1]) ----
    # This is the simplest possible forecaster. Any real model should beat it.
    # It uses the actual lag_1 feature, which after log-inverse is yesterday's DAU.
    print("0. persistence baseline (yesterday = today)...")
    lag1_log = split["X_test"]["lag_1"].values
    persistence_preds = np.expm1(lag1_log)
    results["persistence"] = evaluate(y_test_actual, persistence_preds)
    predictions["persistence"] = list(persistence_preds)

    # ---- 1. Seasonal naive (operates on raw DAU, not log) ----
    print("1. seasonal-naive baseline...")
    # Use raw (non-log) values for seasonal naive
    train_y_raw = inverse_target(split["y_train"].values)
    preds_raw = seasonal_naive(
        train_y_raw, split["dates_train"], split["dates_test"], horizon_lookback=4
    )
    results["seasonal_naive"] = evaluate(y_test_actual, preds_raw)
    predictions["seasonal_naive"] = list(preds_raw)

    # ---- 2. Ridge ----
    print("2. Ridge regression...")
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])
    ridge.fit(split["X_train"], split["y_train"])
    preds = _inv(ridge.predict(split["X_test"]))
    results["ridge"] = evaluate(y_test_actual, preds)
    predictions["ridge"] = list(preds)
    joblib.dump(ridge, MODEL_DIR / "ridge.joblib")

    # ---- 3. Random Forest ----
    print("3. Random Forest (200 trees)...")
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(split["X_train"], split["y_train"])
    preds = _inv(rf.predict(split["X_test"]))
    results["random_forest"] = evaluate(y_test_actual, preds)
    predictions["random_forest"] = list(preds)
    joblib.dump(rf, MODEL_DIR / "random_forest.joblib")

    # ---- 4. Gradient Boosting ----
    print("4. HistGradientBoostingRegressor...")
    gb = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_depth=6,
        l2_regularization=0.1,
        random_state=42,
    )
    gb.fit(split["X_train"], split["y_train"])
    preds = _inv(gb.predict(split["X_test"]))
    results["gradient_boosting"] = evaluate(y_test_actual, preds)
    predictions["gradient_boosting"] = list(preds)
    joblib.dump(gb, MODEL_DIR / "gradient_boosting.joblib")

    # ---- 5. Holt-Winters (Exponential Smoothing) ----
    print("5. Holt-Winters Exponential Smoothing...")
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    # Fit on the raw daily series (last 365 days, matching feature window)
    raw_series = df.tail(365).reset_index(drop=True)
    n_test = len(split["y_test"])
    n_train_raw = len(raw_series) - n_test
    train_raw = raw_series["dau"].iloc[:n_train_raw].clip(lower=0.5)
    test_raw = raw_series["dau"].iloc[n_train_raw:]
    hw_fit = ExponentialSmoothing(
        train_raw.values,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        initialization_method="heuristic",
    ).fit()
    hw_preds = hw_fit.forecast(steps=n_test)
    hw_preds = np.clip(hw_preds, 0, None)
    results["holt_winters"] = evaluate(test_raw.values, hw_preds)
    predictions["holt_winters"] = list(hw_preds)
    joblib.dump(hw_fit, MODEL_DIR / "holt_winters.joblib")

    # ---- Summary ----
    best = min(results.items(), key=lambda kv: kv[1]["rmse"])
    print()
    print("=" * 50)
    print(f"{'model':22s} {'MAE':>8s} {'RMSE':>8s} {'MAPE%':>8s} {'R²':>8s}")
    print("-" * 50)
    for name, m in results.items():
        marker = " ← best" if name == best[0] else ""
        print(f"{name:22s} {m['mae']:>8.2f} {m['rmse']:>8.2f} {m['mape_pct']:>8.2f} {m['r2']:>8.3f}{marker}")
    print(f"\nbest by RMSE: {best[0]}")

    (ARTIFACTS / "forecast_metrics.json").write_text(
        json.dumps({
            "models": results,
            "best_by_rmse": best[0],
            "train_days": int(len(split["X_train"])),
            "val_days": int(len(split["X_val"])),
            "test_days": int(len(split["X_test"])),
            "train_start": str(split["dates_train"].iloc[0].date()),
            "train_end": str(split["dates_train"].iloc[-1].date()),
            "test_start": str(split["dates_test"].iloc[0].date()),
            "test_end": str(split["dates_test"].iloc[-1].date()),
        }, indent=2)
    )

    pd.DataFrame(predictions).to_csv(ARTIFACTS / "forecast_predictions.csv", index=False)
    print(f"\nmodels:      {MODEL_DIR}/")
    print(f"metrics:     {ARTIFACTS / 'forecast_metrics.json'}")
    print(f"predictions: {ARTIFACTS / 'forecast_predictions.csv'}")


if __name__ == "__main__":
    main()
