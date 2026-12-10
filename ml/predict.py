"""Generate a 90-day DAU forecast with prediction intervals.

Uses two complementary approaches:

1. Holt-Winters Exponential Smoothing — direct multi-step forecast with
   its built-in prediction interval via simulation.
2. Ridge regression — iterative one-step-ahead: each day's prediction
   becomes next day's lag_1 input. Prediction intervals are estimated
   by bootstrapping residuals from the validation period.

Both forecasts are saved and the dashboard shows both side-by-side.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

from .features import (
    FEATURE_COLS, load_daily_frame, make_supervised, temporal_split,
    build_features, inverse_target,
)

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "forecast_models"


def holt_winters_forecast(
    raw_series: pd.Series, steps: int = 90, alpha: float = 0.1
) -> pd.DataFrame:
    """Direct H-W forecast with simulated prediction intervals."""

    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    model = ExponentialSmoothing(
        raw_series.clip(lower=0.5).values,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        initialization_method="heuristic",
    ).fit()

    point = np.clip(model.forecast(steps=steps), 0, None)

    # Simulate 500 sample paths to get prediction intervals
    sims = []
    for seed in range(500):
        sim = model.simulate(nsimulations=steps, anchor="end", repetitions=1, random_state=seed)
        sims.append(np.clip(sim, 0, None).ravel())
    sims = np.array(sims)

    lo80 = np.percentile(sims, 10, axis=0)
    hi80 = np.percentile(sims, 90, axis=0)
    lo95 = np.percentile(sims, 2.5, axis=0)
    hi95 = np.percentile(sims, 97.5, axis=0)

    return pd.DataFrame({
        "point": point,
        "lo80": np.clip(lo80, 0, None),
        "hi80": hi80,
        "lo95": np.clip(lo95, 0, None),
        "hi95": hi95,
    })


def ridge_iterative_forecast(
    df_full: pd.DataFrame, ridge_model, steps: int = 90
) -> pd.DataFrame:
    """Iterative one-step-ahead forecasting with the trained Ridge model.

    Builds a running buffer of log-transformed DAU. At each step we
    compute the feature row for the next day using the buffer as lag
    source, feed it through the model, and append the prediction to the
    buffer.
    """

    # Start from the most recent 60 days so we can compute lag_28, rolling_30, etc.
    history = df_full.tail(60).copy().reset_index(drop=True)
    origin = df_full["Date"].min()  # keep days_since_start on the training scale
    # Future days have no observed new users; carry the recent new-user share
    # forward instead of leaving NaN (which fillna(0) turned into "0 new users").
    recent = df_full.tail(28)
    new_share = float(recent["new_users"].sum() / max(recent["dau"].sum(), 1))
    # We need to iteratively extend history with predicted DAU
    last_date = history["Date"].max()
    all_preds_log: list[float] = []
    future_dates: list[pd.Timestamp] = []

    # Residuals from recent in-sample fit for bootstrap CI
    # Use the last 60 days of log-residuals
    X, y, _ = make_supervised(df_full, log_transform=True, tail_days=365)
    in_sample_pred = ridge_model.predict(X)
    residuals = y.values - in_sample_pred
    residuals = residuals[-180:]  # last 180 days of residuals

    # For CI: generate 200 sample paths with random residuals
    n_paths = 200
    paths = np.zeros((n_paths, steps))

    rng = np.random.default_rng(42)
    for path_idx in range(n_paths):
        path_history = history.copy()
        for step in range(steps):
            next_date = last_date + pd.Timedelta(days=step + 1)
            # Build a single-row frame by appending a placeholder day
            tmp_row = path_history.iloc[-1].copy()
            tmp_row["Date"] = next_date
            tmp_row["dau"] = np.nan
            tmp_row["new_users"] = np.nan
            tmp_row["engagement_sec"] = np.nan
            tmp_row["revenue"] = 0.0
            extended = pd.concat(
                [path_history, pd.DataFrame([tmp_row])], ignore_index=True
            )
            feats = build_features(extended, origin=origin)
            # Fill NaN dau so log works
            feats["dau"] = feats["dau"].fillna(0)
            # Log-transform the lag/rolling features (matches training)
            log_cols = [
                c for c in FEATURE_COLS if c.startswith("lag_") or c.startswith("rolling_")
            ]
            for c in log_cols:
                feats[c] = np.log1p(feats[c].clip(lower=0))
            X_row = feats[FEATURE_COLS].iloc[[-1]]
            if X_row.isna().any(axis=None):
                X_row = X_row.fillna(0)
            pred_log = ridge_model.predict(X_row)[0]
            # Add bootstrapped residual for this path
            pred_log_noised = pred_log + rng.choice(residuals)
            pred_raw = float(np.expm1(max(pred_log_noised, 0)))
            paths[path_idx, step] = pred_raw
            # Append to this path's history so lag features reflect predictions
            new_row = tmp_row.copy()
            new_row["dau"] = pred_raw
            new_row["new_users"] = pred_raw * new_share
            path_history = pd.concat(
                [path_history, pd.DataFrame([new_row])], ignore_index=True
            )
            if path_idx == 0:
                future_dates.append(next_date)

    # Median path: the mean of exp(log + residual) is dragged up by a few
    # large positive residuals (e.g. the Aug 2026 burst).
    point = np.median(paths, axis=0)
    lo80 = np.percentile(paths, 10, axis=0)
    hi80 = np.percentile(paths, 90, axis=0)
    lo95 = np.percentile(paths, 2.5, axis=0)
    hi95 = np.percentile(paths, 97.5, axis=0)

    return pd.DataFrame({
        "date": future_dates,
        "point": np.clip(point, 0, None),
        "lo80": np.clip(lo80, 0, None),
        "hi80": hi80,
        "lo95": np.clip(lo95, 0, None),
        "hi95": hi95,
    })


def main() -> None:
    df = load_daily_frame()
    print(f"loaded {len(df)} days, last = {df['Date'].max().date()}")

    # Load trained ridge
    ridge = joblib.load(MODEL_DIR / "ridge.joblib")

    # ---- Ridge iterative forecast ----
    print("generating 90-day Ridge iterative forecast (200 paths)...")
    ridge_fc = ridge_iterative_forecast(df, ridge, steps=90)
    print(f"  ridge mean forecast: first day = {ridge_fc['point'].iloc[0]:.1f}, last day = {ridge_fc['point'].iloc[-1]:.1f}")
    ridge_fc["model"] = "ridge"
    ridge_fc.to_csv(ARTIFACTS / "forecast_ridge_90d.csv", index=False)

    # ---- Holt-Winters direct forecast ----
    print("generating 90-day Holt-Winters forecast (500 simulations)...")
    hw_series = df.tail(365)["dau"].reset_index(drop=True)
    hw_fc = holt_winters_forecast(hw_series, steps=90)
    last_date = df["Date"].max()
    hw_fc.insert(0, "date", [last_date + pd.Timedelta(days=i + 1) for i in range(90)])
    hw_fc["model"] = "holt_winters"
    print(f"  HW mean forecast: first day = {hw_fc['point'].iloc[0]:.1f}, last day = {hw_fc['point'].iloc[-1]:.1f}")
    hw_fc.to_csv(ARTIFACTS / "forecast_hw_90d.csv", index=False)

    # ---- Summary stats ----
    summary = {
        "forecast_start": (df["Date"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        "forecast_end": (df["Date"].max() + pd.Timedelta(days=90)).strftime("%Y-%m-%d"),
        "days": 90,
        "history_last_day": df["Date"].max().strftime("%Y-%m-%d"),
        "history_last_dau": int(df["dau"].iloc[-1]),
        "ridge": {
            "day_1": round(float(ridge_fc["point"].iloc[0]), 1),
            "day_30": round(float(ridge_fc["point"].iloc[29]), 1),
            "day_90": round(float(ridge_fc["point"].iloc[89]), 1),
            "mean": round(float(ridge_fc["point"].mean()), 1),
            "total_users": int(ridge_fc["point"].sum()),
        },
        "holt_winters": {
            "day_1": round(float(hw_fc["point"].iloc[0]), 1),
            "day_30": round(float(hw_fc["point"].iloc[29]), 1),
            "day_90": round(float(hw_fc["point"].iloc[89]), 1),
            "mean": round(float(hw_fc["point"].mean()), 1),
            "total_users": int(hw_fc["point"].sum()),
        },
    }
    (ARTIFACTS / "forecast_90d_summary.json").write_text(json.dumps(summary, indent=2))
    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
