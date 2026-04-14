"""Walk-forward backtest for the DAU forecasting models.

Slides a fixed-size test window across the most recent N days. At each
position, models are retrained on everything before the window and asked
to forecast the window. Reports per-horizon error metrics (1-day,
7-day, 14-day, 30-day) so the team can say:

    "Our forecast is accurate to within X users 1 day ahead and Y users
    30 days ahead."

This is the right way to evaluate time-series models. A single held-out
test (the default in ml/forecast.py) measures one specific window. Walk-
forward measures stability across many.

Outputs:
    ml/artifacts/backtest_summary.json
    ml/artifacts/backtest_per_horizon.csv
    ml/artifacts/charts/07_backtest_horizons.png
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style
from .features import (
    FEATURE_COLS, build_features, load_daily_frame, inverse_target,
)

warnings.filterwarnings("ignore")
ARTIFACTS = Path("ml/artifacts")
CHARTS = ARTIFACTS / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)


def _prepare_log(df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature frame with log-transformed lag/rolling features
    and a `dau_log` target column."""

    feats = build_features(df)
    log_cols = [c for c in FEATURE_COLS if c.startswith("lag_") or c.startswith("rolling_")]
    feats = feats.copy()
    for c in log_cols:
        feats[c] = np.log1p(feats[c].clip(lower=0))
    feats["dau_log"] = np.log1p(feats["dau"].clip(lower=0))
    return feats.dropna(subset=FEATURE_COLS).reset_index(drop=True)


def walk_forward_ridge(
    feats: pd.DataFrame,
    test_start_idx: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Train Ridge on feats[:test_start_idx], predict feats[test_start_idx:+horizon].

    Returns (y_true_raw, y_pred_raw).
    """

    train = feats.iloc[:test_start_idx]
    test = feats.iloc[test_start_idx : test_start_idx + horizon]
    if len(test) == 0:
        return np.array([]), np.array([])

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])
    pipe.fit(train[FEATURE_COLS], train["dau_log"])
    pred_log = pipe.predict(test[FEATURE_COLS])
    return test["dau"].values, np.expm1(pred_log)


def walk_forward_persistence(
    feats: pd.DataFrame, test_start_idx: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Persistence baseline: predict tomorrow = today (using lag_1)."""

    test = feats.iloc[test_start_idx : test_start_idx + horizon]
    if len(test) == 0:
        return np.array([]), np.array([])
    return test["dau"].values, np.expm1(test["lag_1"].values)


def walk_forward_holt_winters(
    df_raw: pd.DataFrame, test_start_idx: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Refit Holt-Winters on raw DAU history and forecast horizon days."""

    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    train_raw = df_raw["dau"].iloc[:test_start_idx].clip(lower=0.5)
    test_raw = df_raw["dau"].iloc[test_start_idx : test_start_idx + horizon]
    if len(test_raw) == 0 or len(train_raw) < 30:
        return np.array([]), np.array([])

    model = ExponentialSmoothing(
        train_raw.values,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        initialization_method="heuristic",
    ).fit()
    preds = np.clip(model.forecast(steps=len(test_raw)), 0, None)
    return test_raw.values, preds


def main() -> None:
    apply_style()
    df = load_daily_frame()
    feats = _prepare_log(df)

    n = len(feats)

    # Walk-forward parameters:
    # - we evaluate the last 180 days (~6 months)
    # - test window = 30 days
    # - step = 7 days (so we get ~26 evaluations)
    # At each step we retrain models from scratch on everything before
    # the test window starts.
    eval_window_days = 180
    test_horizon = 30
    step = 7

    eval_start = max(60, n - eval_window_days - test_horizon)
    starts = list(range(eval_start, n - test_horizon, step))
    print(f"walk-forward backtest: {len(starts)} positions")
    print(f"  eval window:  {feats['Date'].iloc[eval_start].date()} → {feats['Date'].iloc[-1].date()}")
    print(f"  test horizon: {test_horizon} days")
    print(f"  step:         {step} days")
    print()

    rows = []
    for i, t0 in enumerate(starts):
        for model_name, fn in [
            ("persistence", walk_forward_persistence),
            ("ridge",       walk_forward_ridge),
            ("holt_winters", walk_forward_holt_winters),
        ]:
            try:
                if model_name == "holt_winters":
                    y_true, y_pred = fn(df, t0, test_horizon)
                else:
                    y_true, y_pred = fn(feats, t0, test_horizon)
            except Exception as exc:
                continue
            for h in range(min(test_horizon, len(y_true))):
                rows.append({
                    "fold": i,
                    "test_start_date": feats["Date"].iloc[t0].strftime("%Y-%m-%d") if model_name != "holt_winters" else df["Date"].iloc[t0].strftime("%Y-%m-%d"),
                    "model": model_name,
                    "horizon_day": h + 1,
                    "actual": float(y_true[h]),
                    "predicted": float(y_pred[h]),
                    "abs_error": float(abs(y_true[h] - y_pred[h])),
                    "sq_error": float((y_true[h] - y_pred[h]) ** 2),
                })
        if (i + 1) % 10 == 0:
            print(f"  fold {i+1}/{len(starts)}")

    bt = pd.DataFrame(rows)
    bt.to_csv(ARTIFACTS / "backtest_per_horizon.csv", index=False)

    # ---- Per-model, per-horizon-bucket summary ----
    horizon_buckets = [(1, 1, "1d"), (1, 7, "1-7d"), (8, 14, "8-14d"), (15, 30, "15-30d")]
    summary_rows = []
    for model_name in bt["model"].unique():
        for lo, hi, label in horizon_buckets:
            sub = bt[(bt["model"] == model_name) & (bt["horizon_day"].between(lo, hi))]
            if sub.empty:
                continue
            mae = float(sub["abs_error"].mean())
            rmse = float(np.sqrt(sub["sq_error"].mean()))
            n_obs = int(len(sub))
            summary_rows.append({
                "model": model_name,
                "horizon": label,
                "n_observations": n_obs,
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
            })
    summary_df = pd.DataFrame(summary_rows)
    print()
    print("walk-forward backtest summary:")
    print(summary_df.to_string(index=False))

    # ---- Save artifacts ----
    summary_dict = {
        "n_folds": len(starts),
        "eval_window_days": eval_window_days,
        "test_horizon": test_horizon,
        "step": step,
        "eval_start": feats["Date"].iloc[eval_start].strftime("%Y-%m-%d"),
        "eval_end": feats["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "per_model_per_horizon": summary_rows,
    }
    (ARTIFACTS / "backtest_summary.json").write_text(json.dumps(summary_dict, indent=2))

    # ---- Chart: MAE per horizon bucket per model ----
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.25
    models = list(bt["model"].unique())
    horizons = [b[2] for b in horizon_buckets]
    x = np.arange(len(horizons))
    colors = {
        "persistence":  UPOPOLIS_PALETTE["warn"],
        "ridge":        UPOPOLIS_PALETTE["terra"],
        "holt_winters": UPOPOLIS_PALETTE["info"],
    }
    for i, m in enumerate(models):
        vals = [
            next(
                (s["mae"] for s in summary_rows if s["model"] == m and s["horizon"] == h),
                0,
            )
            for h in horizons
        ]
        ax.bar(x + i * width - width, vals, width, label=m, color=colors.get(m, "#888"))
        for j, v in enumerate(vals):
            ax.text(x[j] + i * width - width, v + 0.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(horizons)
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Mean absolute error (users / day)")
    ax.set_title(f"Walk-forward backtest: average error per horizon ({len(starts)} folds × 30-day windows)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS / "07_backtest_horizons.png")
    plt.close(fig)

    print(f"\nartifacts:")
    print(f"  {ARTIFACTS / 'backtest_summary.json'}")
    print(f"  {ARTIFACTS / 'backtest_per_horizon.csv'}")
    print(f"  {CHARTS / '07_backtest_horizons.png'}")


if __name__ == "__main__":
    main()
