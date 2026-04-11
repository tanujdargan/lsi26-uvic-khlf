"""Build a daily feature matrix from the real GA4 CSV.

Features produced (per day):
    dau                - target: active users on day t
    new_users          - new users on day t
    engagement_sec     - average engagement time
    dow_*              - one-hot day of week
    month_*            - one-hot month
    is_weekend         - bool
    day_of_month       - int
    quarter            - int
    week_of_year       - int
    days_since_start   - time index
    lag_1, lag_7, ...  - lag features
    rolling_7_mean     - 7-day rolling average of DAU
    rolling_30_mean    - 30-day rolling average
    rolling_7_std      - short-term volatility
    trend_7            - first difference of 7-day rolling

The feature matrix is written to `ml/artifacts/features.parquet`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from upopolis.io import parse_snapshot

FULL_DATA_PATH = Path("data/full_data.csv")
ARTIFACTS = Path("ml/artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)


def load_daily_frame(path: Path | str | None = None) -> pd.DataFrame:
    """Parse the CSV and join the four daily time-series sections into one frame."""

    path = Path(path) if path else FULL_DATA_PATH
    b = parse_snapshot(path)

    au = b.active_users_daily[["Date", "Active users"]].rename(
        columns={"Active users": "dau"}
    )
    nu = b.new_users_daily[["Date", "New users"]].rename(
        columns={"New users": "new_users"}
    )
    et = b.engagement_time_daily[
        ["Date", "Average engagement time per active user"]
    ].rename(columns={"Average engagement time per active user": "engagement_sec"})
    rev = b.revenue_daily[["Date", "Total revenue"]].rename(
        columns={"Total revenue": "revenue"}
    )

    df = au.merge(nu, on="Date").merge(et, on="Date").merge(rev, on="Date")
    df = df.sort_values("Date").reset_index(drop=True)
    df["dau"] = df["dau"].astype(float)
    df["new_users"] = df["new_users"].astype(float)
    df["engagement_sec"] = df["engagement_sec"].astype(float)
    df["revenue"] = df["revenue"].astype(float)
    return df


def build_features(df: pd.DataFrame, lag_days=(1, 2, 3, 7, 14, 28)) -> pd.DataFrame:
    """Attach lag features and calendar features to the daily frame."""

    out = df.copy()
    out["dow"] = out["Date"].dt.dayofweek
    out["month"] = out["Date"].dt.month
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["day_of_month"] = out["Date"].dt.day
    out["quarter"] = out["Date"].dt.quarter
    out["week_of_year"] = out["Date"].dt.isocalendar().week.astype(int)
    out["days_since_start"] = (out["Date"] - out["Date"].min()).dt.days

    for lag in lag_days:
        out[f"lag_{lag}"] = out["dau"].shift(lag)

    out["rolling_7_mean"] = out["dau"].shift(1).rolling(7).mean()
    out["rolling_30_mean"] = out["dau"].shift(1).rolling(30).mean()
    out["rolling_7_std"] = out["dau"].shift(1).rolling(7).std()
    out["trend_7"] = out["rolling_7_mean"].diff()
    out["rolling_new_7"] = out["new_users"].shift(1).rolling(7).mean()

    # One-hot day of week (for linear models that need it)
    for d in range(7):
        out[f"dow_{d}"] = (out["dow"] == d).astype(int)

    return out


FEATURE_COLS = [
    # lag features
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_28",
    # rolling features
    "rolling_7_mean", "rolling_30_mean", "rolling_7_std", "trend_7", "rolling_new_7",
    # calendar features
    "dow_0", "dow_1", "dow_2", "dow_3", "dow_4", "dow_5", "dow_6",
    "is_weekend", "day_of_month", "quarter", "week_of_year", "month",
    "days_since_start",
]


def make_supervised(
    df: pd.DataFrame,
    log_transform: bool = True,
    tail_days: int | None = 365,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (X, y, date_index) with rows dropped where lag features are NaN.

    Args:
        log_transform: if True, target and lag features are log1p-transformed.
            Compresses the surge peak (352) and cooldown (50) into a similar
            scale so the model learns relative changes rather than absolute
            levels. Inverse transform with np.expm1.
        tail_days: if set, only the last N days of the supervised frame are
            kept. Useful to focus the model on the current regime rather than
            the 2+ years of low-DAU plateau.
    """

    feats = build_features(df)
    feats = feats.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    if log_transform:
        feats = feats.copy()
        log_cols = [c for c in FEATURE_COLS if c.startswith("lag_") or c.startswith("rolling_")]
        for c in log_cols:
            feats[c] = np.log1p(feats[c].clip(lower=0))
        feats["dau"] = np.log1p(feats["dau"].clip(lower=0))

    if tail_days is not None and len(feats) > tail_days:
        feats = feats.iloc[-tail_days:].reset_index(drop=True)

    X = feats[FEATURE_COLS]
    y = feats["dau"]
    dates = feats["Date"]
    return X, y, dates


def inverse_target(y_log: np.ndarray) -> np.ndarray:
    """Undo the log1p target transform."""
    return np.expm1(np.asarray(y_log))


def temporal_split(
    X: pd.DataFrame, y: pd.Series, dates: pd.Series,
    test_days: int = 30, val_days: int = 30,
) -> dict:
    """Temporal train/val/test split with fixed-size tail windows.

    The last `test_days` days are the test set, the `val_days` before
    that are validation, and everything earlier is training. This is
    the realistic business scenario: 'train on history, predict the
    next month'. Much fairer than a percentage split when the series
    has regime changes.
    """

    n = len(X)
    n_test = test_days
    n_val = val_days
    n_train = n - n_val - n_test
    return {
        "X_train": X.iloc[:n_train],
        "y_train": y.iloc[:n_train],
        "dates_train": dates.iloc[:n_train],
        "X_val": X.iloc[n_train : n_train + n_val],
        "y_val": y.iloc[n_train : n_train + n_val],
        "dates_val": dates.iloc[n_train : n_train + n_val],
        "X_test": X.iloc[n_train + n_val :],
        "y_test": y.iloc[n_train + n_val :],
        "dates_test": dates.iloc[n_train + n_val :],
    }


def main() -> None:
    df = load_daily_frame()
    print(f"loaded {len(df)} days from {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"DAU  min {df['dau'].min():.0f}  max {df['dau'].max():.0f}  mean {df['dau'].mean():.1f}")

    feats = build_features(df)
    feats.to_parquet(ARTIFACTS / "features.parquet", index=False)
    print(f"features: {len(feats)} rows x {len(feats.columns)} cols -> {ARTIFACTS / 'features.parquet'}")

    X, y, dates = make_supervised(df)
    split = temporal_split(X, y, dates)
    print(f"train: {len(split['X_train'])}  val: {len(split['X_val'])}  test: {len(split['X_test'])}")


if __name__ == "__main__":
    main()
