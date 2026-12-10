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

from upopolis.io import parse_ga4_export

FULL_DATA_PATH = Path("data/full_data.csv")
ARTIFACTS = Path("ml/artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Calendar feature helpers
# ---------------------------------------------------------------------------
def _build_holiday_set(years: list[int]) -> set[pd.Timestamp]:
    """Return a set of Canadian (federal + Ontario) holiday dates for the
    given years, plus a few US dates that often spike traffic on a
    cross-border platform."""

    try:
        import holidays as hdays
    except ImportError:
        return set()

    ca = hdays.country_holidays("CA", subdiv="ON", years=years)
    us = hdays.country_holidays("US", years=years)
    out = set()
    for d in list(ca.keys()) + list(us.keys()):
        out.add(pd.Timestamp(d))
    return out


def _is_school_year(d: pd.Timestamp) -> int:
    """North American school year roughly = early September to late June.
    Returns 1 if the date is in the school year, 0 if summer break."""

    if d.month in (7, 8):
        return 0
    if d.month == 6 and d.day >= 25:
        return 0
    if d.month == 9 and d.day < 5:
        return 0
    return 1


def _is_summer_break(d: pd.Timestamp) -> int:
    return 1 - _is_school_year(d)


def _is_winter_break(d: pd.Timestamp) -> int:
    """Dec 20 – Jan 5 inclusive."""
    if d.month == 12 and d.day >= 20:
        return 1
    if d.month == 1 and d.day <= 5:
        return 1
    return 0


def _is_march_break(d: pd.Timestamp) -> int:
    """Ontario March break = second full week of March."""
    if d.month == 3 and 9 <= d.day <= 17:
        return 1
    return 0


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add holiday, school-year, and break flags to a daily frame.

    Adds columns:
        is_holiday, days_to_next_holiday, days_since_last_holiday,
        is_school_year, is_summer_break, is_winter_break, is_march_break,
        is_back_to_school_window (Sep 1-15), is_january_window (Jan 5-25)
    """

    out = df.copy()
    years = sorted(set(out["Date"].dt.year.unique().tolist()))
    # Pad both ends so days_to_next_holiday works at the boundaries
    years = list(range(min(years) - 1, max(years) + 2))
    holiday_set = _build_holiday_set(years)

    if not holiday_set:
        # holidays package not available — fill with zeros
        out["is_holiday"] = 0
        out["days_to_next_holiday"] = 365
        out["days_since_last_holiday"] = 365
    else:
        sorted_holidays = sorted(holiday_set)
        out["is_holiday"] = out["Date"].isin(holiday_set).astype(int)

        def _next_dist(d):
            for h in sorted_holidays:
                if h >= d:
                    return min((h - d).days, 365)
            return 365

        def _prev_dist(d):
            for h in reversed(sorted_holidays):
                if h <= d:
                    return min((d - h).days, 365)
            return 365

        out["days_to_next_holiday"] = out["Date"].map(_next_dist).astype(int)
        out["days_since_last_holiday"] = out["Date"].map(_prev_dist).astype(int)

    out["is_school_year"] = out["Date"].map(_is_school_year)
    out["is_summer_break"] = out["Date"].map(_is_summer_break)
    out["is_winter_break"] = out["Date"].map(_is_winter_break)
    out["is_march_break"] = out["Date"].map(_is_march_break)
    out["is_back_to_school"] = out["Date"].apply(
        lambda d: 1 if d.month == 9 and 1 <= d.day <= 15 else 0
    )
    out["is_january_window"] = out["Date"].apply(
        lambda d: 1 if d.month == 1 and 5 <= d.day <= 25 else 0
    )
    return out


def load_daily_frame(path: Path | str | None = None) -> pd.DataFrame:
    """Parse the CSV and join the four daily time-series sections into one frame."""

    path = Path(path) if path else FULL_DATA_PATH
    b = parse_ga4_export(path)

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
    # ponytail: GA4 "Reports snapshot" ranges end on the export day, so the last
    # row is a partial day (2026-04-13 read 16 DAU on export day, 64 once complete).
    # Always drop it; if exports ever end on a completed day this loses one day.
    return df.iloc[:-1].reset_index(drop=True)


def build_features(
    df: pd.DataFrame,
    lag_days=(1, 2, 3, 7, 14, 28),
    origin: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Attach lag features and calendar features to the daily frame.

    `origin` anchors `days_since_start`. Pass the full history's first date
    when building features on a tail slice, or the time index restarts at 0
    and falls outside the range the models were trained on.
    """

    out = df.copy()
    out["dow"] = out["Date"].dt.dayofweek
    out["month"] = out["Date"].dt.month
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["day_of_month"] = out["Date"].dt.day
    out["quarter"] = out["Date"].dt.quarter
    out["week_of_year"] = out["Date"].dt.isocalendar().week.astype(int)
    out["days_since_start"] = (out["Date"] - (origin or out["Date"].min())).dt.days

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

    # Calendar features (holidays, school year, breaks)
    out = add_calendar_features(out)
    return out


FEATURE_COLS = [
    # lag features
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_28",
    # rolling features
    "rolling_7_mean", "rolling_30_mean", "rolling_7_std", "trend_7", "rolling_new_7",
    # calendar features (basic)
    "dow_0", "dow_1", "dow_2", "dow_3", "dow_4", "dow_5", "dow_6",
    "is_weekend", "day_of_month", "quarter", "week_of_year", "month",
    "days_since_start",
    # calendar features (holidays + school year)
    "is_holiday", "days_to_next_holiday", "days_since_last_holiday",
    "is_school_year", "is_summer_break", "is_winter_break", "is_march_break",
    "is_back_to_school", "is_january_window",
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
