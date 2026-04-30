"""KPI calculations and aggregation helpers used across dashboard pages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CoreKPIs:
    days: int
    total_active: int
    avg_daily_active: float
    median_daily_active: float
    peak_dau: int
    peak_dau_date: pd.Timestamp | None
    total_new: int
    total_returning: int
    new_share: float
    returning_share: float


def core_kpis(df: pd.DataFrame, *, active_col: str = "Active users",
              new_col: str = "New users") -> CoreKPIs:
    """Compute the headline KPIs from a daily frame."""
    n = len(df)
    if n == 0 or active_col not in df.columns:
        return CoreKPIs(0, 0, 0.0, 0.0, 0, None, 0, 0, 0.0, 0.0)
    active = df[active_col].fillna(0)
    new = df[new_col].fillna(0) if new_col in df.columns else pd.Series([0] * n)
    returning = (active - new).clip(lower=0)
    total_active = int(active.sum())
    total_new = int(new.sum())
    total_returning = int(returning.sum())
    peak_idx = active.idxmax() if total_active > 0 else None
    peak_date = df.loc[peak_idx, "Date"] if peak_idx is not None and "Date" in df.columns else None
    return CoreKPIs(
        days=n,
        total_active=total_active,
        avg_daily_active=float(active.mean()),
        median_daily_active=float(active.median()),
        peak_dau=int(active.max()) if total_active else 0,
        peak_dau_date=peak_date,
        total_new=total_new,
        total_returning=total_returning,
        new_share=(total_new / total_active) if total_active else 0.0,
        returning_share=(total_returning / total_active) if total_active else 0.0,
    )


def monthly_aggregate(df: pd.DataFrame, *, active_col: str = "Active users",
                      new_col: str = "New users") -> pd.DataFrame:
    """Sum daily series into calendar months. Adds a 3-month rolling average."""
    if "Date" not in df.columns:
        return pd.DataFrame()
    base = df.set_index("Date")
    cols = [c for c in (active_col, new_col) if c in base.columns]
    monthly = base[cols].resample("MS").sum()
    monthly.columns = ["Active", "New"][:len(cols)]
    if "Active" in monthly.columns:
        monthly["Active_3m"] = monthly["Active"].rolling(3, min_periods=1).mean()
    monthly["Year"] = monthly.index.year
    return monthly.reset_index()


WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                 "Saturday", "Sunday"]


def weekday_aggregate(df: pd.DataFrame, *,
                      active_col: str = "Active users") -> pd.Series:
    """Mean active users by day-of-week (Mon→Sun)."""
    if "Date" not in df.columns or active_col not in df.columns:
        return pd.Series(dtype=float)
    out = (df.assign(_dow=df["Date"].dt.day_name())
             .groupby("_dow")[active_col]
             .mean()
             .reindex(WEEKDAY_ORDER))
    return out


def weekend_drop_pct(weekday_series: pd.Series) -> float:
    """Percentage drop from weekday avg to weekend avg. Negative = weekends lower."""
    if weekday_series.empty:
        return 0.0
    weekday = weekday_series[["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]].mean()
    weekend = weekday_series[["Saturday", "Sunday"]].mean()
    if not weekday:
        return 0.0
    return float((weekend / weekday - 1) * 100)


def comparison_table(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """Pretty-format the baseline_comparison.csv for display.

    Returns a DataFrame indexed by metric, columns = views.
    """
    if comparison_df is None or comparison_df.empty:
        return pd.DataFrame()
    pretty_index = {
        "days_included": "Days included",
        "days_excluded": "Days excluded",
        "days_excluded_share": "Days excluded (share)",
        "total_active_user_days": "Total active-user days",
        "avg_daily_active_users": "Avg daily active users",
        "median_daily_active_users": "Median daily active users",
        "peak_dau": "Peak DAU",
        "peak_dau_date": "Peak DAU date",
        "total_new_users": "Total new users",
        "total_returning_user_days": "Total returning user-days",
        "new_user_activity_share": "New-user activity share",
        "returning_activity_share": "Returning activity share",
        "avg_engagement_seconds": "Avg engagement (seconds)",
    }
    pretty_cols = {
        "raw_baseline": "Raw",
        "bot_aware_baseline": "Bot-aware",
        "conservative_baseline": "Conservative",
    }
    df = comparison_df.copy()
    df.index = [pretty_index.get(i, i) for i in df.index]
    df.columns = [pretty_cols.get(c, c) for c in df.columns]
    return df


def format_kpi_value(metric: str, value) -> str:
    """Human-readable formatting for the comparison table."""
    if pd.isna(value):
        return "—"
    s = str(value)
    if "share" in metric.lower():
        try:
            return f"{float(value) * 100:.1f}%"
        except (TypeError, ValueError):
            return s
    if "days" in metric.lower() or "users" in metric.lower() or "peak" in metric.lower():
        try:
            return f"{int(float(value)):,}"
        except (TypeError, ValueError):
            return s
    if "engagement" in metric.lower():
        try:
            return f"{float(value):.2f}"
        except (TypeError, ValueError):
            return s
    return s


def label_distribution(quality_df: pd.DataFrame) -> pd.DataFrame:
    """Count + share of each traffic_quality_label."""
    if quality_df is None or "traffic_quality_label" not in quality_df.columns:
        return pd.DataFrame(columns=["label", "days", "share"])
    counts = quality_df["traffic_quality_label"].value_counts(dropna=False)
    total = counts.sum() or 1
    out = pd.DataFrame({
        "label": counts.index,
        "days": counts.values,
        "share": counts.values / total,
    })
    return out.reset_index(drop=True)


def correlation_matrix(daily: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Pearson correlation across the chosen columns. Skips missing columns."""
    cols = [c for c in columns if c in daily.columns]
    if not cols:
        return pd.DataFrame()
    return daily[cols].corr()


def event_mix(events_df: pd.DataFrame) -> pd.DataFrame:
    """Categorize events into passive vs interactive for the audit page.

    GA4 reports events like `page_view`, `session_start`, `first_visit` as
    automatic / passive, while `click`, `scroll`, `form_submit`, etc. are
    interactive. The audit notebook's framing is that a passive-event share
    near 100% indicates traffic that doesn't engage beyond loading pages.
    """
    if events_df is None or events_df.empty:
        return pd.DataFrame()
    passive = {"page_view", "session_start", "first_visit", "user_engagement",
               "page_view_total", "first_open"}
    out = events_df.copy()
    out["category"] = np.where(
        out["Event name"].isin(passive), "Passive", "Interactive")
    total = out["Event count"].sum() or 1
    out["share"] = out["Event count"] / total
    return out.sort_values("Event count", ascending=False).reset_index(drop=True)
