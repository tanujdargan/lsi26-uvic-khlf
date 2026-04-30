"""Data-quality primitives for the canonical GA4 stacked-report export.

These are the building blocks for the `feat/dq-audit` branch. They intentionally
do not take opinions about what "good" looks like — they just compute the
statistics that humans need in order to form judgements. A separate analysis
script layers interpretation on top of these functions.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd

from .io import GA4ExportBundle


@dataclass
class QualitySummary:
    """One-shot summary of quality indicators. `as_dict()` for JSON output."""

    window_start: str
    window_end: str
    window_days: int
    active_users_total: int
    active_users_avg: float
    new_users_total: int
    new_users_ratio: float  # new / active
    sessions_total: int
    pages_total_views: int
    unique_page_titles: int
    countries_seen: int
    top_country: str
    top_country_share: float
    engagement_time_avg_seconds: float
    weekday_peak: str
    weekday_peak_value: float
    weekend_trough: str
    weekend_trough_value: float
    raw_weekly_retention_pct: float
    cohort_weeks_available: int
    page_title_junk_count: int
    test_event_ratio: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


JUNK_TITLE_PATTERNS = [
    r"^test\b",
    r"^\w*\s*test\b",
    r"fghfghfg",
    r"^second document",
    r"^\.",
    r"^lorem ipsum",
]


def compute_summary(bundle: GA4ExportBundle) -> QualitySummary:
    au = bundle.active_users_daily
    nu = bundle.new_users_daily
    sessions_by_channel = bundle.sessions_by_channel
    page_views = bundle.page_views
    users_by_country = bundle.users_by_country
    engagement = bundle.engagement_time_daily
    retention = bundle.retention_cohorts

    window_start = bundle.window_start.strftime("%Y-%m-%d") if bundle.window_start else "?"
    window_end = bundle.window_end.strftime("%Y-%m-%d") if bundle.window_end else "?"

    active_total = int(au["Active users"].sum()) if au is not None else 0
    active_avg = float(au["Active users"].mean()) if au is not None else 0.0
    new_total = int(nu["New users"].sum()) if nu is not None else 0
    new_ratio = new_total / active_total if active_total else 0.0

    sess_total = (
        int(sessions_by_channel["Sessions"].sum())
        if sessions_by_channel is not None
        else 0
    )

    pages_total = int(page_views["Views"].sum()) if page_views is not None else 0
    unique_pages = int(page_views["Page title and screen class"].nunique()) if page_views is not None else 0

    countries_seen = int(len(users_by_country)) if users_by_country is not None else 0
    top_row = None
    top_country = "?"
    top_share = 0.0
    if users_by_country is not None and not users_by_country.empty:
        top_row = users_by_country.loc[users_by_country["Active users"].idxmax()]
        top_country = str(top_row["Country ID"])
        total = float(users_by_country["Active users"].sum())
        top_share = float(top_row["Active users"]) / total if total else 0.0

    engagement_avg = (
        float(engagement["Average engagement time per active user"].mean())
        if engagement is not None
        else 0.0
    )

    dow = weekday_pattern(bundle)
    peak_row = dow.loc[dow["active_users_mean"].idxmax()] if not dow.empty else None
    weekend = dow[dow["is_weekend"]]
    trough_row = (
        weekend.loc[weekend["active_users_mean"].idxmin()]
        if not weekend.empty
        else None
    )

    raw_wk = _raw_weekly_retention(retention) if retention is not None else float("nan")
    cohort_weeks = _max_cohort_weeks(retention) if retention is not None else 0

    junk = _junk_title_count(page_views) if page_views is not None else 0

    test_ratio = _test_event_ratio(page_views) if page_views is not None else 0.0

    return QualitySummary(
        window_start=window_start,
        window_end=window_end,
        window_days=bundle.window_days or 0,
        active_users_total=active_total,
        active_users_avg=round(active_avg, 2),
        new_users_total=new_total,
        new_users_ratio=round(new_ratio, 4),
        sessions_total=sess_total,
        pages_total_views=pages_total,
        unique_page_titles=unique_pages,
        countries_seen=countries_seen,
        top_country=top_country,
        top_country_share=round(top_share, 4),
        engagement_time_avg_seconds=round(engagement_avg, 2),
        weekday_peak=str(peak_row["day"]) if peak_row is not None else "?",
        weekday_peak_value=round(float(peak_row["active_users_mean"]), 2)
        if peak_row is not None
        else 0.0,
        weekend_trough=str(trough_row["day"]) if trough_row is not None else "?",
        weekend_trough_value=round(float(trough_row["active_users_mean"]), 2)
        if trough_row is not None
        else 0.0,
        raw_weekly_retention_pct=round(raw_wk * 100, 3),
        cohort_weeks_available=cohort_weeks,
        page_title_junk_count=int(junk),
        test_event_ratio=round(test_ratio, 4),
    )


def weekday_pattern(bundle: GA4ExportBundle) -> pd.DataFrame:
    """Aggregate active users + new users by day-of-week."""

    au = bundle.active_users_daily
    nu = bundle.new_users_daily
    if au is None:
        return pd.DataFrame()
    df = au[["Date", "Active users"]].copy()
    if nu is not None:
        df = df.merge(nu[["Date", "New users"]], on="Date")
    df["day"] = df["Date"].dt.day_name()
    df["dow"] = df["Date"].dt.dayofweek
    df["is_weekend"] = df["dow"] >= 5
    agg = (
        df.groupby(["dow", "day", "is_weekend"])
        .agg(
            active_users_mean=("Active users", "mean"),
            active_users_std=("Active users", "std"),
            active_users_n=("Active users", "count"),
            new_users_mean=("New users", "mean") if "New users" in df.columns else ("Active users", "mean"),
        )
        .reset_index()
        .sort_values("dow")
    )
    return agg


def country_distribution(bundle: GA4ExportBundle) -> pd.DataFrame:
    """Return country-level breakdown with share and a plausibility flag."""

    df = bundle.users_by_country
    if df is None:
        return pd.DataFrame()
    out = df.copy()
    total = out["Active users"].sum()
    out["share"] = out["Active users"] / total
    out = out.sort_values("Active users", ascending=False).reset_index(drop=True)

    # Plausibility heuristic: mark any country above 20% share as "investigate".
    # For a Canadian hospital-network platform, any non-CA/US top country is
    # prima facie suspect until linked to a known partnership or outreach.
    out["investigate"] = (out["share"] > 0.20) & (~out["Country ID"].isin(["CA", "US"]))
    return out


def channel_concentration(bundle: GA4ExportBundle) -> dict[str, Any]:
    """Return concentration statistics on acquisition channels."""

    df = bundle.new_users_by_channel
    if df is None or df.empty:
        return {}
    matches = [c for c in df.columns if "channel group" in c.lower()]
    if not matches:
        return {}
    col = matches[0]
    total = df["New users"].sum()
    shares = (df.set_index(col)["New users"] / total).sort_values(ascending=False)
    top2 = float(shares.iloc[:2].sum())
    hhi = float(((shares) ** 2).sum())  # Herfindahl-Hirschman index
    return {
        "top_channel": str(shares.index[0]),
        "top_channel_share": round(float(shares.iloc[0]), 4),
        "top2_share": round(top2, 4),
        "hhi": round(hhi, 4),
        "n_channels": int(len(shares)),
        "shares": shares.round(4).to_dict(),
    }


def _raw_weekly_retention(df: pd.DataFrame) -> float:
    """Across all completed cohorts, what share of Week 0 returned in Week 1?

    Ignores cohorts with `-1` at Week 1 (week not yet elapsed).
    """

    if "Week 0" not in df.columns or "Week 1" not in df.columns:
        return float("nan")
    elig = df[df["Week 1"] != -1]
    if elig.empty:
        return float("nan")
    w0 = elig["Week 0"].sum()
    w1 = elig["Week 1"].sum()
    return w1 / w0 if w0 else float("nan")


def _max_cohort_weeks(df: pd.DataFrame) -> int:
    weeks = [c for c in df.columns if c.startswith("Week ")]
    present = [
        int(c.split()[1]) + 1
        for c in weeks
        if (df[c] != -1).any()
    ]
    return max(present) if present else 0


def _junk_title_count(df: pd.DataFrame) -> int:
    """Count page titles that look like test/garbage entries."""

    import re

    patterns = [re.compile(p, flags=re.IGNORECASE) for p in JUNK_TITLE_PATTERNS]

    titles = df["Page title and screen class"].astype(str)
    mask = titles.apply(lambda s: any(p.search(s) for p in patterns))
    return int(mask.sum())


def _test_event_ratio(df: pd.DataFrame) -> float:
    """Share of total views that came from clearly-junk titles. A very high
    ratio indicates development noise leaked into production analytics."""

    import re

    patterns = [re.compile(p, flags=re.IGNORECASE) for p in JUNK_TITLE_PATTERNS]

    total_views = df["Views"].sum()
    if not total_views:
        return 0.0
    titles = df["Page title and screen class"].astype(str)
    mask = titles.apply(lambda s: any(p.search(s) for p in patterns))
    junk_views = df.loc[mask, "Views"].sum()
    return float(junk_views) / float(total_views)


def daily_series_checks(bundle: GA4ExportBundle) -> dict[str, Any]:
    """Basic integrity of the daily series: gaps, ordering, duplicates."""

    au = bundle.active_users_daily
    if au is None:
        return {}
    dates = au["Date"]
    n = len(dates)
    gaps = (dates.diff().dt.days.fillna(1) != 1).sum()
    duplicates = int(dates.duplicated().sum())
    return {
        "n": n,
        "sorted": bool(dates.is_monotonic_increasing),
        "gaps": int(gaps) - 1 if gaps else 0,  # subtract the NaN from first diff
        "duplicates": duplicates,
        "first": str(dates.min().date()) if n else "?",
        "last": str(dates.max().date()) if n else "?",
    }
