"""Cached data loaders + reusable transforms for the Streamlit dashboard.

Centralizes I/O so each page can call `load_*` without re-parsing the GA4 CSV.
All paths are computed relative to the repository root via `Path` — no hard-
coded absolute paths.

Functions whose first argument is a parsed bundle take it as `_bundle` so
Streamlit's hashing skips the dataclass (it can't pickle/hash some pandas
internals reliably). All transforms copy DataFrames before mutating.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from .io import GA4ExportBundle, default_ga4_export_path, parse_ga4_export

REPO_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = REPO_ROOT / "analysis"
QUALITY_DIR = ANALYSIS_DIR / "bot_traffic_quality_audit"
BASELINE_DIR = ANALYSIS_DIR / "bot_aware_engagement_baseline"
JOURNEY_DIR = ANALYSIS_DIR / "aggregate_user_journey"


# ---------------------------------------------------------------------------
# Cache freshness
# ---------------------------------------------------------------------------

def _data_version() -> float:
    """Latest mtime across the GA4 export and the generated analysis outputs."""
    files = [default_ga4_export_path(), *ANALYSIS_DIR.rglob("*.csv"),
             *ANALYSIS_DIR.rglob("*.json")]
    return max((f.stat().st_mtime for f in files if f.exists()), default=0.0)


@st.cache_resource(show_spinner=False)
def _seen_data_version() -> dict:
    return {"version": None}


def ensure_fresh_caches() -> None:
    """Clear Streamlit caches when the data files change.

    Cache keys only cover function source and arguments, and the loaders take
    none (or unhashed `_bundle`), so a deploy that changes only data kept
    serving the previous export. Called once per rerun from `configure_page`.
    """
    seen = _seen_data_version()
    version = _data_version()
    if seen["version"] != version:
        st.cache_data.clear()
        load_bundle.clear()
        seen["version"] = version


# ---------------------------------------------------------------------------
# Raw GA4 loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Parsing GA4 export…")
def load_bundle() -> GA4ExportBundle:
    """Parse the canonical GA4 CSV once per session."""
    return parse_ga4_export(default_ga4_export_path())


@st.cache_data(show_spinner=False)
def build_daily_frame(_bundle: GA4ExportBundle) -> pd.DataFrame:
    """Merge active + new + 30/7/1-day trend tables into a single daily frame."""
    a = _bundle.active_users_daily[["Date", "Active users"]].copy()
    n = _bundle.new_users_daily[["Date", "New users"]].copy()
    df = a.merge(n, on="Date", how="left")
    if _bundle.active_users_trend is not None:
        cols = [c for c in ["Date", "30 days", "7 days", "1 day"]
                if c in _bundle.active_users_trend.columns]
        t = _bundle.active_users_trend[cols].copy()
        df = df.merge(t, on="Date", how="left")

    df["Returning users"] = (
        df["Active users"].fillna(0) - df["New users"].fillna(0)
    ).clip(lower=0)
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["DayOfWeekNum"] = df["Date"].dt.dayofweek
    df["IsWeekend"] = df["DayOfWeekNum"].isin([5, 6]).astype(int)
    df["Month"] = df["Date"].dt.to_period("M").dt.to_timestamp()
    return df


# ---------------------------------------------------------------------------
# Pre-computed analysis artifacts
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_traffic_quality_daily() -> pd.DataFrame | None:
    """Per-day bot suspicion score + label. Produced by the audit notebook."""
    path = QUALITY_DIR / "traffic_quality_daily.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["Date"])
    return df


@st.cache_data(show_spinner=False)
def load_suspicious_days() -> pd.DataFrame | None:
    path = QUALITY_DIR / "suspicious_days.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["Date"])


@st.cache_data(show_spinner=False)
def load_arima_anomalies() -> pd.DataFrame | None:
    path = QUALITY_DIR / "arima_anomalies.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["Date"])


@st.cache_data(show_spinner=False)
def load_audit_summary() -> dict | None:
    path = QUALITY_DIR / "audit_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


@st.cache_data(show_spinner=False)
def load_daily_baseline() -> pd.DataFrame | None:
    path = BASELINE_DIR / "daily_engagement_baseline.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["Date"])


@st.cache_data(show_spinner=False)
def load_baseline_comparison() -> pd.DataFrame | None:
    path = BASELINE_DIR / "baseline_comparison.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0)
    return df


@st.cache_data(show_spinner=False)
def load_country_baseline() -> pd.DataFrame | None:
    path = BASELINE_DIR / "country_baseline.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_content_baseline() -> pd.DataFrame | None:
    path = BASELINE_DIR / "content_baseline.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_engagement_summary() -> dict | None:
    path = BASELINE_DIR / "bot_aware_engagement_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


@st.cache_data(show_spinner=False)
def load_retention_summary() -> pd.DataFrame | None:
    path = BASELINE_DIR / "retention_baseline_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Composite frames
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def daily_with_quality(_bundle: GA4ExportBundle) -> pd.DataFrame:
    """Daily frame joined with bot-suspicion labels.

    Falls back gracefully when the audit artifacts are absent: returns the raw
    daily frame with a synthetic `traffic_quality_label = 'unknown'` column so
    every page can rely on the column existing.
    """
    daily = build_daily_frame(_bundle).copy()
    quality = load_traffic_quality_daily()
    if quality is None:
        daily["traffic_quality_label"] = "unknown"
        daily["bot_suspicion_score"] = np.nan
        daily["arima_anomaly"] = 0
        daily["is_tracking_warmup"] = 0
        return daily

    join_cols = [
        "Date", "bot_suspicion_score", "traffic_quality_label",
        "arima_anomaly", "is_tracking_warmup",
        "flag_high_new_user_share", "flag_zero_or_low_engagement",
        "flag_traffic_spike", "flag_volume_above_reference",
        "flag_low_returning_activity",
        "flag_weekend_anomaly",
        "engagement_seconds", "expected_active_users", "residual",
        "spike_threshold", "roll_median_au",
    ]
    available = [c for c in join_cols if c in quality.columns]
    return daily.merge(quality[available], on="Date", how="left")


def filter_by_view(df: pd.DataFrame, view: str,
                   label_col: str = "traffic_quality_label") -> pd.DataFrame:
    """Filter a daily frame by the chosen sidebar view.

    - raw            : no filter
    - bot_aware      : drop bot_suspicious days
    - conservative   : keep only likely_human_or_normal
    - suspicious     : keep only bot_suspicious days
    """
    if label_col not in df.columns:
        return df
    if view == "raw":
        return df
    if view == "bot_aware":
        return df[df[label_col] != "bot_suspicious"]
    if view == "conservative":
        return df[df[label_col] == "likely_human_or_normal"]
    if view == "suspicious":
        return df[df[label_col] == "bot_suspicious"]
    return df


def filter_by_date(df: pd.DataFrame, d0, d1, date_col: str = "Date") -> pd.DataFrame:
    if date_col not in df.columns:
        return df
    mask = (df[date_col].dt.date >= d0) & (df[date_col].dt.date <= d1)
    return df.loc[mask].copy()


def value_col_for_view(view: str) -> str:
    """The active-users column name to use under a given view."""
    if view == "raw":
        return "Active users"
    return "Active users"  # caller should `filter_by_view` first


# ---------------------------------------------------------------------------
# Aggregate user journey loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_aggregate_journey_umap() -> pd.DataFrame | None:
    """UMAP/PCA scatter coordinates with journey_stage, views, scope."""
    path = JOURNEY_DIR / "aggregate_journey_umap.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_journey_stage_summary() -> pd.DataFrame | None:
    """Views, page counts, orphan counts by journey stage."""
    path = JOURNEY_DIR / "journey_stage_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_ideal_journey_summary() -> pd.DataFrame | None:
    """Ideal journey templates with per-stage attention flags."""
    path = JOURNEY_DIR / "ideal_journey_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_aggregate_user_journey_summary() -> dict | None:
    """Top-level summary JSON produced by the aggregate journey notebook."""
    path = JOURNEY_DIR / "aggregate_user_journey_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())
