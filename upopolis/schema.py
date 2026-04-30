"""Lightweight schema contracts for parsed GA4 export sections.

Pandera isn't installed in our Python 3.14 environment (it has optional
dependencies that lag behind new Python versions). Instead we hand-roll a tiny
validator that covers the checks we actually want:

- required columns are present
- numeric columns are non-negative (or within a declared range)
- date columns parse to `datetime64[ns]`
- cohort counts follow the GA4 `-1 = not yet available` convention

This runs in a fraction of a millisecond and catches every schema regression
we've seen in practice. If pandera becomes available later, the `validate()`
contract can be backed by it without changing the call sites.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from .io import GA4ExportBundle


@dataclass
class ColumnSpec:
    name: str
    dtype: str = ""  # pandas dtype kind hint ('datetime', 'int', 'float', 'object')
    min_value: float | None = None
    max_value: float | None = None
    allow_minus_one_sentinel: bool = False
    nullable: bool = False


@dataclass
class SectionSpec:
    name: str
    columns: list[ColumnSpec]
    min_rows: int = 0
    max_rows: int | None = None
    extra_checks: list[Callable[[pd.DataFrame], list[str]]] = field(default_factory=list)


def _check_columns(df: pd.DataFrame, spec: SectionSpec) -> list[str]:
    problems: list[str] = []
    missing = [c.name for c in spec.columns if c.name not in df.columns]
    if missing:
        problems.append(f"{spec.name}: missing columns {missing}")
    for col in spec.columns:
        if col.name not in df.columns:
            continue
        series = df[col.name]
        if col.dtype == "datetime" and not pd.api.types.is_datetime64_any_dtype(series):
            problems.append(f"{spec.name}.{col.name}: expected datetime, got {series.dtype}")
        if col.dtype in ("int", "float"):
            if not pd.api.types.is_numeric_dtype(series):
                problems.append(f"{spec.name}.{col.name}: expected numeric, got {series.dtype}")
                continue
            values = series.dropna()
            if col.allow_minus_one_sentinel:
                values = values[values != -1]
            if col.min_value is not None and (values < col.min_value).any():
                bad = int((values < col.min_value).sum())
                problems.append(
                    f"{spec.name}.{col.name}: {bad} values below min={col.min_value}"
                )
            if col.max_value is not None and (values > col.max_value).any():
                bad = int((values > col.max_value).sum())
                problems.append(
                    f"{spec.name}.{col.name}: {bad} values above max={col.max_value}"
                )
        if not col.nullable and series.isna().any():
            problems.append(
                f"{spec.name}.{col.name}: {int(series.isna().sum())} null values (not allowed)"
            )
    if len(df) < spec.min_rows:
        problems.append(f"{spec.name}: only {len(df)} rows (< min {spec.min_rows})")
    if spec.max_rows and len(df) > spec.max_rows:
        problems.append(f"{spec.name}: {len(df)} rows (> max {spec.max_rows})")
    for check in spec.extra_checks:
        problems.extend(check(df))
    return problems


def _retention_monotonic(df: pd.DataFrame) -> list[str]:
    """Each cohort's weekly counts should be monotonically non-increasing
    (ignoring `-1` sentinels, which mean 'week not yet elapsed')."""

    problems: list[str] = []
    weeks = [c for c in df.columns if c.startswith("Week ")]
    for _, row in df.iterrows():
        last = float("inf")
        for w in weeks:
            v = row[w]
            if v == -1:
                break
            if v > last + 1e-9:
                problems.append(
                    f"retention_cohorts[{row.get('Date')}]: non-monotonic at {w}"
                )
                break
            last = v
    return problems


SECTION_SPECS: dict[str, SectionSpec] = {
    "active_users_daily": SectionSpec(
        name="active_users_daily",
        columns=[
            ColumnSpec("Date", "datetime"),
            ColumnSpec("Active users", "int", min_value=0),
        ],
        min_rows=1,
    ),
    "new_users_daily": SectionSpec(
        name="new_users_daily",
        columns=[
            ColumnSpec("Date", "datetime"),
            ColumnSpec("New users", "int", min_value=0),
        ],
        min_rows=1,
    ),
    "engagement_time_daily": SectionSpec(
        name="engagement_time_daily",
        columns=[
            ColumnSpec("Date", "datetime"),
            ColumnSpec("Average engagement time per active user", "float", min_value=0),
        ],
    ),
    "revenue_daily": SectionSpec(
        name="revenue_daily",
        columns=[
            ColumnSpec("Date", "datetime"),
            ColumnSpec("Total revenue", "float", min_value=0),
        ],
    ),
    "new_users_by_channel": SectionSpec(
        name="new_users_by_channel",
        columns=[
            ColumnSpec("First user primary channel group (Default Channel Group)"),
            ColumnSpec("New users", "int", min_value=0),
        ],
    ),
    "users_by_country": SectionSpec(
        name="users_by_country",
        columns=[
            ColumnSpec("Country ID", nullable=True),
            ColumnSpec("Active users", "int", min_value=0),
        ],
    ),
    "retention_cohorts": SectionSpec(
        name="retention_cohorts",
        columns=[
            ColumnSpec("Date"),
            *[
                ColumnSpec(f"Week {i}", "int", allow_minus_one_sentinel=True)
                for i in range(6)
            ],
        ],
        extra_checks=[_retention_monotonic],
    ),
    "page_views": SectionSpec(
        name="page_views",
        columns=[
            ColumnSpec("Page title and screen class"),
            ColumnSpec("Views", "int", min_value=0),
        ],
    ),
    "events": SectionSpec(
        name="events",
        columns=[
            ColumnSpec("Event name"),
            ColumnSpec("Event count", "int", min_value=0),
        ],
    ),
}


def validate_ga4_export(bundle: GA4ExportBundle) -> list[str]:
    """Return a list of human-readable schema problems. Empty list == pass."""

    problems: list[str] = []
    if bundle.window_start is None:
        problems.append("window_start: could not be extracted from any section")
    if bundle.raw_sections < 5:
        problems.append(f"raw_sections: only {bundle.raw_sections} sections parsed")
    for name, spec in SECTION_SPECS.items():
        df = getattr(bundle, name, None)
        if df is None:
            problems.append(f"{name}: section absent")
            continue
        problems.extend(_check_columns(df, spec))
    return problems


# Backward-compatible alias for older notebooks/scripts.
validate_snapshot = validate_ga4_export
