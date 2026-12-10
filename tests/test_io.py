"""Parser tests. Runs against the canonical full GA4 export and a minimal
synthetic export that exercises edge cases (CRLF, missing comment lines,
unknown sections)."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from upopolis import parse_ga4_export, GA4ExportBundle
from upopolis.schema import validate_ga4_export

DATA = Path(__file__).resolve().parent.parent / "data"

# (file, raw sections, days, end date). The 2026-12-09 export renamed the
# engagement-time header, dropped the "Country,Active users" section and ships
# ragged retention rows; the parser normalizes all three.
EXPORTS = [
    (DATA / "full_data.csv", 15, 1288, "2026-12-09"),
    (DATA / "full_data_20260413.csv", 16, 1048, "2026-04-13"),
]


@pytest.mark.parametrize("path,sections,days,end", EXPORTS)
def test_parses_exports_to_same_schema(path, sections, days, end):
    b = parse_ga4_export(path)
    assert b.raw_sections == sections
    assert b.unknown == []
    assert len(b.active_users_daily) == days
    assert b.window_start == pd.Timestamp("2023-06-01")
    assert b.window_end == pd.Timestamp(end)
    assert b.window_days == days
    assert "Average engagement time per active user" in b.engagement_time_daily
    assert list(b.users_by_country_top.columns) == ["Country", "Active users"]
    assert len(b.users_by_country_top) == 7
    weeks = [c for c in b.retention_cohorts.columns if c.startswith("Week ")]
    assert b.retention_cohorts[weeks].notna().all().all()
    unrelated = [p for p in validate_ga4_export(b) if "non-monotonic" not in p]
    assert unrelated == [], unrelated


def test_canonical_full_data_validates():
    b = parse_ga4_export()
    problems = validate_ga4_export(b)
    # We allow the retention non-monotonic check to fail gracefully if GA4
    # ships one, because GA4 cohort tables can be bucket-based rather than
    # strict survival cohorts.
    unrelated = [p for p in problems if "non-monotonic" not in p]
    assert unrelated == [], unrelated


def test_anchoring_to_real_dates():
    b = parse_ga4_export()
    dates = b.active_users_daily["Date"]
    assert dates.iloc[0] == pd.Timestamp("2023-06-01")
    assert dates.iloc[-1] == pd.Timestamp("2026-12-09")
    assert dates.is_monotonic_increasing


def test_crlf_and_windows_line_endings(tmp_path: Path):
    # Build a minimal export with CRLF separators and an unknown section
    csv = (
        "# Account: foo\r\n"
        "# Start date: 20260101\r\n"
        "# End date: 20260103\r\n"
        "Nth day,Active users\r\n"
        "0000,10\r\n"
        "0001,12\r\n"
        "0002,8\r\n"
        "\r\n"
        "# something weird\r\n"
        "Magic Header,Value\r\n"
        "A,1\r\n"
        "B,2\r\n"
    )
    p = tmp_path / "fake.csv"
    p.write_text(csv)
    b = parse_ga4_export(p)
    assert b.active_users_daily is not None
    assert len(b.active_users_daily) == 3
    assert len(b.unknown) == 1
    assert b.window_start == pd.Timestamp("2026-01-01")


def test_cohort_date_parsing():
    b = parse_ga4_export()
    assert b.retention_cohorts is not None
    assert "cohort_start" in b.retention_cohorts.columns
    assert b.retention_cohorts["cohort_start"].notna().all()


def test_page_views_has_real_content():
    b = parse_ga4_export()
    assert b.page_views is not None
    assert len(b.page_views) > 100
    assert b.page_views["Views"].sum() > 1000
    # "Home" is expected to be in the top pages
    top = b.page_views.nlargest(5, "Views")["Page title and screen class"].tolist()
    assert any("Home" in t for t in top)
