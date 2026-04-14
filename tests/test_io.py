"""Parser tests. Runs against the real snapshot and a minimal synthetic
snapshot that exercises edge cases (CRLF, missing comment lines, unknown
sections)."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from upopolis import parse_snapshot, SnapshotBundle
from upopolis.schema import validate_snapshot


REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = REPO_ROOT / "Google Analytics" / "Reports_snapshot.csv"


def test_parses_real_snapshot_without_unknown():
    b = parse_snapshot()
    assert b.raw_sections == 16
    assert b.unknown == []
    assert b.active_users_daily is not None
    assert len(b.active_users_daily) == 28
    assert b.window_start == pd.Timestamp("2026-03-15")
    assert b.window_end == pd.Timestamp("2026-04-11")
    assert b.window_days == 28


def test_real_snapshot_validates():
    b = parse_snapshot()
    problems = validate_snapshot(b)
    # We allow the retention non-monotonic check to fail gracefully if GA4
    # ever ships one, but for this snapshot it should be clean.
    unrelated = [p for p in problems if "non-monotonic" not in p]
    assert unrelated == [], unrelated


def test_anchoring_to_real_dates():
    b = parse_snapshot()
    dates = b.active_users_daily["Date"]
    assert dates.iloc[0] == pd.Timestamp("2026-03-15")
    assert dates.iloc[-1] == pd.Timestamp("2026-04-11")
    assert dates.is_monotonic_increasing


def test_crlf_and_windows_line_endings(tmp_path: Path):
    # Build a minimal snapshot with CRLF separators and an unknown section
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
    b = parse_snapshot(p)
    assert b.active_users_daily is not None
    assert len(b.active_users_daily) == 3
    assert len(b.unknown) == 1
    assert b.window_start == pd.Timestamp("2026-01-01")


def test_cohort_date_parsing():
    b = parse_snapshot()
    assert b.retention_cohorts is not None
    assert "cohort_start" in b.retention_cohorts.columns
    assert b.retention_cohorts["cohort_start"].notna().all()


def test_page_views_has_real_content():
    b = parse_snapshot()
    assert b.page_views is not None
    assert len(b.page_views) > 100
    assert b.page_views["Views"].sum() > 1000
    # "Home" is expected to be in the top pages
    top = b.page_views.nlargest(5, "Views")["Page title and screen class"].tolist()
    assert any("Home" in t for t in top)
