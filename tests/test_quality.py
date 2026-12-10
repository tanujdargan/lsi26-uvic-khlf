"""Quality-primitive tests — mostly shape and invariants."""

from __future__ import annotations

from upopolis import parse_ga4_export
from upopolis.quality import (
    compute_summary,
    country_distribution,
    channel_concentration,
    daily_series_checks,
    weekday_pattern,
)
from upopolis.retention import dual_outcome_reframe, dau_returning_fraction


def test_summary_shape():
    s = compute_summary(parse_ga4_export())
    d = s.as_dict()
    required = {
        "window_start", "window_end", "window_days", "active_users_total",
        "new_users_total", "top_country", "top_country_share",
        "raw_weekly_retention_pct", "page_title_junk_count",
    }
    assert required.issubset(d.keys())
    assert d["window_days"] == 1288


def test_country_flags_top_non_anglo():
    cd = country_distribution(parse_ga4_export())
    # CN has the highest share in this export and should be flagged to
    # investigate because it exceeds 20% and is neither CA nor US.
    cn = cd[cd["Country ID"] == "CN"]
    assert len(cn) == 1
    assert bool(cn["investigate"].iloc[0]) is True


def test_channel_concentration_meaningful():
    c = channel_concentration(parse_ga4_export())
    assert c["top2_share"] > 0.9  # Direct + Organic Search dominate
    assert c["top_channel"] in {"Direct", "Organic Search"}


def test_daily_series_no_gaps():
    d = daily_series_checks(parse_ga4_export())
    assert d["sorted"] is True
    assert d["gaps"] == 0
    assert d["duplicates"] == 0
    assert d["n"] == 1288


def test_weekday_pattern_has_seven_rows():
    w = weekday_pattern(parse_ga4_export())
    assert len(w) == 7
    assert w["is_weekend"].sum() == 2


def test_retention_raw_vs_dau_framings_differ():
    b = parse_ga4_export()
    raw = dual_outcome_reframe(b).raw_week1_pct  # percentage 0-100
    dau = dau_returning_fraction(b) * 100
    # These two numbers should NOT be the same — the existing report conflates
    # them. The test is here so that future refactors can't collapse one into
    # the other without deliberately changing the contract.
    assert abs(raw - dau) > 1.0, (
        f"raw cohort retention ({raw:.2f}%) and DAU-returning-fraction "
        f"({dau:.2f}%) should measure different things"
    )
