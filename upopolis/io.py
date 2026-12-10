"""GA4 stacked-report CSV parser.

The CSV is a concatenation of several mini-reports separated by blank lines.
Each mini-report has a block of `#` comment lines (one of which contains a
`Start date: YYYYMMDD`), a CSV header row, and data rows.

The canonical project input is `data/full_data.csv`. This parser identifies
sections by their *header line*, which is much more stable than relying on the
order GA4 exports sections in.

The parser returns a `GA4ExportBundle` — a small dataclass holding every
recognized section as a `pandas.DataFrame`, plus metadata such as the window
start date and any sections that could not be identified.
"""

from __future__ import annotations

import io as _io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "data" / "full_data.csv"


def default_ga4_export_path() -> Path:
    return DEFAULT_DATA


# Mapping from observed CSV header lines to semantic section names.
# Keys are the full header line (stripped of whitespace). Any section whose
# header does not match lands in `bundle.unknown` so we can see it without
# silently dropping data.
HEADER_MAP: dict[str, str] = {
    "Nth day,Active users": "active_users_daily",
    "Nth day,New users": "new_users_daily",
    "Nth day,Average engagement time per active user": "engagement_time_daily",
    # GA4 renamed this metric in exports after 2026-04 (seen in the 2026-12-09 snapshot).
    "Nth day,Average online active user engagement time": "engagement_time_daily",
    "Nth day,Total revenue": "revenue_daily",
    "First user primary channel group (Default channel group),New users": "new_users_by_channel",
    "First user primary channel group (Default Channel Group),New users": "new_users_by_channel",
    "Session primary channel group (Default channel group),Sessions": "sessions_by_channel",
    "Session primary channel group (Default Channel Group),Sessions": "sessions_by_channel",
    "Country ID,Active users": "users_by_country",
    "Country,Active users": "users_by_country_top",
    "Nth day,30 days,7 days,1 day": "active_users_trend",
    "Date,Week 0,Week 1,Week 2,Week 3,Week 4,Week 5": "retention_cohorts",
    "Page title and screen class,Views": "page_views",
    "Event name,Event count": "events",
    "Event name,Key events": "key_events_events",
    "First user primary channel group (Default channel group),Average 120d value": "channel_ltv",
    "First user primary channel group (Default Channel Group),Average 120d value": "channel_ltv",
    "Item name,Items purchased": "items_purchased",
    "Platform,Key events": "platform_events",
}

# Renamed GA4 columns -> the canonical name the rest of the repo hard-codes.
COLUMN_ALIASES: dict[str, str] = {
    "Average online active user engagement time": "Average engagement time per active user",
}

START_DATE_RE = re.compile(r"Start date:\s*(\d{8})")
END_DATE_RE = re.compile(r"End date:\s*(\d{8})")
NTH_DAY_SECTIONS = {
    "active_users_daily",
    "new_users_daily",
    "engagement_time_daily",
    "revenue_daily",
    "active_users_trend",
}


@dataclass
class GA4ExportBundle:
    """Parsed GA4 export: one DataFrame per recognized section + metadata."""

    active_users_daily: pd.DataFrame | None = None
    new_users_daily: pd.DataFrame | None = None
    engagement_time_daily: pd.DataFrame | None = None
    revenue_daily: pd.DataFrame | None = None
    new_users_by_channel: pd.DataFrame | None = None
    sessions_by_channel: pd.DataFrame | None = None
    users_by_country: pd.DataFrame | None = None
    users_by_country_top: pd.DataFrame | None = None
    active_users_trend: pd.DataFrame | None = None
    retention_cohorts: pd.DataFrame | None = None
    page_views: pd.DataFrame | None = None
    events: pd.DataFrame | None = None
    key_events_events: pd.DataFrame | None = None
    channel_ltv: pd.DataFrame | None = None
    items_purchased: pd.DataFrame | None = None
    platform_events: pd.DataFrame | None = None

    window_start: pd.Timestamp | None = None
    window_end: pd.Timestamp | None = None
    window_days: int | None = None
    unknown: list[dict[str, Any]] = field(default_factory=list)
    raw_sections: int = 0

    def __getitem__(self, name: str) -> pd.DataFrame:
        obj = getattr(self, name, None)
        if obj is None:
            raise KeyError(f"section {name!r} not present in GA4 export")
        return obj

    def summary(self) -> pd.DataFrame:
        """One-row-per-section summary: row count + first/last column names."""

        rows = []
        for name in dict.fromkeys(HEADER_MAP.values()):
            df = getattr(self, name, None)
            if df is None:
                rows.append({"section": name, "rows": 0, "columns": None})
            else:
                rows.append(
                    {
                        "section": name,
                        "rows": len(df),
                        "columns": ", ".join(df.columns),
                    }
                )
        return pd.DataFrame(rows)


def _split_sections(raw: str) -> list[str]:
    """Split on runs of blank lines. Robust to Windows line endings and
    trailing whitespace (which tripped up the notebook parser's naive
    `split('\\n\\n')` on exports with `\\r\\n\\r\\n`)."""

    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 2+ consecutive newlines into the section separator
    chunks = re.split(r"\n{2,}", normalized)
    return [c for c in chunks if c.strip()]


def _parse_section(
    text: str,
) -> tuple[str | None, pd.DataFrame | None, list[str]]:
    """Parse a single section. Returns (header_key, dataframe, comment_lines).

    If the header isn't recognized, the header_key is the raw header string and
    the caller can decide whether to warn.
    """

    lines = [l for l in text.split("\n") if l.strip() != ""]
    comments = [l for l in lines if l.lstrip().startswith("#")]
    data = [l for l in lines if not l.lstrip().startswith("#")]
    if not data:
        return None, None, comments
    header = data[0].strip()
    try:
        df = pd.read_csv(_io.StringIO("\n".join(data)))
    except Exception:
        return header, None, comments
    return header, df, comments


def _extract_window(comments: list[str]) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    start = end = None
    for line in comments:
        if m := START_DATE_RE.search(line):
            start = pd.to_datetime(m.group(1), format="%Y%m%d")
        if m := END_DATE_RE.search(line):
            end = pd.to_datetime(m.group(1), format="%Y%m%d")
    return start, end


def _anchor_nth_day(df: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Convert a `Nth day` column (e.g. '0000', '0001') into real `Date`s."""

    if "Nth day" not in df.columns:
        return df
    df = df.copy()
    offsets = df["Nth day"].astype(str).str.extract(r"(\d+)", expand=False).astype(int)
    df["Date"] = start + pd.to_timedelta(offsets, unit="D")
    # Reorder so Date is the first column
    cols = ["Date"] + [c for c in df.columns if c != "Date"]
    return df[cols]


def _parse_cohort_dates(df: pd.DataFrame, reference_year: int) -> pd.DataFrame:
    """The retention cohort table has dates like '1 Mar - 7 Mar'. Convert the
    start-of-week into a real date using the export section's reference year."""

    if "Date" not in df.columns:
        return df
    out = df.copy()

    def _parse(s: str) -> pd.Timestamp | None:
        if not isinstance(s, str):
            return None
        left = s.split("-")[0].strip()
        for fmt in ("%d %b %Y", "%b %d %Y"):
            try:
                return pd.to_datetime(f"{left} {reference_year}", format=fmt)
            except Exception:
                pass
        return None

    out["cohort_start"] = out["Date"].map(_parse)
    return out


def parse_ga4_export(path: str | Path | None = None) -> GA4ExportBundle:
    """Parse a GA4 stacked-report CSV into a GA4ExportBundle."""

    path = Path(path) if path else DEFAULT_DATA
    raw = path.read_text()
    sections = _split_sections(raw)
    bundle = GA4ExportBundle(raw_sections=len(sections))

    # First pass: find the earliest Start date from any section, so we can
    # anchor the Nth-day columns even if the first section had no comment.
    anchors: list[pd.Timestamp] = []
    for section_text in sections:
        _, _, comments = _parse_section(section_text)
        start, end = _extract_window(comments)
        if start is not None:
            anchors.append(start)
            if bundle.window_start is None:
                bundle.window_start = start
            if end is not None and bundle.window_end is None:
                bundle.window_end = end

    if bundle.window_start and bundle.window_end:
        bundle.window_days = (bundle.window_end - bundle.window_start).days + 1
    elif bundle.window_start and anchors:
        # We don't have an explicit end date: estimate from the Nth-day length
        pass

    # Second pass: populate the bundle
    for section_text in sections:
        header, df, comments = _parse_section(section_text)
        section_start, _ = _extract_window(comments)
        if df is None or header is None:
            bundle.unknown.append({"header": header, "comments": comments})
            continue
        name = HEADER_MAP.get(header)
        df = df.rename(columns=COLUMN_ALIASES)
        if name is None:
            bundle.unknown.append(
                {"header": header, "columns": list(df.columns), "rows": len(df)}
            )
            continue

        # Anchor Nth-day sections to real dates when we have a start date
        if name in NTH_DAY_SECTIONS and bundle.window_start is not None:
            df = _anchor_nth_day(df, bundle.window_start)

        if name == "retention_cohorts":
            reference = section_start or bundle.window_start
            if reference is not None:
                df = _parse_cohort_dates(df, reference.year)
            # Newer exports ship one fewer value per row than the header has
            # Week columns; treat the missing trailing week as "not available".
            weeks = [c for c in df.columns if c.startswith("Week ")]
            df[weeks] = df[weeks].fillna(-1).astype(int)

        setattr(bundle, name, df)

    # Newer exports dropped the "Country,Active users" top-countries section;
    # derive it from the full country table (same codes, top 7 like before).
    if bundle.users_by_country_top is None and bundle.users_by_country is not None:
        bundle.users_by_country_top = (
            bundle.users_by_country.rename(columns={"Country ID": "Country"})
            .nlargest(7, "Active users")
            .reset_index(drop=True)
        )

    # Finalize window_end from Nth-day sections if missing
    if bundle.window_end is None and bundle.active_users_daily is not None:
        dates = bundle.active_users_daily["Date"]
        if len(dates):
            bundle.window_end = dates.max()
            if bundle.window_start is not None:
                bundle.window_days = (bundle.window_end - bundle.window_start).days + 1

    return bundle


# Backward-compatible aliases for older notebooks/scripts.
SnapshotBundle = GA4ExportBundle
parse_snapshot = parse_ga4_export
default_snapshot_path = default_ga4_export_path
