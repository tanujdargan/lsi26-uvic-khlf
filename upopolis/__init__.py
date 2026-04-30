"""Upopolis analytics toolkit.

Shared utilities for parsing the canonical GA4 stacked-report CSV, validating
schemas, running data-quality audits, and building cohort/retention models.

All downstream analysis branches import from this package so that they share a
single, tested parser. If the GA4 export format drifts, it only has to be fixed
in one place.
"""

from .io import (
    parse_ga4_export,
    parse_snapshot,
    GA4ExportBundle,
    SnapshotBundle,
    default_ga4_export_path,
    default_snapshot_path,
)

__all__ = [
    "parse_ga4_export",
    "parse_snapshot",
    "GA4ExportBundle",
    "SnapshotBundle",
    "default_ga4_export_path",
    "default_snapshot_path",
]
