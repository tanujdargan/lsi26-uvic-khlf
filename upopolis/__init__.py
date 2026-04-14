"""Upopolis analytics toolkit.

Shared utilities for parsing the GA4 Reports_snapshot.csv, validating schemas,
running data-quality audits, and building cohort/retention models.

All downstream analysis branches import from this package so that they share a
single, tested parser. If the GA4 export format drifts, it only has to be fixed
in one place.
"""

from .io import (
    parse_snapshot,
    SnapshotBundle,
    default_snapshot_path,
)

__all__ = [
    "parse_snapshot",
    "SnapshotBundle",
    "default_snapshot_path",
]
