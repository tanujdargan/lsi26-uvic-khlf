"""CLI: `python -m upopolis <command>` — quick interactive inspection."""

from __future__ import annotations

import json
import sys

from .io import parse_ga4_export
from .quality import (
    compute_summary,
    country_distribution,
    channel_concentration,
    daily_series_checks,
)
from .retention import dual_outcome_reframe, dau_returning_fraction
from .schema import validate_ga4_export


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    bundle = parse_ga4_export()
    if cmd == "summary":
        print(json.dumps(compute_summary(bundle).as_dict(), indent=2))
    elif cmd == "validate":
        problems = validate_ga4_export(bundle)
        if not problems:
            print("OK — no schema issues found")
            return 0
        for p in problems:
            print(f"  - {p}")
        return 1
    elif cmd == "countries":
        print(country_distribution(bundle).to_string(index=False))
    elif cmd == "channels":
        print(json.dumps(channel_concentration(bundle), indent=2))
    elif cmd == "series":
        print(json.dumps(daily_series_checks(bundle), indent=2))
    elif cmd == "retention":
        est = dual_outcome_reframe(bundle)
        print(json.dumps(est.__dict__, indent=2))
        print(f"\nDAU returning fraction: {dau_returning_fraction(bundle):.4f}")
    elif cmd == "sections":
        print(bundle.summary().to_string(index=False))
    else:
        print(f"unknown command: {cmd}", file=sys.stderr)
        print("available: summary validate countries channels series retention sections", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
