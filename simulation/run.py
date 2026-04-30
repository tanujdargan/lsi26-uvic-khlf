"""CLI entry point for the synthetic event simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style

from .calibration import compare_to_snapshot
from .generate import generate_events

OUT_DIR = Path("data/synthetic")
CHART_DIR = Path("analysis/synthetic_events/charts")


def main() -> int:
    apply_style()
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("generating synthetic Upopolis events...")
    table = generate_events(output_path=OUT_DIR / "events.parquet")
    print(f"  users: {len(table.users)}")
    print(f"  sessions: {len(table.events)}")

    cal = compare_to_snapshot(table)
    print()
    print("CALIBRATION REPORT")
    print(json.dumps(cal.as_dict(), indent=2))

    # Save calibration report
    (OUT_DIR / "calibration.json").write_text(json.dumps(cal.as_dict(), indent=2))

    # Plot: synthetic vs observed daily DAU
    bundle_active = table.daily_active.set_index("Date")["Active users"]

    import pandas as pd
    from upopolis import parse_ga4_export
    obs = parse_ga4_export().active_users_daily.set_index("Date")["Active users"]

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(bundle_active.index, bundle_active.values, color=UPOPOLIS_PALETTE["terra"], label="synthetic DAU", linewidth=2)
    ax.plot(obs.index, obs.values, color=UPOPOLIS_PALETTE["ink"], label="observed DAU", linewidth=2, linestyle="--")
    ax.set_title("Synthetic vs observed daily active users")
    ax.set_ylabel("Active users")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "01_synthetic_vs_observed_dau.png")
    plt.close(fig)

    # Plot: role breakdown
    role_counts = table.users.groupby("role").size().sort_values()
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [UPOPOLIS_PALETTE["bad"] if r == "bot" else UPOPOLIS_PALETTE["terra"] for r in role_counts.index]
    ax.barh(role_counts.index, role_counts.values, color=colors)
    for i, v in enumerate(role_counts.values):
        ax.text(v + 10, i, str(int(v)), va="center", fontsize=9)
    ax.set_title(f"Synthetic user roles (n={len(table.users)})")
    ax.set_xlabel("n users")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "02_user_roles.png")
    plt.close(fig)

    # Plot: country distribution (synthetic)
    country_counts = table.users.groupby("country").size().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(country_counts.index, country_counts.values, color=UPOPOLIS_PALETTE["terra"])
    for i, (c, v) in enumerate(country_counts.items()):
        ax.text(i, v + 15, str(int(v)), ha="center", fontsize=9)
    ax.set_title("Synthetic country distribution")
    ax.set_ylabel("n users")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "03_synthetic_countries.png")
    plt.close(fig)

    print()
    print(f"parquet:    {OUT_DIR / 'events.parquet'}")
    print(f"users:      {OUT_DIR / 'users.parquet'}")
    print(f"calibration: {OUT_DIR / 'calibration.json'}")
    print(f"charts:     {CHART_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
