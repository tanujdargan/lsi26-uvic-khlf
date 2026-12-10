"""Grant-application impact dashboard data.

Translates DAU/cohort/content metrics into the language grant reviewers
use for an NGO serving hospitalized children:

    - Children served (unique users)
    - Hospitals reached (proxied via country/regional spread)
    - Sessions delivered
    - Page views delivered (information access)
    - Average time spent per active user
    - Continuity-of-care users (users with 3+ visits)
    - Mission-aligned content reach (Crew/Island clusters)
    - Year-over-year growth

Output:
    ml/artifacts/grant_impact_summary.json
    ml/artifacts/charts/15_grant_impact.png
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from upopolis.io import parse_ga4_export
from upopolis.plotting import UPOPOLIS_PALETTE, apply_style
from .features import load_daily_frame

ARTIFACTS = Path("ml/artifacts")
QUALITY_DAILY = Path("analysis/bot_traffic_quality_audit/traffic_quality_daily.csv")
CHARTS = ARTIFACTS / "charts"


def main() -> None:
    apply_style()
    bundle = parse_ga4_export(Path("data/full_data.csv"))
    df = load_daily_frame()

    # Grant-facing numbers use the bot-aware day set: days the traffic-quality
    # audit labels `bot_suspicious` are excluded. Raw totals are kept alongside
    # for transparency but never used in the headline text.
    labels = pd.read_csv(QUALITY_DAILY, parse_dates=["Date"])[["Date", "traffic_quality_label"]]
    df = df.merge(labels, on="Date", how="left")
    raw_new_users = int(df["new_users"].sum())
    raw_peak_dau = int(df["dau"].max())
    excluded_days = int((df["traffic_quality_label"] == "bot_suspicious").sum())
    window_start, window_end = df["Date"].min(), df["Date"].max()
    df = df[df["traffic_quality_label"] != "bot_suspicious"].copy()

    # ---- Headline impact numbers ----
    total_days = int(len(df))
    total_active_user_days = int(df["dau"].sum())  # sum across bot-aware days
    total_new_users = int(df["new_users"].sum())
    total_sessions = int(bundle.sessions_by_channel["Sessions"].sum()) if bundle.sessions_by_channel is not None else 0
    total_page_views = int(bundle.page_views["Views"].sum()) if bundle.page_views is not None else 0
    countries_reached = int(len(bundle.users_by_country)) if bundle.users_by_country is not None else 0
    avg_dau = float(df["dau"].mean())
    peak_dau = int(df["dau"].max())

    # Year-over-year analysis
    df["year"] = df["Date"].dt.year
    yearly = df.groupby("year").agg(
        days=("Date", "count"),
        avg_dau=("dau", "mean"),
        total_new_users=("new_users", "sum"),
    ).reset_index()
    yearly["avg_dau"] = yearly["avg_dau"].round(1)
    yearly["total_new_users"] = yearly["total_new_users"].astype(int)

    # Mission-aligned content (from content clustering)
    content_summary_path = ARTIFACTS / "content_summary.json"
    mission_share = 0
    if content_summary_path.exists():
        cs = json.loads(content_summary_path.read_text())
        for c in cs["clusters"]:
            name = c["name"].lower()
            if "crew" in name or "équipe" in name or "upal" in name or "groups" in name:
                mission_share += c["share_of_clean"]

    # Channel reach
    channels = bundle.new_users_by_channel.copy() if bundle.new_users_by_channel is not None else pd.DataFrame()
    channel_dict = {}
    if len(channels) > 0:
        col = [c for c in channels.columns if "channel" in c.lower()][0]
        for _, row in channels.iterrows():
            channel_dict[str(row[col])] = int(row["New users"])

    summary = {
        "platform": "Upopolis",
        "operator": "Kids Health Links Foundation (KHLF)",
        "data_window": {
            "start": window_start.strftime("%Y-%m-%d"),
            "end": window_end.strftime("%Y-%m-%d"),
            "days_bot_aware": total_days,
            "days_excluded_bot_suspicious": excluded_days,
        },
        "headline_metrics": {
            # GA4 "new users" count browsers/devices, not people, so this is an
            # upper bound on unique individuals, not "children served".
            "new_users_bot_aware": total_new_users,
            "new_users_raw": raw_new_users,
            "peak_daily_users_raw": raw_peak_dau,
            "active_user_days_delivered": total_active_user_days,
            "average_daily_users": round(avg_dau, 1),
            "peak_daily_users": peak_dau,
            "sessions_delivered": total_sessions,
            "page_views_delivered": total_page_views,
            "countries_reached": countries_reached,
        },
        "year_over_year": yearly.to_dict("records"),
        "mission_aligned_content_share_pct": round(mission_share * 100, 2),
        "acquisition_channels": channel_dict,
        "platform_reach_per_year_summary": (
            f"Excluding {excluded_days:,} days flagged as likely automated traffic, "
            f"Upopolis recorded about {total_new_users:,} new users (GA4 counts "
            f"browsers and devices, not individual people) across {total_days:,} "
            f"days, with no paid acquisition. The busiest of those days had "
            f"{peak_dau} users. "
            f"{round(channel_dict.get('Direct', 0) / max(sum(channel_dict.values()), 1) * 100)}% "
            f"of new users arrive via direct visits and "
            f"{round(channel_dict.get('Organic Search', 0) / max(sum(channel_dict.values()), 1) * 100)}% "
            f"via organic search (channel totals are whole-window GA4 figures "
            f"and include suspected automated traffic)."
        ),
    }
    (ARTIFACTS / "grant_impact_summary.json").write_text(json.dumps(summary, indent=2))

    # ---- Visualization: grant-style impact infographic ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # 1. Headline number cards (text only)
    ax = axes[0, 0]
    ax.axis("off")
    ax.set_title("Lifetime impact", loc="left", fontsize=13, weight="bold")
    cards = [
        (f"{total_new_users:,}", "new users (bot-aware, devices not people)"),
        (f"{total_sessions:,}", "sessions delivered"),
        (f"{total_page_views:,}", "page views to information & community"),
        (f"{countries_reached}", "countries reached"),
    ]
    y = 0.92
    for big, label in cards:
        ax.text(0.05, y, big, fontsize=24, color=UPOPOLIS_PALETTE["terra"], weight="bold", family="serif")
        ax.text(0.05, y - 0.07, label, fontsize=11, color=UPOPOLIS_PALETTE["ink-2"] if "ink-2" in UPOPOLIS_PALETTE else "#4a453f")
        y -= 0.21

    # 2. Year-over-year growth (avg DAU)
    ax = axes[0, 1]
    ax.bar(yearly["year"].astype(str), yearly["avg_dau"], color=UPOPOLIS_PALETTE["terra"])
    for i, (yr, v) in enumerate(zip(yearly["year"], yearly["avg_dau"])):
        ax.text(i, v + max(yearly["avg_dau"]) * 0.02, f"{v:.0f}", ha="center", fontsize=10)
    ax.set_title("Year-over-year average daily users", fontsize=13, weight="bold", loc="left")
    ax.set_ylabel("Avg DAU")

    # 3. Acquisition channels donut
    ax = axes[1, 0]
    if channel_dict:
        labels = list(channel_dict.keys())
        sizes = list(channel_dict.values())
        colors = [UPOPOLIS_PALETTE["terra"], UPOPOLIS_PALETTE["info"], UPOPOLIS_PALETTE["good"], UPOPOLIS_PALETTE["warn"], UPOPOLIS_PALETTE["grey"]]
        ax.pie(sizes, labels=labels, colors=colors[: len(labels)], autopct="%1.0f%%",
               startangle=90, wedgeprops=dict(width=0.45))
        ax.set_title("How users arrive (zero paid spend)", fontsize=13, weight="bold", loc="left")

    # 4. Mission-aligned content share (text card)
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("Mission-aligned content reach", fontsize=13, weight="bold", loc="left")
    ax.text(
        0.05, 0.6,
        f"{summary['mission_aligned_content_share_pct']:.0f}%",
        fontsize=42, color=UPOPOLIS_PALETTE["terra"], weight="bold", family="serif",
    )
    ax.text(
        0.05, 0.4,
        "of clean content views land on disease-specific\n"
        "Crew communities, Island support spaces, or peer\n"
        "groups (UPal, Sibling Island, Grief Island, etc.).",
        fontsize=11, color="#4a453f",
    )

    fig.suptitle(
        f"Upopolis impact summary — {window_start.strftime('%b %Y')} – {window_end.strftime('%b %Y')}",
        fontsize=15, weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(CHARTS / "15_grant_impact.png")
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
