"""Data-quality audit for the canonical Upopolis GA4 export.

Generates the evidence underlying `DATA_QUALITY_REPORT.md`: charts, JSON
artifacts, and stdout-printable tables. Designed to be idempotent — running it
a second time overwrites all charts from scratch.

Run with:
    .venv/bin/python analysis/dq_audit/run.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from upopolis import parse_ga4_export
from upopolis.plotting import UPOPOLIS_PALETTE, apply_style
from upopolis.quality import (
    compute_summary,
    country_distribution,
    channel_concentration,
    daily_series_checks,
    weekday_pattern,
)
from upopolis.retention import dual_outcome_reframe, dau_returning_fraction
from upopolis.schema import validate_ga4_export

HERE = Path(__file__).parent
CHARTS = HERE / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

# Canonical cloud-hub ISO country codes whose GA4 presence on a Canadian
# pediatric platform is presumptive-bot until linked to a real partnership.
PRESUMPTIVE_CLOUD_HUBS = {"CN", "SG", "HK", "RU", "KZ"}


def main() -> None:
    apply_style()
    bundle = parse_ga4_export()
    artifacts: dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. Window reality check
    # ------------------------------------------------------------------
    summary = compute_summary(bundle)
    artifacts["summary"] = summary.as_dict()
    schema_problems = validate_ga4_export(bundle)
    artifacts["schema_problems"] = schema_problems

    # ------------------------------------------------------------------
    # 2. Country distribution + plausibility
    # ------------------------------------------------------------------
    cd = country_distribution(bundle)
    cd = cd.copy()
    cd["presumptive_cloud_hub"] = cd["Country ID"].isin(PRESUMPTIVE_CLOUD_HUBS)
    cd.to_csv(HERE / "country_distribution.csv", index=False)

    top = cd.nlargest(15, "Active users")
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = [
        UPOPOLIS_PALETTE["bad"] if inv else UPOPOLIS_PALETTE["terra"]
        for inv in top["presumptive_cloud_hub"]
    ]
    ax.barh(top["Country ID"][::-1], top["Active users"][::-1], color=colors[::-1])
    for i, (country, users, share) in enumerate(
        zip(top["Country ID"][::-1], top["Active users"][::-1], top["share"][::-1])
    ):
        ax.text(users + 5, i, f"{users}  ({share*100:.1f}%)", va="center", fontsize=9)
    ax.set_xlabel("Active users (28-day window)")
    ax.set_title("Top 15 countries by active users — red = presumptive cloud hub")
    ax.set_xlim(0, top["Active users"].max() * 1.25)
    fig.tight_layout()
    fig.savefig(CHARTS / "01_country_distribution.png")
    plt.close(fig)

    # APAC vs NA share
    apac_share = cd[cd["Country ID"].isin(PRESUMPTIVE_CLOUD_HUBS)]["share"].sum()
    na_share = cd[cd["Country ID"].isin({"CA", "US"})]["share"].sum()
    row_share = 1 - apac_share - na_share
    artifacts["geo_shares"] = {
        "apac_presumptive_cloud_hubs": round(apac_share, 4),
        "north_america": round(na_share, 4),
        "rest_of_world": round(row_share, 4),
    }

    # ------------------------------------------------------------------
    # 3. Bot-plausibility indicators
    # ------------------------------------------------------------------
    # Views per session (very low = likely bots)
    sess = summary.sessions_total
    views_per_session = summary.pages_total_views / sess if sess else 0
    # Sessions per active user
    sessions_per_active = sess / summary.active_users_total if summary.active_users_total else 0
    # New-user ratio (90% = near-zero cookie persistence)
    new_ratio = summary.new_users_ratio
    # Engagement time (0s = GA4 sees no scroll/click events at all)
    engagement = summary.engagement_time_avg_seconds

    bot_signals = {
        "views_per_session": round(views_per_session, 3),
        "sessions_per_active_user": round(sessions_per_active, 3),
        "new_user_ratio": round(new_ratio, 4),
        "avg_engagement_seconds": round(engagement, 2),
        "apac_cloud_hub_share": round(apac_share, 4),
        "top_country_share": round(summary.top_country_share, 4),
        "junk_title_view_share": round(summary.test_event_ratio, 4),
    }
    # Heuristic bot-score (0..1). Each signal contributes independently;
    # this is a Bayesian-lite composite, not a claim to ground truth.
    score = 0.0
    score += 0.20 * (views_per_session < 2.0)
    score += 0.20 * (engagement < 5.0)
    score += 0.20 * (new_ratio > 0.85)
    score += 0.20 * (apac_share > 0.30)
    score += 0.10 * (summary.top_country_share > 0.20)
    score += 0.10 * (summary.test_event_ratio > 0.02)
    bot_signals["composite_bot_suspicion_score"] = round(score, 2)
    artifacts["bot_signals"] = bot_signals

    fig, ax = plt.subplots(figsize=(10, 5))
    signals = [
        ("Views / session", views_per_session, 2.0, "≥2"),
        ("Engagement sec", engagement, 10.0, "≥10"),
        ("New user ratio", new_ratio, 0.70, "≤0.7"),
        ("APAC cloud-hub share", apac_share, 0.10, "≤0.1"),
        ("Top-country share", summary.top_country_share, 0.25, "≤0.25"),
        ("Junk-title view share", summary.test_event_ratio, 0.01, "≤0.01"),
    ]
    names = [s[0] for s in signals]
    values = [s[1] for s in signals]
    thresh = [s[2] for s in signals]
    # Normalize each metric to [0,1] where 1 = most suspicious
    def _normalize(val, limit, inverted):
        if inverted:
            return min(max((limit - val) / limit if limit else 0, 0), 1)
        return min(max((val - limit) / max(limit, 0.01), 0), 1)
    suspicion = []
    inverted_flags = [True, True, False, False, False, False]
    for v, lim, inv in zip(values, thresh, inverted_flags):
        suspicion.append(_normalize(v, lim, inv))
    colors = [
        UPOPOLIS_PALETTE["good"] if s < 0.33
        else UPOPOLIS_PALETTE["warn"] if s < 0.66
        else UPOPOLIS_PALETTE["bad"]
        for s in suspicion
    ]
    ax.barh(names[::-1], suspicion[::-1], color=colors[::-1])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Normalized suspicion (0 = healthy, 1 = most suspicious)")
    ax.set_title(
        f"Bot-plausibility signals — composite score {score:.2f}/1.00"
    )
    for i, (v, lim, s) in enumerate(zip(values[::-1], thresh[::-1], suspicion[::-1])):
        ax.text(s + 0.02, i, f"obs={v:.3g}  thresh={lim:g}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS / "02_bot_signals.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Retention framing reconciliation
    # ------------------------------------------------------------------
    raw_pct_series = _per_cohort_retention(bundle)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(
        raw_pct_series["cohort"],
        raw_pct_series["week1_pct"] * 100,
        color=UPOPOLIS_PALETTE["bad"],
        alpha=0.85,
    )
    ax.set_ylabel("Week-1 return rate (%)")
    ax.set_title("Raw Week-1 cohort return rate — per weekly cohort")
    for bar, v in zip(ax.patches, raw_pct_series["week1_pct"] * 100):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{v:.2f}%",
            ha="center",
            fontsize=9,
        )
    ax.set_ylim(0, max(raw_pct_series["week1_pct"].max() * 100 * 1.6, 2))
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(CHARTS / "03_cohort_retention.png")
    plt.close(fig)

    est = dual_outcome_reframe(bundle)
    artifacts["retention"] = {
        "raw_week1_pct": est.raw_week1_pct,
        "discharge_adjusted_week1_pct": est.discharge_adjusted_week1_pct,
        "upper_bound_week1_pct": est.upper_bound_week1_pct,
        "dau_returning_fraction_pct": round(dau_returning_fraction(bundle) * 100, 3),
        "existing_report_claim_pct": 15.9,
        "notes": est.notes,
    }

    # Side-by-side: show the four different numbers that all get called "retention"
    labels = [
        "Raw cohort\n(Week-1 / Week-0)",
        "Discharge-adjusted\n(model A1)",
        "Upper bound\n(no hospital users)",
        "DAU returning\n(active - new)/active",
        "Existing report\nclaim",
    ]
    values = [
        est.raw_week1_pct,
        est.discharge_adjusted_week1_pct,
        est.upper_bound_week1_pct,
        artifacts["retention"]["dau_returning_fraction_pct"],
        15.9,
    ]
    colors = [
        UPOPOLIS_PALETTE["bad"],
        UPOPOLIS_PALETTE["warn"],
        UPOPOLIS_PALETTE["terra"],
        UPOPOLIS_PALETTE["info"],
        UPOPOLIS_PALETTE["grey"],
    ]
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, values, color=colors)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.2,
            f"{v:.1f}%",
            ha="center",
            fontsize=11,
            weight="bold",
        )
    ax.set_ylabel("Retention (%) — mind the axis")
    ax.set_title("Five different numbers that all get called 'retention'")
    ax.set_ylim(0, max(values) * 1.25)
    fig.tight_layout()
    fig.savefig(CHARTS / "04_retention_framings.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Weekday pattern reinterpretation
    # ------------------------------------------------------------------
    w = weekday_pattern(bundle)
    fig, ax = plt.subplots(figsize=(10, 5))
    dow_colors = [
        UPOPOLIS_PALETTE["terra"] if not we else UPOPOLIS_PALETTE["grey"]
        for we in w["is_weekend"]
    ]
    ax.bar(w["day"], w["active_users_mean"], color=dow_colors)
    for x, v in zip(range(len(w)), w["active_users_mean"]):
        ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=10)
    ax.set_ylabel("Avg active users")
    ax.set_title("Day-of-week pattern — peak Wed, trough Sun (or is it bot traffic hours?)")
    fig.tight_layout()
    fig.savefig(CHARTS / "05_weekday_pattern.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 6. Engagement-time anomaly + events
    # ------------------------------------------------------------------
    et = bundle.engagement_time_daily
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(
        et["Date"],
        et["Average engagement time per active user"],
        color=UPOPOLIS_PALETTE["bad"],
        marker="o",
    )
    ax.set_title("Average engagement time per active user — GA4 reports 0 seconds every day")
    ax.set_ylabel("seconds")
    ax.set_ylim(-0.5, 1)
    fig.tight_layout()
    fig.savefig(CHARTS / "06_engagement_time.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 7. Junk-title audit
    # ------------------------------------------------------------------
    pv = bundle.page_views
    import re
    patterns = [
        r"^test\b", r"\btest\b", r"fghfghfg", r"^second document",
        r"^\.", r"^lorem ipsum",
    ]
    pr = [re.compile(p, flags=re.IGNORECASE) for p in patterns]
    junk_mask = pv["Page title and screen class"].apply(
        lambda s: any(p.search(str(s)) for p in pr)
    )
    junk = pv[junk_mask].copy()
    junk.to_csv(HERE / "junk_titles.csv", index=False)

    # ------------------------------------------------------------------
    # 8. Retention cohort non-monotonicity
    # ------------------------------------------------------------------
    retention = bundle.retention_cohorts
    weeks = [c for c in retention.columns if c.startswith("Week ")]
    nonmono_rows = []
    for _, row in retention.iterrows():
        last = float("inf")
        for w_col in weeks:
            v = row[w_col]
            if v == -1:
                break
            if v > last:
                nonmono_rows.append(
                    {
                        "cohort": row["Date"],
                        "week": w_col,
                        "previous": last,
                        "current": v,
                    }
                )
                break
            last = v
    artifacts["retention_nonmonotonic"] = nonmono_rows

    # Heatmap of cohort retention
    weeks = [c for c in retention.columns if c.startswith("Week ")]
    ret_pct = retention[weeks].replace(-1, np.nan).div(
        retention["Week 0"], axis=0
    ) * 100
    ret_pct.index = retention["Date"]
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(ret_pct.values, aspect="auto", cmap="OrRd", vmin=0, vmax=20)
    ax.set_xticks(range(len(weeks)))
    ax.set_xticklabels(weeks)
    ax.set_yticks(range(len(ret_pct)))
    ax.set_yticklabels(ret_pct.index, fontsize=9)
    for i in range(ret_pct.shape[0]):
        for j in range(ret_pct.shape[1]):
            v = ret_pct.values[i, j]
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if v > 8 else "black",
                )
    ax.set_title("Cohort retention heatmap — %  of Week 0 active at Week N")
    plt.colorbar(im, ax=ax, label="%")
    fig.tight_layout()
    fig.savefig(CHARTS / "07_cohort_heatmap.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Save all numeric artifacts for downstream consumers
    # ------------------------------------------------------------------
    artifacts["channels"] = channel_concentration(bundle)
    artifacts["daily_series"] = daily_series_checks(bundle)
    (HERE / "artifacts.json").write_text(json.dumps(artifacts, indent=2, default=str))

    print("=" * 60)
    print("DQ AUDIT COMPLETE")
    print("=" * 60)
    print(f"window: {summary.window_start} to {summary.window_end} ({summary.window_days}d)")
    print(f"active users total (28d sum): {summary.active_users_total}")
    print(f"new users total           : {summary.new_users_total}")
    print(f"new-user ratio            : {summary.new_users_ratio:.1%}")
    print()
    print("RETENTION NUMBERS THAT GET CONFLATED:")
    print(f"  raw Week-1 cohort          : {est.raw_week1_pct:.2f}%")
    print(f"  DAU returning fraction     : {dau_returning_fraction(bundle)*100:.2f}%")
    print(f"  discharge-adjusted         : {est.discharge_adjusted_week1_pct:.2f}%")
    print(f"  upper bound (no hosp users): {est.upper_bound_week1_pct:.2f}%")
    print(f"  existing report claim      : 15.90%")
    print()
    print(f"bot-suspicion composite: {score:.2f} / 1.00")
    print(f"  views/session         : {views_per_session:.2f}")
    print(f"  engagement seconds    : {engagement:.2f}")
    print(f"  new-user ratio        : {new_ratio:.1%}")
    print(f"  APAC cloud-hub share  : {apac_share:.1%}")
    print(f"  top country           : {summary.top_country} @ {summary.top_country_share:.1%}")
    print()
    print(f"schema problems: {len(schema_problems)}")
    for p in schema_problems:
        print(f"  - {p}")
    print()
    print(f"non-monotonic cohort rows: {len(nonmono_rows)}")
    print(f"junk page titles: {len(junk)} rows, {junk['Views'].sum()} views")
    print()
    print(f"charts written to {CHARTS}")
    print(f"artifacts.json    -> {HERE / 'artifacts.json'}")


def _per_cohort_retention(bundle) -> pd.DataFrame:
    r = bundle.retention_cohorts
    out = r[["Date", "Week 0", "Week 1"]].copy()
    out = out[out["Week 1"] != -1]
    out.columns = ["cohort", "week0", "week1"]
    out["week1_pct"] = out["week1"] / out["week0"]
    return out


if __name__ == "__main__":
    main()
