"""Executive Overview — stakeholder-friendly summary of the project."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from upopolis.dashboard_charts import (
    raw_vs_bot_aware_chart,
    sensitivity_chart,
    style_axes,
)
from upopolis.dashboard_data import (
    build_daily_frame,
    daily_with_quality,
    load_audit_summary,
    load_baseline_comparison,
    load_bundle,
    load_engagement_summary,
)
from upopolis.dashboard_metrics import (
    comparison_table,
    core_kpis,
    format_kpi_value,
)
from upopolis.dashboard_ui import (
    callout,
    configure_page,
    metric_row,
    page_header,
    section_header,
    sidebar_filters,
)


configure_page("Executive Overview")
page_header(
    "Executive Overview",
    "Headline findings from the Upopolis GA4 analytics project.",
)

bundle = load_bundle()
daily = build_daily_frame(bundle)
daily_q = daily_with_quality(bundle)
comparison = load_baseline_comparison()
audit = load_audit_summary()
engagement = load_engagement_summary()

date_min = daily["Date"].min().date()
date_max = daily["Date"].max().date()

filters = sidebar_filters(
    date_min, date_max,
    show_view=False, show_smoothing=True, show_top_n=False,
    page_label="Executive Overview",
)

# --------------------------------------------------------------------------
# Dataset coverage
# --------------------------------------------------------------------------

section_header("Dataset coverage")

kpis = core_kpis(daily)
metric_row([
    ("Date range", f"{date_min:%b %d, %Y} → {date_max:%b %d, %Y}", None),
    ("Days of data", f"{kpis.days:,}", None),
    ("Total active users", f"{kpis.total_active:,}", None),
    ("Total new users", f"{kpis.total_new:,}", None),
])
metric_row([
    ("Avg DAU (raw)", f"{kpis.avg_daily_active:.1f}", None),
    ("Median DAU (raw)", f"{kpis.median_daily_active:.0f}", None),
    ("Peak DAU (raw)", f"{kpis.peak_dau:,}",
     kpis.peak_dau_date.strftime("%b %d, %Y") if kpis.peak_dau_date is not None else None),
    ("Est. returning users", f"{kpis.total_returning:,}",
     f"{kpis.returning_share * 100:.1f}% of activity"),
])

# --------------------------------------------------------------------------
# Headline findings
# --------------------------------------------------------------------------

section_header("Headline findings")

findings = [
    (
        "Multi-year scale",
        f"Upopolis has been live for {kpis.days:,} days, accumulating "
        f"{kpis.total_active:,} active-user days. The platform is no longer "
        "early-stage — there is enough history to support trend analysis."),
    (
        "Traffic-quality concerns are material",
        (f"The audit flags **{audit.get('rule_based_bot_suspicious_days', 0)} days "
         f"({audit.get('rule_based_bot_suspicious_share', 0) * 100:.1f}%) as "
         "bot-suspicious**, plus a further "
         f"{audit.get('rule_based_uncertain_days', 0)} as uncertain. "
         "Headline GA4 numbers should not be quoted without filtering.")
        if audit else
        "Audit artifacts not found — see the Traffic Quality Audit page."),
    (
        "Bot-aware filtering moves the numbers",
        (f"Excluding bot-suspicious days drops avg DAU from "
         f"{engagement['baseline_metrics']['raw_baseline']['avg_daily_active_users']:.1f} "
         f"to {engagement['baseline_metrics']['bot_aware_baseline']['avg_daily_active_users']:.1f}, "
         f"and peak DAU from "
         f"{engagement['baseline_metrics']['raw_baseline']['peak_dau']:,} to "
         f"{engagement['baseline_metrics']['bot_aware_baseline']['peak_dau']:,}. "
         "The 'real' platform is smaller than the raw curve suggests.")
        if engagement else
        "Bot-aware engagement summary not found."),
    (
        "Engagement and retention remain weak",
        "Even on the bot-aware view, average engagement-per-active-user is "
        "near zero seconds and Week-1 retention is below 1%. Cohort granularity "
        "prevents day-level retention filtering, so retention numbers should "
        "be treated as upper bounds on noise rather than signals of engagement."),
]

for title, body in findings:
    st.markdown(f"**{title}** — {body}")
    st.markdown("")

# --------------------------------------------------------------------------
# Raw vs bot-aware comparison
# --------------------------------------------------------------------------

section_header(
    "Raw vs bot-aware comparison",
    "Same dataset, two interpretations.",
)

if comparison is not None and not comparison.empty:
    pretty = comparison_table(comparison)
    formatted = pretty.copy()
    for col in formatted.columns:
        formatted[col] = [format_kpi_value(idx, v)
                          for idx, v in zip(pretty.index, formatted[col])]
    st.dataframe(formatted, width='stretch')

    st.plotly_chart(
        sensitivity_chart(
            comparison,
            metrics=["avg_daily_active_users", "median_daily_active_users",
                     "peak_dau", "returning_activity_share"],
            title="How KPIs shift as suspicious days are excluded",
        ),
        width='stretch',
    )
else:
    callout(
        "Baseline comparison artifacts not found under "
        "<code>analysis/bot_aware_engagement_baseline/</code>. The Bot-Aware "
        "Baseline page will fall back to raw numbers.",
        kind="warn",
    )

# Time-series overlay
if daily_q is not None and "traffic_quality_label" in daily_q.columns:
    st.plotly_chart(
        raw_vs_bot_aware_chart(daily_q, smoothing=filters.smoothing,
                               title="Raw vs Bot-aware daily active users (smoothed)"),
        width='stretch',
    )

# --------------------------------------------------------------------------
# Final recommendations
# --------------------------------------------------------------------------

section_header("Final recommendations")

callout(
    "<strong>Trust:</strong> the directional pattern (long-term growth, "
    "school-day rhythm, channel concentration in Direct + Organic Search) "
    "holds under bot-aware filtering. Country mix and content distribution "
    "are also stable.",
    kind="good",
)

callout(
    "<strong>Treat with caution:</strong> raw peak DAU numbers, weekend "
    "spikes, and any single-day records — these are most affected by the "
    "bot-suspicious days. Engagement-time and retention metrics are weak "
    "in both views and should not be cited without context.",
    kind="warn",
)

callout(
    "<strong>Next steps before disengagement modelling:</strong>"
    "<ol>"
    "<li>Validate the audit thresholds against a labeled sample of days "
    "(e.g., known campaigns vs known bot incidents).</li>"
    "<li>Decide whether modelling targets the bot-aware or conservative view "
    "— this affects feature distributions materially.</li>"
    "<li>Capture user-level GA4 export (events, IDs) so cohort retention can "
    "be filtered at the day level instead of week level.</li>"
    "<li>Document the chosen baseline in the model card so downstream "
    "stakeholders interpret outputs correctly.</li>"
    "</ol>",
    kind="info",
)

st.divider()
st.caption(
    f"Source artifacts: `analysis/bot_traffic_quality_audit/`, "
    f"`analysis/bot_aware_engagement_baseline/` · raw GA4 from "
    f"`data/full_data.csv`."
)
