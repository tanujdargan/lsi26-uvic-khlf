"""Bot-Aware Baseline — port of `notebooks/bot_aware_engagement_baseline.ipynb`.

Three side-by-side views of the engagement series: raw, bot-aware (drop
suspicious days), and conservative (only days labeled likely_human_or_normal).
This is the page where stakeholders can see *how much filtering moves things*.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from upopolis.dashboard_charts import (
    country_bar_with_review,
    content_bar_with_suspicion,
    engagement_framework_chart,
    kpi_comparison_bars,
    raw_vs_bot_aware_chart,
    rolling_share_chart,
    sensitivity_chart,
    style_axes,
)
from upopolis.dashboard_data import (
    daily_with_quality,
    filter_by_date,
    load_baseline_comparison,
    load_bundle,
    load_content_baseline,
    load_country_baseline,
    load_daily_baseline,
    load_engagement_summary,
    load_retention_summary,
)
from upopolis.dashboard_metrics import (
    comparison_table,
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


configure_page("Bot-Aware Baseline")
page_header(
    "Bot-Aware engagement baseline",
    "Three views of the same dataset: raw, bot-aware (drop suspicious), and "
    "conservative (only likely_human_or_normal).",
)

bundle = load_bundle()
daily_q = daily_with_quality(bundle)
daily_baseline = load_daily_baseline()
comparison = load_baseline_comparison()
country_baseline = load_country_baseline()
content_baseline = load_content_baseline()
retention_summary = load_retention_summary()
engagement = load_engagement_summary()

if daily_baseline is None or comparison is None:
    callout(
        "Baseline artifacts not found under "
        "<code>analysis/bot_aware_engagement_baseline/</code>. Run "
        "<code>notebooks/bot_aware_engagement_baseline.ipynb</code> first.",
        kind="danger",
    )
    st.stop()

date_min = daily_baseline["Date"].min().date()
date_max = daily_baseline["Date"].max().date()
filters = sidebar_filters(
    date_min, date_max,
    show_view=False, show_smoothing=True, show_top_n=True,
    page_label="Bot-Aware Baseline",
)
baseline_f = filter_by_date(daily_baseline, filters.date_min, filters.date_max)

tabs = st.tabs([
    "Baseline Framing", "Daily Baseline", "Three Views", "Core Metrics",
    "Raw vs Bot-Aware", "New vs Returning", "Content Baseline",
    "Country Baseline", "Retention Caution", "Engagement Framework",
    "Key Findings",
])

# --- Baseline Framing tab ---
with tabs[0]:
    section_header("Why three views?")
    st.markdown(
        "**Raw** keeps every day in the data — the GA4 export verbatim.\n\n"
        "**Bot-aware** removes days flagged as `bot_suspicious` by the audit. "
        "It's the recommended default for stakeholder-facing numbers.\n\n"
        "**Conservative** keeps only days labeled `likely_human_or_normal` "
        "and drops both bot-suspicious *and* uncertain days. It's more honest "
        "about what we don't know — but discards roughly half of the days, "
        "which makes it noisy for cohort and content analyses."
    )

    if engagement:
        days = {
            "Raw": engagement["baseline_metrics"]["raw_baseline"]["days_included"],
            "Bot-aware": engagement["baseline_metrics"]["bot_aware_baseline"]["days_included"],
            "Conservative": engagement["baseline_metrics"]["conservative_baseline"]["days_included"],
        }
        st.markdown("**Days kept by each view:**")
        for name, d in days.items():
            st.markdown(f"- {name}: **{d:,} days**")

# --- Daily Baseline tab ---
with tabs[1]:
    section_header("Daily engagement baseline table",
                   "Per-day frame with suspicion score, label, and engagement category.")
    columns_to_show = [c for c in [
        "Date", "active_users", "new_users", "engagement_seconds",
        "active_users_7d", "active_users_30d", "est_returning_users",
        "new_user_share", "returning_user_share",
        "bot_suspicion_score", "traffic_quality_label",
        "arima_anomaly", "day_engagement_category",
    ] if c in baseline_f.columns]
    st.dataframe(
        baseline_f[columns_to_show].sort_values("Date", ascending=False),
        width='stretch', height=440, hide_index=True,
    )

# --- Three Views tab ---
with tabs[2]:
    section_header("Three views — side-by-side")
    if comparison is not None and not comparison.empty:
        pretty = comparison_table(comparison)
        formatted = pretty.copy()
        for col in formatted.columns:
            formatted[col] = [format_kpi_value(idx, v)
                              for idx, v in zip(pretty.index, formatted[col])]
        st.dataframe(formatted, width='stretch')

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(kpi_comparison_bars(comparison,
                                            "avg_daily_active_users",
                                            title="Avg daily active users"),
                        width='stretch')
        st.plotly_chart(kpi_comparison_bars(comparison, "peak_dau",
                                            title="Peak DAU"),
                        width='stretch')
    with col2:
        st.plotly_chart(kpi_comparison_bars(comparison,
                                            "median_daily_active_users",
                                            title="Median daily active users"),
                        width='stretch')
        st.plotly_chart(kpi_comparison_bars(comparison,
                                            "returning_activity_share",
                                            title="Returning activity share"),
                        width='stretch')

# --- Core Metrics tab ---
with tabs[3]:
    section_header("Core metrics across views")
    st.plotly_chart(
        sensitivity_chart(comparison,
                          metrics=["total_active_user_days",
                                   "avg_daily_active_users",
                                   "median_daily_active_users",
                                   "peak_dau"],
                          title="Volume metrics"),
        width='stretch',
    )
    st.plotly_chart(
        sensitivity_chart(comparison,
                          metrics=["new_user_activity_share",
                                   "returning_activity_share"],
                          title="Mix metrics"),
        width='stretch',
    )

# --- Raw vs Bot-Aware tab ---
with tabs[4]:
    section_header("Raw vs Bot-aware time-series",
                   "Smoothed daily active users with bot-suspicious days masked to zero.")
    daily_q_f = filter_by_date(daily_q, filters.date_min, filters.date_max)
    st.plotly_chart(
        raw_vs_bot_aware_chart(daily_q_f, smoothing=filters.smoothing),
        width='stretch',
    )
    callout(
        "Where the green (bot-aware) line drops well below the orange (raw) "
        "line, that's a bot-suspicious episode being masked. Stretches where "
        "they overlap are days the audit considers trustworthy.",
        kind="info",
    )

# --- New vs Returning tab ---
with tabs[5]:
    section_header("New vs Returning across views")
    if engagement and "baseline_metrics" in engagement:
        rows = []
        for view, key in [("Raw", "raw_baseline"),
                          ("Bot-aware", "bot_aware_baseline"),
                          ("Conservative", "conservative_baseline")]:
            m = engagement["baseline_metrics"].get(key, {})
            rows.append({
                "View": view,
                "New share": m.get("new_user_activity_share"),
                "Returning share": m.get("returning_activity_share"),
                "Total new users": m.get("total_new_users"),
                "Total returning user-days": m.get("total_returning_user_days"),
            })
        df = pd.DataFrame(rows)
        display = df.copy()
        display["New share"] = display["New share"].apply(
            lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "—")
        display["Returning share"] = display["Returning share"].apply(
            lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "—")
        display["Total new users"] = display["Total new users"].apply(
            lambda v: f"{int(v):,}" if pd.notna(v) else "—")
        display["Total returning user-days"] = display["Total returning user-days"].apply(
            lambda v: f"{int(v):,}" if pd.notna(v) else "—")
        st.dataframe(display, width='stretch', hide_index=True)
        st.plotly_chart(
            sensitivity_chart(comparison,
                              metrics=["total_new_users",
                                       "total_returning_user_days"],
                              title="Acquisition vs returning volume"),
            width='stretch',
        )
    daily_q_f = filter_by_date(daily_q, filters.date_min, filters.date_max)
    st.plotly_chart(
        rolling_share_chart(daily_q_f),
        width='stretch',
    )
    callout(
        "The 30-day rolling window smooths day-to-day noise. Where the "
        "bot-aware line (dashed) diverges from raw, a sustained influx of "
        "new bot-suspicious users is pulling the raw share up.",
        kind="info",
    )

# --- Content Baseline tab ---
with tabs[6]:
    section_header("Content baseline",
                   "Page views with the audit's suspicious-title flag.")
    if content_baseline is not None and not content_baseline.empty:
        st.plotly_chart(
            content_bar_with_suspicion(content_baseline, top_n=filters.top_n),
            width='stretch',
        )
        if "category" in content_baseline.columns:
            cat = (content_baseline.groupby("category")["Views"]
                   .sum().sort_values(ascending=True).reset_index())
            from upopolis.dashboard_charts import horizontal_bar
            st.plotly_chart(
                horizontal_bar(cat, "Views", "category",
                               title="Views by content category",
                               x_title="Total views",
                               color_above_median=False),
                width='stretch',
            )
        with st.expander("Browse content baseline"):
            st.dataframe(content_baseline.sort_values("Views", ascending=False),
                         width='stretch', hide_index=True, height=420)

# --- Country Baseline tab ---
with tabs[7]:
    section_header("Country baseline with review status")
    if country_baseline is not None and not country_baseline.empty:
        st.plotly_chart(
            country_bar_with_review(country_baseline, top_n=filters.top_n),
            width='stretch',
        )
        with st.expander("Browse country baseline"):
            st.dataframe(country_baseline.sort_values("Active users",
                                                      ascending=False),
                         width='stretch', hide_index=True, height=420)

# --- Retention Caution tab ---
with tabs[8]:
    section_header("Retention — handle with care")
    callout(
        "<strong>Cohort granularity caveat.</strong> GA4's retention export "
        "is weekly, not daily. We can't filter individual days within a "
        "cohort, so the bot-aware baseline cannot be applied here in the "
        "same way as the daily series. The numbers below are the same as "
        "the Raw EDA page — they're shown again so the limitation is "
        "visible to stakeholders.",
        kind="warn",
    )
    if retention_summary is not None and not retention_summary.empty:
        display = retention_summary.copy()
        for col in ("avg_week1_retention", "avg_week2_retention"):
            if col in display.columns:
                display[col] = display[col].apply(
                    lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—")
        st.dataframe(display, width='stretch', hide_index=True)
    elif engagement and "retention_summary" in engagement:
        rs = engagement["retention_summary"]
        metric_row([
            ("Cohorts reported", f"{rs.get('cohorts_reported', 0):,}", None),
            ("Avg Week 1 retention",
             f"{rs.get('avg_week1_retention', 0) * 100:.2f}%", None),
            ("Avg Week 2 retention",
             f"{rs.get('avg_week2_retention', 0) * 100:.2f}%", None),
        ])
        st.caption(rs.get("filter_applied", ""))

# --- Engagement Framework tab ---
with tabs[9]:
    section_header(
        "Engagement framework",
        "Each day is classified by whether it meets the meaningful-engagement "
        "threshold (≥30% returning AND ≥30 s avg engagement time).",
    )
    if "day_engagement_category" in baseline_f.columns:
        st.plotly_chart(
            engagement_framework_chart(baseline_f),
            width='stretch',
        )
        sus_days = baseline_f[baseline_f["traffic_quality_label"] == "bot_suspicious"]
        eng_counts = baseline_f["day_engagement_category"].value_counts()
        sustained_count = int(baseline_f.get("sustained_engagement_window",
                                             pd.Series(dtype=int)).sum()) \
            if "sustained_engagement_window" in baseline_f.columns else None
        diseng_count = int(baseline_f.get("possible_disengagement_window",
                                          pd.Series(dtype=int)).sum()) \
            if "possible_disengagement_window" in baseline_f.columns else None
        rows = [
            ("Meaningful-engagement days",
             f"{eng_counts.get('meaningful_engagement', 0):,}", None),
            ("Light-engagement days",
             f"{eng_counts.get('light_engagement', 0):,}", None),
            ("No-reach days",
             f"{eng_counts.get('no_reach', 0):,}", None),
        ]
        if sustained_count is not None:
            rows.append(("Sustained-engagement windows",
                         f"{sustained_count:,}",
                         "≥50% meaningful over 28 days"))
        if diseng_count is not None:
            rows.append(("Possible-disengagement windows",
                         f"{diseng_count:,}",
                         ">30% AU drop after sustained period"))
        metric_row(rows[:4])
        if len(rows) > 4:
            metric_row(rows[4:])
    if engagement and "engagement_framework_share" in engagement:
        fw = engagement["engagement_framework_share"]
        rows_fw = []
        for view_key, label in [("raw_baseline", "Raw"),
                                ("bot_aware_baseline", "Bot-aware")]:
            m = fw.get(view_key, {})
            rows_fw.append({
                "View": label,
                "Meaningful": f"{m.get('share_meaningful_engagement', 0) * 100:.1f}%",
                "Light engagement": f"{m.get('share_light_engagement', 0) * 100:.1f}%",
                "No reach": f"{m.get('share_no_reach', 0) * 100:.1f}%",
            })
        st.dataframe(pd.DataFrame(rows_fw), width='stretch', hide_index=True)
        callout(
            "<strong>Interpretation.</strong> If nearly all days fall in "
            "<em>light_engagement</em> or <em>no_reach</em>, the platform "
            "has not yet achieved consistent retention-grade engagement. "
            "Use <em>meaningful_engagement</em> day counts as a leading "
            "indicator when comparing grant periods.",
            kind="info",
        )

# --- Key Findings tab ---
with tabs[10]:
    section_header("Key findings")
    if engagement:
        raw = engagement["baseline_metrics"]["raw_baseline"]
        bot = engagement["baseline_metrics"]["bot_aware_baseline"]
        cons = engagement["baseline_metrics"]["conservative_baseline"]

        avg_drop = ((bot["avg_daily_active_users"]
                     / raw["avg_daily_active_users"]) - 1) * 100 \
            if raw["avg_daily_active_users"] else 0.0
        peak_drop = ((bot["peak_dau"] / raw["peak_dau"]) - 1) * 100 \
            if raw["peak_dau"] else 0.0
        ret_lift = ((bot["returning_activity_share"]
                     / raw["returning_activity_share"]) - 1) * 100 \
            if raw["returning_activity_share"] else 0.0

        st.markdown(
            f"- **Avg DAU shifts from {raw['avg_daily_active_users']:.1f} → "
            f"{bot['avg_daily_active_users']:.1f}** ({avg_drop:+.1f}%) under "
            "the bot-aware filter.\n"
            f"- **Peak DAU shifts from {raw['peak_dau']:,} → "
            f"{bot['peak_dau']:,}** ({peak_drop:+.1f}%) — peak-day records "
            "are heavily affected by suspicious episodes.\n"
            f"- **Returning activity share rises from "
            f"{raw['returning_activity_share'] * 100:.1f}% → "
            f"{bot['returning_activity_share'] * 100:.1f}%** ({ret_lift:+.1f}%) "
            "— removing acquisition-only spikes makes the existing audience "
            "look slightly more loyal.\n"
            f"- **Conservative view keeps only {cons['days_included']:,} days** "
            f"({engagement.get('conservative_usable')} usable for KPI baseline). "
            "It's a useful sanity-check but too sparse for cohort analyses."
        )

        callout(
            "<strong>Use bot-aware as the default.</strong> It removes the "
            "clearest sources of noise without throwing away days where the "
            "audit is uncertain. Reserve the conservative view for sensitivity "
            "checks.",
            kind="good",
        )
