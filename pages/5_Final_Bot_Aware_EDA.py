"""Final Bot-Aware EDA — port of `notebooks/upopolis_final_bot_aware_eda.ipynb`.

This is the polished, stakeholder-facing analysis. Every chart that appears
in Raw EDA reappears here, but computed on the bot-aware view (suspicious
days dropped). The sidebar `view` filter lets users switch between bot-aware,
raw, conservative, and suspicious-only — useful for sensitivity checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from upopolis.dashboard_charts import (
    channel_donut,
    correlation_heatmap,
    country_choropleth,
    daily_visitors_chart,
    horizontal_bar,
    monthly_chart,
    new_vs_returning_chart,
    raw_vs_bot_aware_chart,
    retention_curve,
    retention_heatmap,
    style_axes,
    trend_windows_chart,
    weekday_bar_chart,
)
from upopolis.dashboard_data import (
    daily_with_quality,
    filter_by_date,
    filter_by_view,
    load_bundle,
    load_country_baseline,
    load_content_baseline,
    load_daily_baseline,
)
from upopolis.dashboard_metrics import (
    WEEKDAY_ORDER,
    correlation_matrix,
    core_kpis,
    monthly_aggregate,
    weekday_aggregate,
    weekend_drop_pct,
)
from upopolis.dashboard_ui import (
    PALETTE,
    callout,
    configure_page,
    metric_row,
    page_header,
    section_header,
    sidebar_filters,
)


configure_page("Final Bot-Aware EDA")
page_header(
    "Final Bot-Aware EDA",
    "The cleaned analysis. Every chart filters out bot-suspicious days "
    "by default; flip the sidebar view to compare against raw or conservative.",
)

bundle = load_bundle()
daily_q = daily_with_quality(bundle)
country_baseline = load_country_baseline()
content_baseline = load_content_baseline()

# Merge engagement-framework columns from baseline CSV so the extended
# correlation matrix (notebook section 14) has all the same features.
_baseline_extra = load_daily_baseline()
if _baseline_extra is not None:
    _extra_cols = [c for c in [
        "Date", "day_engagement_category", "meaningful_share_28d",
        "sustained_engagement_window", "possible_disengagement_window",
    ] if c in _baseline_extra.columns]
    daily_q = daily_q.merge(_baseline_extra[_extra_cols], on="Date", how="left")

date_min = daily_q["Date"].min().date()
date_max = daily_q["Date"].max().date()
filters = sidebar_filters(
    date_min, date_max,
    show_view=True, show_smoothing=True, show_top_n=True,
    page_label="Final Bot-Aware EDA",
)

if filters.view == "raw":
    callout(
        "<strong>Heads up — currently showing the Raw view.</strong> "
        "This page is intended for the bot-aware view. Switch the "
        "sidebar's <em>Traffic view</em> to <code>bot_aware</code> for "
        "the recommended default.",
        kind="warn",
    )

# Apply filters
daily_view = filter_by_view(daily_q, filters.view)
daily_view = filter_by_date(daily_view, filters.date_min, filters.date_max)

# A note about retention: cohort table can't be filtered by view.
RETENTION_NOTE = (
    "Cohort retention is reported weekly by GA4 and can't be filtered to "
    "individual days. Numbers below are the raw cohorts."
)

tabs = st.tabs([
    "Final KPIs", "Daily Visitors", "Monthly Trend", "Day of Week",
    "Channels", "Geography", "Trend Windows", "Retention",
    "Content", "New vs Returning", "Correlations", "Final Findings",
])

# --- Final KPIs tab ---
with tabs[0]:
    section_header(
        f"Headline KPIs — {filters.view.replace('_', ' ').title()} view",
        f"{len(daily_view):,} days included in the current filter.",
    )
    kpis = core_kpis(daily_view)
    metric_row([
        ("Total active", f"{kpis.total_active:,}", None),
        ("Avg daily active", f"{kpis.avg_daily_active:.1f}", None),
        ("Peak DAU", f"{kpis.peak_dau:,}",
         kpis.peak_dau_date.strftime("%b %d, %Y") if kpis.peak_dau_date is not None else None),
        ("Total new", f"{kpis.total_new:,}", None),
    ])
    metric_row([
        ("Days included", f"{kpis.days:,}", None),
        ("Median DAU", f"{kpis.median_daily_active:.0f}", None),
        ("Returning users", f"{kpis.total_returning:,}",
         f"{kpis.returning_share * 100:.1f}% of activity"),
        ("New share", f"{kpis.new_share * 100:.1f}%", None),
    ])
    st.plotly_chart(
        raw_vs_bot_aware_chart(filter_by_date(daily_q, filters.date_min,
                                              filters.date_max),
                               smoothing=filters.smoothing),
        width='stretch',
    )

# --- Daily Visitors tab ---
with tabs[1]:
    section_header("Daily active vs new users (filtered view)")
    st.plotly_chart(
        daily_visitors_chart(daily_view, smoothing=filters.smoothing),
        width='stretch',
    )

# --- Monthly Trend tab ---
with tabs[2]:
    section_header("Monthly totals + 3-month rolling average")
    monthly = monthly_aggregate(daily_view)
    st.plotly_chart(monthly_chart(monthly), width='stretch')
    if not monthly.empty:
        yearly = monthly.groupby("Year")["Active"].sum().reset_index()
        yearly.columns = ["Year", "Total active-user days"]
        st.plotly_chart(
            horizontal_bar(yearly, "Total active-user days", "Year",
                           title="Annual reach (filtered view)",
                           x_title="Active-user days",
                           color_above_median=False),
            width='stretch',
        )

# --- Day of Week tab ---
with tabs[3]:
    section_header("Weekly rhythm (filtered view)")
    weekday = weekday_aggregate(daily_view)
    st.plotly_chart(weekday_bar_chart(weekday), width='stretch')
    if not weekday.empty:
        weekday_avg = weekday[WEEKDAY_ORDER[:5]].mean()
        weekend_avg = weekday[WEEKDAY_ORDER[5:]].mean()
        drop_pct = weekend_drop_pct(weekday)
        metric_row([
            ("Peak day", str(weekday.idxmax()), f"{weekday.max():.1f}"),
            ("Trough day", str(weekday.idxmin()), f"{weekday.min():.1f}"),
            ("Weekday avg", f"{weekday_avg:.1f}", None),
            ("Weekend drop", f"{drop_pct:+.1f}%", None),
        ])

# --- Channels tab ---
with tabs[4]:
    section_header("Acquisition channels")
    st.caption(
        "Channel mix is reported as a single roll-up by GA4, so it can't be "
        "filtered by view at the day level. Numbers below are the raw rollups."
    )
    new_ch = bundle.new_users_by_channel
    sess_ch = bundle.sessions_by_channel
    if new_ch is not None and sess_ch is not None:
        ch_label_new = next((c for c in new_ch.columns if "channel" in c.lower()),
                            new_ch.columns[0])
        ch_label_sess = next((c for c in sess_ch.columns if "channel" in c.lower()),
                             sess_ch.columns[0])
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                channel_donut(new_ch, ch_label_new, "New users",
                              title="New users by channel"),
                width='stretch',
            )
        with col2:
            st.plotly_chart(
                horizontal_bar(sess_ch, "Sessions", ch_label_sess,
                               title="Sessions by channel",
                               x_title="Total sessions"),
                width='stretch',
            )

# --- Geography tab ---
with tabs[5]:
    section_header("Geography (with bot-suspicion review status)")
    if country_baseline is not None and not country_baseline.empty:
        from upopolis.dashboard_charts import country_bar_with_review
        st.plotly_chart(
            country_bar_with_review(country_baseline, top_n=filters.top_n),
            width='stretch',
        )
        program_share = country_baseline.loc[
            country_baseline["review_status"] == "in_program_region",
            "Active users"].sum() / country_baseline["Active users"].sum()
        review_share = country_baseline.loc[
            country_baseline["review_status"] == "requires_validation",
            "Active users"].sum() / country_baseline["Active users"].sum()
        metric_row([
            ("Program-region share (US/CA)", f"{program_share * 100:.1f}%", None),
            ("Requires-validation share", f"{review_share * 100:.1f}%", None),
            ("Total countries", f"{country_baseline['Country'].nunique():,}",
             None),
        ])
    if bundle.users_by_country is not None:
        st.plotly_chart(country_choropleth(bundle.users_by_country),
                        width='stretch')

# --- Trend Windows tab ---
with tabs[6]:
    section_header("30-day / 7-day / 1-day windows")
    trend = bundle.active_users_trend
    if trend is not None and not trend.empty:
        trend_f = filter_by_date(trend, filters.date_min, filters.date_max)
        st.plotly_chart(trend_windows_chart(trend_f), width='stretch')
    callout(
        "Trend windows are GA4-aggregated and not filtered by suspicion label.",
        kind="info",
    )

# --- Retention tab ---
with tabs[7]:
    section_header("Cohort retention")
    callout(RETENTION_NOTE, kind="warn")
    retention = bundle.retention_cohorts
    if retention is not None and not retention.empty:
        week_cols = [c for c in retention.columns if c.startswith("Week")]
        ret = retention.set_index("Date")[week_cols].replace(-1, np.nan)
        ret_pct = ret.div(ret["Week 0"], axis=0) * 100
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                retention_heatmap(ret, percent=False,
                                  title="Retention — absolute users"),
                width='stretch',
            )
        with col2:
            st.plotly_chart(
                retention_heatmap(ret_pct, percent=True,
                                  title="Retention — % of Week 0 cohort"),
                width='stretch',
            )
        avg_curve = ret_pct.mean(axis=0)
        st.plotly_chart(retention_curve(avg_curve), width='stretch')

# --- Content tab ---
with tabs[8]:
    section_header("Content (with audit's suspicious-title flag)")
    if content_baseline is not None and not content_baseline.empty:
        from upopolis.dashboard_charts import content_bar_with_suspicion
        st.plotly_chart(
            content_bar_with_suspicion(content_baseline, top_n=filters.top_n),
            width='stretch',
        )
        susp_share = (content_baseline.loc[
            content_baseline.get("is_suspicious_title", False),
            "Views"].sum() / content_baseline["Views"].sum()
            if content_baseline["Views"].sum() else 0.0)
        metric_row([
            ("Total page views",
             f"{int(content_baseline['Views'].sum()):,}", None),
            ("Unique pages", f"{len(content_baseline):,}", None),
            ("Suspicious-title view share",
             f"{susp_share * 100:.1f}%", None),
        ])

# --- New vs Returning tab ---
with tabs[9]:
    section_header("New vs Returning (filtered view)")
    st.plotly_chart(new_vs_returning_chart(daily_view),
                    width='stretch')
    if daily_view["Active users"].sum():
        new_pct = float(daily_view["New users"].sum()
                        / daily_view["Active users"].sum() * 100)
        metric_row([
            ("New share", f"{new_pct:.1f}%", None),
            ("Returning share", f"{100 - new_pct:.1f}%", None),
        ])

# --- Correlations tab ---
with tabs[10]:
    section_header("Daily correlations (filtered view)")
    cols = [c for c in [
        "Active users", "New users", "Returning users",
        "engagement_seconds", "30 days", "7 days", "1 day",
        "IsWeekend", "bot_suspicion_score", "arima_anomaly",
        "sustained_engagement_window", "possible_disengagement_window",
    ] if c in daily_view.columns]
    corr = correlation_matrix(daily_view, cols)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(correlation_heatmap(corr), width='stretch')
    with col2:
        st.markdown("**Descriptive statistics**")
        desc_cols = [c for c in [
            "Active users", "New users", "Returning users",
            "engagement_seconds", "30 days", "7 days",
            "bot_suspicion_score", "arima_anomaly",
            "sustained_engagement_window", "possible_disengagement_window",
        ] if c in daily_view.columns]
        st.dataframe(daily_view[desc_cols].describe().round(2),
                     width='stretch', height=440)

# --- Final Findings tab ---
with tabs[11]:
    section_header("Final findings — bot-aware view")
    st.markdown(
        "- **Scale.** The platform's true reach is smaller than the raw "
        "GA4 numbers suggest, but still meaningful — bot-aware avg DAU is "
        "in the high-twenties on a multi-year window.\n"
        "- **Growth.** The directional growth pattern survives bot-aware "
        "filtering, although peak-day records are dramatically reduced.\n"
        "- **Audience rhythm.** Mid-week peaks and weekend troughs persist "
        "in the bot-aware view, consistent with a school-day audience.\n"
        "- **Acquisition.** Direct + Organic Search dominate. Bot-aware "
        "filtering does not change channel rankings, only their volumes.\n"
        "- **Geography.** ~40% of active users come from countries that "
        "warrant validation. Until that's resolved, country-level "
        "comparisons should be limited to US + CA + a small validated set.\n"
        "- **Engagement & retention.** These remain weak even on the cleaned "
        "view. Improving repeat visits and enabling interactive event "
        "tracking are the highest-leverage actions before any modelling work."
    )
    callout(
        "<strong>What to take to stakeholders.</strong> Use bot-aware avg "
        "DAU, returning share, and channel mix as the headline numbers. "
        "Annotate peak-day records with both the raw and bot-aware values, "
        "and mark engagement/retention as open caveats.",
        kind="good",
    )
