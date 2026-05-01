"""Raw EDA — port of `notebooks/upoplis_intial_eda.ipynb`.

Establishes the provenance baseline: what GA4 reports without any bot
filtering. Pages 4 and 5 reframe the same data through the audit lens.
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
    retention_curve,
    retention_heatmap,
    style_axes,
    trend_windows_chart,
    weekday_bar_chart,
)
from upopolis.dashboard_data import (
    build_daily_frame,
    filter_by_date,
    load_bundle,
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


configure_page("Raw GA4 EDA")
page_header(
    "Raw exploratory data analysis of GA4",
    "Every GA4 number, no filtering. This is the provenance baseline — "
    "compare it against the Final Bot-Aware EDA page for the cleaned view.",
)

bundle = load_bundle()
daily = build_daily_frame(bundle)
date_min = daily["Date"].min().date()
date_max = daily["Date"].max().date()

filters = sidebar_filters(
    date_min, date_max,
    show_view=False, show_smoothing=True, show_top_n=True,
    page_label="Raw EDA",
)

daily_f = filter_by_date(daily, filters.date_min, filters.date_max)

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------

tabs = st.tabs([
    "KPIs", "Daily Visitors", "Monthly Trend", "Day of Week",
    "Channels", "Geography", "Trend Windows", "Retention",
    "Content", "New vs Returning", "Correlations",
])

# --- KPIs tab ---
with tabs[0]:
    section_header("Headline KPIs", "Same window as the date filter.")
    kpis = core_kpis(daily_f)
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

    if bundle.engagement_time_daily is not None:
        eng_col = "Average engagement time per active user"
        eng = bundle.engagement_time_daily
        if eng_col in eng.columns:
            tracked = eng[eng[eng_col] > 0]
            avg_eng = tracked[eng_col].mean() if len(tracked) else 0.0
            st.caption(
                f"Engagement-time tracked on {len(tracked):,} of {len(eng):,} "
                f"days. Average when tracked: {avg_eng:.2f} (GA4 unit)."
            )

# --- Daily Visitors tab ---
with tabs[1]:
    section_header("Daily active vs new users",
                   "Active is the headline number GA4 ships; new tracks acquisition.")
    st.plotly_chart(
        daily_visitors_chart(daily_f, smoothing=filters.smoothing),
        width='stretch',
    )
    if len(daily_f) > 100:
        first_90 = daily_f.iloc[:90]["Active users"].mean()
        last_90 = daily_f.tail(90)["Active users"].mean()
        change = (last_90 / first_90 - 1) * 100 if first_90 else 0
        metric_row([
            ("Avg DAU — first 90 days in window", f"{first_90:.1f}", None),
            ("Avg DAU — last 90 days in window", f"{last_90:.1f}",
             f"{change:+.1f}%"),
            ("Smoothing window", f"{filters.smoothing} days", None),
        ])

# --- Monthly Trend tab ---
with tabs[2]:
    section_header("Monthly totals + 3-month rolling average")
    monthly = monthly_aggregate(daily_f)
    st.plotly_chart(monthly_chart(monthly), width='stretch')
    if not monthly.empty:
        yearly = monthly.groupby("Year")["Active"].sum().reset_index()
        yearly.columns = ["Year", "Total active-user days"]
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("**Year-over-year totals**")
            st.dataframe(
                yearly.style.format({"Total active-user days": "{:,}"}),
                width='stretch', hide_index=True,
            )
        with col2:
            st.plotly_chart(
                horizontal_bar(yearly, "Total active-user days", "Year",
                               title="Annual reach", x_title="Active-user days",
                               color_above_median=False),
                width='stretch',
            )

# --- Day of Week tab ---
with tabs[3]:
    section_header("Weekly rhythm",
                   "Every day in the window grouped by its weekday.")
    weekday = weekday_aggregate(daily_f)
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
        if drop_pct < -10:
            callout(
                f"Classic school-day rhythm: weekends drop {abs(drop_pct):.1f}% "
                "vs weekdays. Consistent with an education / support-platform "
                "audience.",
                kind="info",
            )

# --- Channels tab ---
with tabs[4]:
    section_header("Acquisition channels")
    new_ch = bundle.new_users_by_channel
    sess_ch = bundle.sessions_by_channel
    if new_ch is None or sess_ch is None:
        callout("Channel sections missing from this GA4 export.", kind="warn")
    else:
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
        sizes = new_ch["New users"].values
        labels = new_ch[ch_label_new].values
        if len(sizes) >= 2 and sizes.sum() > 0:
            top2 = float(sizes[:2].sum() / sizes.sum() * 100)
            callout(
                f"<strong>Concentration risk:</strong> the top two channels "
                f"({labels[0]} + {labels[1]}) account for {top2:.1f}% of new users.",
                kind="warn",
            )

# --- Geography tab ---
with tabs[5]:
    section_header("Where in the world are the users?")
    countries = bundle.users_by_country
    if countries is None or countries.empty:
        callout("Country section missing from this GA4 export.", kind="warn")
    else:
        top_n = filters.top_n
        topn = countries.nlargest(top_n, "Active users")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(
                horizontal_bar(topn, "Active users", "Country ID",
                               title=f"Top {top_n} countries by active users",
                               x_title="Active users"),
                width='stretch',
            )
        with col2:
            top4 = countries.nlargest(4, "Active users")
            top4_total = int(top4["Active users"].sum())
            rest = int(countries["Active users"].sum() - top4_total)
            fig = go.Figure(go.Pie(
                labels=[f"Top 4 ({'+'.join(top4['Country ID'].astype(str).tolist())})",
                        "Everyone else"],
                values=[top4_total, rest],
                hole=0.5,
                marker=dict(colors=[PALETTE["active"], PALETTE["soft"]],
                            line=dict(color="white", width=2)),
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>%{value:,} (%{percent})<extra></extra>",
            ))
            fig.update_layout(title="User concentration",
                              showlegend=True,
                              legend=dict(orientation="h", yanchor="top",
                                          y=-0.05, xanchor="center", x=0.5))
            st.plotly_chart(style_axes(fig, height=400, legend_top=False),
                            width='stretch')
        st.plotly_chart(country_choropleth(countries),
                        width='stretch')

# --- Trend Windows tab ---
with tabs[6]:
    section_header("30-day / 7-day / 1-day windows",
                   "MAU, WAU, DAU on the same axes — audience freshness.")
    trend = bundle.active_users_trend
    if trend is None or trend.empty:
        callout("Active-users-trend section missing.", kind="warn")
    else:
        trend_f = filter_by_date(trend, filters.date_min, filters.date_max)
        st.plotly_chart(trend_windows_chart(trend_f),
                        width='stretch')

# --- Retention tab ---
with tabs[7]:
    section_header("Cohort retention")
    retention = bundle.retention_cohorts
    if retention is None or retention.empty:
        callout("Retention cohorts section missing.", kind="warn")
    else:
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
        avg_w1 = ret_pct["Week 1"].mean() if "Week 1" in ret_pct.columns else float("nan")
        avg_w2 = ret_pct["Week 2"].mean() if "Week 2" in ret_pct.columns else float("nan")
        metric_row([
            ("Avg Week 1 retention", f"{avg_w1:.2f}%", None),
            ("Avg Week 2 retention", f"{avg_w2:.2f}%", None),
        ])
        if avg_w1 < 5:
            callout(
                "Week-1 retention is well below the 10–20% range typical of "
                "healthy platforms. Improving repeat visits is a major lever.",
                kind="danger",
            )

# --- Content tab ---
with tabs[8]:
    section_header("Top pages")
    pv = bundle.page_views
    if pv is None or pv.empty:
        callout("Page-views section missing.", kind="warn")
    else:
        topn = pv.nlargest(filters.top_n, "Views").copy()
        topn["short"] = topn["Page title and screen class"].astype(str).str[:60]
        st.plotly_chart(
            horizontal_bar(topn, "Views", "short",
                           title=f"Top {filters.top_n} pages by views",
                           x_title="Total views"),
            width='stretch',
        )
        total_views = int(pv["Views"].sum())
        unique_pages = len(pv)
        top5_share = pv.nlargest(5, "Views")["Views"].sum() / total_views * 100 \
            if total_views else 0.0
        metric_row([
            ("Total page views", f"{total_views:,}", None),
            ("Unique pages", f"{unique_pages:,}", None),
            ("Top-5 share", f"{top5_share:.1f}%", None),
        ])
        with st.expander("Browse all pages"):
            st.dataframe(pv.sort_values("Views", ascending=False),
                         width='stretch', height=380, hide_index=True)

# --- New vs Returning tab ---
with tabs[9]:
    section_header("New vs Returning — daily stack",
                   "On any given day, Active ≈ New + Returning.")
    st.plotly_chart(new_vs_returning_chart(daily_f), width='stretch')
    new_pct = (daily_f["New users"].sum() / daily_f["Active users"].sum() * 100
               if daily_f["Active users"].sum() else 0.0)
    metric_row([
        ("New share (overall)", f"{new_pct:.1f}%", None),
        ("Returning share (overall)", f"{100 - new_pct:.1f}%", None),
    ])
    if new_pct > 80:
        callout(
            f"<strong>Heavy new-user skew.</strong> {new_pct:.1f}% of activity "
            "is first-timers — growth depends on acquisition, not retention.",
            kind="warn",
        )

# --- Correlations tab ---
with tabs[10]:
    section_header("How daily metrics move together")
    cols = [c for c in ["Active users", "New users", "Returning users",
                        "30 days", "7 days", "1 day", "IsWeekend"]
            if c in daily_f.columns]
    corr = correlation_matrix(daily_f, cols)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(correlation_heatmap(corr), width='stretch')
    with col2:
        st.markdown("**Descriptive statistics**")
        desc_cols = [c for c in ["Active users", "New users", "Returning users",
                                 "30 days", "7 days"] if c in daily_f.columns]
        st.dataframe(daily_f[desc_cols].describe().round(1),
                     width='stretch', height=440)
