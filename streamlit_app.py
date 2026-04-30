"""Upopolis — full notebook-as-dashboard.

This file ports every visualization and narrative from `upoplis.ipynb` into an
interactive Streamlit dashboard built entirely with Plotly. Run with:

    PYTHONPATH=. .venv/bin/streamlit run streamlit_app.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from upopolis.io import parse_ga4_export

# ---------------------------------------------------------------------------
# Page config + theming
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Upopolis — Exploratory Data Analysis",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAL = {
    "primary": "#c4572a",
    "primary_dark": "#8b3a1a",
    "accent": "#2a7a6a",
    "accent_light": "#3fa18d",
    "dark": "#1a1714",
    "muted": "#8a837a",
    "soft": "#d8d2c6",
    "warn": "#b8922a",
    "cream": "#f5efe6",
}

PLOTLY_TEMPLATE = "plotly_white"

st.markdown(
    f"""
<style>
:root {{
    --upo-primary: {PAL['primary']};
    --upo-accent: {PAL['accent']};
    --upo-dark: {PAL['dark']};
    --upo-cream: {PAL['cream']};
}}

.block-container {{
    padding-top: 1.6rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}}

/* Hero banner */
.hero {{
    background: linear-gradient(135deg, #c4572a 0%, #8b3a1a 50%, #2a7a6a 100%);
    color: white;
    padding: 2rem 2.4rem;
    border-radius: 16px;
    margin-bottom: 1.4rem;
    box-shadow: 0 6px 24px rgba(196, 87, 42, 0.25);
}}
.hero h1 {{
    color: white !important;
    font-size: 2.4rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.5px;
}}
.hero p {{
    color: rgba(255, 255, 255, 0.92);
    font-size: 1.05rem;
    margin: 0;
    max-width: 920px;
    line-height: 1.55;
}}
.hero .meta {{
    margin-top: 0.9rem;
    display: flex; gap: 1.1rem; flex-wrap: wrap;
    font-size: 0.85rem;
    opacity: 0.9;
}}
.hero .meta span {{
    background: rgba(255, 255, 255, 0.14);
    padding: 0.25rem 0.7rem; border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, 0.25);
}}

/* KPI cards */
[data-testid="stMetric"] {{
    background: var(--secondary-background-color, rgba(196, 87, 42, 0.06));
    padding: 1rem 1.2rem;
    border-radius: 12px;
    border: 1px solid rgba(196, 87, 42, 0.18);
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}}
[data-testid="stMetric"]:hover {{
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(196, 87, 42, 0.18);
}}
[data-testid="stMetricLabel"] {{ opacity: 0.75; font-weight: 500; }}
[data-testid="stMetricValue"] {{ color: var(--upo-primary) !important; font-weight: 700; }}

/* Section heading */
.section-title {{
    border-left: 4px solid var(--upo-primary);
    padding: 0.1rem 0 0.1rem 0.9rem;
    margin: 0.3rem 0 0.6rem 0;
}}
.section-title h2 {{ margin: 0; font-size: 1.5rem; color: var(--upo-dark); }}
.section-title .sub {{ color: #6a6258; font-size: 0.95rem; }}

/* Tab container */
[data-baseweb="tab-list"] {{
    gap: 0.2rem;
    border-bottom: 1px solid rgba(196, 87, 42, 0.18);
}}
[data-baseweb="tab"] {{
    background: transparent;
    border-radius: 8px 8px 0 0;
    padding: 0.55rem 1rem;
    font-weight: 500;
}}
[data-baseweb="tab"][aria-selected="true"] {{
    background: rgba(196, 87, 42, 0.10);
    color: var(--upo-primary) !important;
    font-weight: 700;
}}

/* Insight callout */
.callout {{
    background: rgba(42, 122, 106, 0.08);
    border-left: 4px solid var(--upo-accent);
    padding: 0.9rem 1.1rem;
    border-radius: 6px;
    margin: 0.8rem 0;
    font-size: 0.95rem;
    line-height: 1.55;
}}
.callout.warn {{
    background: rgba(184, 146, 42, 0.10);
    border-left-color: #b8922a;
}}
.callout.danger {{
    background: rgba(196, 87, 42, 0.10);
    border-left-color: var(--upo-primary);
}}
.callout strong {{ color: var(--upo-dark); }}

h1 em {{ color: var(--upo-primary); font-style: italic; }}
.stDataFrame, .stTable {{ background: transparent !important; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

DATA_PATH = Path("data/full_data.csv")
UMAP_CACHE = Path("analysis/content_journeys/content_umap.csv")


@st.cache_data(show_spinner="Parsing GA4 export...")
def load_bundle():
    bundle = parse_ga4_export(DATA_PATH)
    return bundle


@st.cache_data(show_spinner=False)
def build_daily_frame(_bundle) -> pd.DataFrame:
    """Merge active + new + trend tables into a single daily frame."""
    a = _bundle.active_users_daily[["Date", "Active users"]].copy()
    n = _bundle.new_users_daily[["Date", "New users"]].copy()
    t = _bundle.active_users_trend[["Date", "30 days", "7 days", "1 day"]].copy()
    df = a.merge(n, on="Date").merge(t, on="Date")
    df["Returning users"] = (df["Active users"] - df["New users"]).clip(lower=0)
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["DayOfWeekNum"] = df["Date"].dt.dayofweek
    df["IsWeekend"] = df["DayOfWeekNum"].isin([5, 6]).astype(int)
    df["Month"] = df["Date"].dt.to_period("M").dt.to_timestamp()
    return df


bundle = load_bundle()
daily = build_daily_frame(bundle)

# Convenient aliases mirroring the notebook
active_users_daily = bundle.active_users_daily.copy()
new_users_daily = bundle.new_users_daily.copy()
engagement_time = bundle.engagement_time_daily.copy()
revenue_daily = bundle.revenue_daily.copy()
new_users_by_channel = bundle.new_users_by_channel.copy()
sessions_by_channel = bundle.sessions_by_channel.copy()
users_by_country_id = bundle.users_by_country.copy()
users_by_country_top = bundle.users_by_country_top.copy()
active_users_trend = bundle.active_users_trend.copy()
retention_cohorts = bundle.retention_cohorts.copy()
page_views = bundle.page_views.copy()
events = bundle.events.copy()


# ---------------------------------------------------------------------------
# Hero banner
# ---------------------------------------------------------------------------

date_min = active_users_daily["Date"].min()
date_max = active_users_daily["Date"].max()

st.markdown(
    f"""
<div class="hero">
  <h1>Upopolis — Exploratory Data Analysis</h1>
  <p>Almost <strong>three years of website traffic data</strong> for Upopolis,
  pulled directly from Google Analytics 4. This dashboard turns a 14-section
  CSV into clear visuals and plain-English summaries — answering how many
  people visit, where they come from, what they read, and whether they stick
  around.</p>
  <div class="meta">
    <span>📅 {date_min.strftime('%b %d, %Y')} → {date_max.strftime('%b %d, %Y')}</span>
    <span>📊 {len(active_users_daily):,} days</span>
    <span>📁 data/full_data.csv</span>
    <span>🧪 12 EDA sections + UMAP content map</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🎛️ Controls")
    st.caption("These controls drive every chart in the **Daily Visitors** and **Trend Windows** tabs.")

    date_range = st.date_input(
        "Date range",
        value=(date_min.date(), date_max.date()),
        min_value=date_min.date(),
        max_value=date_max.date(),
    )
    smoothing = st.slider("Rolling window (days)", 1, 30, 7,
                          help="Applies a moving-average smoothing to the daily series.")

    st.divider()
    st.markdown("### 📚 About")
    st.caption(
        "Upopolis is a Canadian-based platform. This dashboard is a faithful "
        "Plotly port of `upoplis.ipynb`, with every chart interactive — hover, "
        "zoom, pan, or click legend entries to isolate series."
    )
    st.divider()
    st.markdown("**Data source:** `data/full_data.csv` (canonical GA4 export)")

# Resolve date range robustly
if isinstance(date_range, tuple) and len(date_range) == 2:
    d0, d1 = date_range
else:
    d0, d1 = date_min.date(), date_max.date()

mask = (active_users_daily["Date"].dt.date >= d0) & (active_users_daily["Date"].dt.date <= d1)
ad_filt = active_users_daily.loc[mask].copy()
nd_filt = new_users_daily.loc[
    (new_users_daily["Date"].dt.date >= d0) & (new_users_daily["Date"].dt.date <= d1)
].copy()


# ---------------------------------------------------------------------------
# KPI strip (Section 1 of the notebook)
# ---------------------------------------------------------------------------

total_active = int(active_users_daily["Active users"].sum())
avg_daily_active = float(active_users_daily["Active users"].mean())
peak_dau = int(active_users_daily["Active users"].max())
peak_date = active_users_daily.loc[active_users_daily["Active users"].idxmax(), "Date"]
total_new = int(new_users_daily["New users"].sum())
returning_est = max(total_active - total_new, 0)
retention_rate = (returning_est / total_active * 100) if total_active else 0.0
total_revenue = float(revenue_daily["Total revenue"].sum()) if "Total revenue" in revenue_daily.columns else 0.0

eng_col = engagement_time.iloc[:, -1] if "Average engagement time per active user" not in engagement_time.columns else engagement_time["Average engagement time per active user"]
eng_nonzero = eng_col[eng_col > 0]
eng_mean_min = float(eng_nonzero.mean()) if len(eng_nonzero) else 0.0
eng_days_tracked = int(len(eng_nonzero))

st.markdown(
    '<div class="section-title"><h2>1 · Big-picture KPIs</h2>'
    '<div class="sub">The numbers a manager wants in 30 seconds — total reach, '
    'typical day, peak day, and how much of that traffic is repeat visits.</div></div>',
    unsafe_allow_html=True,
)

kpi_cols = st.columns(4)
kpi_cols[0].metric("Total active users", f"{total_active:,}")
kpi_cols[1].metric("Avg daily active", f"{avg_daily_active:,.1f}")
kpi_cols[2].metric("Peak day", f"{peak_dau:,}", help=peak_date.strftime("%B %d, %Y"))
kpi_cols[3].metric("Total new users", f"{total_new:,}")

kpi_cols2 = st.columns(4)
kpi_cols2[0].metric("Est. returning", f"{returning_est:,}")
kpi_cols2[1].metric("Retention rate", f"{retention_rate:.1f}%")
kpi_cols2[2].metric(
    "Avg engagement (min)",
    f"{eng_mean_min:,.2f}" if eng_days_tracked else "—",
    help=f"Tracked on {eng_days_tracked} of {len(eng_col)} days" if eng_days_tracked else "Not tracked in this export",
)
kpi_cols2[3].metric("Total revenue (USD)", f"${total_revenue:,.2f}", help="Pre-monetization platform")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def style_axes(fig, *, height=420, legend_top=True, margin_t=60):
    """Apply consistent styling to a Plotly figure."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=10, r=10, t=margin_t, b=10),
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", size=12, color="#3a3530"),
        title=dict(font=dict(size=15, color=PAL["dark"]), x=0.0, xanchor="left"),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    if legend_top:
        fig.update_layout(legend=dict(
            orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1
        ))
    fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.05)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.05)")
    return fig


def callout(text: str, kind: str = "info"):
    css = {"info": "callout", "warn": "callout warn", "danger": "callout danger"}.get(kind, "callout")
    st.markdown(f'<div class="{css}">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tabs — one per notebook section
# ---------------------------------------------------------------------------

st.markdown("&nbsp;")
tabs = st.tabs([
    "📈 Daily Visitors",
    "📅 Monthly Trend",
    "🗓️ Day of Week",
    "📡 Channels",
    "🌍 Geography",
    "🔁 Trend Windows",
    "🪣 Retention",
    "📰 Top Pages",
    "🌊 New vs Returning",
    "🔗 Correlations",
    "🗺️ Content UMAP",
    "🏁 Wrap-up",
])

# ===========================================================================
# 2 · Daily visitors over time
# ===========================================================================
with tabs[0]:
    st.markdown(
        '<div class="section-title"><h2>2 · Daily visitors over time</h2>'
        '<div class="sub">The classic "website traffic curve" — one point per day for active vs new users.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "**What the chart reveals**\n"
        "- **Trend** — a rising curve means growth; a flat one means stagnation.\n"
        "- **Spikes** — sudden tall peaks usually indicate a press mention, a campaign, or bot traffic.\n"
        "- **Gap between the two lines** — when active is much higher than new, most visitors are returning. "
        "When they overlap, most are first-timers."
    )

    smoothed_active = ad_filt["Active users"].rolling(smoothing, min_periods=1).mean()
    smoothed_new = nd_filt["New users"].rolling(smoothing, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ad_filt["Date"], y=ad_filt["Active users"],
        name="Active users (raw)",
        mode="lines",
        line=dict(color=PAL["primary"], width=1),
        fill="tozeroy", fillcolor="rgba(196, 87, 42, 0.18)",
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Active: %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=ad_filt["Date"], y=smoothed_active,
        name=f"Active — {smoothing}-day mean",
        mode="lines",
        line=dict(color=PAL["primary_dark"], width=2.5),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Smoothed: %{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=nd_filt["Date"], y=nd_filt["New users"],
        name="New users",
        mode="lines",
        line=dict(color=PAL["accent"], width=1.4),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>New: %{y:,}<extra></extra>",
    ))
    fig.add_hline(
        y=avg_daily_active, line_dash="dash", line_color=PAL["muted"],
        annotation_text=f"Avg active ({avg_daily_active:.1f})",
        annotation_position="top right",
    )
    fig.update_layout(title="Daily Active vs New Users — Full History",
                      xaxis_title=None, yaxis_title="Users per day", hovermode="x unified")
    style_axes(fig, height=460)
    st.plotly_chart(fig, use_container_width=True)

    # Quick stats
    if len(active_users_daily) > 104:
        first_90 = active_users_daily.iloc[14:104]["Active users"].mean()
        last_90 = active_users_daily.tail(90)["Active users"].mean()
        change_pct = (last_90 / first_90 - 1) * 100 if first_90 else 0
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg DAU — first 90 meaningful days", f"{first_90:.1f}")
        c2.metric("Avg DAU — last 90 days", f"{last_90:.1f}")
        c3.metric("Change", f"{change_pct:+.1f}%",
                  delta=f"{last_90 - first_90:+.1f} users")


# ===========================================================================
# 3 · Monthly totals
# ===========================================================================
with tabs[1]:
    st.markdown(
        '<div class="section-title"><h2>3 · Monthly totals — the big-picture trend</h2>'
        '<div class="sub">Aggregating daily noise into monthly totals reveals the true growth trajectory.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "Each bar is one calendar month (sum of daily active users). "
        "The line layered on top is a **3-month rolling average** — a smoothing filter that highlights the underlying trend."
    )

    monthly = (active_users_daily.set_index("Date")["Active users"]
               .resample("MS").sum().to_frame("Active"))
    monthly["New"] = new_users_daily.set_index("Date")["New users"].resample("MS").sum()
    monthly["Active_3m"] = monthly["Active"].rolling(3, min_periods=1).mean()
    monthly["Year"] = monthly.index.year

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly.index, y=monthly["Active"],
        name="Active users (monthly total)",
        marker=dict(color=PAL["primary"], opacity=0.78,
                    line=dict(color="white", width=0.5)),
        hovertemplate="<b>%{x|%b %Y}</b><br>Active: %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=monthly.index, y=monthly["Active_3m"],
        name="3-month rolling avg",
        mode="lines+markers",
        line=dict(color=PAL["dark"], width=3),
        marker=dict(size=6, color=PAL["dark"]),
        hovertemplate="<b>%{x|%b %Y}</b><br>3-mo avg: %{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(title="Monthly Active Users — Trend View",
                      xaxis_title=None, yaxis_title="Monthly active users (sum)",
                      hovermode="x unified")
    style_axes(fig, height=440)
    st.plotly_chart(fig, use_container_width=True)

    yearly = monthly.groupby("Year")["Active"].sum().reset_index()
    yearly.columns = ["Year", "Total active-user events"]

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("#### Year-over-year totals")
        st.dataframe(yearly.style.format({"Total active-user events": "{:,}"}),
                     use_container_width=True, hide_index=True)
    with c2:
        fig_y = px.bar(
            yearly, x="Year", y="Total active-user events",
            color="Total active-user events",
            color_continuous_scale=[[0, PAL["soft"]], [1, PAL["primary"]]],
            text="Total active-user events",
        )
        fig_y.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_y.update_layout(title="Annual reach", coloraxis_showscale=False,
                            xaxis_title=None, yaxis_title=None)
        style_axes(fig_y, height=320, legend_top=False)
        st.plotly_chart(fig_y, use_container_width=True)


# ===========================================================================
# 4 · Day of week
# ===========================================================================
with tabs[2]:
    st.markdown(
        '<div class="section-title"><h2>4 · Which day of the week is busiest?</h2>'
        '<div class="sub">Grouping every day in the dataset by its weekday averages out date noise and reveals the weekly rhythm.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "User behaviour differs between weekdays and weekends. For an education- and support-oriented "
        "platform like Upopolis, mid-week weekdays are expected to outperform Saturdays and Sundays."
    )

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_avg = (active_users_daily.assign(DayOfWeek=active_users_daily["Date"].dt.day_name())
               .groupby("DayOfWeek")["Active users"].mean()
               .reindex(dow_order))

    peak_idx = int(dow_avg.values.argmax())
    bar_colors = [PAL["primary"]] * 5 + [PAL["muted"]] * 2
    bar_colors[peak_idx] = PAL["primary_dark"]

    fig = go.Figure(go.Bar(
        x=dow_avg.index, y=dow_avg.values,
        marker=dict(color=bar_colors, line=dict(color="white", width=1)),
        text=[f"{v:.1f}" for v in dow_avg.values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Avg active users: %{y:.1f}<extra></extra>",
    ))
    fig.update_layout(title="Average Active Users by Day of Week",
                      xaxis_title=None, yaxis_title="Avg active users per day",
                      showlegend=False)
    style_axes(fig, height=380, legend_top=False)
    st.plotly_chart(fig, use_container_width=True)

    weekday_avg = dow_avg[["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]].mean()
    weekend_avg = dow_avg[["Saturday", "Sunday"]].mean()
    drop_pct = (weekend_avg / weekday_avg - 1) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak day", dow_avg.idxmax(), f"{dow_avg.max():.1f}")
    c2.metric("Trough day", dow_avg.idxmin(), f"{dow_avg.min():.1f}")
    c3.metric("Weekday avg", f"{weekday_avg:.1f}")
    c4.metric("Weekend drop", f"{drop_pct:+.1f}%", delta_color="inverse")

    callout(
        f"<strong>School-day rhythm.</strong> Weekday traffic averages "
        f"{weekday_avg:.1f} vs {weekend_avg:.1f} on weekends — a "
        f"{abs(drop_pct):.1f}% drop. That's the classic signature of a "
        f"work/school audience rather than a leisure platform.",
        kind="info" if drop_pct < 0 else "warn",
    )


# ===========================================================================
# 5 · Channels
# ===========================================================================
with tabs[3]:
    st.markdown(
        '<div class="section-title"><h2>5 · How do people find Upopolis?</h2>'
        '<div class="sub">GA4 categorizes every visitor by acquisition channel — Direct, Organic Search, Social, Referral, Paid Search, Unassigned.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "- **Direct** — typed the URL or clicked a bookmark (prior awareness).\n"
        "- **Organic Search** — arrived from Google/Bing results.\n"
        "- **Organic Social** — clicked a link on social media.\n"
        "- **Referral** — followed a link from another website.\n"
        "- **Paid Search** — clicked an ad.\n"
        "- **Unassigned** — GA could not classify the source."
    )

    ch_col_new = [c for c in new_users_by_channel.columns if "channel" in c.lower()][0]
    ch_col_sess = [c for c in sessions_by_channel.columns if "channel" in c.lower()][0]

    donut_palette = [PAL["primary"], PAL["accent"], PAL["warn"], PAL["muted"], PAL["soft"], PAL["dark"]]

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Pie(
            labels=new_users_by_channel[ch_col_new],
            values=new_users_by_channel["New users"],
            hole=0.55,
            marker=dict(colors=donut_palette, line=dict(color="white", width=2)),
            textinfo="label+percent",
            textfont=dict(color="white", size=12, family="Inter"),
            hovertemplate="<b>%{label}</b><br>New users: %{value:,}<br>Share: %{percent}<extra></extra>",
        ))
        fig.update_layout(
            title="New Users by Channel",
            annotations=[dict(text=f"{int(new_users_by_channel['New users'].sum()):,}<br><span style='font-size:11px; color:#888'>new users</span>",
                              x=0.5, y=0.5, font_size=18, showarrow=False, font_color=PAL["dark"])],
        )
        style_axes(fig, height=420, legend_top=False, margin_t=60)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sess_sorted = sessions_by_channel.sort_values("Sessions", ascending=True)
        median = sessions_by_channel["Sessions"].median()
        bar_colors = [PAL["primary"] if v > median else PAL["muted"] for v in sess_sorted["Sessions"]]
        fig = go.Figure(go.Bar(
            x=sess_sorted["Sessions"], y=sess_sorted[ch_col_sess],
            orientation="h",
            marker=dict(color=bar_colors, line=dict(color="white", width=1)),
            text=[f"{int(v):,}" for v in sess_sorted["Sessions"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Sessions: %{x:,}<extra></extra>",
        ))
        fig.update_layout(title="Sessions by Channel",
                          xaxis_title="Total sessions", yaxis_title=None, showlegend=False)
        style_axes(fig, height=420, legend_top=False)
        st.plotly_chart(fig, use_container_width=True)

    sizes = new_users_by_channel["New users"].values
    labels = new_users_by_channel[ch_col_new].values
    top2 = sizes[:2].sum() / sizes.sum() * 100
    callout(
        f"<strong>Two channels do almost everything.</strong> "
        f"<em>{labels[0]}</em> + <em>{labels[1]}</em> account for "
        f"<strong>{top2:.1f}%</strong> of new users. Social and paid channels are largely untapped.",
        kind="warn",
    )


# ===========================================================================
# 6 · Geography
# ===========================================================================
with tabs[4]:
    st.markdown(
        '<div class="section-title"><h2>6 · Where in the world are the users?</h2>'
        '<div class="sub">GA4 resolves each visitor\'s IP to a country.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "Since Upopolis is a **Canadian-based platform**, Canada is expected near the top. "
        "Large counts from data-center-heavy regions sometimes reflect genuine international interest — "
        "and sometimes indicate **bot or crawler traffic**."
    )

    top10 = users_by_country_id.nlargest(10, "Active users").sort_values("Active users", ascending=True)
    threshold = top10["Active users"].median()
    bar_colors = [PAL["primary"] if v > threshold else PAL["muted"] for v in top10["Active users"]]

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = go.Figure(go.Bar(
            x=top10["Active users"], y=top10["Country ID"],
            orientation="h",
            marker=dict(color=bar_colors, line=dict(color="white", width=1)),
            text=[f"{int(v):,}" for v in top10["Active users"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Active users: %{x:,}<extra></extra>",
        ))
        fig.update_layout(title="Top 10 Countries by Active Users",
                          xaxis_title="Active users", yaxis_title=None, showlegend=False)
        style_axes(fig, height=460, legend_top=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        top4 = users_by_country_id.nlargest(4, "Active users")
        top4_total = int(top4["Active users"].sum())
        rest_total = int(users_by_country_id["Active users"].sum() - top4_total)
        top4_names = "+".join(top4["Country ID"].tolist())

        fig = go.Figure(go.Pie(
            labels=[f"Top 4 ({top4_names})", "Everyone else"],
            values=[top4_total, rest_total],
            hole=0.4,
            marker=dict(colors=[PAL["primary"], PAL["soft"]], line=dict(color="white", width=2)),
            textinfo="percent",
            textfont=dict(color="white", size=14, family="Inter"),
            hovertemplate="<b>%{label}</b><br>Active users: %{value:,}<br>Share: %{percent}<extra></extra>",
        ))
        fig.update_layout(title="User Concentration",
                          legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5))
        style_axes(fig, height=460, legend_top=False, margin_t=60)
        st.plotly_chart(fig, use_container_width=True)

    # World choropleth bonus visualization
    st.markdown("#### Bonus — global heatmap")
    fig_choro = go.Figure(go.Choropleth(
        locations=users_by_country_id["Country ID"],
        z=users_by_country_id["Active users"],
        locationmode="ISO-3" if users_by_country_id["Country ID"].str.len().max() == 3 else "country names",
        colorscale=[[0, PAL["soft"]], [0.5, PAL["warn"]], [1, PAL["primary_dark"]]],
        marker_line_color="white", marker_line_width=0.4,
        colorbar=dict(title="Active users", thickness=12, len=0.7),
        hovertemplate="<b>%{location}</b><br>Active users: %{z:,}<extra></extra>",
    ))
    if users_by_country_id["Country ID"].str.len().max() == 2:
        # ISO-2 doesn't work directly with Plotly choropleth; fall back to a textual map
        fig_choro.update_traces(locationmode="ISO-3")
        # Best-effort: leave it; users see country codes in tooltip
    fig_choro.update_layout(
        title="Active users by country (full distribution)",
        geo=dict(showframe=False, showcoastlines=True, projection_type="natural earth"),
    )
    style_axes(fig_choro, height=420, legend_top=False)
    st.plotly_chart(fig_choro, use_container_width=True)

    total_countries = len(users_by_country_id)
    top4_share = top4_total / users_by_country_id["Active users"].sum() * 100
    c1, c2 = st.columns(2)
    c1.metric("Total countries", f"{total_countries}")
    c2.metric("Top-4 share", f"{top4_share:.1f}%")


# ===========================================================================
# 7 · Trend windows (30d / 7d / 1d)
# ===========================================================================
with tabs[5]:
    st.markdown(
        '<div class="section-title"><h2>7 · Trend windows — 30-day, 7-day, 1-day</h2>'
        '<div class="sub">GA4 publishes three overlapping active-user counts. Plotting them together reveals "audience freshness."</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "- **1-day active** — unique users that single day (same as DAU).\n"
        "- **7-day active** — unique users in the previous 7 days.\n"
        "- **30-day active** — unique users in the previous 30 days (MAU).\n\n"
        "When the 30-day curve rises while the 1-day curve stays flat, the site is adding users overall "
        "but not improving daily engagement."
    )

    aut = active_users_trend.copy()
    aut = aut[(aut["Date"].dt.date >= d0) & (aut["Date"].dt.date <= d1)]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=aut["Date"], y=aut["30 days"],
        name="30-day active (MAU)",
        mode="lines",
        line=dict(color=PAL["muted"], width=2.6),
        fill="tozeroy", fillcolor="rgba(138, 131, 122, 0.12)",
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>30-d: %{y:,}<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=aut["Date"], y=aut["7 days"],
        name="7-day active",
        mode="lines",
        line=dict(color=PAL["accent"], width=1.4, dash="dash"),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>7-d: %{y:,}<extra></extra>",
    ), secondary_y=True)
    fig.add_trace(go.Scatter(
        x=aut["Date"], y=aut["1 day"],
        name="1-day active (DAU)",
        mode="lines",
        line=dict(color=PAL["primary"], width=1, dash="dot"),
        opacity=0.85,
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>1-d: %{y:,}<extra></extra>",
    ), secondary_y=True)

    fig.update_layout(title="Active Users Trend — 30d / 7d / 1d Windows", hovermode="x unified")
    fig.update_yaxes(title_text="30-day active users", secondary_y=False, color=PAL["muted"])
    fig.update_yaxes(title_text="7-day / 1-day active users", secondary_y=True, color=PAL["primary"])
    style_axes(fig, height=460)
    st.plotly_chart(fig, use_container_width=True)

    # Stats
    if len(active_users_trend) > 30:
        d30_start = int(active_users_trend["30 days"].iloc[30])
        d30_end = int(active_users_trend["30 days"].iloc[-1])
        peak_idx = active_users_trend["30 days"].idxmax()
        d30_peak = int(active_users_trend.loc[peak_idx, "30 days"])
        d30_peak_date = active_users_trend.loc[peak_idx, "Date"].strftime("%b %d, %Y")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAU — first stable", f"{d30_start:,}")
        c2.metric("MAU — most recent", f"{d30_end:,}",
                  delta=f"{(d30_end / d30_start - 1) * 100:+.1f}% vs first" if d30_start else None)
        c3.metric("MAU — all-time peak", f"{d30_peak:,}", help=d30_peak_date)
        c4.metric("Drop from peak", f"{(d30_end / d30_peak - 1) * 100:+.1f}%",
                  delta_color="inverse")


# ===========================================================================
# 8 · Retention
# ===========================================================================
with tabs[6]:
    st.markdown(
        '<div class="section-title"><h2>8 · Retention — do people come back?</h2>'
        '<div class="sub">Cohort tables track how many of week-N joiners returned in subsequent weeks.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "- **Week 0** = the cohort size (everyone who joined that week).\n"
        "- **Week 1, 2, 3…** = how many of those same users returned N weeks later.\n"
        "- A value of `-1` simply means not enough time has passed to measure yet."
    )

    week_cols = [c for c in retention_cohorts.columns if c.startswith("Week")]
    ret = retention_cohorts.set_index("Date")[week_cols].replace(-1, np.nan)
    ret_pct = ret.div(ret["Week 0"], axis=0) * 100

    col1, col2 = st.columns(2)
    with col1:
        fig = px.imshow(
            ret.values, x=ret.columns, y=ret.index,
            text_auto=".0f",
            color_continuous_scale=[[0, PAL["cream"]], [0.4, PAL["warn"]], [1, PAL["primary_dark"]]],
            aspect="auto",
        )
        fig.update_layout(title="Retention — Absolute Users",
                          coloraxis_colorbar=dict(title="Users", thickness=10, len=0.7),
                          xaxis_title=None, yaxis_title=None)
        style_axes(fig, height=420, legend_top=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.imshow(
            ret_pct.values, x=ret_pct.columns, y=ret_pct.index,
            text_auto=".1f",
            color_continuous_scale="RdYlGn",
            zmin=0, zmax=100, aspect="auto",
        )
        fig.update_layout(title="Retention — % of Week 0 Cohort",
                          coloraxis_colorbar=dict(title="% of Week 0", thickness=10, len=0.7),
                          xaxis_title=None, yaxis_title=None)
        style_axes(fig, height=420, legend_top=False)
        st.plotly_chart(fig, use_container_width=True)

    # Average retention curve
    avg_curve = ret_pct.mean(axis=0)
    fig_curve = go.Figure(go.Scatter(
        x=avg_curve.index, y=avg_curve.values,
        mode="lines+markers",
        line=dict(color=PAL["primary"], width=3),
        marker=dict(size=10, color=PAL["primary"], line=dict(color="white", width=2)),
        fill="tozeroy", fillcolor="rgba(196, 87, 42, 0.12)",
        hovertemplate="<b>%{x}</b><br>Avg retention: %{y:.2f}%<extra></extra>",
    ))
    fig_curve.update_layout(title="Average retention curve (across all cohorts)",
                            yaxis_title="% of Week 0 returning", xaxis_title=None)
    style_axes(fig_curve, height=300, legend_top=False)
    st.plotly_chart(fig_curve, use_container_width=True)

    avg_w1 = ret_pct["Week 1"].mean() if "Week 1" in ret_pct.columns else np.nan
    avg_w2 = ret_pct["Week 2"].mean() if "Week 2" in ret_pct.columns else np.nan
    c1, c2 = st.columns(2)
    c1.metric("Avg Week 1 retention", f"{avg_w1:.2f}%")
    c2.metric("Avg Week 2 retention", f"{avg_w2:.2f}%")

    if avg_w1 < 5:
        callout(
            "<strong>⚠️ Very low retention.</strong> The bucket leaks — most visitors do not return. "
            "A healthy platform typically retains 10–20% of users in Week 1. Improving retention is the "
            "single largest growth lever Upopolis has.",
            kind="danger",
        )
    elif avg_w1 < 15:
        callout("<strong>Moderate retention.</strong> There is room to grow repeat visits.", kind="warn")
    else:
        callout("<strong>✅ Healthy retention.</strong>", kind="info")


# ===========================================================================
# 9 · Top pages + events
# ===========================================================================
with tabs[7]:
    st.markdown(
        '<div class="section-title"><h2>9 · What content are people looking at?</h2>'
        '<div class="sub">The top 15 pages almost always account for the majority of all traffic.</div></div>',
        unsafe_allow_html=True,
    )

    n_pages = st.slider("Number of top pages to display", 5, 30, 15, key="top_n_pages")

    top_pages = page_views.nlargest(n_pages, "Views").copy()
    top_pages["Short"] = top_pages["Page title and screen class"].str[:55]
    top_pages = top_pages.sort_values("Views", ascending=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = go.Figure(go.Bar(
            x=top_pages["Views"], y=top_pages["Short"],
            orientation="h",
            marker=dict(
                color=top_pages["Views"],
                colorscale=[[0, PAL["soft"]], [1, PAL["primary_dark"]]],
                line=dict(color="white", width=0.5),
                showscale=False,
            ),
            text=[f"{int(v):,}" for v in top_pages["Views"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Views: %{x:,}<extra></extra>",
        ))
        fig.update_layout(title=f"Top {n_pages} Pages by Views",
                          xaxis_title="Total views", yaxis_title=None, showlegend=False)
        style_axes(fig, height=540, legend_top=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        evt_colors = [PAL["primary"], PAL["accent"], PAL["warn"], PAL["muted"], PAL["dark"]][:len(events)]
        fig = go.Figure(go.Bar(
            x=events["Event name"], y=events["Event count"],
            marker=dict(color=evt_colors, line=dict(color="white", width=1)),
            text=[f"{int(v):,}" for v in events["Event count"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
        ))
        fig.update_layout(title="GA4 event counts",
                          xaxis_title=None, yaxis_title="Count", showlegend=False)
        style_axes(fig, height=540, legend_top=False)
        st.plotly_chart(fig, use_container_width=True)

    total_views = int(page_views["Views"].sum())
    unique_pages = len(page_views)
    top5_share = page_views.nlargest(5, "Views")["Views"].sum() / total_views * 100
    c1, c2, c3 = st.columns(3)
    c1.metric("Total page views", f"{total_views:,}")
    c2.metric("Unique pages", f"{unique_pages:,}")
    c3.metric("Top-5 share", f"{top5_share:.1f}%")

    callout(
        f"<strong>Power-law distribution.</strong> Just 5 pages account for "
        f"{top5_share:.1f}% of all views — the home page, docs archive, login, and a small "
        f"handful of others do most of the work. The long tail of {unique_pages - 5:,} pages "
        f"shares the remaining {100 - top5_share:.1f}%.",
        kind="info",
    )

    with st.expander("📋 Browse all pages"):
        st.dataframe(
            page_views.sort_values("Views", ascending=False),
            use_container_width=True, height=400, hide_index=True,
        )


# ===========================================================================
# 10 · New vs returning (stacked)
# ===========================================================================
with tabs[8]:
    st.markdown(
        '<div class="section-title"><h2>10 · New vs Returning — the leaky-bucket view</h2>'
        '<div class="sub">On any given day, Active ≈ New + Returning. Stacking the two reveals what drives growth.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "- A tall **orange layer (New)** with only a thin **teal strip (Returning)** is the classic "
        "leaky-bucket signal — water constantly pouring into a cracked pail.\n"
        "- A growing teal layer over time would indicate that visitors are starting to stick.\n"
        "- A small number of days have `New > Active` due to GA4's modelling — those negative values are clipped to zero."
    )

    merged = active_users_daily[["Date", "Active users"]].merge(
        new_users_daily[["Date", "New users"]], on="Date"
    )
    merged["Returning users"] = (merged["Active users"] - merged["New users"]).clip(lower=0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=merged["Date"], y=merged["Returning users"],
        name="Returning",
        mode="lines",
        line=dict(width=0.5, color=PAL["accent"]),
        fillcolor="rgba(42, 122, 106, 0.7)",
        stackgroup="one",
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Returning: %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=merged["Date"], y=merged["New users"],
        name="New",
        mode="lines",
        line=dict(width=0.5, color=PAL["primary"]),
        fillcolor="rgba(196, 87, 42, 0.78)",
        stackgroup="one",
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>New: %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=merged["Date"], y=merged["Active users"],
        name="Total active",
        mode="lines",
        line=dict(color=PAL["dark"], width=1, dash="dash"),
        opacity=0.6,
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Total active: %{y:,}<extra></extra>",
    ))
    fig.update_layout(title="New vs Returning Users — Daily (stacked)",
                      xaxis_title=None, yaxis_title="Users", hovermode="x unified")
    style_axes(fig, height=480)
    st.plotly_chart(fig, use_container_width=True)

    new_pct = merged["New users"].sum() / merged["Active users"].sum() * 100
    ret_pct = 100 - new_pct
    c1, c2 = st.columns(2)
    c1.metric("New share (overall)", f"{new_pct:.1f}%")
    c2.metric("Returning share (overall)", f"{ret_pct:.1f}%")
    if new_pct > 80:
        callout(
            f"<strong>⚠️ Heavy new-user skew.</strong> {new_pct:.1f}% of all visits are first-timers — "
            "growth is driven almost entirely by acquisition, not by retention.",
            kind="danger",
        )


# ===========================================================================
# 11 · Correlations
# ===========================================================================
with tabs[9]:
    st.markdown(
        '<div class="section-title"><h2>11 · How daily metrics move together</h2>'
        '<div class="sub">Correlation is a number between −1 and +1 describing how two quantities move in relation to each other.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "- **+1** — perfectly in sync (up together).\n"
        "- **0** — no relationship.\n"
        "- **−1** — perfectly opposite.\n\n"
        "**Expected outcomes:** `Active users ↔ New users` strong positive; `IsWeekend` mildly negative."
    )

    corr_cols = ["Active users", "New users", "Returning users", "30 days", "7 days", "IsWeekend"]
    corr = daily[corr_cols].corr()

    col1, col2 = st.columns([1, 1])
    with col1:
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=12, color="black"),
            colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
            colorbar=dict(title="r", thickness=10, len=0.7),
            hovertemplate="<b>%{y}</b> ↔ <b>%{x}</b><br>r = %{z:.2f}<extra></extra>",
        ))
        fig.update_layout(title="Correlation Matrix — Daily Metrics", xaxis_title=None, yaxis_title=None)
        fig.update_xaxes(tickangle=-30)
        style_axes(fig, height=480, legend_top=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Descriptive statistics")
        desc = daily[["Active users", "New users", "Returning users", "30 days", "7 days"]].describe().round(1)
        st.dataframe(desc, use_container_width=True, height=480)


# ===========================================================================
# 12 · UMAP
# ===========================================================================
with tabs[10]:
    st.markdown(
        '<div class="section-title"><h2>12 · Content similarity map — UMAP</h2>'
        '<div class="sub">A different question: not <em>which</em> pages are popular, but <em>which pages talk about similar things?</em></div></div>',
        unsafe_allow_html=True,
    )

    with st.expander("📖 What is UMAP, and how is this map built?", expanded=False):
        st.markdown(
            """
**UMAP** ("Uniform Manifold Approximation and Projection") squashes high-dimensional data
down to **two dimensions** so we can plot it. Imagine every page title as a point floating in
a room with hundreds of axes (one per word). Two pages that share many words are physically
close in that room; two pages that share none are far apart. UMAP flattens that room onto a
sheet of paper while preserving close-neighbor relationships as faithfully as possible.

It works in two stages:

1. **Build a fuzzy graph of neighbors.** For each point, UMAP finds its `n_neighbors` closest
   companions (we use 20) and remembers how strong each connection is.
2. **Lay that graph flat.** UMAP arranges the same points in 2D, tugging neighbors together
   and pushing strangers apart, until the 2D layout matches the original neighbor graph.

Two consequences when reading the chart:

- **Local distances are meaningful.** If two dots end up next to each other, their original
  titles really do share vocabulary or structure.
- **Global distances are not.** The gap between two clusters is *not* a precise measure of
  how different they are — UMAP optimizes neighborhoods, not the whole layout.

#### How this particular map is built

1. **Load page titles** via the robust GA4 parser in `upopolis/io.py`.
2. **Clean & canonicalize.** Strip the `- Upopolis` suffix, remove pagination markers like
   `Page 3 of 18`, drop noise rows (login, search results, test pages), then collapse
   duplicate canonical titles by summing views.
3. **Vectorize each title with TF-IDF** using uni- and bi-grams, English stop-words removed,
   `min_df=3`, `max_df=0.5`, `max_features=5000`.
4. **Cluster with KMeans (`k = 13`)** — the silhouette-optimal value, matching `ml/content.py`.
5. **Project to 2D with UMAP** using cosine distance, `n_neighbors=20`, `min_dist=0.08`.

#### How to read the plot

- **Each dot = one cleaned page title** (duplicates collapsed, views summed).
- **Distance ≈ wording similarity.** Pages that sit close share vocabulary.
- **Dot size = log of total views.** `log1p(views)` keeps a 24,000-view page from visually
  swallowing 100-view pages.
- **Color = KMeans cluster.**
- **Annotated labels** mark the top 12 pages by views — anchors for what each region is about.

UMAP is **exploratory**, not causal. Excellent for spotting groups, outliers, and surprising
neighbors — but it does *not* prove that one page drives traffic to another.
            """
        )

    @st.cache_data(show_spinner="Building TF-IDF + KMeans + UMAP…")
    def build_umap(_bundle):
        """Compute TF-IDF → KMeans → UMAP, or load cache."""
        if UMAP_CACHE.exists():
            df = pd.read_csv(UMAP_CACHE)
            df.columns = [c.strip() for c in df.columns]
            return df, None, None

        try:
            import umap as _umap
        except ImportError:
            return None, None, "umap-learn is not installed"

        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer

        UPOPOLIS_SUFFIX = re.compile(r"\s*[-–]\s*Upopolis(?:\s*Island)?\s*$", re.IGNORECASE)
        PAGINATION_RE = re.compile(r"\bPage\s+\d+(?:\s+of\s+\d+)?\b", re.IGNORECASE)
        NOISE_RES = [
            re.compile(r"^You searched for", re.IGNORECASE),
            re.compile(r"^Login", re.IGNORECASE),
            re.compile(r"^Logging out", re.IGNORECASE),
            re.compile(r"fghfghfg", re.IGNORECASE),
            re.compile(r"^test\b", re.IGNORECASE),
            re.compile(r"^second document", re.IGNORECASE),
            re.compile(r"^\.", re.IGNORECASE),
        ]

        def canonicalize(t):
            if not isinstance(t, str):
                return ""
            t = UPOPOLIS_SUFFIX.sub("", t).strip()
            t = PAGINATION_RE.sub("", t).strip()
            t = re.sub(r"\s+", " ", t)
            return t.rstrip(" -–")

        def is_noise(t):
            if not isinstance(t, str):
                return True
            return bool(PAGINATION_RE.search(t) or any(r.search(t) for r in NOISE_RES))

        pv = _bundle.page_views.copy()
        pv.columns = ["title", "views"]
        pv["noise"] = pv["title"].map(is_noise)
        pv["canonical"] = pv["title"].map(canonicalize)
        clean = pv[~pv["noise"] & (pv["canonical"].str.len() > 1)]
        agg = (clean.groupby("canonical", as_index=False)["views"]
               .sum().sort_values("views", ascending=False).reset_index(drop=True))

        vect = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                               min_df=3, max_df=0.5, max_features=5000)
        X = vect.fit_transform(agg["canonical"].tolist())

        K = 13
        km = KMeans(n_clusters=K, random_state=42, n_init=20)
        agg["cluster"] = km.fit_predict(X)

        reducer = _umap.UMAP(n_neighbors=20, min_dist=0.08, metric="cosine", random_state=42)
        emb = reducer.fit_transform(X)
        agg["umap_x"] = emb[:, 0]
        agg["umap_y"] = emb[:, 1]

        # Cluster summary with top terms
        terms = np.array(vect.get_feature_names_out())
        rows = []
        for c in range(K):
            centroid = km.cluster_centers_[c]
            top_term_idx = centroid.argsort()[::-1][:5]
            top_terms = [terms[i] for i in top_term_idx if centroid[i] > 0][:5]
            members = agg[agg["cluster"] == c]
            top_pages = members.nlargest(3, "views")["canonical"].tolist()
            rows.append({
                "cluster": c,
                "n_pages": len(members),
                "total_views": int(members["views"].sum()),
                "top_terms": ", ".join(top_terms),
                "top_pages": " | ".join(p[:30] for p in top_pages),
            })
        cluster_summary = pd.DataFrame(rows).sort_values("total_views", ascending=False).reset_index(drop=True)

        return agg, cluster_summary, None

    umap_df, cluster_summary, umap_err = build_umap(bundle)

    if umap_err:
        st.error(f"Could not build UMAP: {umap_err}")
    elif umap_df is None:
        st.warning("UMAP coordinates unavailable.")
    else:
        # Build cluster labels
        K = int(umap_df["cluster"].nunique())
        umap_df = umap_df.copy()
        umap_df["log_views"] = np.log1p(umap_df["views"])
        umap_df["size"] = umap_df["log_views"] * 4 + 4
        umap_df["cluster_label"] = "Cluster " + umap_df["cluster"].astype(str)

        # Distinct color palette for K clusters
        colors_husl = px.colors.qualitative.Bold + px.colors.qualitative.Vivid
        if len(colors_husl) < K:
            colors_husl = colors_husl * (K // len(colors_husl) + 1)
        color_map = {f"Cluster {c}": colors_husl[c] for c in range(K)}

        fig = px.scatter(
            umap_df, x="umap_x", y="umap_y",
            color="cluster_label",
            size="size", size_max=30,
            color_discrete_map=color_map,
            hover_data={
                "canonical": True, "views": ":,", "cluster": True,
                "size": False, "cluster_label": False,
                "umap_x": False, "umap_y": False,
            },
            labels={"umap_x": "UMAP 1", "umap_y": "UMAP 2", "cluster_label": "Cluster"},
        )
        fig.update_traces(
            marker=dict(line=dict(color="white", width=0.6), opacity=0.78),
            hovertemplate="<b>%{customdata[0]}</b><br>Views: %{customdata[1]:,}<br>Cluster: %{customdata[2]}<extra></extra>",
        )

        # Annotate top 12 by views
        top12 = umap_df.nlargest(12, "views")
        for _, row in top12.iterrows():
            fig.add_annotation(
                x=row["umap_x"], y=row["umap_y"],
                text=row["canonical"][:32],
                showarrow=True, arrowhead=0, arrowwidth=0.8, arrowcolor="#888",
                ax=14, ay=-14,
                font=dict(size=10, color=PAL["dark"], family="Inter"),
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="rgba(0,0,0,0.1)", borderwidth=0.5, borderpad=2,
            )

        fig.update_layout(
            title="Content Similarity Map — UMAP of cleaned page titles",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02,
                        title=dict(text="Cluster")),
            plot_bgcolor="white",
        )
        style_axes(fig, height=620, legend_top=False, margin_t=80)
        fig.update_layout(legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02))
        st.plotly_chart(fig, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Cleaned pages plotted", f"{len(umap_df):,}")
        c2.metric("Total clean views", f"{int(umap_df['views'].sum()):,}")
        c3.metric("Number of clusters", f"{K}")

        if cluster_summary is not None:
            st.markdown("#### Cluster summary (sorted by total views)")
            st.dataframe(
                cluster_summary.style.format({"total_views": "{:,}", "n_pages": "{:,}"}),
                use_container_width=True, hide_index=True,
            )
        else:
            # Build a lighter summary from the cached CSV
            summary = (umap_df.groupby("cluster")
                       .agg(n_pages=("canonical", "count"),
                            total_views=("views", "sum"),
                            top_pages=("canonical", lambda s: " | ".join(s.head(3).tolist())))
                       .sort_values("total_views", ascending=False)
                       .reset_index())
            st.markdown("#### Cluster summary")
            st.dataframe(
                summary.style.format({"total_views": "{:,}", "n_pages": "{:,}"}),
                use_container_width=True, hide_index=True,
            )

        callout(
            "<strong>Reading the map.</strong> UMAP preserves local neighborhoods better than global "
            "distances, so close pages are meaningfully similar, but far-apart distances should not "
            "be over-interpreted. Large dots identify high-traffic content within each neighborhood. "
            "If clusters overlap heavily, page-title text alone isn't enough to separate those content "
            "types — content tagging or full body text would be needed for sharper boundaries.",
            kind="info",
        )


# ===========================================================================
# 13 · Wrap-up
# ===========================================================================
with tabs[11]:
    st.markdown(
        '<div class="section-title"><h2>🏁 Wrap-up — key findings</h2>'
        '<div class="sub">Taken together, the charts tell a consistent story about Upopolis.</div></div>',
        unsafe_allow_html=True,
    )

    findings = [
        ("📏 Scale",
         "The platform has been live for nearly three years and has accumulated **100,000+ page views** "
         f"across {len(active_users_daily):,} days of data."),
        ("📈 Growth with a recent pullback",
         "The overall long-run trajectory is upward — the 30-day window rose from ~615 users in mid-2023 "
         "to a peak of **4,515 on Mar 3, 2026** — but the most recent six weeks show a sharp drop back to "
         "1,666. The site is bigger than it was, yet the late-2025 / early-2026 spike has not held — "
         "worth investigating."),
        ("📡 Acquisition",
         "Nearly all traffic (~96%) arrives through just **two channels**: Direct and Organic Search. "
         "Social and paid channels remain largely untapped."),
        ("🌍 Geography",
         "The top four countries account for more than 80% of users. Canada (the host country) ranks high, "
         "alongside unexpectedly large counts from CN, US, and SG — some of which likely reflect bot "
         "traffic worth filtering."),
        ("🗓️ Weekly pattern",
         "Mid-week is busiest; weekends drop by around **35%** — a classic school/work-day audience signature."),
        ("🪣 Retention",
         "Week-1 return rates are **well below 1%**. The site attracts first-time visitors effectively but "
         "struggles to bring them back. Improving retention is the single largest growth lever."),
        ("📰 Content",
         "A small set of pages (Home, Docs, Login, Webinars, About) captures a disproportionate share of "
         "views — a textbook **power-law distribution**."),
    ]

    for emoji_title, body in findings:
        st.markdown(
            f"<div style='background:rgba(196,87,42,0.05); border-left:3px solid {PAL['primary']}; "
            f"padding:0.8rem 1.1rem; margin:0.55rem 0; border-radius:6px;'>"
            f"<strong style='color:{PAL['dark']};'>{emoji_title}</strong> — {body}"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### 🚀 Suggested next steps")
    st.markdown(
        "- 🔧 **Investigate the retention drop** — is the login flow adding friction, or is the content not sticky enough?\n"
        "- 🤖 **Apply bot-filtering** to measure the true human audience size.\n"
        "- 🌱 **Double down on what works** (Organic Search) before investing in paid growth."
    )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    f"📓 Dashboard port of **upoplis.ipynb** · Plotly + Streamlit · "
    f"Data window: {date_min.strftime('%b %d, %Y')} → {date_max.strftime('%b %d, %Y')} · "
    f"{len(active_users_daily):,} days · "
    f"Run with `PYTHONPATH=. .venv/bin/streamlit run streamlit_app.py`"
)
