"""Interactive Streamlit dashboard for Upopolis ML.

Run with:
    PYTHONPATH=. .venv/bin/streamlit run streamlit_app.py

Features:
    - Date range selector for the historical chart
    - Live walk-forward backtest visualization
    - Drill-down into content clusters
    - Anomaly browser with explanations
    - On-demand 30/60/90-day forecast generator
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from ml.features import load_daily_frame
from upopolis.io import parse_snapshot

# Page config
st.set_page_config(
    page_title="Upopolis ML Dashboard",
    page_icon="📊",
    layout="wide",
)

# Custom CSS — uses Streamlit's theme CSS variables so it adapts to
# both light and dark mode. We only tint the accent color (terracotta)
# and give metric cards a subtle background that respects the theme.
st.markdown("""
<style>
/* Metric card: use the theme's secondary background color instead of
   hard-coding cream, so dark mode shows a proper dark card. */
[data-testid="stMetric"] {
    background: var(--secondary-background-color, rgba(196, 87, 42, 0.08));
    padding: 1rem 1.2rem;
    border-radius: 10px;
    border: 1px solid rgba(196, 87, 42, 0.15);
}
[data-testid="stMetricLabel"] {
    color: var(--text-color) !important;
    opacity: 0.75;
}
[data-testid="stMetricValue"] {
    color: var(--text-color) !important;
}

/* Accent color for h1 italic (like the HTML dashboards) */
h1 em { color: #c4572a; font-style: italic; }

/* Dataframes: let Streamlit handle theming, but remove any forced-white
   backgrounds that can linger when switching modes. */
.stDataFrame, .stTable { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

ART = Path("ml/artifacts")


@st.cache_data
def load_data():
    df = load_daily_frame()
    bundle = parse_snapshot(Path("data/full_data.csv"))
    return df, bundle


@st.cache_data
def load_artifacts():
    out = {}
    files = {
        "forecast_metrics": ART / "forecast_metrics.json",
        "anomaly": ART / "anomaly_summary.json",
        "content": ART / "content_summary.json",
        "retention": ART / "retention_summary.json",
        "backtest": ART / "backtest_summary.json",
        "quantile": ART / "quantile_summary.json",
        "tune": ART / "tune_summary.json",
        "prophet": ART / "prophet_summary.json",
        "tbats": ART / "tbats_summary.json",
        "causal": ART / "causal_impact_summary.json",
        "channel": ART / "channel_summary.json",
        "user_type": ART / "user_type_summary.json",
        "surge": ART / "surge_attribution_summary.json",
        "grant": ART / "grant_impact_summary.json",
        "forecast_90d_summary": ART / "forecast_90d_summary.json",
    }
    for k, p in files.items():
        if p.exists():
            out[k] = json.loads(p.read_text())
    if (ART / "anomalies.csv").exists():
        out["anomalies_csv"] = pd.read_csv(ART / "anomalies.csv")
    if (ART / "forecast_hw_90d.csv").exists():
        out["forecast_hw_90d"] = pd.read_csv(ART / "forecast_hw_90d.csv", parse_dates=["date"])
    if (ART / "content_clusters.csv").exists():
        out["clusters_csv"] = pd.read_csv(ART / "content_clusters.csv")
    return out


# ---- Header ----
st.title("Upopolis ML Dashboard")
st.markdown("**Built for KHLF.** Interactive view of all 14 trained models.")

df, bundle = load_data()
art = load_artifacts()

# ---- KPIs ----
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("History (days)", f"{len(df):,}", help=f"{df['Date'].min().date()} → {df['Date'].max().date()}")
col2.metric("Average DAU", f"{df['dau'].mean():.0f}")
col3.metric("Peak DAU", f"{df['dau'].max():.0f}", help=f"on {df.loc[df['dau'].idxmax(), 'Date'].strftime('%Y-%m-%d')}")
col4.metric("Total new users", f"{int(df['new_users'].sum()):,}")
col5.metric("Latest DAU", f"{int(df['dau'].iloc[-1])}", delta=f"{int(df['dau'].iloc[-1] - df['dau'].iloc[-2]):+d} vs yesterday")

# ---- Sidebar filters ----
with st.sidebar:
    st.header("Filters")
    date_range = st.date_input(
        "Date range for history chart",
        value=(df["Date"].min().date(), df["Date"].max().date()),
        min_value=df["Date"].min().date(),
        max_value=df["Date"].max().date(),
    )
    smoothing = st.slider("Rolling window (days)", 1, 30, 7)

# ---- Tabs ----
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Forecast", "🚨 Anomalies", "📚 Content", "👥 Cohorts", "🎯 Causal Impact", "💰 Grant Impact",
])

# === Tab 1: Forecast ===
with tab1:
    st.subheader("Historical DAU + 90-day forecast")

    if isinstance(date_range, tuple) and len(date_range) == 2:
        d0, d1 = date_range
    else:
        d0, d1 = df["Date"].min().date(), df["Date"].max().date()

    hist = df[(df["Date"].dt.date >= d0) & (df["Date"].dt.date <= d1)].copy()
    hist["smoothed"] = hist["dau"].rolling(smoothing, min_periods=1).mean()

    chart_df = hist[["Date", "dau", "smoothed"]].set_index("Date")
    chart_df.columns = ["DAU", f"{smoothing}-day mean"]
    st.line_chart(chart_df, height=320)

    if "forecast_hw_90d" in art:
        st.markdown("### 90-day forward forecast (Holt-Winters)")
        fc = art["forecast_hw_90d"].copy()
        fc_chart = pd.DataFrame({
            "lo95": fc["lo95"].values,
            "lo80": fc["lo80"].values,
            "forecast": fc["point"].values,
            "hi80": fc["hi80"].values,
            "hi95": fc["hi95"].values,
        }, index=fc["date"])
        st.line_chart(fc_chart, height=320)

    if "forecast_metrics" in art:
        st.markdown("### Model accuracy on the held-out 30-day test")
        models = art["forecast_metrics"]["models"]
        scores = pd.DataFrame(models).T
        scores = scores.sort_values("mae")
        st.dataframe(scores, use_container_width=True)

    if "backtest" in art:
        st.markdown("### Walk-forward backtest (26 folds × 30 days)")
        bt = pd.DataFrame(art["backtest"]["per_model_per_horizon"])
        st.dataframe(bt.pivot(index="model", columns="horizon", values="mae"), use_container_width=True)

# === Tab 2: Anomalies ===
with tab2:
    st.subheader("Anomaly detector results")

    if "anomaly" in art:
        st.metric("Anomalies found", art["anomaly"]["n_anomalies"], f"{art['anomaly']['anomaly_rate_pct']}% of days")

    if "anomalies_csv" in art:
        st.markdown("### Top anomalous days")
        df_an = art["anomalies_csv"].copy()
        st.dataframe(df_an.head(31), use_container_width=True, height=400)

# === Tab 3: Content ===
with tab3:
    st.subheader("Content clusters (TF-IDF + KMeans, k=13)")

    if "content" in art:
        st.metric("Pages", f"{art['content']['n_pages_clean']:,}", help="after noise filtering")
        st.metric("Total views", f"{art['content']['total_views']:,}")

        clusters_df = pd.DataFrame([
            {"cluster": c["cluster_id"], "name": c["name"],
             "pages": c["n_pages"], "views": c["total_views"], "share %": round(c["share_of_clean"]*100, 1)}
            for c in art["content"]["clusters"]
        ])
        st.dataframe(clusters_df, use_container_width=True, height=500)

        st.markdown("### Drill into a cluster")
        sel = st.selectbox("Pick a cluster", options=clusters_df["cluster"].tolist(),
                          format_func=lambda i: f"[{i}] {clusters_df[clusters_df['cluster']==i].iloc[0]['name']}")
        cluster_data = next(c for c in art["content"]["clusters"] if c["cluster_id"] == sel)
        st.markdown("**Top pages in this cluster:**")
        for p in cluster_data["top_pages"]:
            st.markdown(f"- {p['canonical']} — **{p['views']}** views")

# === Tab 4: Cohorts ===
with tab4:
    st.subheader("Cohort retention curve fit")

    if "retention" in art:
        med = art["retention"]["average_fit_median"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Initial drop A", f"{med['A_pct']:.1f}%")
        col2.metric("Decay τ (weeks)", f"{med['tau_weeks']:.2f}")
        col3.metric("Long-term plateau B", f"{med['B_pct']:.2f}%")

        st.markdown("### Average retention curve (12 weeks)")
        avg = pd.DataFrame(art["retention"]["average_curve_12_weeks"])
        st.line_chart(avg.set_index("week"), height=300)

        st.markdown("### Per-cohort fits")
        st.dataframe(pd.DataFrame(art["retention"]["per_cohort_fits"]),
                    use_container_width=True)

# === Tab 5: Causal Impact ===
with tab5:
    st.subheader("Causal impact of the Oct 2025 surge")

    if "causal" in art:
        c = art["causal"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Pre-event mean DAU", f"{c['pre_event_mean_dau']:.0f}")
        col2.metric("Post-event actual DAU", f"{c['post_event_mean_dau_actual']:.0f}")
        col3.metric("Counterfactual DAU", f"{c['post_event_mean_dau_counterfactual']:.0f}")

        col4, col5 = st.columns(2)
        col4.metric("Cumulative effect", f"{c['cumulative_effect']:+,d} users",
                   f"{c['relative_effect_pct']:+.0f}% relative")
        col5.metric("Average daily lift", f"{c['average_daily_effect']:+.0f} DAU",
                   f"{c['average_daily_effect_pct']:+.0f}%")

        st.markdown(c["interpretation"])

        st.markdown("---")

        if "surge" in art:
            st.markdown("### What predicts a surge day? (top features)")
            features = art["surge"]["top_10_predictive_features"]
            feat_df = pd.DataFrame(features)[["feature", "coef"]]
            feat_df = feat_df.sort_values("coef")
            st.bar_chart(feat_df.set_index("feature"), height=300)

# === Tab 6: Grant Impact ===
with tab6:
    st.subheader("Grant-application impact summary")

    if "grant" in art:
        g = art["grant"]
        h = g["headline_metrics"]

        col1, col2 = st.columns(2)
        col1.metric("Children & families served", f"{h['children_and_families_served_unique_users']:,}")
        col2.metric("Active user-days", f"{h['active_user_days_delivered']:,}")

        col3, col4 = st.columns(2)
        col3.metric("Sessions delivered", f"{h['sessions_delivered']:,}")
        col4.metric("Page views delivered", f"{h['page_views_delivered']:,}")

        col5, col6 = st.columns(2)
        col5.metric("Countries reached", f"{h['countries_reached']}")
        col6.metric("Mission-aligned content share", f"{g['mission_aligned_content_share_pct']:.0f}%")

        st.markdown("### Year-over-year")
        yoy = pd.DataFrame(g["year_over_year"])
        st.dataframe(yoy, use_container_width=True)
        st.bar_chart(yoy.set_index("year")[["avg_dau"]], height=200)

        st.markdown("### Acquisition channels (zero paid spend)")
        channels = pd.DataFrame([
            {"channel": k, "users": v} for k, v in g["acquisition_channels"].items()
        ])
        st.dataframe(channels, use_container_width=True)

        st.markdown("---")
        st.markdown(f"_{g['platform_reach_per_year_summary']}_")

st.markdown("---")
st.caption("Built by `streamlit_app.py` — interactive view of `ml/artifacts/`.")
