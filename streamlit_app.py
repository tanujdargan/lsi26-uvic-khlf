"""Upopolis analytics dashboard — entrypoint.

Multi-page Streamlit app. Navigation is declared explicitly so the landing page
appears as "Home" instead of the entrypoint filename. Run from the repo root:

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

from upopolis.dashboard_data import (
    build_daily_frame,
    load_audit_summary,
    load_bundle,
    load_engagement_summary,
)
from upopolis.dashboard_ui import (
    callout,
    configure_page,
    metric_row,
    page_header,
    section_header,
)


def render_home() -> None:
    configure_page("Home")

    bundle = load_bundle()
    daily = build_daily_frame(bundle)
    audit = load_audit_summary()
    engagement = load_engagement_summary()

    date_min = daily["Date"].min().date()
    date_max = daily["Date"].max().date()
    n_days = len(daily)

    st.markdown("<div style='height: 1.5rem'></div>", unsafe_allow_html=True)
    logo_cols = st.columns([1, 2, 1])
    with logo_cols[1]:
        st.image("images/KHLF Logo.webp", use_container_width=True)
    st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)

    page_header(
        "Upopolis Analytics Dashboard",
        "Three and a half years of GA4 traffic — raw exploration, traffic-quality audit, "
        "and bot-aware analytical baseline for stakeholders. Built in partnership "
        "with the Kids Health Links Foundation (KHLF).",
    )

    with st.sidebar:
        st.markdown("### Navigation")
        st.caption(
            "Use the page list above to move between sections. The "
            "**Executive Overview** is the recommended starting point; "
            "**Final Bot-Aware EDA** is the stakeholder-facing result."
        )

    section_header("Dataset coverage")
    metric_row([
        ("Days of data", f"{n_days:,}", None),
        ("Total active users", f"{int(daily['Active users'].sum()):,}", None),
        ("Total new users", f"{int(daily['New users'].sum()):,}", None),
    ])

    st.markdown(" ")
    section_header(
        "What this dashboard answers",
        "Each page is a self-contained analysis with notebook-style sub-tabs.",
    )

    st.markdown(
        "- **Executive Overview** — stakeholder summary: scale, growth, traffic "
        "quality, and final recommendations.\n"
        "- **Raw GA4 EDA** — what GA4 reports without any filtering. Establishes the "
        "provenance baseline.\n"
        "- **Traffic Quality Audit** — a transparent, rule-based review of "
        "bot-suspicion signals across days, countries, content, and events.\n"
        "- **Bot-Aware Baseline** — three side-by-side views (raw / bot-aware / "
        "conservative) with KPI deltas.\n"
        "- **Final Bot-Aware EDA** — the polished analysis on the cleaned "
        "dataset; this is the version stakeholders should rely on.\n"
        "- **Methodology** — definitions, thresholds, assumptions, and "
        "reproducibility notes."
    )

    if audit:
        section_header("At-a-glance — bot-suspicion audit")
        metric_row([
            (
                "Bot-suspicious days",
                f"{audit.get('rule_based_bot_suspicious_days', 0):,}",
                f"{audit.get('rule_based_bot_suspicious_share', 0) * 100:.1f}% of days",
            ),
            (
                "Uncertain days",
                f"{audit.get('rule_based_uncertain_days', 0):,}",
                f"{audit.get('rule_based_uncertain_share', 0) * 100:.1f}% of days",
            ),
            (
                "ARIMA anomaly days",
                f"{audit.get('arima_anomaly_days', 0):,}",
                f"{audit.get('arima_anomaly_share', 0) * 100:.1f}% of days",
            ),
            (
                "Tracking warmup",
                f"{audit.get('tracking_warmup_days', 0)} days",
                f"{audit.get('tracking_warmup_start')} → {audit.get('tracking_warmup_end')}",
            ),
        ])
    else:
        callout(
            "Bot-suspicion audit artifacts not found under "
            "<code>analysis/bot_traffic_quality_audit/</code>. The Traffic Quality "
            "Audit page will explain the methodology, but live numbers will be "
            "limited until the audit notebook is re-run.",
            kind="warn",
        )

    if engagement:
        raw = engagement.get("baseline_metrics", {}).get("raw_baseline", {})
        bot = engagement.get("baseline_metrics", {}).get("bot_aware_baseline", {})
        if raw and bot:
            section_header("Raw vs Bot-aware — headline numbers")
            delta_avg = (
                bot.get("avg_daily_active_users", 0)
                - raw.get("avg_daily_active_users", 0)
            )
            metric_row([
                ("Avg DAU — Raw", f"{raw.get('avg_daily_active_users', 0):.1f}", None),
                (
                    "Avg DAU — Bot-aware",
                    f"{bot.get('avg_daily_active_users', 0):.1f}",
                    f"{delta_avg:+.1f} vs raw",
                ),
                (
                    "Returning share — Raw",
                    f"{raw.get('returning_activity_share', 0) * 100:.1f}%",
                    None,
                ),
                (
                    "Returning share — Bot-aware",
                    f"{bot.get('returning_activity_share', 0) * 100:.1f}%",
                    None,
                ),
            ])

    callout(
        "<strong>How to read this dashboard.</strong> Raw numbers describe what "
        "GA4 reported. Bot-aware numbers are what we believe to be a more "
        "trustworthy signal of human engagement. The two should be read together — "
        "raw is provenance, bot-aware is interpretation. See the Methodology page "
        "for assumptions, thresholds, and limitations.",
        kind="info",
    )

    st.divider()
    st.caption(
        f"Data source: `data/full_data.csv` · "
        f"{date_min:%b %d, %Y} → {date_max:%b %d, %Y} · "
        f"{n_days:,} days · run with `streamlit run streamlit_app.py`"
    )


selected_page = st.navigation([
    st.Page(render_home, title="Home", default=True),
    st.Page("pages/1_Executive_Overview.py", title="Executive Overview"),
    st.Page("pages/6_Methodology.py", title="Methodology"),
    st.Page("pages/2_Raw_EDA.py", title="Raw GA4 EDA"),
    st.Page("pages/3_Traffic_Quality_Audit.py", title="Traffic Quality Audit"),
    st.Page("pages/4_Bot_Aware_Baseline.py", title="Bot Aware Baseline"),
    st.Page("pages/5_Final_Bot_Aware_EDA.py", title="Final Bot Aware EDA"),
    st.Page("pages/7_Aggregate_User_Journey.py", title="Aggregate User Journey"),
])
selected_page.run()
