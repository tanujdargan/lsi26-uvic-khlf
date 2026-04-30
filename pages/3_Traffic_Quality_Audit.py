"""Traffic Quality Audit — port of `notebooks/bot_traffic_quality_audit.ipynb`.

Transparent, rule-based review of bot-suspicion signals. This is *not* a
definitive bot detector — it's a quality-screening layer that flags days,
countries, pages, and event mixes that warrant human review before being
quoted as headline numbers.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from upopolis.dashboard_charts import (
    arima_anomaly_chart,
    content_bar_with_suspicion,
    country_bar_with_review,
    event_mix_bar,
    horizontal_bar,
    label_share_pie,
    style_axes,
    suspicion_score_distribution,
    suspicious_days_timeseries,
)
from upopolis.dashboard_data import (
    filter_by_date,
    load_arima_anomalies,
    load_audit_summary,
    load_bundle,
    load_content_baseline,
    load_country_baseline,
    load_suspicious_days,
    load_traffic_quality_daily,
)
from upopolis.dashboard_metrics import (
    event_mix,
    label_distribution,
)
from upopolis.dashboard_quality import (
    BOT_THRESHOLDS,
    FLAG_DESCRIPTIONS,
    LABEL_DESCRIPTIONS,
    SCORE_THRESHOLDS,
    SUSPICIOUS_TITLE_PATTERNS,
)
from upopolis.dashboard_ui import (
    callout,
    configure_page,
    metric_row,
    page_header,
    section_header,
    sidebar_filters,
)


configure_page("Traffic Quality Audit")
page_header(
    "Traffic Quality Audit",
    "A transparent, rule-based review of which days, countries, pages, and "
    "events look bot-driven enough to warrant exclusion or flagging.",
)

callout(
    "<strong>Important framing.</strong> This is a <em>traffic-quality</em> "
    "review, not a bot detector. Flags identify days that look statistically "
    "anomalous — they should be reviewed, not deleted. Use language like "
    "<em>bot-suspicious</em> or <em>traffic-quality risk</em> rather than "
    "absolute claims.",
    kind="warn",
)

bundle = load_bundle()
quality = load_traffic_quality_daily()
suspicious = load_suspicious_days()
arima = load_arima_anomalies()
audit = load_audit_summary()
country_baseline = load_country_baseline()
content_baseline = load_content_baseline()

if quality is None:
    callout(
        "Audit artifacts not found under "
        "<code>analysis/bot_traffic_quality_audit/</code>. Run "
        "<code>notebooks/bot_traffic_quality_audit.ipynb</code> first to "
        "generate <code>traffic_quality_daily.csv</code> and the related "
        "outputs.",
        kind="danger",
    )
    st.stop()

date_min = quality["Date"].min().date()
date_max = quality["Date"].max().date()
filters = sidebar_filters(
    date_min, date_max,
    show_view=False, show_smoothing=False, show_top_n=True,
    page_label="Traffic Quality Audit",
)
quality_f = filter_by_date(quality, filters.date_min, filters.date_max)

tabs = st.tabs([
    "Audit Framing", "Suspicion Score", "Suspicious Days",
    "Country Signals", "Content Signals", "Event Mix",
    "Anomaly Detection", "Sensitivity Analysis", "Findings",
])

# --- Audit Framing tab ---
with tabs[0]:
    section_header("Why a traffic-quality audit?")
    st.markdown(
        "Headline GA4 numbers can be inflated by bot crawls, automated link "
        "checks, and spike events with no engagement. A single noisy month can "
        "make a year look healthier than it is. The audit answers two questions:\n\n"
        "1. **Which days look statistically anomalous** under five transparent rules?\n"
        "2. **Where else does the noise show up** — countries, pages, events, ARIMA residuals?"
    )

    section_header("Five suspicion flags", "Each fires independently per day.")
    for flag, desc in FLAG_DESCRIPTIONS.items():
        st.markdown(f"- **`{flag}`** — {desc}")

    st.markdown(" ")
    section_header("Composite score and labels")
    st.markdown(
        f"The **bot-suspicion score** is the *mean* of the five flags, "
        f"so it ranges from 0.0 to 1.0 in steps of 0.2. Classification:\n\n"
        f"- `likely_human_or_normal` — score < {SCORE_THRESHOLDS['uncertain']:.1f}\n"
        f"- `uncertain` — {SCORE_THRESHOLDS['uncertain']:.1f} ≤ score < {SCORE_THRESHOLDS['bot_suspicious']:.1f}\n"
        f"- `bot_suspicious` — score ≥ {SCORE_THRESHOLDS['bot_suspicious']:.1f}\n"
        f"- `tracking_warmup_period` — first {BOT_THRESHOLDS['tracking_warmup_days']} days, "
        "excluded from flagging because GA4 signal had not yet stabilized."
    )

    with st.expander("Threshold values"):
        st.json(BOT_THRESHOLDS)
    with st.expander("Label definitions"):
        for k, v in LABEL_DESCRIPTIONS.items():
            st.markdown(f"- **{k}** — {v}")

# --- Suspicion Score tab ---
with tabs[1]:
    section_header("Distribution of bot-suspicion scores")
    st.plotly_chart(suspicion_score_distribution(quality_f),
                    width='stretch')

    dist = label_distribution(quality_f)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(label_share_pie(dist), width='stretch')
    with col2:
        st.markdown("**Label counts in window**")
        if not dist.empty:
            display = dist.copy()
            display["share"] = display["share"].apply(lambda v: f"{v * 100:.1f}%")
            display["days"] = display["days"].apply(lambda v: f"{int(v):,}")
            st.dataframe(display, width='stretch', hide_index=True)

# --- Suspicious Days tab ---
with tabs[2]:
    section_header("Top suspicious days",
                   "Sorted by suspicion score, then by active users.")
    if suspicious is not None and not suspicious.empty:
        susp_f = filter_by_date(suspicious, filters.date_min, filters.date_max)
        cols_to_show = [c for c in [
            "Date", "active_users", "new_users", "engagement_seconds",
            "bot_suspicion_score", "traffic_quality_label",
            "flag_high_new_user_share", "flag_zero_or_low_engagement",
            "flag_traffic_spike", "flag_low_returning_activity",
            "flag_weekend_anomaly", "arima_anomaly",
        ] if c in susp_f.columns]
        top = (susp_f.sort_values(["bot_suspicion_score", "active_users"],
                                  ascending=[False, False])
                     .head(filters.top_n))
        st.dataframe(top[cols_to_show], width='stretch',
                     hide_index=True, height=420)
    else:
        callout("Suspicious-days CSV not available.", kind="warn")

    section_header("Suspicion score over time")
    st.plotly_chart(suspicious_days_timeseries(quality_f),
                    width='stretch')

# --- Country Signals tab ---
with tabs[3]:
    section_header("Country distribution with review status",
                   "<code>requires_validation</code> = data-center heavy or "
                   "high bot-risk; <code>in_program_region</code> = US / CA.")
    if country_baseline is not None and not country_baseline.empty:
        st.plotly_chart(
            country_bar_with_review(country_baseline,
                                    top_n=filters.top_n),
            width='stretch',
        )
        review_share = country_baseline.loc[
            country_baseline["review_status"] == "requires_validation",
            "Active users"].sum() / country_baseline["Active users"].sum()
        program_share = country_baseline.loc[
            country_baseline["review_status"] == "in_program_region",
            "Active users"].sum() / country_baseline["Active users"].sum()
        metric_row([
            ("Program-region share", f"{program_share * 100:.1f}%", None),
            ("Requires-validation share", f"{review_share * 100:.1f}%", None),
            ("Total countries", f"{country_baseline['Country'].nunique():,}",
             None),
        ])
        with st.expander("Browse all countries"):
            st.dataframe(country_baseline.sort_values("Active users",
                                                      ascending=False),
                         width='stretch', hide_index=True, height=420)
    else:
        callout("Country baseline file not available.", kind="warn")

# --- Content Signals tab ---
with tabs[4]:
    section_header("Page-title quality")
    st.markdown(
        "Suspicious patterns: " +
        ", ".join(f"`{p}`" for p in SUSPICIOUS_TITLE_PATTERNS) +
        " (matched anywhere in the title, case-insensitive)."
    )
    if content_baseline is not None and not content_baseline.empty:
        st.plotly_chart(
            content_bar_with_suspicion(content_baseline,
                                       top_n=filters.top_n),
            width='stretch',
        )
        susp_share = (content_baseline.loc[
            content_baseline.get("is_suspicious_title", False),
            "Views"].sum() / content_baseline["Views"].sum()
            if content_baseline["Views"].sum() else 0.0)
        n_susp = int(content_baseline.get("is_suspicious_title", False).sum())
        metric_row([
            ("Suspicious-title pages", f"{n_susp:,}", None),
            ("Suspicious view share", f"{susp_share * 100:.1f}%", None),
            ("Unique pages", f"{len(content_baseline):,}", None),
        ])
        with st.expander("Browse content baseline"):
            st.dataframe(content_baseline.sort_values("Views", ascending=False),
                         width='stretch', hide_index=True, height=420)
    else:
        callout("Content baseline file not available.", kind="warn")

# --- Event Mix tab ---
with tabs[5]:
    section_header("Passive vs interactive events")
    if bundle.events is not None and not bundle.events.empty:
        em = event_mix(bundle.events)
        st.plotly_chart(event_mix_bar(em), width='stretch')
        if not em.empty:
            passive_share = em.loc[em["category"] == "Passive", "share"].sum()
            metric_row([
                ("Passive event share", f"{passive_share * 100:.2f}%",
                 "page_view, session_start, etc."),
                ("Interactive event share", f"{(1 - passive_share) * 100:.2f}%",
                 "click, scroll, form_submit, etc."),
                ("Total events", f"{int(em['Event count'].sum()):,}", None),
            ])
        if audit and audit.get("passive_event_share", 0) > 0.99:
            callout(
                f"<strong>Engagement signal is essentially missing.</strong> "
                f"Passive events make up "
                f"{audit.get('passive_event_share', 0) * 100:.2f}% of all "
                "events — the property has not enabled meaningful interaction "
                "tracking. This limits how much we can say about behaviour, "
                "regardless of bot filtering.",
                kind="warn",
            )
    else:
        callout("Events section missing from this GA4 export.", kind="warn")

# --- Anomaly Detection tab ---
with tabs[6]:
    section_header("ARIMA-based anomaly detection")
    st.markdown(
        "An ARIMA model predicts the next day's active users from the recent "
        "history. Days where the actual value falls far outside the predicted "
        "range are flagged as anomalies — useful as a second signal alongside "
        "the rule-based flags."
    )
    if arima is not None and not arima.empty:
        arima_f = filter_by_date(arima, filters.date_min, filters.date_max)
        st.plotly_chart(arima_anomaly_chart(arima_f),
                        width='stretch')
        flagged = arima_f[arima_f.get("arima_anomaly", 0) == 1]
        metric_row([
            ("ARIMA anomaly days in window", f"{len(flagged):,}", None),
            ("Share of window",
             f"{(len(flagged) / max(len(arima_f), 1)) * 100:.1f}%", None),
        ])
    else:
        callout("ARIMA anomaly file not available.", kind="warn")

# --- Sensitivity Analysis tab ---
with tabs[7]:
    section_header("How much does each rule contribute?",
                   "Days that fire each individual flag, in the current window.")
    flag_cols = [c for c in [
        "flag_high_new_user_share", "flag_zero_or_low_engagement",
        "flag_traffic_spike", "flag_low_returning_activity",
        "flag_weekend_anomaly",
    ] if c in quality_f.columns]
    if flag_cols:
        flag_counts = (quality_f[flag_cols].sum()
                       .sort_values(ascending=True)
                       .reset_index())
        flag_counts.columns = ["flag", "days"]
        st.plotly_chart(
            horizontal_bar(flag_counts, "days", "flag",
                           title="Days fired by each suspicion flag",
                           x_title="Days flagged"),
            width='stretch',
        )
        any_flag = (quality_f[flag_cols].any(axis=1)).sum()
        all_flags = (quality_f[flag_cols].all(axis=1)).sum()
        metric_row([
            ("Days with at least one flag", f"{any_flag:,}",
             f"{any_flag / max(len(quality_f), 1) * 100:.1f}% of window"),
            ("Days with every flag", f"{all_flags:,}", None),
        ])

# --- Findings tab ---
with tabs[8]:
    section_header("Audit findings")
    if audit:
        metric_row([
            ("Bot-suspicious days",
             f"{audit.get('rule_based_bot_suspicious_days', 0):,}",
             f"{audit.get('rule_based_bot_suspicious_share', 0) * 100:.1f}% of all days"),
            ("Uncertain days",
             f"{audit.get('rule_based_uncertain_days', 0):,}",
             f"{audit.get('rule_based_uncertain_share', 0) * 100:.1f}%"),
            ("ARIMA anomalies",
             f"{audit.get('arima_anomaly_days', 0):,}",
             f"{audit.get('arima_anomaly_share', 0) * 100:.1f}%"),
            ("Suspicious-title view share",
             f"{audit.get('suspicious_page_title_share', 0) * 100:.1f}%", None),
        ])
        callout(
            "**Bottom line.** Roughly one in four days is bot-suspicious, "
            "another one in six is uncertain. Country mix shows ~40% of "
            "active users coming from countries that warrant validation. "
            "Engagement signal is essentially missing because the property "
            "has not enabled interactive event tracking. Headline GA4 "
            "numbers should not be used without filtering.",
            kind="warn",
        )
    else:
        callout("Audit summary JSON not available.", kind="warn")
