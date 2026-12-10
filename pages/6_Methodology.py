"""Methodology — definitions, assumptions, thresholds, reproducibility."""

from __future__ import annotations

import streamlit as st

from upopolis.dashboard_data import load_audit_summary, load_engagement_summary
from upopolis.dashboard_quality import (
    BOT_THRESHOLDS,
    FLAG_DESCRIPTIONS,
    LABEL_DESCRIPTIONS,
    PROGRAM_REGION_COUNTRIES,
    REQUIRES_VALIDATION_COUNTRIES,
    SUSPICIOUS_TITLE_PATTERNS,
)
from upopolis.dashboard_ui import (
    callout,
    configure_page,
    page_header,
    section_header,
)


configure_page("Methodology")
page_header(
    "Methodology, assumptions, and reproducibility",
    "Everything a reviewer needs to evaluate or replicate the analysis.",
)

audit = load_audit_summary()
engagement = load_engagement_summary()

# ---------------------------------------------------------------------------
# Data source
# ---------------------------------------------------------------------------

section_header("Data source")
st.markdown(
    "- **Source:** GA4 stacked-report CSV exported by the Upopolis property.\n"
    "- **Path:** `data/full_data.csv` (14+ sections in a single file).\n"
    "- **Parser:** `upopolis.io.parse_ga4_export` — splits on blank lines, "
    "matches each section by header row, anchors `Nth day` columns to real "
    "dates using the export's `Start date:` comment.\n"
    "- **No PII** is included in the export — section grain is daily totals, "
    "weekly cohorts, country IDs, page titles, and event names."
)

# ---------------------------------------------------------------------------
# GA4 export structure
# ---------------------------------------------------------------------------

section_header("GA4 export structure")
st.markdown(
    "The parser maps each GA4 section to a named `DataFrame` on the bundle. "
    "The dashboard relies on the following sections being present:\n\n"
    "- `active_users_daily`, `new_users_daily`\n"
    "- `engagement_time_daily`, `revenue_daily`\n"
    "- `active_users_trend` (30/7/1-day windows)\n"
    "- `new_users_by_channel`, `sessions_by_channel`\n"
    "- `users_by_country`\n"
    "- `retention_cohorts`\n"
    "- `page_views`, `events`\n\n"
    "Missing sections degrade the relevant chart but do not crash the app."
)

# ---------------------------------------------------------------------------
# Metric definitions
# ---------------------------------------------------------------------------

section_header("Metric definitions")
st.markdown(
    "- **Active users (DAU)** — distinct users active on a given day, as "
    "reported by GA4.\n"
    "- **New users** — first-time users that day.\n"
    "- **Returning users (estimated)** — `max(active − new, 0)`. Approximate "
    "because GA4 sometimes models active and new from different aggregations.\n"
    "- **30-/7-/1-day active** — distinct users active in the trailing N "
    "days, as reported in the active-users-trend section. Treat 1-day = DAU.\n"
    "- **Engagement seconds** — average engagement time per active user, in "
    "seconds. The Upopolis property has minimal interactive event tracking "
    "enabled, so engagement is near zero on most days.\n"
    "- **Week-N retention** — % of a week's cohort active in week N+1, N+2, "
    "etc. GA4 reports this at weekly grain only.\n"
    "- **New / Returning activity share** — `total new` or `total returning` "
    "divided by `total active`, summed over the window."
)

# ---------------------------------------------------------------------------
# Bot-suspicion logic
# ---------------------------------------------------------------------------

section_header("Bot-suspicion logic")
st.markdown(
    "The audit computes a set of 0/1 rules per day. Thresholds are calibrated "
    "on a pre-surge reference period (after warm-up, up to 2025-09-30). Rules:"
)
for flag, desc in FLAG_DESCRIPTIONS.items():
    st.markdown(f"- **`{flag}`** — {desc}")

st.markdown("**Rule → label:**")
st.markdown(
    "- `bot_suspicious` — high new-user share **and** unusual volume "
    "(rolling spike or above the reference ceiling) on the same day\n"
    "- `uncertain` — only one of those two kinds of evidence\n"
    "- `likely_human_or_normal` — neither\n"
    f"- `tracking_warmup_period` for the first {BOT_THRESHOLDS['tracking_warmup_days']} days\n\n"
    "The suspicion score (mean of the scored flags) is kept for ranking only."
)
with st.expander("Threshold values used by the audit"):
    st.json(BOT_THRESHOLDS)
with st.expander("Label definitions"):
    for k, v in LABEL_DESCRIPTIONS.items():
        st.markdown(f"- **{k}** — {v}")

# ---------------------------------------------------------------------------
# Cleaning / filtering assumptions
# ---------------------------------------------------------------------------

section_header("Cleaning and filtering assumptions")
st.markdown(
    "- The **bot-aware view** drops days labeled `bot_suspicious`. It keeps "
    "`uncertain`, `likely_human_or_normal`, and warmup days. This is the "
    "recommended default for stakeholder-facing numbers.\n"
    "- The **conservative view** keeps only `likely_human_or_normal` days. "
    "Used as a sensitivity check, not as the headline.\n"
    "- **Tracking warmup days** are excluded from suspicion flagging because "
    "the GA4 signal had not yet stabilized — they are *not* automatically "
    "removed from the bot-aware view, but they should be interpreted with care.\n"
    "- **Country review status** flags entire countries, not specific days. "
    f"Program-region: {sorted(PROGRAM_REGION_COUNTRIES)}. "
    f"Requires-validation: {sorted(REQUIRES_VALIDATION_COUNTRIES)}.\n"
    "- **Suspicious page titles** are flagged by case-insensitive substring "
    f"match against {SUSPICIOUS_TITLE_PATTERNS}."
)

# ---------------------------------------------------------------------------
# Limitations
# ---------------------------------------------------------------------------

section_header("Known limitations")
st.markdown(
    "- **Aggregate-only data.** GA4's stacked report is daily roll-ups — we "
    "cannot inspect individual user journeys, IP ranges, or user-agent "
    "strings, all of which would strengthen bot detection.\n"
    "- **Engagement signal is missing.** The property records mostly passive "
    "events (`page_view`, `session_start`, `first_visit`). Without "
    "interactive events we can't separate \"loaded the page\" from "
    "\"engaged with the page.\"\n"
    "- **Retention granularity.** Cohort retention is weekly, so day-level "
    "filtering doesn't apply. The bot-aware retention numbers are the same "
    "as the raw retention numbers.\n"
    "- **Threshold sensitivity.** The 0.6 / 0.3 cutoffs and 28-day rolling "
    "window are reasonable defaults but were not validated against a labeled "
    "sample. The audit page exposes flag-level counts so the impact of each "
    "rule is visible.\n"
    "- **No backfill of returning identity.** \"Returning\" is a daily "
    "estimate, not a tracked individual. We can't tell whether the same "
    "person returned on five different days or five different people each "
    "returned once."
)

# ---------------------------------------------------------------------------
# Recommended future work
# ---------------------------------------------------------------------------

section_header("Recommended future work")
st.markdown(
    "1. **Validate thresholds** against a labeled sample of days with known "
    "campaign or known bot incidents.\n"
    "2. **Enable interactive event tracking** on the GA4 property "
    "(`click`, `scroll`, `form_submit`, `engagement_time_msec`) so future "
    "audits have a real engagement signal.\n"
    "3. **Capture user-level export** (events with user_pseudo_id) to enable "
    "day-level cohort filtering and proper sequencing analyses.\n"
    "4. **Document a single canonical view** in the model card or README so "
    "downstream stakeholders are not comparing raw vs bot-aware numbers "
    "without realizing it.\n"
    "5. **Add a country-allowlist filter** for analyses that should be "
    "restricted to program regions until external traffic is validated."
)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

section_header("Reproducibility")
st.markdown(
    "**To reproduce all figures:**\n\n"
    "1. From the repo root, install the analysis dependencies:\n"
    "   ```bash\n"
    "   pip install -r requirements.txt   # or use the venv at .venv\n"
    "   ```\n"
    "2. Re-run the notebooks if the audit / baseline artifacts under "
    "`analysis/` are missing or stale:\n"
    "   ```bash\n"
    "   jupyter execute notebooks/bot_traffic_quality_audit.ipynb\n"
    "   jupyter execute notebooks/bot_aware_engagement_baseline.ipynb\n"
    "   ```\n"
    "3. Launch the dashboard:\n"
    "   ```bash\n"
    "   streamlit run streamlit_app.py\n"
    "   ```\n\n"
    "**Layout:**\n\n"
    "- `streamlit_app.py` — entry page.\n"
    "- `pages/*.py` — one file per major page.\n"
    "- `upopolis/dashboard_*.py` — shared loaders, metrics, chart builders, "
    "UI helpers, and quality constants.\n"
    "- `data/full_data.csv` — canonical GA4 export.\n"
    "- `analysis/bot_traffic_quality_audit/` — audit artifacts.\n"
    "- `analysis/bot_aware_engagement_baseline/` — baseline artifacts."
)

if audit:
    with st.expander("audit_summary.json (live values)"):
        st.json(audit)

if engagement:
    with st.expander("bot_aware_engagement_summary.json (live values)"):
        st.json(engagement)

callout(
    "Every threshold and label definition lives in "
    "<code>upopolis/dashboard_quality.py</code>. Edit there to change "
    "behavior across every page consistently.",
    kind="info",
)
