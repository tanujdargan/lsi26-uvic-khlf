"""Bot-suspicion / traffic-quality constants used by the dashboard.

The full audit lives in `notebooks/bot_traffic_quality_audit.ipynb`; this
module surfaces the constants and category lookups so dashboard pages can
display them as part of the methodology and color-code charts consistently.
"""

from __future__ import annotations

# Thresholds — keep in sync with the audit notebook. Mirrors
# analysis/bot_traffic_quality_audit/audit_summary.json -> thresholds.
BOT_THRESHOLDS = {
    "rolling_window_days": 28,
    "tracking_warmup_days": 90,
    "high_new_user_share": 0.85,
    "low_engagement_seconds": 5.0,
    "spike_k_mad": 3.0,
    "low_returning_ratio": 0.10,
    "low_returning_min_au": 5,
}

# Score → label classification.
SCORE_THRESHOLDS = {
    "bot_suspicious": 0.6,
    "uncertain": 0.3,
}

# Suspicious page-title patterns (case-insensitive substrings).
SUSPICIOUS_TITLE_PATTERNS = [
    "wp-login", "wp_login", "login", "admin",
    "?s=", "page=", "search",
    "phpmyadmin", "xmlrpc",
]

# Country review status for the audit.
PROGRAM_REGION_COUNTRIES = {"US", "CA"}
REQUIRES_VALIDATION_COUNTRIES = {
    "CN", "SG", "IN", "AU", "GB", "RU", "BR", "DE", "FR",
    "JP", "KR", "VN", "TR", "ID",
}

LABEL_DESCRIPTIONS = {
    "likely_human_or_normal": (
        "Score below 0.3 — none or very few of the five suspicion flags fired."
    ),
    "uncertain": (
        "Score in 0.3–0.6 — at least one suspicion flag fired, but not enough "
        "to confidently mark the day as bot-driven."
    ),
    "bot_suspicious": (
        "Score ≥ 0.6 — three or more suspicion flags fired simultaneously."
    ),
    "tracking_warmup_period": (
        "Within the first 90 days of GA4 tracking, where the analytics signal "
        "was not yet stable. Excluded from suspicion flagging."
    ),
}

FLAG_DESCRIPTIONS = {
    "flag_high_new_user_share": (
        "More than 85% of the day's active users were marked as new — "
        "bot crawls have no cookies, so they look first-time."
    ),
    "flag_zero_or_low_engagement": (
        "Average engagement time per active user was below 5 seconds."
    ),
    "flag_traffic_spike": (
        "Active users exceeded median + 3·MAD over the rolling 28-day window."
    ),
    "flag_low_returning_activity": (
        "Estimated returning users fell below 10% of the day's active users "
        "(when the day had at least 5 active users)."
    ),
    "flag_weekend_anomaly": (
        "Saturday or Sunday traffic exceeded the rolling weekday median."
    ),
}
