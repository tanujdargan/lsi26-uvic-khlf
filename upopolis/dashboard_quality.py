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
    # Calibrated in the audit on the pre-surge reference period (to 2025-09-30);
    # the authoritative values are in audit_summary.json -> thresholds.
    "high_new_user_share": 0.938,
    "volume_ceiling_dau": 57.1,
    "reference_period_end": "2025-09-30",
    "low_engagement_seconds": 5.0,
    "engagement_flag_enabled": False,
    "spike_k_mad": 3.0,
    "low_returning_ratio": 0.10,
    "low_returning_min_au": 5,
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
        "Neither an automated-looking audience nor unusual volume."
    ),
    "uncertain": (
        "Only one kind of evidence: either an automated-looking audience "
        "(very high new-user share) or unusual volume, not both."
    ),
    "bot_suspicious": (
        "Both kinds of evidence on the same day: new-user share above the "
        "calibrated threshold AND a traffic spike or volume above the "
        "pre-surge reference ceiling."
    ),
    "tracking_warmup_period": (
        "Within the first 90 days of GA4 tracking, where the analytics signal "
        "was not yet stable. Excluded from suspicion flagging."
    ),
}

FLAG_DESCRIPTIONS = {
    "flag_high_new_user_share": (
        "New-user share above the pre-surge reference period's 95th "
        "percentile (about 94%) — bot crawls have no cookies, so they look "
        "first-time."
    ),
    "flag_zero_or_low_engagement": (
        "Engagement time below 5 seconds. Switched off: Upopolis never sends "
        "GA4's user_engagement event, so the metric is ~0 on every day."
    ),
    "flag_traffic_spike": (
        "Active users exceeded median + 3·MAD over the rolling 28-day window."
    ),
    "flag_volume_above_reference": (
        "Active users above the pre-surge reference ceiling (median + "
        "3 × robust MAD, about 57 DAU). Unlike the rolling spike rule, it does "
        "not adapt to a sustained plateau."
    ),
    "flag_low_returning_activity": (
        "Estimated returning users below 10% of active users. Shown for "
        "reference only — it duplicates the new-user-share rule, so it is "
        "not scored."
    ),
    "flag_weekend_anomaly": (
        "Saturday or Sunday traffic exceeded the rolling weekday median."
    ),
}
