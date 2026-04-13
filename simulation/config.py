"""Calibration parameters for the synthetic Upopolis event simulator.

Every number here is either directly observed from the snapshot or a
research-backed default. If you change the snapshot, most of these will drift
and should be re-calibrated. The `simulation/calibration.py` module checks
how well a generated dataset matches the observed aggregates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta


# ---------------------------------------------------------------------------
# Population-level parameters
# ---------------------------------------------------------------------------
# Observed in the 28-day snapshot: 1,565 new users. Bot contamination means
# the true human new-user count is probably half of that. We generate a
# 3,000-user population concentrated in the observed window so that
# re-aggregation matches the snapshot's ~62 avg DAU.
TOTAL_USERS = 3000

# Share of the population that is bot/crawler traffic. The DQ audit composite
# suspicion score maxed at 1.00/1.00 with every signal triggering, and we
# estimate ~50% of traffic is bot contamination based on CN+SG APAC cloud-hub
# share of 50.6% plus the zero-engagement and high new-user-ratio signals.
BOT_SHARE = 0.50

# Breakdown of the HUMAN population into role buckets. Based on the content-
# journeys discovery that Upopolis serves multiple archetypes visible in the
# page titles (not just hospitalized children).
HUMAN_ROLE_SHARES = {
    "hospitalized_child": 0.45,      # patients using the platform in-hospital
    "family_member": 0.20,           # parents, siblings, relatives
    "child_life_specialist": 0.08,   # clinical staff using professional content
    "youth_visitor": 0.15,           # general youth audience, not hospitalized
    "professional_visitor": 0.07,    # researchers, educators, other orgs
    "alumni": 0.05,                  # previously-hospitalized returning users
}

# Channel distribution (First-user channel group). From Section 4 of the CSV:
# Direct 1192, Organic Search 346, Organic Social ~30, Referral ~5
CHANNEL_SHARES = {
    "Direct": 0.76,
    "Organic Search": 0.22,
    "Organic Social": 0.02,
    "Referral": 0.00,
}
# (these match the snapshot's new_users_by_channel within a percent)

# Country distribution for HUMAN users. Calibrated to give a Canadian-first
# platform with some US reach, small UK/Australia/India tail, no APAC bots.
HUMAN_COUNTRY_SHARES = {
    "CA": 0.55,
    "US": 0.22,
    "GB": 0.04,
    "IN": 0.03,
    "AU": 0.03,
    "DE": 0.02,
    "MX": 0.02,
    "FR": 0.02,
    "OTHER": 0.07,
}

# Country distribution for BOT users. Reflects the DQ-audit finding of
# APAC-cloud-hub dominance.
BOT_COUNTRY_SHARES = {
    "CN": 0.45,
    "SG": 0.40,
    "HK": 0.05,
    "RU": 0.03,
    "KZ": 0.02,
    "OTHER": 0.05,
}

# Scope: Upopolis main site vs Upopolis Island (subsite). The content-
# journeys analysis found Island is 11.3% of clean views.
HUMAN_SCOPE_SHARES = {"main": 0.85, "island": 0.15}
BOT_SCOPE_SHARES = {"main": 1.00, "island": 0.00}   # bots don't discover subsites

# Hospital count: Upopolis partners with a small set of pediatric hospitals.
# We assign hospitalized users to one of N hospitals for stratification.
HOSPITAL_COUNT = 8
HOSPITAL_NAMES = [
    "SickKids Toronto",
    "BC Children's Vancouver",
    "CHU Sainte-Justine Montreal",
    "Stollery Edmonton",
    "IWK Halifax",
    "Alberta Children's Calgary",
    "McMaster Children's Hamilton",
    "CHEO Ottawa",
]

# Pediatric length-of-stay PMF (days). Short-stay dominant.
LOS_PMF = {
    1: 0.30,
    2: 0.18,
    3: 0.12,
    4: 0.09,
    5: 0.07,
    6: 0.05,
    7: 0.04,
    10: 0.06,
    14: 0.04,
    21: 0.03,
    30: 0.02,
}


# ---------------------------------------------------------------------------
# Session dynamics
# ---------------------------------------------------------------------------
# Bot sessions: near-zero engagement, one pageview, weekday-heavy.
BOT_SESSION = {
    "page_views_mean": 1.2,
    "page_views_std": 0.5,
    "engagement_mean_seconds": 0.0,
    "engagement_std_seconds": 0.5,
    "sessions_per_user_mean": 1.05,
    "weekday_bias": 0.82,  # 82% on weekdays
}

# Human session shapes vary by role.
HUMAN_SESSION_BY_ROLE = {
    "hospitalized_child": {
        "page_views_mean": 4.5,
        "page_views_std": 2.5,
        "engagement_mean_seconds": 180,
        "engagement_std_seconds": 120,
        "sessions_per_active_day_mean": 1.2,
        "weekday_bias": 0.70,  # 70% weekday (hospital staff facilitate)
    },
    "family_member": {
        "page_views_mean": 3.0,
        "page_views_std": 1.8,
        "engagement_mean_seconds": 120,
        "engagement_std_seconds": 80,
        "sessions_per_active_day_mean": 1.1,
        "weekday_bias": 0.55,  # slightly weekday-leaning
    },
    "child_life_specialist": {
        "page_views_mean": 6.0,
        "page_views_std": 3.0,
        "engagement_mean_seconds": 240,
        "engagement_std_seconds": 150,
        "sessions_per_active_day_mean": 1.3,
        "weekday_bias": 0.88,  # professional → weekday hours
    },
    "youth_visitor": {
        "page_views_mean": 2.2,
        "page_views_std": 1.5,
        "engagement_mean_seconds": 60,
        "engagement_std_seconds": 50,
        "sessions_per_active_day_mean": 1.05,
        "weekday_bias": 0.50,  # no bias
    },
    "professional_visitor": {
        "page_views_mean": 3.5,
        "page_views_std": 2.0,
        "engagement_mean_seconds": 150,
        "engagement_std_seconds": 100,
        "sessions_per_active_day_mean": 1.1,
        "weekday_bias": 0.80,
    },
    "alumni": {
        "page_views_mean": 2.5,
        "page_views_std": 1.5,
        "engagement_mean_seconds": 90,
        "engagement_std_seconds": 60,
        "sessions_per_active_day_mean": 1.1,
        "weekday_bias": 0.60,
    },
}

# Return-probability exponential decay parameters per role.
# On day d after first visit, P(return today) = base * exp(-d / tau)
HUMAN_RETURN_DECAY = {
    "hospitalized_child": {"base": 0.55, "tau": 4.0},   # in-hospital → high return while admitted
    "family_member": {"base": 0.18, "tau": 6.0},
    "child_life_specialist": {"base": 0.30, "tau": 20.0},
    "youth_visitor": {"base": 0.08, "tau": 3.0},
    "professional_visitor": {"base": 0.12, "tau": 10.0},
    "alumni": {"base": 0.05, "tau": 30.0},
}


# ---------------------------------------------------------------------------
# Time window for the simulation
# ---------------------------------------------------------------------------
# Matches the regime-detection reconstructed window: Feb 14 – Apr 11, 2026
SIM_START = date(2026, 2, 14)
SIM_END = date(2026, 4, 11)


@dataclass
class SimulationConfig:
    total_users: int = TOTAL_USERS
    bot_share: float = BOT_SHARE
    human_role_shares: dict[str, float] = field(default_factory=lambda: dict(HUMAN_ROLE_SHARES))
    channel_shares: dict[str, float] = field(default_factory=lambda: dict(CHANNEL_SHARES))
    human_country_shares: dict[str, float] = field(default_factory=lambda: dict(HUMAN_COUNTRY_SHARES))
    bot_country_shares: dict[str, float] = field(default_factory=lambda: dict(BOT_COUNTRY_SHARES))
    human_scope_shares: dict[str, float] = field(default_factory=lambda: dict(HUMAN_SCOPE_SHARES))
    bot_scope_shares: dict[str, float] = field(default_factory=lambda: dict(BOT_SCOPE_SHARES))
    hospital_count: int = HOSPITAL_COUNT
    hospital_names: list[str] = field(default_factory=lambda: list(HOSPITAL_NAMES))
    los_pmf: dict[int, float] = field(default_factory=lambda: dict(LOS_PMF))
    bot_session: dict = field(default_factory=lambda: dict(BOT_SESSION))
    human_session_by_role: dict = field(default_factory=lambda: {
        k: dict(v) for k, v in HUMAN_SESSION_BY_ROLE.items()
    })
    human_return_decay: dict = field(default_factory=lambda: {
        k: dict(v) for k, v in HUMAN_RETURN_DECAY.items()
    })
    sim_start: date = SIM_START
    sim_end: date = SIM_END
    seed: int = 42

    @property
    def n_days(self) -> int:
        return (self.sim_end - self.sim_start).days + 1


def default_config() -> SimulationConfig:
    return SimulationConfig()
