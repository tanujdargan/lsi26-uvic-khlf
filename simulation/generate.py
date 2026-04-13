"""Main generator: population → users → sessions → events DataFrame.

Design:
- User generation is vectorized where possible (numpy draws per population).
- Session generation loops per user but is still fast for ~3,200 users.
- Output is a "long" events DataFrame, one row per (user, session, page_view_batch).
  For simplicity each session is represented by one row with a `page_views`
  count — we do NOT emit individual page-view rows. Downstream models only
  need session-level aggregates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SimulationConfig, default_config


def _draw_categorical(
    rng: np.random.Generator, shares: dict, n: int
) -> np.ndarray:
    keys = list(shares.keys())
    probs = np.array([shares[k] for k in keys], dtype=float)
    probs = probs / probs.sum()
    return np.array(keys)[rng.choice(len(keys), size=n, p=probs)]


def _draw_los(rng: np.random.Generator, pmf: dict, n: int) -> np.ndarray:
    keys = np.array(list(pmf.keys()))
    probs = np.array(list(pmf.values()), dtype=float)
    probs = probs / probs.sum()
    return keys[rng.choice(len(keys), size=n, p=probs)]


def _phase_probs(cfg: SimulationConfig, floor: float = 0.0) -> np.ndarray:
    """Per-day cohort probability from the configured phase profile.

    Each entry in `cfg.phase_profile` is (name, end_date, weight). Every day
    in phase N gets `weight` probability mass; the vector is normalized.
    `floor` adds a uniform baseline — used for bots, which are less
    phase-concentrated than humans.
    """

    n_days = cfg.n_days
    weights = np.full(n_days, floor, dtype=float)

    prev_end_idx = 0
    for _name, end_date, weight in cfg.phase_profile:
        end_idx = min(n_days, (end_date - cfg.sim_start).days + 1)
        if end_idx > prev_end_idx:
            weights[prev_end_idx:end_idx] += weight
        prev_end_idx = end_idx

    return weights / weights.sum()


@dataclass
class UserPopulation:
    users: pd.DataFrame  # columns: user_id, is_bot, role, country, channel, scope, cohort_date, hospital_id, los_days
    n_human: int
    n_bot: int


@dataclass
class EventTable:
    events: pd.DataFrame  # columns: user_id, session_date, is_first_session, page_views, engagement_seconds, ...
    users: pd.DataFrame
    config: SimulationConfig
    daily_active: pd.DataFrame
    daily_new: pd.DataFrame


def generate_users(cfg: SimulationConfig) -> UserPopulation:
    rng = np.random.default_rng(cfg.seed)

    n = cfg.total_users
    n_bot = int(round(n * cfg.bot_share))
    n_human = n - n_bot

    # --- Humans ---
    roles = _draw_categorical(rng, cfg.human_role_shares, n_human)
    human_country = _draw_categorical(rng, cfg.human_country_shares, n_human)
    human_scope = _draw_categorical(rng, cfg.human_scope_shares, n_human)
    human_channel = _draw_categorical(rng, cfg.channel_shares, n_human)

    # Assign LOS only to hospitalized children (others get NaN)
    los = np.full(n_human, np.nan)
    hosp_mask = roles == "hospitalized_child"
    los[hosp_mask] = _draw_los(rng, cfg.los_pmf, int(hosp_mask.sum()))

    # Assign hospital id for hospitalized + child life specialists
    hospital_id = np.full(n_human, -1, dtype=int)
    staff_mask = (roles == "hospitalized_child") | (roles == "child_life_specialist")
    hospital_id[staff_mask] = rng.integers(
        0, cfg.hospital_count, size=int(staff_mask.sum())
    )

    # Cohort date distribution from the phase profile (plateau → surge →
    # peak → cooldown). See simulation.config.PHASE_PROFILE.
    probs = _phase_probs(cfg)
    cohort_day_offsets = rng.choice(cfg.n_days, size=n_human, p=probs)

    human_df = pd.DataFrame(
        {
            "user_id": [f"u{i:05d}" for i in range(n_human)],
            "is_bot": False,
            "role": roles,
            "country": human_country,
            "channel": human_channel,
            "scope": human_scope,
            "cohort_date": [cfg.sim_start + timedelta(days=int(d)) for d in cohort_day_offsets],
            "hospital_id": hospital_id,
            "los_days": los,
        }
    )

    # --- Bots ---
    bot_country = _draw_categorical(rng, cfg.bot_country_shares, n_bot)
    bot_scope = _draw_categorical(rng, cfg.bot_scope_shares, n_bot)
    bot_channel = _draw_categorical(rng, cfg.channel_shares, n_bot)
    # Bots follow a milder phase profile (floor raises the baseline so
    # they're not as concentrated in the peak as human cohorts are).
    bot_probs = _phase_probs(cfg, floor=0.3)
    bot_cohort_offsets = rng.choice(cfg.n_days, size=n_bot, p=bot_probs)
    bot_df = pd.DataFrame(
        {
            "user_id": [f"b{i:05d}" for i in range(n_bot)],
            "is_bot": True,
            "role": "bot",
            "country": bot_country,
            "channel": bot_channel,
            "scope": bot_scope,
            "cohort_date": [cfg.sim_start + timedelta(days=int(d)) for d in bot_cohort_offsets],
            "hospital_id": -1,
            "los_days": np.nan,
        }
    )

    users = pd.concat([human_df, bot_df], ignore_index=True)
    users["cohort_date"] = pd.to_datetime(users["cohort_date"])
    return UserPopulation(users=users, n_human=n_human, n_bot=n_bot)


def _weekday_factor(day: date, weekday_bias: float) -> float:
    """Return a multiplier for session probability based on weekday vs weekend.
    weekday_bias is the fraction of total weight that should go to the 5
    weekdays; (1 - weekday_bias) goes to the 2 weekend days.
    """

    is_weekend = day.weekday() >= 5
    # Weight ratio
    weekday_weight = weekday_bias / 5
    weekend_weight = (1 - weekday_bias) / 2
    if is_weekend:
        return 2 * weekend_weight  # scale so total factor averages ~1
    return 2 * weekday_weight


def _generate_sessions_for_user(
    user: pd.Series, cfg: SimulationConfig, rng: np.random.Generator
) -> list[dict]:
    """Return a list of session-event dicts for a single user."""

    sessions: list[dict] = []
    cohort = user["cohort_date"].date()
    is_bot = user["is_bot"]

    if is_bot:
        shape = cfg.bot_session
        # Bots: single session (with small probability of repeat)
        n_sessions_target = 1
        if rng.random() < (shape["sessions_per_user_mean"] - 1.0):
            n_sessions_target = 2
        day_offset = 0
        for i in range(n_sessions_target):
            day = cohort + timedelta(days=int(day_offset))
            if day > cfg.sim_end:
                break
            weekday_factor = _weekday_factor(day, shape["weekday_bias"])
            if rng.random() > weekday_factor:
                day_offset += 1
                continue
            page_views = max(
                1, int(round(rng.normal(shape["page_views_mean"], shape["page_views_std"])))
            )
            eng = max(
                0.0, rng.normal(shape["engagement_mean_seconds"], shape["engagement_std_seconds"])
            )
            sessions.append(
                {
                    "user_id": user["user_id"],
                    "session_date": pd.Timestamp(day),
                    "is_first_session": (i == 0),
                    "page_views": page_views,
                    "engagement_seconds": eng,
                    "role": user["role"],
                    "is_bot": True,
                    "scope": user["scope"],
                    "country": user["country"],
                    "channel": user["channel"],
                    "hospital_id": int(user["hospital_id"]),
                }
            )
            day_offset += int(rng.integers(5, 15))  # bots come back rarely
        return sessions

    # Human session generation
    role = user["role"]
    shape = cfg.human_session_by_role[role]
    decay = cfg.human_return_decay[role]

    # First session always happens on cohort_date
    _emit_session(sessions, user, shape, cohort, is_first=True, rng=rng)

    # Determine horizon: for hospitalized children, horizon = min(los, sim_end)
    # For others, horizon = sim_end
    if role == "hospitalized_child" and not np.isnan(user["los_days"]):
        horizon = min(
            cohort + timedelta(days=int(user["los_days"])),
            cfg.sim_end,
        )
    else:
        horizon = cfg.sim_end

    # Simulate daily return Bernoulli decisions
    day = cohort + timedelta(days=1)
    days_since_first = 1
    while day <= horizon:
        p_return = decay["base"] * np.exp(-days_since_first / decay["tau"])
        p_return *= _weekday_factor(day, shape["weekday_bias"])
        if rng.random() < p_return:
            _emit_session(sessions, user, shape, day, is_first=False, rng=rng)
        day += timedelta(days=1)
        days_since_first += 1

    return sessions


def _emit_session(
    acc: list[dict],
    user: pd.Series,
    shape: dict,
    day: date,
    is_first: bool,
    rng: np.random.Generator,
) -> None:
    page_views = max(
        1, int(round(rng.normal(shape["page_views_mean"], shape["page_views_std"])))
    )
    eng = max(
        0.0, rng.normal(shape["engagement_mean_seconds"], shape["engagement_std_seconds"])
    )
    acc.append(
        {
            "user_id": user["user_id"],
            "session_date": pd.Timestamp(day),
            "is_first_session": is_first,
            "page_views": page_views,
            "engagement_seconds": eng,
            "role": user["role"],
            "is_bot": False,
            "scope": user["scope"],
            "country": user["country"],
            "channel": user["channel"],
            "hospital_id": int(user["hospital_id"]),
        }
    )


def generate_events(
    cfg: SimulationConfig | None = None,
    output_path: str | Path | None = None,
) -> EventTable:
    cfg = cfg or default_config()
    rng = np.random.default_rng(cfg.seed)

    pop = generate_users(cfg)
    all_sessions: list[dict] = []
    for _, user in pop.users.iterrows():
        all_sessions.extend(_generate_sessions_for_user(user, cfg, rng))

    events = pd.DataFrame(all_sessions)
    if events.empty:
        raise RuntimeError("generated zero sessions — check config")

    # Compute daily active + new tables
    events["session_date"] = pd.to_datetime(events["session_date"])
    daily_active = (
        events.groupby("session_date")["user_id"].nunique().reset_index()
    )
    daily_active.columns = ["Date", "Active users"]
    daily_new = (
        events[events["is_first_session"]]
        .groupby("session_date")["user_id"]
        .nunique()
        .reset_index()
    )
    daily_new.columns = ["Date", "New users"]

    result = EventTable(
        events=events, users=pop.users, config=cfg,
        daily_active=daily_active, daily_new=daily_new,
    )

    if output_path is None:
        output_path = Path("data/synthetic/events.parquet")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(output_path, index=False)
    pop.users.to_parquet(output_path.parent / "users.parquet", index=False)

    return result
