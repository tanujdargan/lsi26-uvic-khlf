"""Compare generated synthetic events against the observed snapshot."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from upopolis import parse_ga4_export

from .generate import EventTable


@dataclass
class CalibrationReport:
    observed_window_start: str
    observed_window_end: str
    simulation_start: str
    simulation_end: str
    simulation_days: int
    n_users_total: int
    n_users_bot: int
    n_users_human: int
    n_sessions_total: int
    avg_sessions_per_user: float
    mean_pageviews_per_session: float
    mean_engagement_seconds: float
    # Calibration deltas vs observed window
    observed_avg_dau: float
    synthetic_avg_dau_in_observed_window: float
    observed_new_user_ratio: float
    synthetic_new_user_ratio_in_observed_window: float
    synthetic_bot_share_in_observed_window: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_to_snapshot(table: EventTable) -> CalibrationReport:
    bundle = parse_ga4_export()
    events = table.events
    users = table.users

    obs_start = bundle.window_start
    obs_end = bundle.window_end
    # Subset synthetic to the observed window for direct comparison
    mask = (events["session_date"] >= obs_start) & (events["session_date"] <= obs_end)
    syn = events[mask]

    syn_daily_active = syn.groupby("session_date")["user_id"].nunique()
    syn_daily_new = (
        syn[syn["is_first_session"]]
        .groupby("session_date")["user_id"]
        .nunique()
    )
    syn_avg_dau = float(syn_daily_active.mean()) if len(syn_daily_active) else 0.0

    obs_avg_dau = float(bundle.active_users_daily["Active users"].mean())
    obs_new_ratio = float(
        bundle.new_users_daily["New users"].sum()
        / bundle.active_users_daily["Active users"].sum()
    )
    syn_new_ratio = float(
        syn_daily_new.sum() / max(syn_daily_active.sum(), 1)
    )

    bot_share_window = float(
        syn[syn["is_bot"]]["user_id"].nunique() / max(syn["user_id"].nunique(), 1)
    )

    return CalibrationReport(
        observed_window_start=str(obs_start.date()),
        observed_window_end=str(obs_end.date()),
        simulation_start=str(table.config.sim_start),
        simulation_end=str(table.config.sim_end),
        simulation_days=table.config.n_days,
        n_users_total=int(len(users)),
        n_users_bot=int(users["is_bot"].sum()),
        n_users_human=int((~users["is_bot"]).sum()),
        n_sessions_total=int(len(events)),
        avg_sessions_per_user=round(float(len(events) / len(users)), 3),
        mean_pageviews_per_session=round(float(events["page_views"].mean()), 3),
        mean_engagement_seconds=round(float(events["engagement_seconds"].mean()), 2),
        observed_avg_dau=round(obs_avg_dau, 2),
        synthetic_avg_dau_in_observed_window=round(syn_avg_dau, 2),
        observed_new_user_ratio=round(obs_new_ratio, 4),
        synthetic_new_user_ratio_in_observed_window=round(syn_new_ratio, 4),
        synthetic_bot_share_in_observed_window=round(bot_share_window, 4),
    )
