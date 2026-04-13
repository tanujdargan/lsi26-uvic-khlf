"""Reusable ML model functions for the synthetic Upopolis events.

Each function takes pandas DataFrames (events, users) and returns a tidy
result that can be rendered or serialized. The functions are deliberately
thin wrappers around sklearn / lifelines primitives so the Upopolis-
specific code stays in one place and the framework code stays boring.

These models are designed to work identically on real GA4 BigQuery event
data — the schemas match. If this pipeline is ever pointed at production
data, the only changes should be the parquet paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from lifelines import CoxPHFitter, KaplanMeierFitter


# ---------------------------------------------------------------------------
# Cohort retention
# ---------------------------------------------------------------------------
def cohort_retention_curve(
    events: pd.DataFrame,
    users: pd.DataFrame,
    cohort_freq: str = "W",
    n_days: int = 14,
) -> pd.DataFrame:
    """Compute the fraction of each cohort still active at day N.

    `cohort_freq` is a pandas frequency string. 'W' = weekly cohorts.
    Returns a long-form DataFrame with columns: cohort, day, retained, total.
    """

    users = users.copy()
    users["cohort"] = pd.to_datetime(users["cohort_date"]).dt.to_period(cohort_freq).dt.start_time

    # Map user_id → cohort
    cohort_map = users.set_index("user_id")["cohort"]
    e = events.copy()
    e["cohort"] = e["user_id"].map(cohort_map)
    e["days_since_cohort"] = (
        pd.to_datetime(e["session_date"]) - pd.to_datetime(e["cohort"])
    ).dt.days

    rows: list[dict] = []
    cohort_sizes = users.groupby("cohort").size().to_dict()
    for cohort, group in e.groupby("cohort"):
        total = int(cohort_sizes.get(cohort, 0))
        if total == 0:
            continue
        for day in range(n_days + 1):
            retained = int(
                group[group["days_since_cohort"] == day]["user_id"].nunique()
            )
            rows.append(
                {
                    "cohort": cohort,
                    "day": day,
                    "retained": retained,
                    "total": total,
                    "retention": retained / total if total else 0.0,
                }
            )
    return pd.DataFrame(rows)


def retention_by_role(
    events: pd.DataFrame, users: pd.DataFrame, n_days: int = 14
) -> pd.DataFrame:
    """Aggregate retention curve by user role."""

    # events already has 'role' column from the simulator, so we only
    # need cohort_date from users.
    cohort_map = users.set_index("user_id")["cohort_date"]
    e = events.copy()
    e["cohort_date"] = e["user_id"].map(cohort_map)
    e["days_since_cohort"] = (
        pd.to_datetime(e["session_date"]) - pd.to_datetime(e["cohort_date"])
    ).dt.days
    e = e[e["days_since_cohort"] >= 0]

    rows: list[dict] = []
    for role, role_users in users.groupby("role"):
        total = int(len(role_users))
        role_events = e[e["role"] == role]
        for day in range(n_days + 1):
            retained = int(
                role_events[role_events["days_since_cohort"] == day]["user_id"].nunique()
            )
            rows.append(
                {
                    "role": role,
                    "day": day,
                    "retained": retained,
                    "total": total,
                    "retention": retained / total if total else 0.0,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dual-outcome validation: does "discharge-adjusted retention" actually
# recover ground truth when we know each user's LOS?
# ---------------------------------------------------------------------------
@dataclass
class DualOutcomeValidation:
    raw_day7_retention: float  # observed Week-1 return rate across all users
    discharge_adjusted_day7: float  # after excluding users still "hospitalized" at day 7
    ground_truth_day7_retention: float  # computed from actual role + LOS
    recovery_error_pct_points: float  # adjusted vs ground_truth

    def as_dict(self) -> dict:
        return {
            "raw_day7_retention_pct": round(self.raw_day7_retention * 100, 3),
            "discharge_adjusted_day7_pct": round(self.discharge_adjusted_day7 * 100, 3),
            "ground_truth_day7_retention_pct": round(self.ground_truth_day7_retention * 100, 3),
            "recovery_error_pct_points": round(self.recovery_error_pct_points * 100, 3),
        }


def validate_dual_outcome(
    events: pd.DataFrame,
    users: pd.DataFrame,
    hospitalized_share_estimate: float = 0.45,
    prob_still_here_at_day7: float = 0.15,
) -> DualOutcomeValidation:
    """Test whether the `dual_outcome_reframe` heuristic recovers the
    real retention rate when measured against ground-truth LOS.

    Setup:
    - Raw day-7 retention = fraction of users with any session at day ≥ 7
      since their first session.
    - Discharge-adjusted heuristic: exclude `share * still_here` users from
      the denominator. The rest is "returning" or "genuinely churned".
    - Ground truth: for each user, compute whether they *could* have
      returned (role != hospitalized or los_days >= 7) AND whether they
      *did*. Ground truth retention is: (users who returned) / (users who
      could have returned).
    """

    # Each user's first and any day-7+ session
    first = events.groupby("user_id")["session_date"].min()
    users_first = users.set_index("user_id").join(first.rename("first_seen"))
    events_byuser = events.merge(
        first.rename("first_seen").to_frame(), left_on="user_id", right_index=True
    )
    events_byuser["days_since_first"] = (
        pd.to_datetime(events_byuser["session_date"])
        - pd.to_datetime(events_byuser["first_seen"])
    ).dt.days
    retained_users = set(
        events_byuser[events_byuser["days_since_first"] >= 7]["user_id"].unique()
    )

    all_users = users_first.dropna(subset=["first_seen"]).index.tolist()
    total = len(all_users)

    raw_retention = len(retained_users) / total if total else 0.0

    # Dual-outcome heuristic adjustment (the one in upopolis.retention)
    non_hosp = total * (1 - hospitalized_share_estimate)
    still_in_hosp = total * hospitalized_share_estimate * prob_still_here_at_day7
    eligible = non_hosp + still_in_hosp
    adjusted = len(retained_users) / eligible if eligible else 0.0

    # Ground truth: user could have returned iff role != hospitalized_child
    # OR los_days >= 7
    can_return = users_first.apply(
        lambda r: r["role"] != "hospitalized_child"
        or (pd.notna(r["los_days"]) and r["los_days"] >= 7),
        axis=1,
    )
    # Only count users with valid first_seen (non-NaN)
    can_return = can_return & users_first["first_seen"].notna()
    truth_eligible = int(can_return.sum())
    truth_returned = len([u for u in retained_users if u in users_first.index[can_return]])
    truth_retention = truth_returned / truth_eligible if truth_eligible else 0.0

    return DualOutcomeValidation(
        raw_day7_retention=raw_retention,
        discharge_adjusted_day7=adjusted,
        ground_truth_day7_retention=truth_retention,
        recovery_error_pct_points=adjusted - truth_retention,
    )


# ---------------------------------------------------------------------------
# Kaplan-Meier survival
# ---------------------------------------------------------------------------
def survival_by_role(
    events: pd.DataFrame, users: pd.DataFrame, horizon_days: int = 40
) -> dict[str, Any]:
    """Build duration + event columns per user and fit KM per role."""

    first = events.groupby("user_id")["session_date"].min()
    last = events.groupby("user_id")["session_date"].max()
    u = users.set_index("user_id").join(first.rename("first")).join(last.rename("last"))
    u = u.dropna(subset=["first", "last"])
    u["duration"] = (
        pd.to_datetime(u["last"]) - pd.to_datetime(u["first"])
    ).dt.days.astype("float64")
    # Event = churned (1) if last session is > 14 days before the window end
    window_end = events["session_date"].max()
    u["event"] = (
        (pd.to_datetime(window_end) - pd.to_datetime(u["last"])).dt.days > 14
    ).astype(int)
    # Anyone with duration > 0 gets actual duration; zero-duration users get 0.5
    u.loc[u["duration"] == 0, "duration"] = 0.5

    results: dict[str, Any] = {}
    curves: dict[str, pd.DataFrame] = {}
    for role, group in u.groupby("role"):
        if len(group) < 10:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(group["duration"].values, event_observed=group["event"].values, label=role)
        survival = kmf.survival_function_.iloc[:, 0]
        median = kmf.median_survival_time_
        results[role] = {
            "n": int(len(group)),
            "events_observed": int(group["event"].sum()),
            "median_days": float(median) if not np.isinf(median) else None,
            "survival_at_day_1": float(survival.iloc[min(2, len(survival) - 1)]),
            "survival_at_day_7": float(survival.iloc[min(14, len(survival) - 1)])
            if len(survival) > 14
            else None,
        }
        # Densify the survival function to a regular grid for plotting
        grid = np.arange(0, horizon_days + 1)
        dense = pd.Series(
            [float(survival.asof(t)) if t in survival.index or survival.index.size else 1.0 for t in grid],
            index=grid,
        ).ffill().fillna(1.0)
        curves[role] = dense

    return {"by_role": results, "curves": curves, "user_frame": u}


def cox_ph(
    events: pd.DataFrame, users: pd.DataFrame
) -> pd.DataFrame:
    """Fit a Cox PH model on synthetic features.

    Uses: duration, event (from survival_by_role), plus features:
    - is_bot
    - scope_island
    - channel_direct
    - has_hospital
    """

    first = events.groupby("user_id")["session_date"].min()
    last = events.groupby("user_id")["session_date"].max()
    u = users.set_index("user_id").join(first.rename("first")).join(last.rename("last"))
    u = u.dropna(subset=["first", "last"]).copy()
    u["duration"] = (
        pd.to_datetime(u["last"]) - pd.to_datetime(u["first"])
    ).dt.days.astype("float64")
    u.loc[u["duration"] == 0, "duration"] = 0.5
    window_end = events["session_date"].max()
    u["event"] = (
        (pd.to_datetime(window_end) - pd.to_datetime(u["last"])).dt.days > 14
    ).astype(int)

    u["is_bot_int"] = u["is_bot"].astype(int)
    u["scope_island"] = (u["scope"] == "island").astype(int)
    u["channel_direct"] = (u["channel"] == "Direct").astype(int)
    u["has_hospital"] = (u["hospital_id"] >= 0).astype(int)

    df = u[["duration", "event", "is_bot_int", "scope_island", "channel_direct", "has_hospital"]]
    df = df[df["duration"] > 0]

    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, duration_col="duration", event_col="event", show_progress=False)
    return cph.summary


# ---------------------------------------------------------------------------
# Churn prediction — lightweight logistic regression with calibration
# ---------------------------------------------------------------------------
def churn_model(
    events: pd.DataFrame, users: pd.DataFrame
) -> dict[str, Any]:
    """Predict whether a user will churn within 14 days of their first session.

    Features: sessions_first_3_days, pageviews_first_3_days,
    engagement_first_3_days, role one-hot, is_bot, scope.
    Temporal split: train on users cohorted in first 70% of the window,
    test on the last 30%.
    """

    first = events.groupby("user_id")["session_date"].min()
    u = users.set_index("user_id").join(first.rename("first"))
    u = u.dropna(subset=["first"]).copy()

    # Build features from events in the first 3 days
    e = events.merge(first.rename("first").to_frame(), left_on="user_id", right_index=True)
    e["days_since_first"] = (
        pd.to_datetime(e["session_date"]) - pd.to_datetime(e["first"])
    ).dt.days
    early = e[e["days_since_first"] < 3]
    feat = early.groupby("user_id").agg(
        sessions_first_3d=("session_date", "count"),
        pageviews_first_3d=("page_views", "sum"),
        engagement_first_3d=("engagement_seconds", "sum"),
    )
    u = u.join(feat).fillna({
        "sessions_first_3d": 0,
        "pageviews_first_3d": 0,
        "engagement_first_3d": 0,
    })

    # Label: churn if no sessions after day 7
    retained_mask = e.groupby("user_id")["days_since_first"].max() >= 7
    u["retained"] = u.index.map(lambda uid: bool(retained_mask.get(uid, False)))
    u["churn"] = (~u["retained"]).astype(int)

    # Temporal split
    u["first"] = pd.to_datetime(u["first"])
    split_date = u["first"].quantile(0.7)
    train = u[u["first"] <= split_date]
    test = u[u["first"] > split_date]
    if len(train) < 50 or len(test) < 50:
        return {"error": "insufficient users for split"}

    features = [
        "sessions_first_3d",
        "pageviews_first_3d",
        "engagement_first_3d",
        "is_bot",
    ]
    X_train = train[features].astype(float).values
    y_train = train["churn"].values
    X_test = test[features].astype(float).values
    y_test = test["churn"].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=500, class_weight="balanced")
    model.fit(X_train_s, y_train)
    p_test = model.predict_proba(X_test_s)[:, 1]

    auc = roc_auc_score(y_test, p_test) if len(np.unique(y_test)) > 1 else float("nan")
    brier = brier_score_loss(y_test, p_test)

    # Expected Calibration Error (10 bins)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for i in range(10):
        mask = (p_test >= bins[i]) & (p_test < bins[i + 1])
        if mask.sum() > 0:
            bin_acc = y_test[mask].mean()
            bin_conf = p_test[mask].mean()
            ece += (mask.sum() / len(p_test)) * abs(bin_acc - bin_conf)

    # Subgroup AUC: bots vs humans
    sub_aucs = {}
    for is_bot_val in [True, False]:
        mask = test["is_bot"] == is_bot_val
        if mask.sum() > 10 and len(np.unique(y_test[mask])) > 1:
            sub_aucs[f"is_bot={is_bot_val}"] = round(
                roc_auc_score(y_test[mask], p_test[mask]), 3
            )

    return {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_churn_rate": round(float(y_train.mean()), 3),
        "test_churn_rate": round(float(y_test.mean()), 3),
        "overall_auc": round(float(auc), 3),
        "brier_score": round(float(brier), 4),
        "expected_calibration_error": round(float(ece), 4),
        "subgroup_auc": sub_aucs,
        "coefficients": {
            k: round(float(v), 4)
            for k, v in zip(features, model.coef_[0])
        },
    }


# ---------------------------------------------------------------------------
# RFM segmentation
# ---------------------------------------------------------------------------
def rfm_segments(
    events: pd.DataFrame, users: pd.DataFrame, reference_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Compute R, F, M scores per user and assign a segment label."""

    if reference_date is None:
        reference_date = events["session_date"].max()
    else:
        reference_date = pd.Timestamp(reference_date)

    agg = events.groupby("user_id").agg(
        last_session=("session_date", "max"),
        sessions=("session_date", "count"),
        total_pageviews=("page_views", "sum"),
        total_engagement=("engagement_seconds", "sum"),
    )
    agg["recency_days"] = (reference_date - pd.to_datetime(agg["last_session"])).dt.days

    # Robust quintile scoring: use percentile-rank and digitize so we don't
    # error out when the underlying distribution is too concentrated (e.g.
    # most Upopolis users have exactly 1 session, so a naive pd.qcut fails).
    def _quintile(series: pd.Series, reverse: bool = False) -> pd.Series:
        pct = series.rank(pct=True, ascending=not reverse)
        scores = np.ceil(pct * 5).clip(1, 5).astype(int)
        return scores

    agg["R"] = _quintile(agg["recency_days"], reverse=True)  # lower days = better = higher score
    agg["F"] = _quintile(agg["sessions"])
    agg["M"] = _quintile(agg["total_engagement"] + agg["total_pageviews"] * 10)
    agg["RFM_score"] = agg["R"] + agg["F"] + agg["M"]

    def seg(row):
        R, F, M = row["R"], row["F"], row["M"]
        if R >= 4 and F >= 4 and M >= 4:
            return "Champion"
        if R >= 3 and F >= 3:
            return "Loyal"
        if R <= 2 and F >= 3:
            return "At-risk"
        if R >= 4 and F <= 2:
            return "New/Promising"
        if R <= 2 and F <= 2:
            return "Lost"
        return "Hibernating"

    agg["segment"] = agg.apply(seg, axis=1)
    agg = agg.join(users.set_index("user_id")[["role", "is_bot", "scope"]])
    return agg.reset_index()
