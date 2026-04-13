"""End-to-end ML pipeline driver on synthetic events.

Produces artifacts.json + charts + ML_PIPELINE.md input data.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style

from .models import (
    cohort_retention_curve,
    retention_by_role,
    validate_dual_outcome,
    survival_by_role,
    cox_ph,
    churn_model,
    rfm_segments,
)

HERE = Path(__file__).parent
CHARTS = HERE / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

EVENTS_PATH = Path("data/synthetic/events.parquet")
USERS_PATH = Path("data/synthetic/users.parquet")


def main() -> None:
    apply_style()

    if not EVENTS_PATH.exists():
        raise FileNotFoundError(
            f"{EVENTS_PATH} not found. Run `PYTHONPATH=. .venv/bin/python -m simulation.run` first."
        )

    events = pd.read_parquet(EVENTS_PATH)
    users = pd.read_parquet(USERS_PATH)
    events["session_date"] = pd.to_datetime(events["session_date"])
    users["cohort_date"] = pd.to_datetime(users["cohort_date"])

    print(f"loaded {len(events)} events across {len(users)} users")

    artifacts: dict = {
        "n_events": int(len(events)),
        "n_users": int(len(users)),
    }

    # ------------------------------------------------------------------
    # Cohort retention — by week of cohort
    # ------------------------------------------------------------------
    cr = cohort_retention_curve(events, users, cohort_freq="W", n_days=14)
    cr.to_csv(HERE / "cohort_retention.csv", index=False)

    fig, ax = plt.subplots(figsize=(13, 5))
    cohorts = sorted(cr["cohort"].unique())
    import matplotlib.colors as mcolors
    cmap = plt.cm.OrRd(np.linspace(0.3, 0.9, len(cohorts)))
    for i, c in enumerate(cohorts):
        sub = cr[cr["cohort"] == c]
        if sub["total"].iloc[0] < 20:
            continue
        ax.plot(
            sub["day"],
            sub["retention"] * 100,
            color=cmap[i],
            linewidth=2,
            label=f"{pd.Timestamp(c).strftime('%Y-%m-%d')}  (n={sub['total'].iloc[0]})",
        )
    ax.set_title("Cohort retention curves (weekly cohorts, synthetic)")
    ax.set_xlabel("Day since first visit")
    ax.set_ylabel("% of cohort with a session on day N")
    ax.legend(loc="upper right", fontsize=8, ncol=1)
    fig.tight_layout()
    fig.savefig(CHARTS / "01_cohort_retention_curves.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Retention by role — the mission-relevant cut
    # ------------------------------------------------------------------
    rr = retention_by_role(events, users, n_days=14)
    rr.to_csv(HERE / "retention_by_role.csv", index=False)

    fig, ax = plt.subplots(figsize=(13, 6))
    role_colors = {
        "hospitalized_child": UPOPOLIS_PALETTE["terra"],
        "family_member": UPOPOLIS_PALETTE["info"],
        "child_life_specialist": UPOPOLIS_PALETTE["good"],
        "youth_visitor": UPOPOLIS_PALETTE["warn"],
        "professional_visitor": UPOPOLIS_PALETTE["ink"],
        "alumni": UPOPOLIS_PALETTE["terra_light"],
        "bot": UPOPOLIS_PALETTE["bad"],
    }
    for role in rr["role"].unique():
        sub = rr[rr["role"] == role]
        ax.plot(
            sub["day"],
            sub["retention"] * 100,
            color=role_colors.get(role, UPOPOLIS_PALETTE["grey"]),
            linewidth=2.5,
            label=f"{role} (n={sub['total'].iloc[0]})",
            marker="o",
            markersize=4,
        )
    ax.set_title("Retention by user role — day-N return curves")
    ax.set_xlabel("Day since first visit")
    ax.set_ylabel("% of users with a session on day N")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS / "02_retention_by_role.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Dual-outcome validation — the critical ground-truth test
    # ------------------------------------------------------------------
    val = validate_dual_outcome(events, users)
    artifacts["dual_outcome_validation"] = val.as_dict()

    fig, ax = plt.subplots(figsize=(10, 5))
    labels = ["Raw Day-7\n(naive)", "Discharge-adjusted\n(heuristic)", "Ground truth\n(from LOS)"]
    values = [
        val.raw_day7_retention * 100,
        val.discharge_adjusted_day7 * 100,
        val.ground_truth_day7_retention * 100,
    ]
    colors = [
        UPOPOLIS_PALETTE["bad"],
        UPOPOLIS_PALETTE["warn"],
        UPOPOLIS_PALETTE["good"],
    ]
    bars = ax.bar(labels, values, color=colors)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.3,
            f"{v:.1f}%",
            ha="center",
            fontsize=12,
            weight="bold",
        )
    ax.set_title("Dual-outcome retention — heuristic vs ground truth")
    ax.set_ylabel("Day-7 retention (%)")
    ax.set_ylim(0, max(values) * 1.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "03_dual_outcome_validation.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Kaplan-Meier survival by role
    # ------------------------------------------------------------------
    km = survival_by_role(events, users, horizon_days=40)
    artifacts["survival_by_role"] = {
        k: {kk: vv for kk, vv in v.items() if kk != "user_frame"}
        for k, v in km["by_role"].items()
    }
    curves = km["curves"]

    fig, ax = plt.subplots(figsize=(13, 6))
    for role, curve in curves.items():
        ax.step(
            curve.index,
            curve.values,
            where="post",
            linewidth=2,
            color=role_colors.get(role, UPOPOLIS_PALETTE["grey"]),
            label=role,
        )
    ax.set_title("Kaplan-Meier survival curves by role (synthetic)")
    ax.set_xlabel("Days since first session")
    ax.set_ylabel("S(t) = P(still retained)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS / "04_kaplan_meier.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Cox PH
    # ------------------------------------------------------------------
    cph = cox_ph(events, users)
    cph.to_csv(HERE / "cox_summary.csv")
    artifacts["cox_ph_summary"] = {
        idx: {
            "coef": round(float(row["coef"]), 4),
            "exp_coef": round(float(row["exp(coef)"]), 4),
            "p_value": round(float(row["p"]), 5),
        }
        for idx, row in cph.iterrows()
    }

    # Forest plot of hazard ratios
    fig, ax = plt.subplots(figsize=(11, 4))
    coefs = cph["coef"].values
    lower = cph["coef lower 95%"].values if "coef lower 95%" in cph.columns else coefs
    upper = cph["coef upper 95%"].values if "coef upper 95%" in cph.columns else coefs
    names = cph.index.tolist()
    y = np.arange(len(names))
    ax.errorbar(
        coefs,
        y,
        xerr=[coefs - lower, upper - coefs],
        fmt="o",
        color=UPOPOLIS_PALETTE["terra"],
        capsize=4,
    )
    ax.axvline(0, color=UPOPOLIS_PALETTE["grey"], linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("log hazard ratio (Cox coefficient)")
    ax.set_title("Cox proportional hazards — covariate effects on churn")
    fig.tight_layout()
    fig.savefig(CHARTS / "05_cox_forest.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Churn model
    # ------------------------------------------------------------------
    churn = churn_model(events, users)
    artifacts["churn_model"] = churn

    # ------------------------------------------------------------------
    # RFM segmentation
    # ------------------------------------------------------------------
    rfm = rfm_segments(events, users)
    rfm.to_csv(HERE / "rfm.csv", index=False)
    seg_counts = rfm.groupby("segment").size().sort_values(ascending=False)
    artifacts["rfm_segments"] = {
        str(k): int(v) for k, v in seg_counts.items()
    }
    # Per-segment composition by role
    seg_role = (
        rfm.groupby(["segment", "role"]).size().unstack(fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    seg_role.plot(kind="barh", stacked=True, ax=ax, colormap="OrRd")
    ax.set_title("RFM segment composition by user role")
    ax.set_xlabel("n users")
    fig.tight_layout()
    fig.savefig(CHARTS / "06_rfm_segments.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Bot vs clean cohort retention comparison
    # ------------------------------------------------------------------
    clean_users = users[~users["is_bot"]]
    clean_events = events[~events["is_bot"]]
    clean_cr = cohort_retention_curve(clean_events, clean_users, cohort_freq="W", n_days=14)

    # Aggregate full-dataset and clean-only retention at day 7
    def _day_retention(df, day):
        day_df = df[df["day"] == day]
        if day_df.empty:
            return 0.0
        return float(day_df["retained"].sum() / day_df["total"].sum())

    day7_all = _day_retention(cr, 7)
    day7_clean = _day_retention(clean_cr, 7)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(
        ["All users", "Humans only\n(bots removed)"],
        [day7_all * 100, day7_clean * 100],
        color=[UPOPOLIS_PALETTE["grey"], UPOPOLIS_PALETTE["terra"]],
    )
    for b, v in zip(bars, [day7_all, day7_clean]):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.3,
            f"{v*100:.2f}%",
            ha="center",
            fontsize=12,
            weight="bold",
        )
    ax.set_ylabel("Day-7 retention (%)")
    ax.set_title(
        f"Bot contamination impact on retention: "
        f"delta = {(day7_clean - day7_all) * 100:.2f} pts"
    )
    ax.set_ylim(0, max(day7_all, day7_clean) * 1.3 * 100)
    fig.tight_layout()
    fig.savefig(CHARTS / "07_bot_impact.png")
    plt.close(fig)

    artifacts["bot_impact"] = {
        "day7_all": round(day7_all, 4),
        "day7_clean": round(day7_clean, 4),
        "delta_points": round((day7_clean - day7_all) * 100, 3),
    }

    # ------------------------------------------------------------------
    # Save everything
    # ------------------------------------------------------------------
    (HERE / "artifacts.json").write_text(json.dumps(artifacts, indent=2, default=str))

    print()
    print("ML PIPELINE RESULTS")
    print("=" * 50)
    print("dual-outcome validation:")
    for k, v in val.as_dict().items():
        print(f"  {k}: {v}")
    print()
    print("survival medians:")
    for role, stats in artifacts["survival_by_role"].items():
        print(f"  {role:25s} n={stats['n']:4d} median={stats['median_days']}")
    print()
    print("churn model:")
    print(json.dumps(artifacts.get("churn_model", {}), indent=2))
    print()
    print("RFM segments:")
    for seg, n in seg_counts.items():
        print(f"  {seg:20s} {n}")
    print()
    print(f"bot impact on day-7 retention:")
    print(f"  all:   {day7_all:.4f}")
    print(f"  clean: {day7_clean:.4f}")
    print(f"  delta: {(day7_clean-day7_all)*100:+.2f} pts")


if __name__ == "__main__":
    main()
