"""Retention math, including a dual-outcome (discharge vs churn) reframing.

The existing report treats non-return as churn. For Upopolis — a platform for
hospitalized children — a user who stops logging in is often a child who was
discharged home, which is the *desired* outcome. The retention math here
separates "raw return rate" (what GA4 measures) from "engagement-conditional
retention" (the subset of users whose first-week behavior is inconsistent with
early discharge).

With only aggregate cohort data we can't label individuals, but we can bound
the discharged share from above using hospital length-of-stay distributions,
and we can compute a likelihood-weighted "true churn" estimate that flags the
scale of the interpretation error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .io import GA4ExportBundle

# Canadian pediatric hospital length-of-stay distribution (approximation from
# published CIHI reports: short-stay discharges dominate, mean LOS ~3.5 days
# for pediatric medical/surgical admissions). This is a *model*, not a claim —
# the functions below expose it so the user can override with real data.
DEFAULT_LOS_PMF = {
    1: 0.35,
    2: 0.20,
    3: 0.12,
    4: 0.08,
    5: 0.06,
    6: 0.04,
    7: 0.03,
    "8-14": 0.07,
    "15-30": 0.04,
    "31+": 0.01,
}


@dataclass
class RetentionEstimate:
    raw_week1_pct: float
    lower_bound_week1_pct: float  # assumes 0 users were hospitalized
    upper_bound_week1_pct: float  # assumes all cohort users were hospitalized
    discharge_adjusted_week1_pct: float
    cohorts_used: int
    notes: str


def raw_cohort_retention(df: pd.DataFrame) -> pd.DataFrame:
    """Per-cohort return rate table (Week 1 / Week 0) ignoring censored rows.

    Columns: cohort_start, week0, week1, week1_pct.
    """

    if df is None or df.empty:
        return pd.DataFrame(columns=["cohort_start", "week0", "week1", "week1_pct"])
    out = df[["cohort_start", "Week 0", "Week 1"]].copy()
    out.columns = ["cohort_start", "week0", "week1"]
    out = out[out["week1"] != -1].copy()
    out["week1_pct"] = (out["week1"] / out["week0"]).round(4)
    return out


def dual_outcome_reframe(
    bundle: GA4ExportBundle,
    los_pmf: dict | None = None,
    hospitalized_share: float = 0.6,
) -> RetentionEstimate:
    """Reframe the raw retention number as a three-way partition.

    Given a cohort of N week-0 users, assume a fraction `hospitalized_share` are
    hospitalized children using the platform from their bed, and the rest are
    parents, family, child-life specialists, or curious visitors. Apply the
    length-of-stay PMF to the hospitalized subset: only users with LOS ≥ 7 days
    are *available* to return in Week 1. Everyone else is a latent discharge,
    not a churn.

    Returns upper and lower bounds plus a best-estimate adjusted rate.
    """

    retention = bundle.retention_cohorts
    if retention is None:
        raise ValueError("GA4 export has no retention_cohorts")

    raw = raw_cohort_retention(retention)
    if raw.empty:
        return RetentionEstimate(
            raw_week1_pct=float("nan"),
            lower_bound_week1_pct=float("nan"),
            upper_bound_week1_pct=float("nan"),
            discharge_adjusted_week1_pct=float("nan"),
            cohorts_used=0,
            notes="no cohorts with Week 1 data",
        )

    los = los_pmf or DEFAULT_LOS_PMF
    # Probability that a hospitalized user is still in-hospital at day 7:
    # = share of LOS >= 7 days
    still_in_hospital_week1 = 0.0
    for key, p in los.items():
        if isinstance(key, int) and key >= 7:
            still_in_hospital_week1 += p
        elif isinstance(key, str):
            first = key.split("-")[0].lstrip("+")
            lower = int(first.rstrip("+"))
            if lower >= 7 or key.endswith("+") and lower >= 7:
                still_in_hospital_week1 += p
            elif "-" in key:
                lo, hi = [int(x) for x in key.split("-")]
                if lo >= 7:
                    still_in_hospital_week1 += p
                elif hi >= 7:
                    # Partial — interpolate linearly across the bucket
                    frac = (hi - 7 + 1) / (hi - lo + 1)
                    still_in_hospital_week1 += p * frac
    still_in_hospital_week1 = min(max(still_in_hospital_week1, 0.0), 1.0)

    w0 = raw["week0"].sum()
    w1 = raw["week1"].sum()
    raw_pct = w1 / w0

    # Eligible Week-1 denominator after removing latent discharges
    non_hosp = w0 * (1 - hospitalized_share)
    hosp_still_here = w0 * hospitalized_share * still_in_hospital_week1
    eligible = non_hosp + hosp_still_here

    adjusted = w1 / eligible if eligible > 0 else float("nan")
    lower = raw_pct  # unadjusted floor
    upper = w1 / (w0 * (1 - hospitalized_share)) if hospitalized_share < 1 else 1.0

    notes = (
        f"hospitalized_share={hospitalized_share:.2f}, "
        f"hospitalized_still_here_at_week1={still_in_hospital_week1:.2f}, "
        f"w0={w0}, w1={w1}, eligible={eligible:.0f}"
    )

    return RetentionEstimate(
        raw_week1_pct=round(float(raw_pct) * 100, 3),
        lower_bound_week1_pct=round(float(lower) * 100, 3),
        upper_bound_week1_pct=round(float(upper) * 100, 3),
        discharge_adjusted_week1_pct=round(float(adjusted) * 100, 3),
        cohorts_used=int(len(raw)),
        notes=notes,
    )


def dau_returning_fraction(bundle: GA4ExportBundle) -> float:
    """Estimate the fraction of daily active users who are *returning* (i.e.
    not first-time). This is what the existing report calls 'retention' and
    conflates with cohort retention.

    Returning ≈ active - new, clipped at zero.
    """

    au = bundle.active_users_daily
    nu = bundle.new_users_daily
    if au is None or nu is None:
        return float("nan")
    merged = au.merge(nu, on="Date")
    active_total = merged["Active users"].sum()
    new_total = merged["New users"].sum()
    returning = max(active_total - new_total, 0)
    return returning / active_total if active_total else float("nan")
