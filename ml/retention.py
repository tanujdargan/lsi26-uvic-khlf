"""Cohort retention model on the real GA4 cohort table.

The CSV has 6 weekly cohorts with weeks 0 through 5. We fit a two-term
exponential decay model to each cohort:

    R(w) = A * exp(-w/tau) + B

where A is the fast-decay amplitude, tau the decay rate in weeks, and
B the long-term "retained plateau". A new cohort's expected retention
curve is then the mean fit across historical cohorts.

With only 6 cohorts this is a modest model, but it gives interpretable
curves and forward predictions for Week 4-12 that KHLF can plot against
incoming data to spot regime changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from upopolis.io import parse_ga4_export

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "retention_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def decay(w, A, tau, B):
    return A * np.exp(-w / tau) + B


def fit_cohort(week0: int, weeks: list[int], values: list[int]) -> dict:
    """Fit decay model to one cohort. Returns A, tau, B in percentage units."""

    ret = np.array(values) / week0 * 100  # percent
    w = np.array(weeks, dtype=float)
    try:
        popt, pcov = curve_fit(
            decay, w, ret,
            p0=[100, 1.0, 5.0],
            bounds=([0, 0.1, 0], [150, 10.0, 100]),
            maxfev=5000,
        )
        A, tau, B = popt
        residuals = ret - decay(w, A, tau, B)
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
    except Exception as e:
        return {"fit_error": str(e)}

    return {
        "A_pct": round(float(A), 3),
        "tau_weeks": round(float(tau), 3),
        "B_pct": round(float(B), 3),
        "rmse_pp": round(rmse, 3),
    }


def main() -> None:
    bundle = parse_ga4_export(Path("data/full_data.csv"))
    cohorts = bundle.retention_cohorts.copy()
    print(f"cohort table: {len(cohorts)} rows")
    print(cohorts.to_string(index=False))
    print()

    week_cols = [c for c in cohorts.columns if c.startswith("Week ")]

    fits = []
    curves = []
    for _, row in cohorts.iterrows():
        week0 = int(row["Week 0"])
        if week0 == 0:
            continue
        weeks = []
        values = []
        for i, c in enumerate(week_cols):
            v = row[c]
            if v == -1:
                break
            weeks.append(i)
            values.append(int(v))
        if len(weeks) < 3:
            continue
        fit = fit_cohort(week0, weeks, values)
        fit["cohort"] = str(row["Date"])
        fit["week0"] = int(week0)
        fit["n_weeks_observed"] = int(len(weeks))
        fits.append(fit)

        # Forward predict weeks 0..12
        w_ext = np.arange(0, 13)
        if "A_pct" in fit:
            pred = decay(w_ext, fit["A_pct"], fit["tau_weeks"], fit["B_pct"])
            curves.append({
                "cohort": fit["cohort"],
                "weeks": list(w_ext.tolist()),
                "predicted_retention_pct": list(np.round(pred, 3)),
                "observed_pct": list(
                    np.round(np.array(values) / week0 * 100, 3)
                ),
            })

    # Mean/median fit parameters — the "average cohort"
    params_df = pd.DataFrame([f for f in fits if "A_pct" in f])
    mean_fit = {
        "A_pct": round(float(params_df["A_pct"].mean()), 3),
        "tau_weeks": round(float(params_df["tau_weeks"].mean()), 3),
        "B_pct": round(float(params_df["B_pct"].mean()), 3),
    }
    median_fit = {
        "A_pct": round(float(params_df["A_pct"].median()), 3),
        "tau_weeks": round(float(params_df["tau_weeks"].median()), 3),
        "B_pct": round(float(params_df["B_pct"].median()), 3),
    }

    # Predict week-12 retention using the median fit (more robust to outliers)
    w_future = np.arange(0, 13)
    avg_curve = decay(
        w_future, median_fit["A_pct"], median_fit["tau_weeks"], median_fit["B_pct"]
    )

    summary = {
        "model": "R(w) = A * exp(-w/tau) + B  (least squares, 3 parameters)",
        "n_cohorts": int(len(fits)),
        "per_cohort_fits": fits,
        "per_cohort_curves": curves,
        "average_fit_mean": mean_fit,
        "average_fit_median": median_fit,
        "average_curve_12_weeks": [
            {"week": int(w), "retention_pct": round(float(r), 3)}
            for w, r in zip(w_future, avg_curve)
        ],
    }

    joblib.dump({"fits": fits, "median_fit": median_fit}, MODEL_DIR / "cohort_decay.joblib")
    (ARTIFACTS / "retention_summary.json").write_text(json.dumps(summary, indent=2))

    print("per-cohort fits (A * exp(-w/tau) + B):")
    print(params_df.to_string(index=False))
    print()
    print(f"median fit: A={median_fit['A_pct']:.1f}%, tau={median_fit['tau_weeks']:.2f} weeks, B={median_fit['B_pct']:.1f}%")
    print()
    print("predicted retention curve (from median fit):")
    for w, r in zip(w_future, avg_curve):
        print(f"  Week {w:2d}: {r:.2f}%")
    print(f"\nmodel: {MODEL_DIR / 'cohort_decay.joblib'}")


if __name__ == "__main__":
    main()
