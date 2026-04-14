"""Counterfactual causal impact analysis for the Oct 2025 surge.

The idea (following Brodersen et al 2015, "CausalImpact"):
    1. Define a pre-event window where the platform was in steady state.
    2. Fit a forecasting model to the pre-event window only.
    3. Forecast forward through the post-event window — this is what
       DAU "would have been" without the intervention.
    4. The causal effect = actual − counterfactual, summed over the
       post-event window.

We use Holt-Winters (additive trend + weekly seasonality) as the
counterfactual model. Confidence intervals come from 500 simulated
sample paths.

Outputs:
    ml/artifacts/causal_impact_summary.json
    ml/artifacts/causal_impact_series.csv
    ml/artifacts/charts/11_causal_impact.png
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style
from .features import load_daily_frame

ARTIFACTS = Path("ml/artifacts")
CHARTS = ARTIFACTS / "charts"

# Treatment date — when the surge began. From the feat/regime-detection
# branch's binary segmentation: 2025-10-06.
TREATMENT_DATE = pd.Timestamp("2025-10-06")


def main() -> None:
    apply_style()
    df = load_daily_frame()
    df = df[["Date", "dau"]].copy()

    pre = df[df["Date"] < TREATMENT_DATE].copy()
    post = df[df["Date"] >= TREATMENT_DATE].copy()
    print(f"pre-event:  {len(pre)} days ({pre['Date'].min().date()} → {pre['Date'].max().date()})")
    print(f"post-event: {len(post)} days ({post['Date'].min().date()} → {post['Date'].max().date()})")

    # Fit HW on the pre-event window
    print("fitting Holt-Winters on pre-event window...")
    model = ExponentialSmoothing(
        pre["dau"].clip(lower=0.5).values,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        initialization_method="heuristic",
    ).fit()

    # Counterfactual point forecast for the post-event period
    cf_point = np.clip(model.forecast(steps=len(post)), 0, None)

    # Simulate 500 paths for confidence intervals
    sims = []
    for seed in range(500):
        sim = model.simulate(nsimulations=len(post), anchor="end", repetitions=1, random_state=seed)
        sims.append(np.clip(sim, 0, None).ravel())
    sims = np.array(sims)
    cf_lo80 = np.percentile(sims, 10, axis=0)
    cf_hi80 = np.percentile(sims, 90, axis=0)
    cf_lo95 = np.percentile(sims, 2.5, axis=0)
    cf_hi95 = np.percentile(sims, 97.5, axis=0)

    # Causal effect
    actual = post["dau"].values
    effect = actual - cf_point
    effect_lo = actual - cf_hi80
    effect_hi = actual - cf_lo80

    cumulative_effect = float(effect.sum())
    cumulative_lo = float(effect_lo.sum())
    cumulative_hi = float(effect_hi.sum())

    relative_effect_pct = float(effect.sum() / cf_point.sum() * 100) if cf_point.sum() > 0 else 0

    summary = {
        "model": "Holt-Winters (additive trend + weekly seasonality, 7-period)",
        "treatment_date": TREATMENT_DATE.strftime("%Y-%m-%d"),
        "pre_event_days": int(len(pre)),
        "post_event_days": int(len(post)),
        "pre_event_mean_dau": round(float(pre["dau"].mean()), 2),
        "post_event_mean_dau_actual": round(float(actual.mean()), 2),
        "post_event_mean_dau_counterfactual": round(float(cf_point.mean()), 2),
        "average_daily_effect": round(float(effect.mean()), 2),
        "average_daily_effect_pct": round(float((actual.mean() - cf_point.mean()) / cf_point.mean() * 100) if cf_point.mean() > 0 else 0, 2),
        "cumulative_effect": int(cumulative_effect),
        "cumulative_effect_lo80": int(cumulative_lo),
        "cumulative_effect_hi80": int(cumulative_hi),
        "relative_effect_pct": round(relative_effect_pct, 2),
        "interpretation": (
            "Positive cumulative effect = the surge added users above what "
            "the platform's pre-surge trajectory would have produced."
        ),
    }
    (ARTIFACTS / "causal_impact_summary.json").write_text(json.dumps(summary, indent=2))

    # Save the series
    series = pd.DataFrame({
        "date": post["Date"].dt.strftime("%Y-%m-%d").values,
        "actual_dau": actual,
        "counterfactual_dau": cf_point,
        "counterfactual_lo80": cf_lo80,
        "counterfactual_hi80": cf_hi80,
        "daily_effect": effect,
    })
    series.round(2).to_csv(ARTIFACTS / "causal_impact_series.csv", index=False)

    # Chart
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax = axes[0]
    ax.plot(pre["Date"], pre["dau"], color=UPOPOLIS_PALETTE["grey"], linewidth=1, label="Pre-event history")
    ax.plot(post["Date"], actual, color=UPOPOLIS_PALETTE["ink"], linewidth=2, label="Actual (post-event)")
    ax.plot(post["Date"], cf_point, color=UPOPOLIS_PALETTE["info"], linewidth=2, linestyle="--", label="Counterfactual (no surge)")
    ax.fill_between(post["Date"], cf_lo80, cf_hi80, color=UPOPOLIS_PALETTE["info"], alpha=0.15, label="80% CI of counterfactual")
    ax.axvline(TREATMENT_DATE, color=UPOPOLIS_PALETTE["bad"], linestyle=":", linewidth=1.5)
    ax.text(TREATMENT_DATE, ax.get_ylim()[1] * 0.92, " surge start ", color=UPOPOLIS_PALETTE["bad"], fontsize=9)
    ax.set_ylabel("DAU")
    ax.set_title(f"Causal impact of the Oct 2025 surge — counterfactual via Holt-Winters")
    ax.legend(loc="upper left")

    ax2 = axes[1]
    ax2.fill_between(post["Date"], 0, effect, where=effect > 0, color=UPOPOLIS_PALETTE["good"], alpha=0.4, label="excess users")
    ax2.fill_between(post["Date"], 0, effect, where=effect < 0, color=UPOPOLIS_PALETTE["bad"], alpha=0.4, label="deficit")
    ax2.plot(post["Date"], effect, color=UPOPOLIS_PALETTE["ink"], linewidth=1)
    ax2.axhline(0, color=UPOPOLIS_PALETTE["grey"], linewidth=0.8)
    ax2.set_ylabel("Daily effect (actual − counterfactual)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left")

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "11_causal_impact.png")
    plt.close(fig)

    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
