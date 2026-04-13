"""Quantile regression for proper prediction intervals.

Fits three GradientBoostingRegressor models with quantile loss at
q = 0.1, 0.5, 0.9, giving an 80% prediction interval directly from the
model rather than from simulation.

Outputs:
    ml/artifacts/forecast_models/qr_q10.joblib
    ml/artifacts/forecast_models/qr_q50.joblib
    ml/artifacts/forecast_models/qr_q90.joblib
    ml/artifacts/quantile_summary.json
    ml/artifacts/forecast_quantile_30d.csv
    ml/artifacts/charts/08_quantile_intervals.png
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style
from .features import (
    FEATURE_COLS, load_daily_frame, make_supervised, temporal_split,
    inverse_target,
)

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "forecast_models"
CHARTS = ARTIFACTS / "charts"


def fit_quantile(X_train, y_train, q: float) -> GradientBoostingRegressor:
    model = GradientBoostingRegressor(
        loss="quantile",
        alpha=q,
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=5,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def main() -> None:
    apply_style()
    df = load_daily_frame()
    X, y_log, dates = make_supervised(df, log_transform=True, tail_days=365)
    split = temporal_split(X, y_log, dates, test_days=30, val_days=30)

    print(f"training quantile models on {len(split['X_train'])} days...")
    models = {}
    for q in [0.1, 0.5, 0.9]:
        m = fit_quantile(split["X_train"], split["y_train"], q)
        models[q] = m
        joblib.dump(m, MODEL_DIR / f"qr_q{int(q*100):02d}.joblib")

    # Predict on test
    test_actual = inverse_target(split["y_test"].values)
    test_dates = split["dates_test"]
    p10 = inverse_target(models[0.1].predict(split["X_test"]))
    p50 = inverse_target(models[0.5].predict(split["X_test"]))
    p90 = inverse_target(models[0.9].predict(split["X_test"]))

    # Coverage check: what fraction of actuals fall inside the [p10, p90] band?
    inside = ((test_actual >= p10) & (test_actual <= p90)).mean()

    # Pinball loss per quantile (lower = better-calibrated)
    pl10 = mean_pinball_loss(test_actual, p10, alpha=0.1)
    pl50 = mean_pinball_loss(test_actual, p50, alpha=0.5)
    pl90 = mean_pinball_loss(test_actual, p90, alpha=0.9)

    # MAE of the median (q=0.5) prediction
    mae_p50 = float(np.mean(np.abs(test_actual - p50)))

    summary = {
        "n_train": int(len(split["X_train"])),
        "n_test": int(len(split["X_test"])),
        "p50_mae": round(mae_p50, 3),
        "interval_coverage_pct": round(float(inside) * 100, 2),
        "target_coverage_pct": 80.0,
        "pinball_loss": {
            "q10": round(float(pl10), 4),
            "q50": round(float(pl50), 4),
            "q90": round(float(pl90), 4),
        },
        "model": "GradientBoostingRegressor(loss='quantile', alpha=q, n_estimators=400, lr=0.05, max_depth=4)",
    }
    (ARTIFACTS / "quantile_summary.json").write_text(json.dumps(summary, indent=2))

    out = pd.DataFrame({
        "date": test_dates.dt.strftime("%Y-%m-%d").values,
        "actual": test_actual,
        "p10": p10,
        "p50": p50,
        "p90": p90,
    })
    out.round(2).to_csv(ARTIFACTS / "forecast_quantile_30d.csv", index=False)

    # Chart: actual + median + 80% band
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.fill_between(test_dates, p10, p90, color=UPOPOLIS_PALETTE["terra_light"], alpha=0.6, label="80% prediction interval (q10–q90)")
    ax.plot(test_dates, p50, color=UPOPOLIS_PALETTE["terra"], linewidth=2.5, label="median forecast (q50)")
    ax.plot(test_dates, test_actual, color=UPOPOLIS_PALETTE["ink"], linewidth=2, marker="o", markersize=4, label="actual")
    ax.set_title(f"Quantile-regression intervals — coverage {inside*100:.0f}% (target 80%)")
    ax.set_ylabel("DAU")
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "08_quantile_intervals.png")
    plt.close(fig)

    print()
    print(f"  median MAE on test set: {mae_p50:.2f}")
    print(f"  interval coverage:      {inside*100:.0f}% (target 80%)")
    print(f"  pinball loss q10/50/90: {pl10:.3f} / {pl50:.3f} / {pl90:.3f}")
    print(f"\nartifacts:")
    print(f"  models:    {MODEL_DIR}/qr_q*.joblib")
    print(f"  summary:   {ARTIFACTS / 'quantile_summary.json'}")
    print(f"  forecast:  {ARTIFACTS / 'forecast_quantile_30d.csv'}")
    print(f"  chart:     {CHARTS / '08_quantile_intervals.png'}")


if __name__ == "__main__":
    main()
