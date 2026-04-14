"""TBATS forecasting model.

TBATS = Trigonometric seasonality, Box-Cox transformation, ARMA errors,
Trend, Seasonal components. From the BATS family (De Livera et al 2011).
Designed for series with multiple seasonalities and complex patterns.

Outputs:
    ml/artifacts/forecast_models/tbats.joblib
    ml/artifacts/forecast_tbats_30d.csv
    ml/artifacts/forecast_tbats_90d.csv
    ml/artifacts/tbats_summary.json
    ml/artifacts/charts/10_tbats_forecast.png
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Monkey-patch sklearn.utils.validation.check_array to accept the
# legacy `force_all_finite` argument that tbats uses but newer sklearn
# has renamed to `ensure_all_finite`.
import sklearn.utils.validation as _skv
_orig_check_array = _skv.check_array


def _patched_check_array(*args, **kwargs):
    if "force_all_finite" in kwargs:
        kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
    return _orig_check_array(*args, **kwargs)


_skv.check_array = _patched_check_array

# Also patch the qualified name used by tbats
import tbats.abstract.Estimator as _tbats_est
_tbats_est.check_array = _patched_check_array

from sklearn.metrics import mean_absolute_error, mean_squared_error
from tbats import BATS

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style
from .features import load_daily_frame

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "forecast_models"
CHARTS = ARTIFACTS / "charts"


def main() -> None:
    apply_style()
    df = load_daily_frame()

    # Use last 365 days only — TBATS on the full series is slow and
    # the surge dominates long-term seasonality
    series = df.tail(365)["dau"].clip(lower=0.5).values
    dates = df.tail(365)["Date"].reset_index(drop=True)

    n_test = 30
    train = series[:-n_test]
    test = series[-n_test:]

    print(f"training BATS on {len(train)} days (weekly seasonality=7)...")
    estimator = BATS(
        seasonal_periods=(7,),
        use_box_cox=False,
        use_trend=True,
        use_damped_trend=True,
        use_arma_errors=True,
        n_jobs=1,
    )
    fit = estimator.fit(train)

    # Test predictions
    test_pred = fit.forecast(steps=n_test)
    test_pred = np.clip(test_pred, 0, None)

    test_mae = float(mean_absolute_error(test, test_pred))
    test_rmse = float(np.sqrt(mean_squared_error(test, test_pred)))
    print(f"  test MAE: {test_mae:.2f}")
    print(f"  test RMSE: {test_rmse:.2f}")

    # Save test
    test_dates = dates.iloc[-n_test:].dt.strftime("%Y-%m-%d").values
    test_out = pd.DataFrame({
        "date": test_dates,
        "actual": test,
        "predicted": test_pred,
    })
    test_out.round(2).to_csv(ARTIFACTS / "forecast_tbats_30d.csv", index=False)

    # 90-day forward forecast: refit on full last 365 days
    print("generating 90-day forward forecast...")
    estimator2 = BATS(
        seasonal_periods=(7,),
        use_box_cox=False,
        use_trend=True,
        use_damped_trend=True,
        use_arma_errors=True,
        n_jobs=1,
    )
    full_fit = estimator2.fit(series)
    fwd = full_fit.forecast(steps=90)
    fwd = np.clip(fwd, 0, None)
    last_date = df["Date"].max()
    fwd_dates = [last_date + pd.Timedelta(days=i + 1) for i in range(90)]
    fwd_out = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in fwd_dates],
        "point": fwd,
    })
    fwd_out.round(2).to_csv(ARTIFACTS / "forecast_tbats_90d.csv", index=False)

    # Save model
    try:
        joblib.dump(full_fit, MODEL_DIR / "tbats.joblib")
    except Exception as exc:
        print(f"  (could not pickle TBATS: {exc})")

    summary = {
        "model": "TBATS (seasonal_periods=[7], damped trend, ARMA errors)",
        "n_train": int(len(train)),
        "n_test": int(n_test),
        "test_mae": round(test_mae, 3),
        "test_rmse": round(test_rmse, 3),
        "forward_90d": {
            "day_1": round(float(fwd[0]), 2),
            "day_30": round(float(fwd[29]), 2),
            "day_90": round(float(fwd[89]), 2),
            "mean": round(float(fwd.mean()), 2),
            "total_users": int(fwd.sum()),
        },
    }
    (ARTIFACTS / "tbats_summary.json").write_text(json.dumps(summary, indent=2))

    # Chart
    fig, ax = plt.subplots(figsize=(13, 5))
    hist_tail = df.tail(120)
    ax.plot(hist_tail["Date"], hist_tail["dau"], color=UPOPOLIS_PALETTE["ink"], linewidth=2, label="History (last 120 days)")
    ax.plot(fwd_dates, fwd, color=UPOPOLIS_PALETTE["good"], linewidth=2.5, label="TBATS forecast")
    ax.axvline(last_date, color=UPOPOLIS_PALETTE["grey"], linestyle="--", alpha=0.6)
    ax.set_title(f"TBATS 90-day forecast — test MAE {test_mae:.1f}")
    ax.set_ylabel("DAU")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "10_tbats_forecast.png")
    plt.close(fig)

    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
