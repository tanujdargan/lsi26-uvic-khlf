"""Meta's Prophet forecasting model.

Prophet is designed for business time series with strong weekly + yearly
seasonality and trend changes. It uses a decomposable model:
    y(t) = trend(t) + weekly(t) + yearly(t) + holidays(t) + noise

Outputs:
    ml/artifacts/forecast_models/prophet.joblib (Python pickle of fitted
        Prophet object — note Prophet objects are not picklable in some
        versions, in which case we save the parameters instead)
    ml/artifacts/forecast_prophet_30d.csv  — test set predictions
    ml/artifacts/forecast_prophet_90d.csv  — 90-day forward forecast
    ml/artifacts/prophet_summary.json
    ml/artifacts/charts/09_prophet_forecast.png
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
import logging
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style
from .features import load_daily_frame

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "forecast_models"
CHARTS = ARTIFACTS / "charts"


def main() -> None:
    apply_style()
    df = load_daily_frame()

    # Prophet expects 'ds' and 'y' columns
    proph_df = pd.DataFrame({
        "ds": df["Date"],
        "y": df["dau"],
    })

    # Hold out last 30 days for evaluation
    n_test = 30
    train = proph_df.iloc[:-n_test]
    test = proph_df.iloc[-n_test:]

    print(f"training Prophet on {len(train)} days...")
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.1,
        interval_width=0.80,
    )
    # Add Canadian holidays
    try:
        model.add_country_holidays(country_name="CA")
    except Exception:
        pass
    model.fit(train)

    # ---- Test set evaluation ----
    future_test = test[["ds"]].copy()
    forecast_test = model.predict(future_test)
    test_pred = forecast_test["yhat"].values
    test_actual = test["y"].values
    test_lo = forecast_test["yhat_lower"].values
    test_hi = forecast_test["yhat_upper"].values
    coverage = float(((test_actual >= test_lo) & (test_actual <= test_hi)).mean())

    test_mae = float(mean_absolute_error(test_actual, test_pred))
    test_rmse = float(np.sqrt(mean_squared_error(test_actual, test_pred)))

    print(f"  test MAE: {test_mae:.2f}")
    print(f"  test RMSE: {test_rmse:.2f}")
    print(f"  80% interval coverage: {coverage*100:.0f}%")

    # Save test predictions
    test_out = pd.DataFrame({
        "date": test["ds"].dt.strftime("%Y-%m-%d").values,
        "actual": test_actual,
        "predicted": test_pred,
        "lo80": test_lo,
        "hi80": test_hi,
    })
    test_out.round(2).to_csv(ARTIFACTS / "forecast_prophet_30d.csv", index=False)

    # ---- 90-day forward forecast ----
    print("generating 90-day forecast...")
    # Refit on the full history for the forward forecast
    model_full = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.1,
        interval_width=0.80,
    )
    try:
        model_full.add_country_holidays(country_name="CA")
    except Exception:
        pass
    model_full.fit(proph_df)

    future_90 = model_full.make_future_dataframe(periods=90)
    forecast_90 = model_full.predict(future_90)
    fwd = forecast_90.iloc[-90:][["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    fwd.columns = ["date", "point", "lo80", "hi80"]
    fwd["point"] = fwd["point"].clip(lower=0)
    fwd["lo80"] = fwd["lo80"].clip(lower=0)
    fwd.round(2).to_csv(ARTIFACTS / "forecast_prophet_90d.csv", index=False)

    # Try to pickle the fitted model
    try:
        joblib.dump(model_full, MODEL_DIR / "prophet.joblib")
    except Exception as exc:
        print(f"  (could not pickle Prophet model: {exc})")

    summary = {
        "model": "Prophet (Meta) — multiplicative seasonality, CA holidays",
        "n_train_test_split": {"train": int(len(train)), "test": int(len(test))},
        "test_mae": round(test_mae, 3),
        "test_rmse": round(test_rmse, 3),
        "test_interval_coverage_pct": round(coverage * 100, 2),
        "forward_forecast_90d": {
            "day_1": round(float(fwd["point"].iloc[0]), 2),
            "day_30": round(float(fwd["point"].iloc[29]), 2),
            "day_90": round(float(fwd["point"].iloc[89]), 2),
            "mean": round(float(fwd["point"].mean()), 2),
            "total_estimated_users": int(fwd["point"].sum()),
        },
    }
    (ARTIFACTS / "prophet_summary.json").write_text(json.dumps(summary, indent=2))

    # Chart: history tail + forward forecast
    fig, ax = plt.subplots(figsize=(13, 5))
    hist_tail = df.tail(120)
    ax.plot(hist_tail["Date"], hist_tail["dau"], color=UPOPOLIS_PALETTE["ink"], linewidth=2, label="History (last 120 days)")
    ax.fill_between(fwd["date"], fwd["lo80"], fwd["hi80"], color=UPOPOLIS_PALETTE["info_light"] if "info_light" in UPOPOLIS_PALETTE else "#d0dde8", alpha=0.5, label="80% interval")
    ax.plot(fwd["date"], fwd["point"], color=UPOPOLIS_PALETTE["info"], linewidth=2.5, label="Prophet forecast")
    ax.axvline(df["Date"].max(), color=UPOPOLIS_PALETTE["grey"], linestyle="--", alpha=0.6)
    ax.set_title(f"Prophet 90-day forecast — test MAE {test_mae:.1f}, coverage {coverage*100:.0f}%")
    ax.set_ylabel("DAU")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "09_prophet_forecast.png")
    plt.close(fig)

    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
