"""Separate forecasts for new vs returning users.

DAU = new users + returning users. The forecast for total DAU hides
which lever is moving. This module fits separate Holt-Winters models
to each component so KHLF can see whether a change is acquisition (new)
or engagement (returning).

Outputs:
    ml/artifacts/user_type_forecast.csv
    ml/artifacts/user_type_summary.json
    ml/artifacts/charts/13_user_type_forecast.png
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


def fit_and_forecast(series: pd.Series, n_test: int = 30, n_forward: int = 30) -> dict:
    train = series.iloc[:-n_test].clip(lower=0.5)
    test = series.iloc[-n_test:]

    model = ExponentialSmoothing(
        train.values,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        initialization_method="heuristic",
    ).fit()
    test_pred = np.clip(model.forecast(steps=n_test), 0, None)
    test_mae = float(np.mean(np.abs(test.values - test_pred)))

    full_model = ExponentialSmoothing(
        series.clip(lower=0.5).values,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        initialization_method="heuristic",
    ).fit()
    fwd = np.clip(full_model.forecast(steps=n_forward), 0, None)

    return {
        "test_mae": round(test_mae, 3),
        "test_actual_mean": round(float(test.mean()), 2),
        "next_30d_mean": round(float(fwd.mean()), 2),
        "next_30d_total": int(fwd.sum()),
        "forward_curve": [round(float(x), 2) for x in fwd],
    }


def main() -> None:
    apply_style()
    df = load_daily_frame()

    df["returning_users"] = (df["dau"] - df["new_users"]).clip(lower=0)
    new_series = df["new_users"]
    ret_series = df["returning_users"]

    print(f"new users daily: mean {new_series.mean():.1f}, max {new_series.max():.0f}")
    print(f"returning daily: mean {ret_series.mean():.1f}, max {ret_series.max():.0f}")

    new_fc = fit_and_forecast(new_series)
    ret_fc = fit_and_forecast(ret_series)

    summary = {
        "model": "Holt-Winters (additive trend + weekly seasonality)",
        "test_horizon_days": 30,
        "forecast_horizon_days": 30,
        "new_users": {
            "historic_mean": round(float(new_series.mean()), 2),
            "historic_max": int(new_series.max()),
            **new_fc,
        },
        "returning_users": {
            "historic_mean": round(float(ret_series.mean()), 2),
            "historic_max": int(ret_series.max()),
            **ret_fc,
        },
        "interpretation": (
            "If only new_users is rising/falling → acquisition lever. "
            "If only returning_users is moving → engagement / retention lever."
        ),
    }
    # Drop curves from the summary JSON (kept in CSV)
    s2 = json.loads(json.dumps(summary, default=str))
    for k in ("new_users", "returning_users"):
        s2[k].pop("forward_curve", None)
    (ARTIFACTS / "user_type_summary.json").write_text(json.dumps(s2, indent=2))

    last_date = df["Date"].max()
    forecast_dates = [last_date + pd.Timedelta(days=i + 1) for i in range(30)]
    out = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in forecast_dates],
        "new_users_forecast": new_fc["forward_curve"],
        "returning_users_forecast": ret_fc["forward_curve"],
    })
    out["total_dau_forecast"] = out["new_users_forecast"] + out["returning_users_forecast"]
    out.to_csv(ARTIFACTS / "user_type_forecast.csv", index=False)

    # Chart
    fig, ax = plt.subplots(figsize=(13, 5.5))
    hist_tail = df.tail(120)
    ax.fill_between(
        hist_tail["Date"],
        0,
        hist_tail["new_users"],
        color=UPOPOLIS_PALETTE["terra"],
        alpha=0.6,
        label="History — new users",
    )
    ax.fill_between(
        hist_tail["Date"],
        hist_tail["new_users"],
        hist_tail["new_users"] + hist_tail["returning_users"],
        color=UPOPOLIS_PALETTE["info"],
        alpha=0.5,
        label="History — returning users",
    )

    ax.fill_between(
        forecast_dates,
        0,
        new_fc["forward_curve"],
        color=UPOPOLIS_PALETTE["terra"],
        alpha=0.3,
        hatch="//",
        label="Forecast — new users",
    )
    ax.fill_between(
        forecast_dates,
        new_fc["forward_curve"],
        np.array(new_fc["forward_curve"]) + np.array(ret_fc["forward_curve"]),
        color=UPOPOLIS_PALETTE["info"],
        alpha=0.3,
        hatch="//",
        label="Forecast — returning users",
    )
    ax.axvline(last_date, color=UPOPOLIS_PALETTE["grey"], linestyle="--", alpha=0.6)
    ax.set_title("New vs returning users — historical + 30-day forecast")
    ax.set_ylabel("Users / day")
    ax.legend(loc="upper left", fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "13_user_type_forecast.png")
    plt.close(fig)

    print()
    print(json.dumps(s2, indent=2))


if __name__ == "__main__":
    main()
