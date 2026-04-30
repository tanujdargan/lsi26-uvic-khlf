"""Per-channel forecasting.

The GA4 export only gives channel-level totals (over the whole window),
not per-day per-channel. We allocate the daily new-users series across
channels using the observed channel proportions from the
new_users_by_channel table, then fit a separate Holt-Winters model to
each per-channel daily series.

Outputs:
    ml/artifacts/channel_forecasts.csv     30-day forward forecast per channel
    ml/artifacts/channel_summary.json
    ml/artifacts/charts/12_channel_forecasts.png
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

from upopolis.io import parse_ga4_export
from upopolis.plotting import UPOPOLIS_PALETTE, apply_style

ARTIFACTS = Path("ml/artifacts")
CHARTS = ARTIFACTS / "charts"


def main() -> None:
    apply_style()
    bundle = parse_ga4_export(Path("data/full_data.csv"))

    # Daily new users
    daily = bundle.new_users_daily[["Date", "New users"]].copy()
    daily.columns = ["Date", "new_users"]
    daily = daily.sort_values("Date").reset_index(drop=True)

    # Channel proportions (over the whole window — best we can do without
    # per-day per-channel data)
    cb = bundle.new_users_by_channel.copy()
    chan_col = [c for c in cb.columns if "channel group" in c.lower()][0]
    cb = cb.rename(columns={chan_col: "channel"})
    total_new = cb["New users"].sum()
    cb["share"] = cb["New users"] / total_new

    main_channels = cb[cb["share"] > 0.005].copy()  # at least 0.5%
    print(f"channels (share > 0.5%):")
    print(main_channels.to_string(index=False))

    # Allocate daily new users across channels
    forecasts = {}
    metrics_per_channel = {}
    for _, row in main_channels.iterrows():
        ch = row["channel"]
        share = row["share"]
        daily_chan = daily.copy()
        daily_chan["new_users"] = daily_chan["new_users"] * share

        # Hold out last 30 days for evaluation
        n_test = 30
        train = daily_chan["new_users"].iloc[:-n_test].clip(lower=0.5)
        test = daily_chan["new_users"].iloc[-n_test:]

        try:
            model = ExponentialSmoothing(
                train.values,
                trend="add",
                seasonal="add",
                seasonal_periods=7,
                initialization_method="heuristic",
            ).fit()
            test_pred = np.clip(model.forecast(steps=n_test), 0, None)
            test_mae = float(np.mean(np.abs(test.values - test_pred)))

            # Refit on full and forecast 30 days forward
            full_model = ExponentialSmoothing(
                daily_chan["new_users"].clip(lower=0.5).values,
                trend="add",
                seasonal="add",
                seasonal_periods=7,
                initialization_method="heuristic",
            ).fit()
            fwd = np.clip(full_model.forecast(steps=30), 0, None)
            forecasts[ch] = {
                "test_mae": round(test_mae, 3),
                "test_actual_mean": round(float(test.mean()), 2),
                "share_pct": round(float(share * 100), 2),
                "next_30d_total": int(fwd.sum()),
                "next_30d_mean": round(float(fwd.mean()), 2),
                "forward_curve": [round(float(x), 2) for x in fwd],
            }
            metrics_per_channel[ch] = test_mae
        except Exception as exc:
            print(f"  {ch}: failed ({exc})")

    last_date = daily["Date"].max()
    forecast_dates = [last_date + pd.Timedelta(days=i + 1) for i in range(30)]

    # Save flat CSV
    rows = []
    for ch, info in forecasts.items():
        for i, v in enumerate(info["forward_curve"]):
            rows.append({
                "channel": ch,
                "date": forecast_dates[i].strftime("%Y-%m-%d"),
                "predicted_new_users": v,
            })
    pd.DataFrame(rows).to_csv(ARTIFACTS / "channel_forecasts.csv", index=False)

    summary = {
        "model": "Holt-Winters per channel, allocated by overall share",
        "n_channels": len(forecasts),
        "test_horizon_days": 30,
        "forecast_horizon_days": 30,
        "channels": {ch: {k: v for k, v in info.items() if k != "forward_curve"} for ch, info in forecasts.items()},
    }
    (ARTIFACTS / "channel_summary.json").write_text(json.dumps(summary, indent=2))

    # Chart: stacked area of forecast
    fig, ax = plt.subplots(figsize=(13, 5))
    colors = [UPOPOLIS_PALETTE["terra"], UPOPOLIS_PALETTE["info"], UPOPOLIS_PALETTE["good"], UPOPOLIS_PALETTE["warn"]]
    sorted_ch = sorted(forecasts.items(), key=lambda kv: -kv[1]["share_pct"])
    bottom = np.zeros(30)
    for i, (ch, info) in enumerate(sorted_ch):
        vals = np.array(info["forward_curve"])
        ax.fill_between(
            forecast_dates,
            bottom,
            bottom + vals,
            label=f"{ch} ({info['share_pct']:.0f}%)",
            color=colors[i % len(colors)],
            alpha=0.7,
        )
        bottom = bottom + vals
    ax.set_title("Per-channel new-user forecast — next 30 days (stacked)")
    ax.set_ylabel("New users / day")
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "12_channel_forecasts.png")
    plt.close(fig)

    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
