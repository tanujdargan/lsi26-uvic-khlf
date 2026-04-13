"""Weekly auto-report generator.

Reads the latest data, computes last-7-day metrics, compares to the
forecast, identifies any anomalies in the past week, and emits a
one-page markdown report into reports/.

Designed to run weekly via cron. Each report is named by its week-end
date so they accumulate as a folder of weekly snapshots.

Usage:
    PYTHONPATH=. .venv/bin/python -m ml.weekly_report
    PYTHONPATH=. .venv/bin/python -m ml.weekly_report --date 2026-04-13

Crontab example (Mondays at 9 AM):
    0 9 * * 1 cd /path/to/repo && PYTHONPATH=. .venv/bin/python -m ml.weekly_report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .features import load_daily_frame
from .monitor import status_for_day

REPORTS = Path("reports")
REPORTS.mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None,
                        help="Week-end date (YYYY-MM-DD). Default: latest day in data.")
    args = parser.parse_args()

    df = load_daily_frame()
    week_end = pd.Timestamp(args.date) if args.date else df["Date"].max()
    week_start = week_end - pd.Timedelta(days=6)

    week_data = df[(df["Date"] >= week_start) & (df["Date"] <= week_end)].copy()
    if len(week_data) == 0:
        print(f"no data in window {week_start.date()} - {week_end.date()}")
        return 1

    # Previous week for comparison
    prev_end = week_start - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=6)
    prev_data = df[(df["Date"] >= prev_start) & (df["Date"] <= prev_end)]

    # Forecast for this week (trained on everything before week_start)
    train = df[df["Date"] < week_start]["dau"].clip(lower=0.5)
    forecast_vals = []
    if len(train) >= 30:
        try:
            hw = ExponentialSmoothing(
                train.values, trend="add", seasonal="add",
                seasonal_periods=7, initialization_method="heuristic",
            ).fit()
            forecast_vals = list(np.clip(hw.forecast(steps=len(week_data)), 0, None))
        except Exception:
            forecast_vals = [float(train.tail(7).mean())] * len(week_data)
    else:
        forecast_vals = [float(train.mean()) if len(train) else 0] * len(week_data)

    week_data = week_data.reset_index(drop=True)
    week_data["forecast"] = forecast_vals
    week_data["deviation"] = week_data["dau"] - week_data["forecast"]

    # Run monitor for each day to flag anomalies
    statuses = []
    for d in week_data["Date"]:
        statuses.append(status_for_day(d))
    anomalies = [s for s in statuses if s.get("status") == "ANOMALY"]

    # Stats
    week_total_dau = int(week_data["dau"].sum())
    week_avg = float(week_data["dau"].mean())
    week_total_new = int(df.loc[(df["Date"] >= week_start) & (df["Date"] <= week_end), "new_users"].sum())
    prev_avg = float(prev_data["dau"].mean()) if len(prev_data) else 0
    wow_change = (week_avg - prev_avg) / prev_avg * 100 if prev_avg > 0 else 0
    forecast_total = int(sum(forecast_vals))
    forecast_delta = week_total_dau - forecast_total

    # Build markdown report
    md = f"""# Upopolis Weekly Report

**Week:** {week_start.strftime('%Y-%m-%d')} → {week_end.strftime('%Y-%m-%d')}
**Generated:** {pd.Timestamp.today().strftime('%Y-%m-%d %H:%M')}

## Headline numbers

| Metric | This week | Last week | Δ |
|---|---:|---:|---:|
| Average daily active users | **{week_avg:.0f}** | {prev_avg:.0f} | **{wow_change:+.0f}%** |
| Total active users (sum of days) | {week_total_dau} | — | — |
| Total new users (sum of days) | {week_total_new} | — | — |
| Forecast for the week (sum) | {forecast_total} | — | — |
| Actual − forecast | **{forecast_delta:+d}** | — | — |

## What the model expected vs what happened

| Day | Date | Actual | Forecast | Δ | Status |
|---|---|---:|---:|---:|---|
"""
    for i, row in week_data.iterrows():
        s = statuses[i]
        status_label = {
            "NORMAL": "OK",
            "WARNING": "warn",
            "ANOMALY": "**ANOMALY**",
        }.get(s.get("status", "?"), s.get("status", "?"))
        md += (
            f"| {row['Date'].strftime('%a')} | "
            f"{row['Date'].strftime('%Y-%m-%d')} | "
            f"{int(row['dau'])} | "
            f"{row['forecast']:.0f} | "
            f"{row['deviation']:+.0f} | "
            f"{status_label} |\n"
        )

    md += f"""

## Anomalies

"""
    if anomalies:
        for a in anomalies:
            md += f"- **{a['date']}** — {a['actual_dau']} DAU vs forecast {a['forecast_dau']} ({a['deviation_sigmas']:+.1f}σ). Investigate.\n"
    else:
        md += "_No anomalies this week. Everything within 2σ of forecast._\n"

    md += f"""

## Read this section, NGO team

This week:
- DAU averaged **{week_avg:.0f}** users per day, {'up' if wow_change > 0 else 'down'} **{abs(wow_change):.0f}%** vs last week's {prev_avg:.0f}.
- The forecast model expected about {forecast_total / len(week_data):.0f} users/day. {'Actuals beat expectations' if forecast_delta > 0 else 'Actuals were below expectations'} by {abs(forecast_delta)} users over the week.
- {'There were ' + str(len(anomalies)) + ' anomalous days this week — investigate the events listed above.' if anomalies else 'No anomalous days. The platform is in steady state.'}

Action items:
- {'Investigate the anomalous days listed above. Match each to a known event (webinar, press, partnership, etc).' if anomalies else 'No urgent actions needed this week.'}
- Compare next week's DAU against the next forecast band (computed automatically each Monday).

---

*Generated by `ml/weekly_report.py`. Read `ML_RESULTS_FOR_KHLF.md` for the
full plain-language guide to the models behind this report.*
"""

    out_path = REPORTS / f"weekly_{week_end.strftime('%Y-%m-%d')}.md"
    out_path.write_text(md)
    print(f"wrote {out_path}")
    print()
    print(f"Week {week_start.date()} → {week_end.date()}: avg DAU {week_avg:.0f} ({wow_change:+.0f}% WoW), {len(anomalies)} anomalies")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
