"""Daily monitoring script — designed for cron.

What it does:
    1. Loads the most recent data/full_data.csv (re-export it daily from GA4)
    2. Reads yesterday's DAU
    3. Compares yesterday's DAU to the trained Holt-Winters forecast
    4. Runs the trained Isolation Forest anomaly detector on yesterday's row
    5. Prints a one-line status line: NORMAL / WARNING / ANOMALY
    6. Exits with code 0 (NORMAL/WARNING) or 1 (ANOMALY) so cron can
       trigger an alert email.

Usage:
    PYTHONPATH=. .venv/bin/python -m ml.monitor
    PYTHONPATH=. .venv/bin/python -m ml.monitor --json    # JSON output
    PYTHONPATH=. .venv/bin/python -m ml.monitor --date 2026-04-13

Crontab example (run every morning at 8 AM):
    0 8 * * * cd /path/to/repo && PYTHONPATH=. .venv/bin/python -m ml.monitor >> monitor.log 2>&1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .features import load_daily_frame
from .anomaly import build_anomaly_features

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "anomaly_models"


def status_for_day(target_date: pd.Timestamp | None = None, as_json: bool = False) -> dict:
    df = load_daily_frame()

    if target_date is None:
        # Default = the most recent day in the data
        target_date = df["Date"].max()
    else:
        target_date = pd.Timestamp(target_date)

    if target_date not in set(df["Date"]):
        return {
            "status": "ERROR",
            "message": f"date {target_date.strftime('%Y-%m-%d')} not in data",
        }

    target_idx = df.index[df["Date"] == target_date][0]
    actual_dau = int(df.loc[target_idx, "dau"])

    # ---- Forecast comparison ----
    # Train HW on everything BEFORE the target day, predict the target day.
    train = df[df["Date"] < target_date]["dau"].clip(lower=0.5)
    if len(train) >= 30:
        try:
            hw = ExponentialSmoothing(
                train.values,
                trend="add",
                seasonal="add",
                seasonal_periods=7,
                initialization_method="heuristic",
            ).fit()
            forecast = float(np.clip(hw.forecast(1), 0, None)[0])
            # Use the recent residual std as a 1-sigma band
            in_sample_resid = train.values[-30:] - hw.fittedvalues[-30:]
            sigma = float(np.std(in_sample_resid))
        except Exception:
            forecast = float(train.tail(7).mean())
            sigma = float(train.tail(30).std() or 10)
    else:
        forecast = float(train.mean()) if len(train) else 0
        sigma = float(train.std() or 10)

    deviation = actual_dau - forecast
    deviation_sigmas = deviation / sigma if sigma > 0 else 0

    # ---- Anomaly detector ----
    anomaly_status = "OK"
    anomaly_score = 0.0
    iso_path = MODEL_DIR / "isolation_forest.joblib"
    if iso_path.exists():
        try:
            iso = joblib.load(iso_path)
            full_feats = build_anomaly_features(df)
            row = full_feats.loc[full_feats["Date"] == target_date].iloc[[0]]
            feature_cols = [
                "dau_log", "new_users_log", "engagement_log",
                "dow", "month", "dau_z_7d", "dau_diff_1", "dau_diff_7",
            ]
            X = row[feature_cols].values
            anomaly_score = float(iso.decision_function(X)[0])
            is_anomaly = iso.predict(X)[0] == -1
            anomaly_status = "ANOMALY" if is_anomaly else "OK"
        except Exception as exc:
            anomaly_status = f"ERROR: {exc}"

    # ---- Status determination ----
    if anomaly_status == "ANOMALY" or abs(deviation_sigmas) > 3:
        status = "ANOMALY"
    elif abs(deviation_sigmas) > 2:
        status = "WARNING"
    else:
        status = "NORMAL"

    return {
        "date": target_date.strftime("%Y-%m-%d"),
        "actual_dau": actual_dau,
        "forecast_dau": round(forecast, 2),
        "deviation": round(deviation, 2),
        "deviation_sigmas": round(deviation_sigmas, 2),
        "anomaly_detector": anomaly_status,
        "anomaly_score": round(anomaly_score, 4),
        "status": status,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None,
                        help="YYYY-MM-DD date to check (default = latest)")
    parser.add_argument("--json", action="store_true", help="output JSON")
    args = parser.parse_args()

    result = status_for_day(args.date, as_json=args.json)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        emoji = {
            "NORMAL": "[OK]",
            "WARNING": "[WARNING]",
            "ANOMALY": "[ANOMALY]",
            "ERROR": "[ERROR]",
        }.get(result.get("status", "ERROR"), "[?]")
        msg = (
            f"{emoji} {result.get('date', '?')}  "
            f"DAU {result.get('actual_dau', '?')}  "
            f"forecast {result.get('forecast_dau', '?')}  "
            f"({result.get('deviation_sigmas', '?'):+.1f}σ)  "
            f"anomaly: {result.get('anomaly_detector', '?')}  "
            f"=> {result.get('status', '?')}"
        )
        print(msg)

    if result.get("status") == "ANOMALY":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
