"""Anomaly detection on the daily time series.

Model: sklearn IsolationForest on a feature matrix with daily metrics
and 7-day rolling z-score. Flags days that are statistically unusual.

Output: list of anomaly dates + scores, saved model.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .features import load_daily_frame

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "anomaly_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def build_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dau_log"] = np.log1p(out["dau"].clip(lower=0))
    out["new_users_log"] = np.log1p(out["new_users"].clip(lower=0))
    out["engagement_log"] = np.log1p(out["engagement_sec"].clip(lower=0))
    out["dow"] = out["Date"].dt.dayofweek
    out["month"] = out["Date"].dt.month
    # 7-day rolling z-score on DAU (how unusual is today vs the last week?)
    rm = out["dau"].rolling(7, min_periods=1).mean()
    rs = out["dau"].rolling(7, min_periods=1).std().replace(0, np.nan)
    out["dau_z_7d"] = ((out["dau"] - rm) / rs).fillna(0)
    out["dau_diff_1"] = out["dau"].diff().fillna(0)
    out["dau_diff_7"] = out["dau"].diff(7).fillna(0)
    return out


def main() -> None:
    df = load_daily_frame()
    feats = build_anomaly_features(df)

    feature_cols = [
        "dau_log", "new_users_log", "engagement_log",
        "dow", "month", "dau_z_7d", "dau_diff_1", "dau_diff_7",
    ]
    X = feats[feature_cols].values

    model = IsolationForest(
        n_estimators=300,
        contamination=0.03,  # expect ~3% anomalies
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)
    joblib.dump(model, MODEL_DIR / "isolation_forest.joblib")

    feats["anomaly_score"] = model.decision_function(X)  # higher = more normal
    feats["is_anomaly"] = model.predict(X) == -1

    anomalies = feats[feats["is_anomaly"]].copy()
    anomalies = anomalies.sort_values("anomaly_score")
    anomalies_out = anomalies[["Date", "dau", "new_users", "engagement_sec", "dau_z_7d", "anomaly_score"]].copy()
    anomalies_out.columns = ["date", "dau", "new_users", "engagement", "z_7d", "score"]
    anomalies_out["date"] = anomalies_out["date"].dt.strftime("%Y-%m-%d")
    anomalies_out.round(3).to_csv(ARTIFACTS / "anomalies.csv", index=False)

    # Artifacts summary
    top_anomalies = anomalies_out.head(20).to_dict(orient="records")
    summary = {
        "total_days": int(len(feats)),
        "n_anomalies": int(len(anomalies)),
        "anomaly_rate_pct": round(float(len(anomalies) / len(feats) * 100), 2),
        "top_20_anomalies": top_anomalies,
        "mean_anomaly_score": round(float(feats["anomaly_score"].mean()), 4),
        "model": "IsolationForest(n_estimators=300, contamination=0.03)",
        "features": feature_cols,
    }
    (ARTIFACTS / "anomaly_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"total days: {len(feats)}")
    print(f"detected {len(anomalies)} anomalies ({len(anomalies)/len(feats)*100:.1f}%)")
    print(f"\ntop 10 most anomalous days:")
    print(anomalies_out.head(10).to_string(index=False))
    print(f"\nmodel: {MODEL_DIR / 'isolation_forest.joblib'}")
    print(f"anomalies: {ARTIFACTS / 'anomalies.csv'}")


if __name__ == "__main__":
    main()
