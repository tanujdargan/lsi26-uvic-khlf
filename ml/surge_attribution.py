"""Surge attribution: what features predict that a day is in a surge?

We define a "surge day" as any day where the 14-day rolling mean DAU
exceeds 80 (about 2.5× the long-term plateau of 26 DAU). This is a
data-driven definition that picks out the Oct 2025 - Feb 2026 surge
period plus any other elevated periods.

Then we train a logistic regression to predict surge-day from features
that are AVAILABLE BEFORE THE SURGE STARTS (lagged features only) plus
calendar features. The model coefficients tell us what conditions
historically precede a surge.

Outputs:
    ml/artifacts/surge_attribution_summary.json
    ml/artifacts/surge_periods.csv
    ml/artifacts/charts/14_surge_attribution.png
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style
from .features import build_features, load_daily_frame

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "surge_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CHARTS = ARTIFACTS / "charts"


# For real attribution we use ONLY calendar features. Including lagged
# DAU (lag_7, rolling_30_mean, etc) leaks the answer because rolling DAU
# is essentially "is today already in a surge". The question we want to
# answer is: which calendar conditions are historically associated with
# surge days?
PRE_SURGE_FEATURES = [
    "dow_0", "dow_1", "dow_2", "dow_3", "dow_4", "dow_5", "dow_6",
    "month", "quarter", "week_of_year",
    "is_school_year", "is_back_to_school",
    "is_winter_break", "is_january_window", "is_march_break",
    "is_summer_break", "is_holiday", "days_to_next_holiday",
    "days_since_last_holiday",
]


def main() -> None:
    apply_style()
    df = load_daily_frame()
    feats = build_features(df)

    # Define surge day: 14-day rolling mean > 80
    feats["dau_14d"] = feats["dau"].rolling(14, min_periods=1).mean()
    feats["is_surge"] = (feats["dau_14d"] > 80).astype(int)

    # Find contiguous surge periods for reporting
    surge_dates = feats[feats["is_surge"] == 1]["Date"]
    if len(surge_dates) > 0:
        period_groups = (surge_dates.diff().dt.days != 1).cumsum()
        periods = []
        for grp_id, dates in surge_dates.groupby(period_groups):
            periods.append({
                "start": dates.iloc[0].strftime("%Y-%m-%d"),
                "end": dates.iloc[-1].strftime("%Y-%m-%d"),
                "days": int(len(dates)),
            })
        pd.DataFrame(periods).to_csv(ARTIFACTS / "surge_periods.csv", index=False)
    else:
        periods = []

    print(f"surge days: {feats['is_surge'].sum()} of {len(feats)} ({feats['is_surge'].mean()*100:.1f}%)")
    print(f"contiguous surge periods: {len(periods)}")

    # Drop rows with missing lag features
    avail = feats.dropna(subset=PRE_SURGE_FEATURES).reset_index(drop=True)
    print(f"training rows after lag-feature dropna: {len(avail)}")

    X = avail[PRE_SURGE_FEATURES].astype(float)
    y = avail["is_surge"]

    # The surge happened in the last ~20% of the window, so a strict
    # temporal split puts all positives in the test set. For an
    # ATTRIBUTION model (descriptive, not predictive) we use a
    # stratified random split instead.
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y,
    )
    print(f"train: {len(X_train)} ({y_train.sum()} surge days), test: {len(X_test)} ({y_test.sum()} surge days)")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, MODEL_DIR / "logistic.joblib")

    train_pred = pipe.predict(X_train)
    test_pred = pipe.predict(X_test)
    train_proba = pipe.predict_proba(X_train)[:, 1]
    test_proba = pipe.predict_proba(X_test)[:, 1]

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    try:
        test_auc = roc_auc_score(y_test, test_proba)
    except Exception:
        test_auc = float("nan")

    cm = confusion_matrix(y_test, test_pred)

    # Coefficient table
    lr = pipe.named_steps["lr"]
    coefs = pd.DataFrame({
        "feature": PRE_SURGE_FEATURES,
        "coef": lr.coef_[0],
        "abs_coef": np.abs(lr.coef_[0]),
    }).sort_values("abs_coef", ascending=False)

    summary = {
        "model": "LogisticRegression(class_weight=balanced, C=1.0)",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "surge_definition": "14-day rolling mean DAU > 80",
        "n_surge_days_total": int(feats["is_surge"].sum()),
        "n_surge_periods": len(periods),
        "train_accuracy": round(float(train_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_auc": round(float(test_auc), 4),
        "test_confusion_matrix": cm.tolist(),
        "top_10_predictive_features": coefs.head(10).to_dict("records"),
    }
    (ARTIFACTS / "surge_attribution_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )

    # Chart: top features
    top = coefs.head(12)
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = [UPOPOLIS_PALETTE["good"] if c > 0 else UPOPOLIS_PALETTE["bad"] for c in top["coef"]]
    ax.barh(top["feature"][::-1], top["coef"][::-1], color=colors[::-1])
    ax.axvline(0, color=UPOPOLIS_PALETTE["grey"], linewidth=0.8)
    ax.set_title("Surge attribution — top features that predict 'is this day in a surge'")
    ax.set_xlabel("Logistic regression coefficient (positive = makes surge more likely)")
    fig.tight_layout()
    fig.savefig(CHARTS / "14_surge_attribution.png")
    plt.close(fig)

    print()
    print(f"test accuracy: {test_acc:.3f}")
    print(f"test AUC: {test_auc:.3f}")
    print(f"\nTop 10 features:")
    print(coefs.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
