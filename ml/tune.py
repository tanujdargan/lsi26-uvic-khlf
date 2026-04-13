"""Hyperparameter tuning with TimeSeriesSplit cross-validation.

Tunes Ridge alpha and HistGradientBoostingRegressor hyperparameters on
the log-transformed feature matrix using a 5-fold time-series split (no
leakage, walk-forward expansion). Saves the tuned models alongside the
default ones.

Outputs:
    ml/artifacts/forecast_models/ridge_tuned.joblib
    ml/artifacts/forecast_models/gb_tuned.joblib
    ml/artifacts/tune_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import (
    FEATURE_COLS, load_daily_frame, make_supervised, temporal_split,
    inverse_target,
)

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "forecast_models"


def main() -> None:
    df = load_daily_frame()
    X, y, dates = make_supervised(df, log_transform=True, tail_days=365)
    split = temporal_split(X, y, dates, test_days=30, val_days=30)

    # Combine train+val for cross-validation
    X_cv = pd.concat([split["X_train"], split["X_val"]])
    y_cv = pd.concat([split["y_train"], split["y_val"]])

    tscv = TimeSeriesSplit(n_splits=5)

    # Ridge
    print("tuning Ridge...")
    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())])
    ridge_grid = {
        "ridge__alpha": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
    }
    ridge_search = RandomizedSearchCV(
        ridge_pipe,
        ridge_grid,
        n_iter=9,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=42,
        n_jobs=-1,
    )
    ridge_search.fit(X_cv, y_cv)
    print(f"  best alpha: {ridge_search.best_params_['ridge__alpha']}")
    print(f"  best CV MAE (log space): {-ridge_search.best_score_:.4f}")
    joblib.dump(ridge_search.best_estimator_, MODEL_DIR / "ridge_tuned.joblib")

    # HistGradientBoosting
    print("tuning HistGradientBoosting...")
    gb_grid = {
        "max_iter": [200, 300, 500, 800],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_depth": [3, 4, 5, 6, 8],
        "l2_regularization": [0.0, 0.1, 0.5, 1.0],
        "min_samples_leaf": [5, 10, 20],
    }
    gb = HistGradientBoostingRegressor(random_state=42)
    gb_search = RandomizedSearchCV(
        gb,
        gb_grid,
        n_iter=20,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=42,
        n_jobs=-1,
    )
    gb_search.fit(X_cv, y_cv)
    print(f"  best params: {gb_search.best_params_}")
    print(f"  best CV MAE (log space): {-gb_search.best_score_:.4f}")
    joblib.dump(gb_search.best_estimator_, MODEL_DIR / "gb_tuned.joblib")

    # Evaluate both on the held-out test set
    test_actual = inverse_target(split["y_test"].values)

    ridge_pred = inverse_target(ridge_search.best_estimator_.predict(split["X_test"]))
    gb_pred = inverse_target(gb_search.best_estimator_.predict(split["X_test"]))

    ridge_mae = float(mean_absolute_error(test_actual, ridge_pred))
    gb_mae = float(mean_absolute_error(test_actual, gb_pred))

    summary = {
        "n_train_cv": int(len(X_cv)),
        "n_test": int(len(split["X_test"])),
        "ridge": {
            "best_alpha": float(ridge_search.best_params_["ridge__alpha"]),
            "cv_mae_log": round(-float(ridge_search.best_score_), 4),
            "test_mae_raw": round(ridge_mae, 3),
        },
        "gradient_boosting": {
            "best_params": {k: (float(v) if isinstance(v, (int, float, np.integer, np.floating)) else v) for k, v in gb_search.best_params_.items()},
            "cv_mae_log": round(-float(gb_search.best_score_), 4),
            "test_mae_raw": round(gb_mae, 3),
        },
    }
    (ARTIFACTS / "tune_summary.json").write_text(json.dumps(summary, indent=2))

    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
