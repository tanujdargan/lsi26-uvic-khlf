"""Upopolis ML models trained on the real GA4 dataset (1,288 days as of the 2026-12-09 export).

Contents:
    features.py  — build daily feature matrix from the parsed CSV
    forecast.py  — train and evaluate DAU forecasting models
    anomaly.py   — Isolation Forest anomaly detection
    content.py   — TF-IDF + KMeans clustering over page titles
    retention.py — cohort-level retention prediction
    run.py       — end-to-end driver (train all, save all, predict)

All trained models are saved to `ml/artifacts/` as joblib pickles and
loadable with `joblib.load`. See `ML_RESULTS_FOR_KHLF.md` for plain-
language summaries.
"""
