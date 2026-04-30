# Upopolis GA4 Analytics and ML Repository

This repository analyzes Google Analytics 4 (GA4) traffic for Upopolis, a
Kids Health Links Foundation (KHLF) platform. The work started as exploratory
data analysis in a notebook and grew into a set of dashboards, data-quality
audits, forecasting models, retention analyses, anomaly detection, and
synthetic-event experiments.

The most important workflow to build on is:

```text
notebooks/upoplis_intial_eda.ipynb
notebooks/bot_traffic_quality_audit.ipynb
notebooks/bot_aware_engagement_baseline.ipynb
```

The first notebook is the primary exploratory analysis. The second audits
bot-suspicious and low-quality traffic, including ARIMA/SARIMA-style anomaly
detection. The third recomputes a bot-aware engagement baseline before any
retention or disengagement model is treated as reliable.

There is also a Streamlit version of the notebook:

```text
streamlit_app.py
```

Use the notebook when you want to understand or extend the analysis. Use the
Streamlit app when you want to present the same ideas interactively.

## Quick Start

Create a virtual environment and install the packages used by the repo:

```bash
python3 -m venv .venv
.venv/bin/pip install pandas numpy matplotlib scipy seaborn scikit-learn \
    statsmodels lifelines ruptures jinja2 pyarrow pytest streamlit plotly \
    jupyter holidays prophet tbats umap-learn
```

Run the tests:

```bash
.venv/bin/python -m pytest tests/ -q
```

Inspect the parsed GA4 data from the command line:

```bash
.venv/bin/python -m upopolis summary
.venv/bin/python -m upopolis validate
.venv/bin/python -m upopolis sections
```

Run the Streamlit dashboard:

```bash
PYTHONPATH=. .venv/bin/streamlit run streamlit_app.py
```

Open the notebook:

```bash
jupyter notebook notebooks/upoplis_intial_eda.ipynb
jupyter notebook notebooks/bot_traffic_quality_audit.ipynb
jupyter notebook notebooks/bot_aware_engagement_baseline.ipynb
```

## What This Repo Is Trying To Answer

The repo is organized around practical analytics questions:

1. How many people use Upopolis each day?
2. Is traffic growing, flat, or declining?
3. Which channels bring users in?
4. Which countries appear in the traffic?
5. Do users come back after their first visit?
6. Which pages and content areas receive attention?
7. Are there suspicious signals that look like bot or crawler traffic?
8. Can we forecast future daily active users?
9. Can we detect unusual traffic spikes?
10. Can we separate normal non-return from true churn in a hospital context?

For a non-ML reader: most of the "models" here are not magic black boxes. They
are structured ways of answering simple questions like "what will tomorrow's
traffic probably look like?", "which days look unusual?", or "which users/pages
look similar to each other?"

## Most Important Files

### `notebooks/upoplis_intial_eda.ipynb`

The main EDA notebook. This is the best starting point.

It contains:

- Setup and plotting styles.
- GA4 CSV loading and table splitting.
- Friendly names for each GA4 section.
- KPI summary: total users, new users, returning estimate, page views, sessions.
- Daily active users and new users over time.
- Monthly traffic totals.
- Day-of-week patterns.
- Acquisition channels.
- Country distribution.
- 30-day, 7-day, and 1-day trend windows.
- Retention cohort analysis.
- Top page/content analysis.
- New-vs-returning users.
- Correlation matrix.
- Content similarity map using TF-IDF, KMeans, and UMAP.
- Wrap-up findings and suggested next steps.

If you only have time to understand one file, read this notebook.

### `notebooks/bot_traffic_quality_audit.ipynb`

The traffic-quality audit notebook. This is the next step after EDA.

It contains:

- Daily bot-suspicion feature engineering.
- Rule-based traffic-quality labels.
- Country concentration review.
- Page/content quality review.
- Event-mix review.
- ARIMA/SARIMA-style anomaly detection for unusual traffic spikes.
- Exported daily traffic-quality outputs.

Saved outputs live in:

```text
analysis/bot_traffic_quality_audit/
```

The audit should be read as a bot-suspicion review, not definitive bot
identification. The current aggregate GA4 export does not include enough
session-level evidence to prove which individual visits are bots.

### `notebooks/bot_aware_engagement_baseline.ipynb`

The bot-aware baseline notebook. This is the bridge between traffic-quality
review and future retention/disengagement modeling.

It compares:

- Raw GA4 baseline.
- Bot-aware cautious baseline, excluding bot-suspicious days.
- Conservative baseline, excluding bot-suspicious and uncertain days.

Saved outputs live in:

```text
analysis/bot_aware_engagement_baseline/
```

Use this notebook when deciding which engagement metrics are stable enough for
reporting and which ones need more data or caveats.

### `streamlit_app.py`

An interactive dashboard version of the EDA and reporting layer.

It uses:

- `upopolis.io.parse_ga4_export` to load the GA4 CSV robustly.
- Plotly for interactive charts.
- Streamlit tabs that mirror the notebook sections.

This file is useful for presenting the analysis to people who do not want to
run a notebook.

### `data/full_data.csv`

The main long-form GA4 data file used by the notebook, dashboard, and ML code.
Several ML artifacts describe this as a 1,048-day data window from June 2023 to
April 2026.

### `upopolis/`

Shared Python utilities:

- `io.py`: parses GA4 CSV exports into named tables.
- `schema.py`: checks whether parsed tables have expected fields.
- `quality.py`: computes data-quality summaries.
- `retention.py`: retention math, including discharge-vs-churn reframing.
- `plotting.py`: shared colors and chart styling.
- `__main__.py`: command-line interface.

### `ml/`

Machine learning and statistical modeling scripts trained mainly from
`data/full_data.csv`.

Most saved model outputs live in:

```text
ml/artifacts/
```

### `analysis/`

Deeper analysis branches:

- `bot_traffic_quality_audit/`: outputs from the notebook-based traffic-quality
  audit.
- `bot_aware_engagement_baseline/`: outputs from the bot-aware engagement
  baseline notebook.
- `dq_audit/`: data-quality and bot-suspicion audit.
- `content_journeys/`: page-title/content structure analysis.
- `regime_detection/`: change-point detection and anomaly analysis.
- `full_history/`: synthetic full-history regime analysis.
- `ml_pipeline/`: event-level ML models on synthetic users/events.
- `synthetic_events/`: documentation for synthetic event generation.

### `simulation/`

Synthetic event generator. This creates fake but realistic user/session/event
data so models can be tested before real user-level BigQuery data is available.

### `dashboard/`

Static HTML dashboards generated from saved artifacts.

### `tests/`

Unit tests for the parser and data-quality helpers.

## Data Caveats You Should Know

The repo contains strong evidence that bot or crawler traffic may contaminate
the GA4 numbers.

The data-quality audit finds signals such as:

- Very low engagement time.
- Very high new-user ratio.
- Large traffic shares from countries that may represent cloud or crawler
  sources.
- Suspicious page titles and pagination patterns.
- Retention tables with confusing or non-monotonic behavior.

This matters because ML models trained on contaminated traffic will forecast or
explain contaminated traffic. Before making product or funding decisions, the
recommended workflow is:

1. Run the EDA to understand the current data.
2. Run the traffic-quality audit.
3. Recompute the bot-aware engagement baseline.
4. Decide what should count as meaningful engagement and possible
   disengagement.
5. Train forecasting/retention models only after the target metric is clean
   enough to defend.

In simple terms: clean the measuring stick before optimizing the platform.

Current notebook outputs show why this matters:

- `analysis/bot_traffic_quality_audit/audit_summary.json` reports 329
  bot-suspicious days out of 1,048 analyzed days, plus 44 ARIMA anomaly days.
- `analysis/bot_aware_engagement_baseline/bot_aware_engagement_summary.json`
  shows average daily active users dropping from 39.99 in the raw baseline to
  27.18 in the bot-aware cautious baseline.
- The same bot-aware baseline raises the estimated returning activity share
  from 11.8% to 19.5%, which changes how retention and engagement should be
  interpreted.

These are sensitivity-analysis results, not proof that every excluded day is a
bot day. The aggregate GA4 export forces day-level caution; user-level or
session-level data would allow cleaner filtering.

## Existing ML Models and What They Do

This section lists the models that currently exist in the repo. Some are
trained and saved in `ml/artifacts/`; others are analysis models in scripts or
synthetic-event pipelines.

### 1. Persistence Baseline

File: `ml/forecast.py`

Purpose: predicts that tomorrow's daily active users will equal yesterday's.

Plain-language explanation: this is the simplest possible forecast. It is a
baseline. If a complex model cannot beat this, the complex model is probably not
adding useful information.

Saved output:

- Included in `ml/artifacts/forecast_metrics.json`
- Included in `ml/artifacts/forecast_predictions.csv`

### 2. Seasonal Naive Forecast

File: `ml/forecast.py`

Purpose: predicts a day based on recent traffic from the same weekday.

Plain-language explanation: Mondays are compared with recent Mondays, Tuesdays
with recent Tuesdays, and so on. This checks whether weekly patterns explain
traffic.

Saved output:

- Included in `ml/artifacts/forecast_metrics.json`
- Included in `ml/artifacts/forecast_predictions.csv`

### 3. Ridge Regression Forecast

Files:

- `ml/forecast.py`
- `ml/predict.py`
- `ml/tune.py`

Purpose: predicts daily active users from lagged traffic, rolling averages, day
of week, month, holidays, and school-calendar features.

Plain-language explanation: Ridge regression is a simple weighted formula. It
learns how much each input matters, while keeping the formula from becoming too
sensitive to noise.

Saved models:

- `ml/artifacts/forecast_models/ridge.joblib`
- `ml/artifacts/forecast_models/ridge_tuned.joblib`

Saved outputs:

- `ml/artifacts/forecast_ridge_90d.csv`
- `ml/artifacts/forecast_metrics.json`
- `ml/artifacts/tune_summary.json`

### 4. Random Forest Forecast

File: `ml/forecast.py`

Purpose: predicts daily active users using many decision trees.

Plain-language explanation: a decision tree asks a sequence of yes/no questions
like "was yesterday high?" or "is this a weekend?" A random forest averages many
trees so that no single tree dominates.

Saved model:

- `ml/artifacts/forecast_models/random_forest.joblib`

Saved output:

- Included in `ml/artifacts/forecast_metrics.json`

### 5. Gradient Boosting Forecast

Files:

- `ml/forecast.py`
- `ml/tune.py`

Purpose: predicts daily active users using a sequence of small models that
correct each other's mistakes.

Plain-language explanation: the first model makes a rough guess. The next model
focuses on where the previous one was wrong. Repeating that process can produce
a strong predictor, but it can also overfit noisy data.

Saved models:

- `ml/artifacts/forecast_models/gradient_boosting.joblib`
- `ml/artifacts/forecast_models/gb_tuned.joblib`

Saved outputs:

- Included in `ml/artifacts/forecast_metrics.json`
- Included in `ml/artifacts/tune_summary.json`

### 6. Holt-Winters Forecast

Files:

- `ml/forecast.py`
- `ml/predict.py`
- `ml/backtest.py`
- `ml/channel_forecast.py`
- `ml/user_type_forecast.py`
- `ml/causal_impact.py`
- `ml/monitor.py`
- `ml/weekly_report.py`

Purpose: forecasts daily active users using recent level, trend, and weekly
seasonality.

Plain-language explanation: Holt-Winters is built for time series. It tries to
learn three things: the current traffic level, whether traffic is trending up or
down, and whether certain weekdays are usually higher or lower.

Saved model:

- `ml/artifacts/forecast_models/holt_winters.joblib`

Saved outputs:

- `ml/artifacts/forecast_hw_90d.csv`
- `ml/artifacts/forecast_metrics.json`
- `ml/artifacts/backtest_summary.json`
- `ml/artifacts/channel_summary.json`
- `ml/artifacts/user_type_summary.json`
- `ml/artifacts/causal_impact_summary.json`

### 7. SARIMAX / Seasonal ARIMA Helper

File: `ml/forecast.py`

Purpose: defines a seasonal ARIMA-style model for daily active users.

Plain-language explanation: ARIMA models forecast a time series from its own
past values. SARIMAX adds seasonality, such as weekly patterns. This can be
useful for traffic forecasting, especially if bot-adjusted traffic is available.

Current status: the helper function exists in the code, but the main
`ml/forecast.py` training flow currently does not add SARIMAX to the saved
metrics or artifacts. It is available to wire in, but it is not currently one
of the reported trained models.

### 8. Prophet Forecast

File: `ml/prophet_model.py`

Purpose: forecasts traffic with Meta's Prophet model, including weekly/yearly
seasonality and Canadian holidays.

Plain-language explanation: Prophet is designed for business time series. It
breaks traffic into trend, seasonality, holidays, and uncertainty.

Saved model:

- `ml/artifacts/forecast_models/prophet.joblib`

Saved outputs:

- `ml/artifacts/forecast_prophet_30d.csv`
- `ml/artifacts/forecast_prophet_90d.csv`
- `ml/artifacts/prophet_summary.json`

### 9. TBATS Forecast

File: `ml/tbats_model.py`

Purpose: forecasts traffic with weekly seasonality and ARMA-style error terms.

Plain-language explanation: TBATS is another time-series model. It is often
used when the data has seasonal patterns and changing trends.

Saved model:

- `ml/artifacts/forecast_models/tbats.joblib`

Saved outputs:

- `ml/artifacts/forecast_tbats_30d.csv`
- `ml/artifacts/forecast_tbats_90d.csv`
- `ml/artifacts/tbats_summary.json`

### 10. Quantile Regression Forecasts

File: `ml/quantile.py`

Purpose: predicts a lower bound, middle estimate, and upper bound for traffic.

Plain-language explanation: instead of only saying "we expect 60 users", this
model tries to say "a low case is 45, a middle case is 60, and a high case is
85." This is useful because forecasts should include uncertainty.

Saved models:

- `ml/artifacts/forecast_models/qr_q10.joblib`
- `ml/artifacts/forecast_models/qr_q50.joblib`
- `ml/artifacts/forecast_models/qr_q90.joblib`

Saved outputs:

- `ml/artifacts/forecast_quantile_30d.csv`
- `ml/artifacts/quantile_summary.json`

### 11. Walk-Forward Backtest

File: `ml/backtest.py`

Purpose: evaluates forecast models repeatedly over time.

Plain-language explanation: instead of testing a model once, this script slides
through the recent history, retrains the model, and checks how well it predicts
the next 30 days. This is a more honest test of forecasting reliability.

Models compared:

- Persistence baseline
- Ridge regression
- Holt-Winters

Saved outputs:

- `ml/artifacts/backtest_summary.json`
- `ml/artifacts/backtest_per_horizon.csv`
- `ml/artifacts/charts/07_backtest_horizons.png`

### 12. Channel Forecast

File: `ml/channel_forecast.py`

Purpose: forecasts future new users by acquisition channel.

Plain-language explanation: this separates traffic sources such as Direct,
Organic Search, Organic Social, and Referral. It helps answer "where will the
next users probably come from?"

Model used:

- Holt-Winters per channel, with channel shares.

Saved outputs:

- `ml/artifacts/channel_forecasts.csv`
- `ml/artifacts/channel_summary.json`
- `ml/artifacts/charts/12_channel_forecasts.png`

### 13. New-vs-Returning User Forecast

File: `ml/user_type_forecast.py`

Purpose: forecasts new users separately from returning users.

Plain-language explanation: total traffic can hide the real issue. If new users
fall, acquisition is the problem. If returning users fall, retention or
engagement is the problem.

Model used:

- Holt-Winters for new users.
- Holt-Winters for returning users.

Saved outputs:

- `ml/artifacts/user_type_forecast.csv`
- `ml/artifacts/user_type_summary.json`
- `ml/artifacts/charts/13_user_type_forecast.png`

### 14. Isolation Forest Anomaly Detection

File: `ml/anomaly.py`

Purpose: identifies unusual traffic days.

Plain-language explanation: this model looks for days that do not behave like
normal days. A flagged day might be a campaign, a site issue, a bot spike, a
news event, or a data problem.

Saved model:

- `ml/artifacts/anomaly_models/isolation_forest.joblib`

Saved outputs:

- `ml/artifacts/anomalies.csv`
- `ml/artifacts/anomaly_summary.json`
- `ml/artifacts/charts/04_anomalies.png`

### 15. Cohort Retention Decay Model

File: `ml/retention.py`

Purpose: models how quickly weekly cohorts stop returning.

Plain-language explanation: a cohort is a group of users who first appeared in
the same week. This model estimates how fast that group shrinks over later
weeks.

Model used:

- Exponential decay curve: `R(w) = A * exp(-w/tau) + B`

Saved model:

- `ml/artifacts/retention_models/cohort_decay.joblib`

Saved outputs:

- `ml/artifacts/retention_summary.json`
- `ml/artifacts/charts/06_retention_curves.png`

### 16. Content Clustering Model

Files:

- `ml/content.py`
- `analysis/content_journeys/run.py`
- `notebooks/upoplis_intial_eda.ipynb`

Purpose: groups similar page titles into content clusters.

Plain-language explanation: the model converts page titles into numbers based
on their words, then groups similar pages together. This helps identify content
areas such as home pages, groups, profiles, messages, medical content, or admin
pages.

Models used:

- TF-IDF text vectorizer.
- KMeans clustering.
- UMAP visualization in the notebook/content analysis.

Saved models:

- `ml/artifacts/content_models/tfidf.joblib`
- `ml/artifacts/content_models/kmeans.joblib`

Saved outputs:

- `ml/artifacts/content_clusters.csv`
- `ml/artifacts/content_summary.json`
- `analysis/content_journeys/content_umap.csv`
- `analysis/content_journeys/CONTENT_JOURNEYS.md`

### 17. Surge Attribution Logistic Regression

File: `ml/surge_attribution.py`

Purpose: estimates which calendar conditions are associated with surge days.

Plain-language explanation: this model asks whether certain calendar features,
such as school year, holidays, month, or season, are linked with high-traffic
periods.

Model used:

- Logistic regression.

Saved model:

- `ml/artifacts/surge_models/logistic.joblib`

Saved outputs:

- `ml/artifacts/surge_attribution_summary.json`
- `ml/artifacts/surge_periods.csv`
- `ml/artifacts/charts/14_surge_attribution.png`

### 18. Causal Impact / Counterfactual Surge Model

File: `ml/causal_impact.py`

Purpose: estimates how much extra traffic appeared after the October 2025 surge
compared with what would have happened without the surge.

Plain-language explanation: it trains a forecast on the period before the surge
and then asks, "what would traffic have looked like if the old pattern had
continued?" The difference between actual traffic and that forecast is the
estimated impact.

Model used:

- Holt-Winters counterfactual forecast.

Saved outputs:

- `ml/artifacts/causal_impact_series.csv`
- `ml/artifacts/causal_impact_summary.json`
- `ml/artifacts/charts/11_causal_impact.png`

### 19. Grant Impact Summary

File: `ml/grant_impact.py`

Purpose: packages model outputs and business metrics for grant/funding
communication.

Plain-language explanation: this is less a standalone ML model and more a
reporting layer. It summarizes reach, usage, traffic sources, and mission
alignment in funder-friendly terms.

Saved outputs:

- `ml/artifacts/grant_impact_summary.json`
- `ml/artifacts/charts/15_grant_impact.png`

### 20. Daily Monitoring Forecast

Files:

- `ml/monitor.py`
- `ml/weekly_report.py`

Purpose: checks whether recent traffic is meaningfully above or below expected
traffic.

Plain-language explanation: this is the operational version of forecasting. It
can be used in a scheduled job to say "yesterday was normal" or "yesterday was
unusual and should be investigated."

Model used:

- Holt-Winters, with fallbacks when there is not enough data.

Saved/report outputs:

- Weekly markdown reports in `reports/`

## Synthetic-Event ML Models

The repo also contains an event-level ML pipeline under:

```text
analysis/ml_pipeline/
```

These models use synthetic events from:

```text
data/synthetic/events.parquet
data/synthetic/users.parquet
```

Why synthetic data exists: the GA4 CSV is mostly aggregate data. Many useful
models need user-level event data, such as one row per session or per user. The
synthetic data provides a realistic stand-in so the modeling code can be built
and tested before a real BigQuery export is available.

### 21. Cohort Retention Curves on Synthetic Events

Files:

- `analysis/ml_pipeline/models.py`
- `analysis/ml_pipeline/run.py`

Purpose: measures what fraction of each user cohort returns after each day.

Plain-language explanation: this answers "of the users who started this week,
how many came back after 1 day, 7 days, 14 days, etc.?"

Saved outputs:

- `analysis/ml_pipeline/cohort_retention.csv`
- `analysis/ml_pipeline/charts/01_cohort_retention_curves.png`

### 22. Retention by Role

Files:

- `analysis/ml_pipeline/models.py`
- `analysis/ml_pipeline/run.py`

Purpose: compares retention across user types, such as hospitalized children,
family members, alumni, professionals, and bots.

Plain-language explanation: not all users should behave the same way. A
hospitalized child may naturally stop using the platform after discharge, while
an alumni or family user may have a different pattern.

Saved outputs:

- `analysis/ml_pipeline/retention_by_role.csv`
- `analysis/ml_pipeline/charts/02_retention_by_role.png`

### 23. Dual-Outcome Retention Validation

Files:

- `upopolis/retention.py`
- `analysis/ml_pipeline/models.py`

Purpose: separates "did not return because the child was discharged" from "did
not return because the user churned."

Plain-language explanation: on a hospital platform, non-return is not always
bad. A child leaving the hospital may stop logging in for a good reason. This
modeling idea prevents the analysis from treating healthy discharge as product
failure.

Saved outputs:

- `analysis/ml_pipeline/charts/03_dual_outcome_validation.png`
- Included in `analysis/ml_pipeline/artifacts.json`

### 24. Kaplan-Meier Survival Model

Files:

- `analysis/ml_pipeline/models.py`
- `analysis/ml_pipeline/run.py`

Purpose: estimates how long different user groups remain active.

Plain-language explanation: survival analysis is a way to model "time until an
event." Here the event is becoming inactive or churned.

Saved outputs:

- `analysis/ml_pipeline/charts/04_kaplan_meier.png`
- Included in `analysis/ml_pipeline/artifacts.json`

### 25. Cox Proportional Hazards Model

Files:

- `analysis/ml_pipeline/models.py`
- `analysis/ml_pipeline/run.py`

Purpose: estimates which factors increase or decrease churn risk.

Plain-language explanation: this model asks questions like "are bot users more
likely to disappear quickly?" or "does Island usage relate to longer activity?"

Saved outputs:

- `analysis/ml_pipeline/cox_summary.csv`
- `analysis/ml_pipeline/charts/05_cox_forest.png`

### 26. Churn Prediction Logistic Regression

Files:

- `analysis/ml_pipeline/models.py`
- `analysis/ml_pipeline/run.py`

Purpose: predicts whether a user will churn based on early behavior.

Plain-language explanation: this model looks at the first few days of activity
and tries to guess whether a user will keep using the platform.

Important caveat: the existing synthetic-pipeline report warns that this churn
model is weak on the available feature set. It should not be treated as a
deployment-ready churn model.

Saved outputs:

- Included in `analysis/ml_pipeline/artifacts.json`
- Described in `analysis/ml_pipeline/ML_PIPELINE.md`

### 27. RFM Segmentation

Files:

- `analysis/ml_pipeline/models.py`
- `analysis/ml_pipeline/run.py`

Purpose: groups users by recency, frequency, and engagement.

Plain-language explanation:

- Recency: how recently did the user visit?
- Frequency: how often did the user visit?
- Monetary/engagement proxy: how much did the user do?

The output labels users as segments such as Champion, Loyal, At-risk,
New/Promising, Lost, and Hibernating.

Saved outputs:

- `analysis/ml_pipeline/rfm.csv`
- `analysis/ml_pipeline/charts/06_rfm_segments.png`

### 28. Bot-Impact Comparison

Files:

- `analysis/ml_pipeline/run.py`
- `analysis/ml_pipeline/ML_PIPELINE.md`

Purpose: compares retention with bots included versus bots removed.

Plain-language explanation: if bot users behave very differently from human
users, including them can make retention look worse or better than it really is.
This analysis shows how much the answer changes when suspected bots are
excluded.

Saved outputs:

- `analysis/ml_pipeline/charts/07_bot_impact.png`
- Included in `analysis/ml_pipeline/artifacts.json`

## Other Analysis Models

### 29. Data-Quality Bot-Suspicion Score

Files:

- `analysis/dq_audit/run.py`
- `analysis/dq_audit/DATA_QUALITY_REPORT.md`

Purpose: scores whether the GA4 export looks contaminated by bot or crawler
traffic.

Plain-language explanation: this is a rule-based scoring system, not a trained
ML model. It combines signals like engagement time, new-user ratio, country
concentration, and suspicious page titles.

Saved outputs:

- `analysis/dq_audit/artifacts.json`
- `analysis/dq_audit/charts/02_bot_signals.png`
- `analysis/dq_audit/DATA_QUALITY_REPORT.md`

### 30. Regime Detection / Change-Point Detection

Files:

- `analysis/regime_detection/run.py`
- `analysis/full_history/run.py`

Purpose: finds periods where the traffic pattern changes.

Plain-language explanation: this looks for breakpoints in the timeline, such as
a long plateau, a surge, a peak, and a cooldown.

Models/algorithms used:

- `ruptures.Binseg` binary segmentation.
- Median absolute deviation anomaly detection.

Saved outputs:

- `analysis/regime_detection/reconstructed_dau.csv`
- `analysis/regime_detection/artifacts.json`
- `analysis/full_history/daily_dau.csv`
- `analysis/full_history/artifacts.json`

## How To Think About The Models

For a non-ML reader, the models fall into five families:

### Forecasting models

These try to predict future daily active users.

Examples:

- Persistence
- Seasonal naive
- Ridge regression
- Random forest
- Gradient boosting
- Holt-Winters
- Prophet
- TBATS
- Quantile regression
- SARIMAX helper

Use these for questions like:

- What might traffic look like next week?
- Is current traffic above or below expectation?
- How uncertain is the forecast?

### Anomaly models

These try to identify days that look unusual.

Examples:

- Isolation Forest
- MAD-based anomaly detection

Use these for questions like:

- Was March 25 unusual?
- Did a spike come from real outreach, a crawler, or a tracking issue?

### Retention and churn models

These try to understand whether users come back.

Examples:

- Cohort retention decay
- Dual-outcome retention
- Kaplan-Meier survival
- Cox proportional hazards
- Churn logistic regression

Use these for questions like:

- Do users return after their first visit?
- Which user groups remain active longer?
- Are we accidentally treating healthy discharge as churn?

### Content models

These group and map pages.

Examples:

- TF-IDF + KMeans
- UMAP visualization

Use these for questions like:

- What content areas exist?
- Which pages dominate usage?
- Are users mostly visiting mission-aligned content, admin pages, login pages,
  or noisy crawler paths?

### Data-quality and bot models

These check whether the data can be trusted.

Examples:

- Bot-suspicion score
- Bot-impact retention comparison

Use these before drawing strategic conclusions.

## Recommended Workflow For Future Work

If you are building on this repo, follow this order:

1. Start with `notebooks/upoplis_intial_eda.ipynb`.
2. Confirm that the source data is `data/full_data.csv`.
3. Run the parser checks:

   ```bash
   .venv/bin/python -m upopolis validate
   .venv/bin/python -m upopolis sections
   ```

4. Review the traffic-quality audit notebook and outputs:

   ```text
   notebooks/bot_traffic_quality_audit.ipynb
   analysis/bot_traffic_quality_audit/audit_summary.json
   ```

5. Review the bot-aware engagement baseline:

   ```text
   notebooks/bot_aware_engagement_baseline.ipynb
   analysis/bot_aware_engagement_baseline/bot_aware_engagement_summary.json
   ```

6. Decide what counts as meaningful engagement and possible disengagement.
7. Use `streamlit_app.py` for presentation.
8. Use `ml/` scripts only after you understand the target metric you want to
   model.
9. If user-level data becomes available, adapt `analysis/ml_pipeline/` from
   synthetic events to real BigQuery events.

## Common Commands

Run core CLI summaries:

```bash
.venv/bin/python -m upopolis summary
.venv/bin/python -m upopolis countries
.venv/bin/python -m upopolis channels
.venv/bin/python -m upopolis retention
```

Build feature matrix:

```bash
PYTHONPATH=. .venv/bin/python -m ml.features
```

Train core forecasting models:

```bash
PYTHONPATH=. .venv/bin/python -m ml.forecast
```

Run walk-forward backtest:

```bash
PYTHONPATH=. .venv/bin/python -m ml.backtest
```

Run anomaly detection:

```bash
PYTHONPATH=. .venv/bin/python -m ml.anomaly
```

Run content clustering:

```bash
PYTHONPATH=. .venv/bin/python -m ml.content
```

Run retention model:

```bash
PYTHONPATH=. .venv/bin/python -m ml.retention
```

Run data-quality audit:

```bash
PYTHONPATH=. .venv/bin/python analysis/dq_audit/run.py
```

Open the notebook-based traffic-quality and bot-aware baseline analyses:

```bash
jupyter notebook notebooks/bot_traffic_quality_audit.ipynb
jupyter notebook notebooks/bot_aware_engagement_baseline.ipynb
```

Run synthetic-event ML pipeline:

```bash
PYTHONPATH=. .venv/bin/python -m analysis.ml_pipeline.run
```

## Repository Map

```text
.
|-- notebooks/
|   |-- upoplis_intial_eda.ipynb     Main EDA notebook
|   |-- bot_traffic_quality_audit.ipynb
|   `-- bot_aware_engagement_baseline.ipynb
|-- streamlit_app.py                 Interactive Streamlit port of notebook
|-- data/
|   |-- full_data.csv                Main long GA4 export
|   `-- synthetic/                   Synthetic events, users, calibration
|-- upopolis/                        Shared parser, quality, retention helpers
|-- ml/                              Forecasting, anomaly, content, retention models
|   `-- artifacts/                   Saved model outputs, charts, summaries
|-- analysis/
|   |-- bot_traffic_quality_audit/   Notebook outputs for traffic quality
|   |-- bot_aware_engagement_baseline/
|   |                                  Notebook outputs for bot-aware metrics
|   |-- dq_audit/                    Data-quality and bot-suspicion audit
|   |-- content_journeys/            Content/page analysis
|   |-- regime_detection/            Change-point and anomaly analysis
|   |-- full_history/                Synthetic full-history analysis
|   |-- ml_pipeline/                 Synthetic event-level ML pipeline
|   `-- synthetic_events/            Synthetic event documentation
|-- simulation/                      Synthetic data generator
|-- dashboard/                       Static HTML dashboards
|-- tests/                           Unit tests
|-- project-extension-ideas.md       Future model ideas and critique
|-- upopolis_report_v2.md            Consolidated report
|-- upopolis_ml_report.md            Earlier ML report
|-- ML_RESULTS_FOR_KHLF.md           Plain-language model results
`-- README.md                        This guide
```

## What To Improve Next

High-value next steps:

1. Review the bot-aware baseline with the Upopolis/KHLF team and agree on what
   counts as meaningful engagement.
2. Define possible disengagement carefully, separating concerning drop-off from
   healthy discharge, recovery, or one-time informational use.
3. Add bot-aware metrics and caveats to `streamlit_app.py` so presentation
   views do not rely only on raw GA4 traffic.
4. Create a clean `likely_human_dau` or `bot_aware_dau` target before
   retraining forecasts.
5. Replace synthetic-event assumptions with real GA4 BigQuery event export when
   available.
6. Continue treating retention carefully: on a pediatric hospital platform,
   non-return can mean recovery/discharge, not product failure.
