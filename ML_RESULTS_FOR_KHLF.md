# Upopolis ML Results — Plain English

A non-technical summary of the machine learning models built for KHLF's
Upopolis platform. No jargon. Each model gets the same five-question
treatment:

1. **What does it do?**
2. **What data did it learn from?**
3. **How well does it work?**
4. **What does it tell us about Upopolis?**
5. **What should KHLF do with this?**

If you only read one section, read **Section 2 — The 90-day forecast**
and **Section 4 — Anomaly detection**. Those are the two most useful
outputs for day-to-day decisions.

---

> **Data update (2026-12-09, local test).** The canonical input is now the
> June 1, 2023 to December 9, 2026 GA4 export (1,288 days; models use 1,287 complete days). The headline table below is refreshed from the regenerated `ml/artifacts/`. The detailed sections after it still describe the April 13, 2026 run and have not been rewritten.
> **Traffic warning.** GA4's country report shows the October 2025 "surge" was
> 59% China, and April–December 2026 traffic was 72% Singapore plus China, with
> engagement rates under 1% (Canada: 51–57%). The August 20–21, 2026 spike was
> 97% Singapore. Treat surge-era growth as mostly automated traffic, not reach.
> The ML models are trained on raw, unfiltered DAU. See `README.md` for the
> bot-aware and conservative baselines.

## The numbers that matter, in one place

| Thing | Value |
|---|---|
| Days of history we trained on | **1,287 days** (Jun 1 2023 → Dec 8 2026; the partial export day is dropped) |
| Total new users in that history | **57,426** raw; **31,399** bot-aware (GA4 counts devices, not people) |
| Highest single-day active users | **1,680** (Aug 21 2026, likely bot spike; previous peak 352 on Feb 11 2026) |
| Average daily active users overall | **49** |
| Average daily active users in the last 30 days | **68** (raw) |
| Best forecasting model on the last 30 days | **Gradient boosting**, MAE 21.3 |
| Average error of the chosen forecast model | **±21 users per day** |
| Days flagged as unusual by the anomaly model | **38 of 1,287** (3%) |
| Number of distinct content topics found | **13 clusters** |
| Cohort retention plateau (long-term return rate) | **~0.14%** (Oct 25 to Dec 5 2026 cohorts) |
| Forecast for the next 90 days (mean DAU) | **~75 per day** (Holt-Winters, Dec 9 2026 → Mar 8 2027; raw, includes automated traffic) |

---

## 1. What we built (the short version)

Five separate machine learning models, all trained on the real GA4
data file at `data/full_data.csv`:

1. **Forecasting model** — predicts how many users will visit Upopolis
   tomorrow, next week, next month, and next 90 days.
2. **Anomaly detector** — flags days where something unusual happened
   (a spike, a crash, an unexpected change).
3. **Content clustering** — groups Upopolis pages into 13 topic
   buckets so the team can see which kinds of content get the most
   attention.
4. **Cohort retention model** — fits a curve to how many new users
   come back week 1, week 2, week 3, etc.
5. **Geographic and channel summaries** — descriptive only, used to
   feed the dashboard.

All five are trained scripts that produce saved model files under
`ml/artifacts/`. They can be re-run on new data without code changes.

---

## 2. The 90-day forecast (the most useful output)

### What does it do?
Predicts daily active users for the next 90 days, with a confidence
range so the team can plan for the best and worst cases.

### What data did it learn from?
The last 365 days of real DAU history (Apr 2025 – Apr 2026), which
includes the full surge, peak, and cooldown cycle.

### How well does it work?
We compared **6 different forecasting approaches** on the last 30
days of real data (Mar 14 – Apr 13 2026). Each model was trained on
everything before that 30-day window, then asked to predict it.

| Model | Average error per day | Best model? |
|---|---:|:---:|
| **Persistence** ("today = yesterday") | **20 users** | ★ best |
| Ridge regression | 24 users | second |
| Holt-Winters seasonal smoothing | 31 users | third |
| Seasonal naive (4-week average) | 55 users | |
| Gradient Boosting | 55 users | |
| Random Forest | 68 users | |

**The simplest possible model wins.** "Today's DAU will look like
yesterday's DAU" beats every fancy model. That's because Upopolis's
daily numbers are very strongly tied to the previous day — there's
no long-range dependency for the model to exploit.

For the 90-day forecast we use **Holt-Winters** instead of persistence,
because persistence can only predict one day ahead. Holt-Winters
captures the weekly pattern (Wednesday peaks, weekend troughs) and
extrapolates the recent trend.

### What does it tell us about Upopolis?
The forecast for the next 90 days (May – July 2026) projects a mean
DAU of about **55 per day**, with the 80% confidence range running
from roughly 30 to 95 users on any given day. The total number of
unique users we expect to see across all 90 days is approximately
**4,900**.

This is consistent with the cooldown regime that started in March
2026 — the platform is settled into a lower steady state, not still
declining.

### What should KHLF do with this?
- **Use it as a sanity check.** Each week, compare the actual DAU
  for the past 7 days against the forecast band. If actuals stay
  inside the 80% band, things are normal. If they fall outside, ask
  why.
- **Use it for planning.** If you're preparing a campaign, a webinar,
  or a partnership launch, the forecast gives you a baseline. You can
  measure the campaign's effect by how much DAU went above the
  forecast.
- **Don't over-trust the long tail.** The further out the forecast
  goes (60-90 days), the wider the confidence band. Treat day-1 to
  day-30 as a real forecast, day-31 to day-90 as a rough expectation.

![90-day forecast](ml/artifacts/charts/03_90day_forecast.png)

---

## 3. Forecasting model accuracy — how the comparison was done

We held out the last 30 days of real data, trained each model on
everything before, and asked it to predict those 30 days. This is
called a *held-out test*. It's the fairest way to measure forecast
accuracy.

The 30-day test window happens to include the March 25 spike (205
DAU) and a wide range of other days from 16 to 87. Models that
predicted close to the right number scored well. Models that
extrapolated old surge values into the cooldown period scored badly.

![model scorecard](ml/artifacts/charts/01_model_scorecard.png)

![predictions vs actual](ml/artifacts/charts/02_predictions_vs_actual.png)

**Key takeaway:** simple models that follow the most recent trend
beat complex models that try to learn complicated patterns. This is
a well-known result in time-series forecasting, and it means KHLF
doesn't need an expensive ML pipeline to forecast Upopolis traffic
— a good baseline is most of the way there.

---

## 4. Anomaly detection — which days were unusual?

### What does it do?
Looks at every day in the 1,048-day history and flags the ones that
don't fit the normal pattern. It uses 8 features per day: DAU, new
users, engagement time, day of week, month, the day's distance from
the 7-day average, and the change from yesterday and from a week ago.

### What model?
Isolation Forest from scikit-learn. 300 trees, contamination
parameter set to 3% (so we expect about 31 anomalies in 1,048 days).

### How well does it work?
We can't directly measure accuracy because we don't have ground-
truth labels for which days were "really" unusual. But the model's
top results match exactly what a human would flag:

| Date | DAU | What was happening |
|---|---:|---|
| 2026-02-11 | **352** | The all-time peak — the existing report's max DAU |
| 2026-01-21 | 288 | Major surge spike |
| 2025-11-28 | 291 | November surge spike |
| 2026-02-03 | 257 | Pre-peak spike |
| 2025-10-20 | 183 | First day of the surge |
| 2025-12-03 | 219 | December spike |
| **2026-03-25** | **205** | The unexplained March 25 anomaly |
| 2026-02-05 | 263 | Pre-peak spike |
| 2026-02-09 | 204 | Two days before peak |
| 2025-11-02 | 202 | November surge |

**31 anomalies total** over 1,048 days. Most are spikes during the
Oct 2025 – Feb 2026 surge. The most interesting one is the **March
25 2026** spike — it sits inside the cooldown period and there's no
obvious cause. The team should check the calendar for that date
(was there a webinar? a press mention? a partnership go-live?). A
3× one-day boost from an unknown source is worth replicating.

### What should KHLF do with this?
- **Run the detector weekly** on new data. Whenever a day is flagged,
  ask why. If it's a known event, log it. If it's not, investigate.
- **Build a calendar** of the 31 historical anomalies and try to
  match each one to a real-world event (webinar, press, social post,
  hospital partnership, school break). Whichever ones you can
  attribute to specific causes are templates for things you can do
  on purpose.

![anomalies](ml/artifacts/charts/04_anomalies.png)

---

## 5. Content clustering — what topics live on Upopolis?

### What does it do?
Reads all 2,671 page titles from Upopolis, groups them into 13
topic clusters, and ranks each cluster by how many views it gets.

### How was the number of clusters chosen?
Automatically. We tried 5 through 13 clusters and kept the value
with the highest silhouette score (a measure of how cleanly groups
separate). 13 won.

### What were the 13 clusters?

| # | Cluster name (auto-generated) | Pages | Views | Share |
|---|---|---:|---:|---:|
| 3 | upopolis / events / settings | 1,034 | 56,752 | 57.9% |
| 12 | **home / crew / équipe** | 109 | 26,240 | **26.8%** |
| 6 | groups / activity | 187 | 5,928 | 6.0% |
| 10 | upal / claire upal | 52 | 1,927 | 2.0% |
| 11 | things upopolis | 22 | 1,632 | 1.7% |
| 2 | upop / krista / manager | 81 | 1,051 | 1.1% |
| 1 | jes / upop coordinator | 28 | 926 | 0.9% |
| 4 | friends / requests | 114 | 832 | 0.9% |
| 7 | admin / alithya | 60 | 759 | 0.8% |
| 5 | notifications | 78 | 621 | 0.6% |
| 0 | profile / change photo | 182 | 614 | 0.6% |
| 8 | media / sarah | 106 | 508 | 0.5% |
| 9 | nikunj mistry | 28 | 175 | 0.2% |

### What does it tell us about Upopolis?
Two things stand out:

1. **The "Crew / Équipe" cluster is 27% of all views.** This is the
   disease-specific support communities (Crohn's & Colitis Crew,
   Cardiology Crew, Cancer Crew, Scoliosis Crew, etc.) — many of
   them with English/French parallel pages. The fact that these get
   over a quarter of all views means the support communities are
   doing real work. They are the highest-traffic mission-aligned
   content on the platform.

2. **Cluster 3 is too generic.** It's a catch-all for "everything
   that didn't fit the other clusters" — the events page, settings
   pages, top-level navigation. 58% of views landing here means the
   clustering can't tell them apart structurally. A better future
   model would use page body text, not just titles.

3. **Several clusters are named after staff members** (Krista, Jes,
   Sarah, Claire, Nikunj). These are page titles with the staff
   member's name in them — group activity feeds, message threads,
   author bylines. They each get under 2% of views but show that
   private/social content has its own structure.

### What should KHLF do with this?
- **Promote the Crew communities.** They're already 27% of traffic.
  Featuring them on the home page would lift them further.
- **Investigate the "generic" cluster 3.** It's too big and too
  vague. With body-text data (not just titles) we could split it
  into proper topic groups.
- **Audit the staff-name clusters.** Some of these may be the same
  PII issue we found earlier — staff names appearing in page titles
  flowing into analytics. Worth a privacy review.

![content clusters](ml/artifacts/charts/05_content_clusters.png)

---

## 6. Retention curve fitting — how fast do users drop off?

### What does it do?
For each weekly cohort of new users (the last 6 cohorts in the data,
from Mar 1 to Apr 11 2026), we fit a curve of the form
**R(week) = A · exp(−week/τ) + B**, where:

- **A** is how much of the cohort drops in the early period
- **τ** ("tau") is the speed of the early dropoff
- **B** is the long-term retained fraction

### How does it work?
Standard non-linear least-squares curve fitting using `scipy`.
Each cohort gets its own three-parameter fit. We then take the
median of the parameters across cohorts as the "average cohort"
behavior.

### What does it tell us about Upopolis?
Across the 6 cohorts:

| Parameter | Median value | Plain English |
|---|---:|---|
| A | 99.6% | Almost everyone drops out... |
| τ | 0.16 weeks (~1.1 days) | ...within about a day of their first visit |
| B | 0.4% | The long-term retained fraction is 0.4% |

**The retention curve is essentially a cliff.** From day 1 to day 2,
the cohort goes from 100% → ~5%. By Week 1, it's down to ~1%. By
Week 2 onward, it stabilizes at about 0.4%.

### What should KHLF do with this?
This is the same finding as before, but now with a real model
behind it: **the platform loses 99% of arriving users within their
first day**. The 0.4% who stick are the people who become regular
users, and they're the ones the platform exists to serve.

Three actions:
1. **Focus product changes on the first 24 hours.** Anything that
   gets a new user to come back on Day 2 has roughly 100× more
   leverage than anything aimed at Day 30+ users.
2. **Treat the 0.4% as champions.** They're the people who
   experienced enough value on first visit to commit. Survey them.
   Find out what hooked them. Replicate it for new arrivals.
3. **Stop reporting "average return rate."** Aggregate retention
   averages over a population that is 99.6% one-time visitors and
   0.4% loyal users. The average is dominated by the one-time
   visitors and tells you nothing about the loyal cohort.

![retention curves](ml/artifacts/charts/06_retention_curves.png)

---

## 7. The full 1,048-day history (for context)

This is the chart that puts everything else in context. The whole
2-year-and-10-month timeline of Upopolis daily active users.

![full history](ml/artifacts/charts/00_full_history.png)

You can clearly see:

- **Plateau** from June 2023 to September 2025 (~25 DAU baseline)
- **Surge** beginning October 2025 (the platform went from ~30 DAU
  to over 100 in 8 weeks)
- **Peak** February 11 2026 at 352 DAU
- **Cooldown** through March and April 2026, settling around 50 DAU

The forecast says the platform will stay near 50-60 DAU through July
2026 unless something specific happens to push it back up.

---

## What's saved on disk

All trained models live under `ml/artifacts/`:

```
ml/artifacts/
├── features.parquet              ← daily feature matrix
├── forecast_models/
│   ├── ridge.joblib              ← Ridge regression
│   ├── random_forest.joblib      ← Random Forest
│   ├── gradient_boosting.joblib  ← HistGradientBoosting
│   └── holt_winters.joblib       ← Holt-Winters fitted state
├── forecast_metrics.json         ← per-model accuracy on the test set
├── forecast_predictions.csv      ← actual vs predicted on the test set
├── forecast_hw_90d.csv           ← 90-day forecast with confidence bands
├── forecast_ridge_90d.csv        ← Ridge iterative forecast
├── forecast_90d_summary.json     ← forecast summary stats
├── anomaly_models/
│   └── isolation_forest.joblib   ← anomaly detector
├── anomalies.csv                 ← list of 31 flagged days
├── anomaly_summary.json          ← anomaly summary stats
├── content_models/
│   ├── tfidf.joblib              ← TF-IDF vectorizer
│   └── kmeans.joblib             ← k=13 KMeans
├── content_clusters.csv          ← page → cluster assignment
├── content_summary.json          ← cluster summary
├── retention_models/
│   └── cohort_decay.joblib       ← per-cohort decay fit + median params
├── retention_summary.json        ← cohort fit details + 12-week prediction
└── charts/                       ← all 7 plots used in this report
```

To load any model from Python:
```python
import joblib
ridge = joblib.load("ml/artifacts/forecast_models/ridge.joblib")
isolation = joblib.load("ml/artifacts/anomaly_models/isolation_forest.joblib")
tfidf = joblib.load("ml/artifacts/content_models/tfidf.joblib")
kmeans = joblib.load("ml/artifacts/content_models/kmeans.joblib")
```

## How to retrain everything from scratch

```bash
PYTHONPATH=. .venv/bin/python -m ml.features    # build the feature matrix
PYTHONPATH=. .venv/bin/python -m ml.forecast    # train 6 forecasting models
PYTHONPATH=. .venv/bin/python -m ml.predict     # generate the 90-day forecast
PYTHONPATH=. .venv/bin/python -m ml.anomaly     # train anomaly detector
PYTHONPATH=. .venv/bin/python -m ml.content     # train content clusters
PYTHONPATH=. .venv/bin/python -m ml.retention   # fit cohort retention curves
PYTHONPATH=. .venv/bin/python -m ml.make_charts # regenerate all charts
```

Total runtime end-to-end: about 90 seconds on a laptop.

---

*This is the single document KHLF should read first. The other
documents in the repo (DATA_QUALITY_REPORT.md, CONTENT_JOURNEYS.md,
REGIME_DETECTION.md, ML_PIPELINE.md, upopolis_report_v2.md) go
deeper on specific parts but use more technical language. This
document covers the same ground in plain English.*
