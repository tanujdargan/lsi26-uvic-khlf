# Upopolis ML for Social Impact — Full Analysis Report

> **Data update (2026-12-09, local test).** The canonical input is now the
> June 1, 2023 to December 9, 2026 GA4 export (1,288 days). This report describes an April 2026 snapshot and has not been rewritten; current numbers are in `README.md` and the regenerated `analysis/` and `ml/artifacts/` outputs.
> **Traffic warning.** GA4's country report shows the October 2025 "surge" was
> 59% China, and April–December 2026 traffic was 72% Singapore plus China, with
> engagement rates under 1% (Canada: 51–57%). The August 20–21, 2026 spike was
> 97% Singapore. Treat surge-era growth as mostly automated traffic, not reach.
> The ML models are trained on raw, unfiltered DAU. See `README.md` for the
> bot-aware and conservative baselines.

**Platform:** Upopolis (GA4 Property)
**Data range:** June 15, 2023 – April 10, 2026 (1,031 days)
**Prepared:** April 10, 2026

---

## Executive Summary

Upopolis has experienced three distinct growth phases over its tracked lifetime: a long plateau (~25 DAU, Jun 2023–Sep 2025), a major surge (peak 352 DAU, Oct 2025–Feb 2026), and a current cooldown (Mar–Apr 2026, –51% from peak). The platform has acquired 36,859 total new users organically — almost entirely through Direct traffic and Organic Search — with zero paid acquisition spend and zero revenue to date.

The single most critical finding: **retention is 15.9%**. 84% of users who arrive never return. The platform is excellent at drawing users in and very poor at keeping them. All growth strategies below are anchored to fixing this first.

---

## Dataset Overview

| Metric | Value |
|---|---|
| Date range | Jun 15, 2023 – Apr 10, 2026 |
| Total days tracked | 1,031 |
| Average daily active users | 40.5 |
| Peak daily active users | 352 (Feb 11, 2026) |
| Total new users | 36,859 |
| Average return rate | 15.9% |
| New user fraction | 84.1% |
| Total revenue | $0.00 |
| 2023 avg DAU | 27.6 |
| 2024 avg DAU | 25.8 |
| 2025 avg DAU | 45.5 |
| 2026 avg DAU (YTD) | 101.9 |

### Top acquisition channels

| Channel | New Users | Share |
|---|---|---|
| Direct | 20,593 | 56% |
| Organic Search | 14,751 | 40% |
| Organic Social | 925 | 3% |
| Referral | 583 | 2% |
| Paid Search | 1 | <1% |

### Top markets

| Country | Active Users | Share |
|---|---|---|
| China | 10,756 | 29.5% |
| USA | 8,639 | 23.7% |
| Canada | 8,310 | 22.8% |
| Singapore | 2,259 | 6.2% |
| UK | 972 | 2.7% |
| India | 878 | 2.4% |
| Australia | 368 | 1.0% |
| Germany | 323 | 0.9% |

---

## Key Diagnostic Findings

### 1. Retention crisis
84.1% of users never return after their first visit. The average returning-user count is only ~4.8/day despite 35.8 new users/day arriving. This is the leaky bucket problem — no amount of acquisition growth will compound if users don't return.

### 2. Surge identification and cooldown
The Oct 2025 inflection was dramatic: growth went from ~29 DAU (Sep 2025) to ~109 DAU (Nov 2025) in 8 weeks, a +275% jump. The cause is unknown from this dataset alone. February 2026 peaked at 153 DAU average. March–April 2026 reversed sharply (–51% in one month). Understanding this surge trigger is priority research.

### 3. Weekday vs. weekend cliff
Wednesday peaks at 50.1 average active users; Sunday troughs at 28.6. A 43% drop from mid-week to weekend indicates a school/student or professional user base. Content and campaigns should align to weekday rhythms.

### 4. Geographic concentration risk
China (29.5%), USA (23.7%), Canada (22.8%) = 76% of traffic. No evidence of localization investment for the largest market (China). Singapore at 6.2% is disproportionately high relative to population — potentially a student hub.

### 5. Zero revenue
$0 across 1,031 days. Pre-monetization is a valid phase, but it means no behavioral signal from paying users and no sustainability runway from product revenue.

### 6. Channel concentration risk
96% of all new users come from two channels (Direct + Organic Search). Organic Social and Referral are negligible. The platform has no viral or paid growth engine — growth depends entirely on SEO and word-of-mouth.

---

## ML Model Architectures

---

### Model 1: Cohort Retention (D1/D7/D30/D90)

**Goal:** Measure the percentage of users from each weekly cohort who return on day 1, 7, 30, and 90 after first visit. Identify the "aha moment" threshold — the day-N after which users become long-term retained.

**Why it matters for Upopolis:** Current aggregate retention of 15.9% is an average that hides whether the problem is users bouncing immediately (D1) or dropping off over weeks. Knowing where in the journey users leave tells product teams exactly what to fix.

#### Required data schema

```sql
-- user_events table (minimum viable)
CREATE TABLE user_events (
  user_id       VARCHAR(64) NOT NULL,
  session_date  DATE        NOT NULL,
  country       VARCHAR(2),
  channel       VARCHAR(64),
  is_new_user   BOOLEAN,
  PRIMARY KEY (user_id, session_date)
);

-- cohort_users derived table
CREATE TABLE cohort_users AS
SELECT
  user_id,
  MIN(session_date) AS cohort_date,
  channel,
  country
FROM user_events
GROUP BY user_id, channel, country;
```

#### Pipeline

```
Raw GA4 events
  → Extract user_id + session_date
  → Assign cohort_date (first-seen date)
  → For each user, compute days_since_cohort per event
  → Aggregate: for cohort week W, what % returned on day 1, 7, 30, 90?
  → Output: retention matrix [cohort_week × day_bucket]
```

#### Model choice
No ML needed for basic curves — this is pure SQL aggregation. ML enters for:
- Predicting which users in a new cohort will churn (see Model 3)
- Finding the "magic number" day-N threshold via survival curve inflection (see Model 4)

#### Output format

| Cohort Week | D1 | D7 | D30 | D90 |
|---|---|---|---|---|
| 2025-W40 | 22% | 14% | 8% | 4% |
| 2025-W44 | 31% | 19% | 11% | 6% |
| 2025-W48 | 28% | 17% | 9% | — |

#### Action triggers
- D1 < 20% → fix onboarding flow (unclear value proposition on first visit)
- D7 < 10% → add day-3 and day-5 re-engagement nudges
- D30 < 5% → content or feature gap; users aren't finding a reason to return weekly
- Cohort curves improving over time → product changes are working

---

### Model 2: Seasonality Decomposition (STL)

**Goal:** Separate Upopolis's time series into three additive components: trend (true platform growth), seasonality (school-year calendar effects), and residual (noise + one-off events). This lets the team know whether growth is real or just seasonal.

**Why it matters:** The Oct 2025 surge coincides with the start of the North American school year (post-summer). Without decomposition, it's impossible to know if the surge is platform momentum or just students returning to school and discovering Upopolis.

#### Required data
The existing daily active users time series is sufficient. No additional schema needed.

#### Algorithm: STL (Seasonal and Trend decomposition using Loess)

```python
from statsmodels.tsa.seasonal import STL
import pandas as pd

df = pd.read_csv('upopolis_timeseries.csv', parse_dates=['Date'])
df = df.set_index('Date').asfreq('D')['Active_users'].fillna(method='ffill')

# period=365 for annual seasonality (school year)
# period=7 for weekly seasonality
stl_annual = STL(df, period=365, robust=True).fit()
stl_weekly = STL(df, period=7, robust=True).fit()

trend    = stl_annual.trend
seasonal = stl_annual.seasonal
residual = stl_annual.resid
```

#### Output components

| Component | What it shows | Upopolis hypothesis |
|---|---|---|
| Trend | True underlying growth | Slow plateau 2023–2025, genuine acceleration late 2025 |
| Annual seasonal | School-year calendar effect | Sep–Dec peak, Jul–Aug trough |
| Weekly seasonal | Day-of-week pattern | Wed peak, weekend trough (already confirmed) |
| Residual | Anomalies, one-off events | Surge spike, media mentions, product launches |

#### Key questions this answers
1. What fraction of the Oct 2025 surge is seasonal vs. genuine?
2. Should Upopolis plan campaigns around Sep (school start) and Jan (new semester)?
3. Is the current April 2026 cooldown a seasonal trough or a genuine platform decline?

#### Action triggers
- If seasonal component accounts for >50% of surge → growth strategy must account for summer trough
- If trend component is still rising despite seasonal pullback → platform is genuinely healthy
- If residual has large unexplained spikes → correlate with external events (Model 6)

---

### Model 3: Predictive Churn Model

**Goal:** Binary classifier that predicts, for each active user, their probability of not returning within the next 30 days. Flag high-risk users for proactive re-engagement before they leave.

**Why it matters:** Currently Upopolis can only react to churn after it happens. A predictive model shifts to prevention — intervening with the right user at the right time.

#### Required data schema

```sql
-- features table: one row per user per week
CREATE TABLE user_features AS
SELECT
  user_id,
  snapshot_date,
  days_since_last_visit,
  sessions_last_7d,
  sessions_last_30d,
  total_sessions_lifetime,
  acquisition_channel,
  country,
  days_since_first_visit,
  -- label: did they return in the next 30 days?
  CASE WHEN next_visit_date <= snapshot_date + INTERVAL '30 days'
       THEN 0 ELSE 1 END AS churned_30d
FROM user_session_summary;
```

#### Feature engineering

| Feature | Type | Signal |
|---|---|---|
| `days_since_last_visit` | Numeric | Primary churn signal |
| `sessions_last_7d` | Numeric | Recent engagement depth |
| `sessions_last_30d` | Numeric | Monthly engagement trend |
| `rolling_session_decay` | Numeric | sessions_last_7d / sessions_last_30d |
| `days_since_first_visit` | Numeric | User age / maturity |
| `acquisition_channel` | Categorical | Direct users may have higher intent |
| `country` | Categorical | Geographic behavior differences |
| `is_weekday_user` | Boolean | Engagement pattern |
| `cohort_week_retention_avg` | Numeric | How similar users in same cohort retained |

#### Model choice: Gradient Boosted Trees (XGBoost / LightGBM)

```python
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit

# Time-based split (never leak future into training)
tscv = TimeSeriesSplit(n_splits=5)

model = lgb.LGBMClassifier(
  n_estimators=500,
  learning_rate=0.05,
  num_leaves=31,
  class_weight='balanced',  # handle churn imbalance
  random_state=42
)

# Evaluate on held-out time window
# Target metric: AUC-ROC + precision@top-20% (actionable cohort)
```

Why GBT over logistic regression: handles non-linear interactions (e.g., a user with 0 sessions last 7 days who is only day 3 of their lifecycle is very different from one who is day 60)

#### Evaluation metrics

| Metric | Target | Why |
|---|---|---|
| AUC-ROC | > 0.80 | Overall discrimination |
| Precision@top-20% | > 0.65 | Re-engagement budget constraint |
| Recall@threshold-0.7 | > 0.55 | Catch most churners |
| Brier score | < 0.15 | Calibrated probabilities |

#### Action triggers
- Score > 0.7 → email/push re-engagement campaign
- Score > 0.85 → personal outreach (for premium/high-value users)
- Score < 0.3 → do nothing (user is healthy)
- Weekly model refresh as new session data arrives

---

### Model 4: Survival Analysis (Kaplan-Meier / Cox PH)

**Goal:** Model each user's "time to churn" as a survival event. Estimate the median user lifespan, plot survival curves by segment (channel, country, cohort), and identify hazard rate spikes (days when users are most likely to leave).

**Why it matters:** Survival analysis gives the answer to "how long does a typical Upopolis user last?" — and more importantly, whether that lifespan differs by acquisition channel, geography, or signup cohort.

#### Required data schema

```sql
-- survival_events table
CREATE TABLE survival_events (
  user_id         VARCHAR(64) PRIMARY KEY,
  cohort_date     DATE,
  last_seen_date  DATE,
  channel         VARCHAR(64),
  country         VARCHAR(2),
  -- duration in days from first to last visit
  T               INTEGER GENERATED ALWAYS AS
                  (last_seen_date - cohort_date) STORED,
  -- event=1 if churned (last_seen > 30d ago), 0 if still active (censored)
  E               BOOLEAN
);
```

#### Kaplan-Meier curves

```python
from lifelines import KaplanMeierFitter, CoxPHFitter

kmf = KaplanMeierFitter()
kmf.fit(durations=df['T'], event_observed=df['E'], label='All users')
# median survival = day where S(t) crosses 0.5

# Segment curves by channel
for channel, grp in df.groupby('channel'):
    kmf.fit(grp['T'], grp['E'], label=channel)
    # plot overlapping curves to compare
```

#### Cox Proportional Hazards — covariate effects

```python
cph = CoxPHFitter()
cph.fit(df[['T','E','channel_encoded','country_encoded',
            'sessions_first_7d','is_weekday_user']], 
        duration_col='T', event_col='E')
cph.print_summary()
# Hazard ratio > 1 = higher risk, < 1 = protective
```

#### Expected outputs

| Segment | Hypothesized median lifespan |
|---|---|
| All users | ~7–14 days |
| Direct channel | Longer (higher intent) |
| Organic Search | Moderate |
| Canada / USA users | Longer (English content match) |
| China users | Shorter (if no localization) |
| Users with 3+ sessions in week 1 | Much longer |

#### Action triggers
- Hazard spike at day 3 → add day-2 onboarding email
- Hazard spike at day 14 → add week-2 feature discovery prompt
- Channel with HR > 1.5 vs. Direct → investigate content/fit mismatch
- "Magic number" sessions: find minimum sessions in week 1 where survival curve stays above 50% at day 30

---

### Model 5: RFM Segmentation

**Goal:** Score every user on Recency (days since last visit), Frequency (total sessions), and Monetary value (proxy: sessions × engagement time, since revenue = $0). Bucket users into actionable segments for targeted campaigns.

**Why it matters:** Not all 36,859 users deserve the same re-engagement effort. RFM separates champions who should get loyalty features from lost users where the cost of re-engagement exceeds the benefit.

#### Required data schema

```sql
CREATE TABLE rfm_scores AS
SELECT
  user_id,
  -- Recency: days since last visit (lower = better)
  CURRENT_DATE - MAX(session_date) AS recency_days,
  -- Frequency: total sessions
  COUNT(*) AS frequency,
  -- Monetary proxy: total engagement minutes (or page views)
  SUM(session_duration_seconds) / 60.0 AS monetary_minutes,
  -- Quintile scores 1–5
  NTILE(5) OVER (ORDER BY MAX(session_date) DESC) AS R_score,
  NTILE(5) OVER (ORDER BY COUNT(*) ASC) AS F_score,
  NTILE(5) OVER (ORDER BY SUM(session_duration_seconds) ASC) AS M_score
FROM user_events
GROUP BY user_id;
```

#### Segment definitions

| Segment | R | F | M | Action |
|---|---|---|---|---|
| Champions | 5 | 5 | 5 | Loyalty features, beta access |
| Loyal users | 4–5 | 4–5 | 3–5 | Referral program, testimonials |
| At-risk | 2–3 | 3–5 | 3–5 | Re-engagement email, "we miss you" |
| Promising | 4–5 | 1–2 | 1–2 | Onboarding nudges, feature discovery |
| New users | 5 | 1 | 1 | Onboarding sequence only |
| Lost | 1–2 | 1–2 | 1–2 | Low-cost win-back or sunset |
| Hibernating | 1–2 | 3–5 | 3–5 | Reactivation campaign, new content |

#### Current Upopolis hypothesis (given 84% new-user fraction)
- ~80% of users are in "New users" or "Lost" buckets
- "Champions" and "Loyal" buckets are tiny — critical to grow these
- Priority: move "Promising" users to "Loyal" via week-1 engagement programs

#### Implementation

```python
import pandas as pd

df = pd.read_sql("SELECT * FROM rfm_scores", conn)

# Composite score
df['RFM_score'] = df['R_score'] + df['F_score'] + df['M_score']

# Segment assignment
def segment(row):
    r,f,m = row['R_score'], row['F_score'], row['M_score']
    if r >= 4 and f >= 4 and m >= 4: return 'Champion'
    if r >= 3 and f >= 3: return 'Loyal'
    if r <= 2 and f >= 3: return 'At-risk'
    if r >= 4 and f <= 2: return 'Promising'
    if r == 5 and f == 1: return 'New'
    if r <= 2 and f <= 2: return 'Lost'
    return 'Hibernating'

df['segment'] = df.apply(segment, axis=1)
```

---

### Model 6: Surge Attribution

**Goal:** Identify what caused the Oct 2025 inflection point. Cross-correlate external signals (news mentions, App Store ranking changes, social media volume, academic calendar events) with the Upopolis DAU time series to rank candidate causes by explanatory power.

**Why it matters:** The surge added ~100 DAU in 8 weeks. If the cause is understood, it can be deliberately replicated or amplified. If it was a one-time external event, Upopolis should plan for the cooldown cycle that follows.

#### Candidate external signals to collect

| Signal | Source | How to get |
|---|---|---|
| News mentions | Google News / Mention.com | RSS / API scraping |
| Social media volume | Twitter/X API, Reddit API | Keyword: "upopolis" |
| App Store ranking | SensorTower / AppFollow | Historical rank data |
| Academic calendar | School-year start dates by country | Manual lookup (CA, US, CN, SG) |
| Competitor events | Competitor press releases | Manual monitoring |
| Google Trends | trends.google.com | `pytrends` library |

#### Method: Cross-Correlation Analysis

```python
from scipy.signal import correlate
import numpy as np

# Normalize both series to zero mean, unit variance
dau = (df['Active_users'] - df['Active_users'].mean()) / df['Active_users'].std()
signal = (df['news_mentions'] - df['news_mentions'].mean()) / df['news_mentions'].std()

# Cross-correlation: what lag maximizes correlation?
xcorr = correlate(dau, signal, mode='full')
lags = np.arange(-len(dau)+1, len(dau))
best_lag = lags[np.argmax(xcorr)]

# If best_lag = -7: news mentions LEAD DAU by 7 days (causal candidate)
# If best_lag = +7: news mentions FOLLOW DAU (consequence, not cause)
```

#### Method: Granger Causality Test

```python
from statsmodels.tsa.stattools import grangercausalitytests

# Does news_mentions Granger-cause Active_users?
result = grangercausalitytests(
    df[['Active_users', 'news_mentions']], 
    maxlag=14
)
# p < 0.05 at lag k → signal k days ago predicts DAU today
```

#### Surge event timeline (hypothesis)

| Date | DAU | Hypothesis |
|---|---|---|
| Sep 2025 | 35 | Normal baseline |
| Oct 1, 2025 | ~40 | School year starts (CA/US) |
| Oct 15, 2025 | ~56 | Surge begins — unknown trigger |
| Nov 2025 | 109 | Sustained growth — viral or press |
| Dec 2025 | 121 | Peak before holiday |
| Feb 2026 | 153 | Second peak — semester start |
| Mar 2026 | 75 | Rapid cooldown |

#### Action triggers
- Confirmed external trigger found → build a calendar of future trigger dates and prepare content/infrastructure
- No external trigger found → surge was organic word-of-mouth; find the referral source
- Surge correlates with academic calendar → Upopolis is a student platform; build academic year strategy

---

### Model 7: Geographic Expansion Scoring

**Goal:** Rank every country not yet in the top-10 by expansion potential, using a composite score of population, English/Mandarin proficiency, internet penetration, youth population (student demographic fit), and current Upopolis user density as a baseline signal.

**Why it matters:** Upopolis already has organic traction in 100+ countries with zero paid spend. Some of those countries have high untapped potential; scoring them prevents spray-and-pray localization.

#### Scoring framework

```python
# Composite expansion score (0–100)
def expansion_score(country):
    score = 0
    score += normalize(country['youth_population_pct']) * 25      # student fit
    score += normalize(country['internet_penetration_pct']) * 20  # reachability
    score += normalize(country['english_proficiency_index']) * 20 # content fit
    score += normalize(country['gdp_per_capita']) * 15            # monetization potential
    score += normalize(country['upopolis_users_per_1m_pop']) * 20 # organic signal
    return score
```

#### Data sources

| Variable | Source |
|---|---|
| Youth population (15–29) | UN World Population Prospects |
| Internet penetration | ITU / World Bank |
| English proficiency | EF EPI index |
| GDP per capita | World Bank |
| Current Upopolis users | GA4 export (this dataset) |

#### Current top organic signals outside top-10

Based on active user counts relative to population, the following markets have disproportionate Upopolis presence: Ireland (248 users in country of 5M = 50/million), Singapore (2,259 users in country of 6M = 377/million — highest density globally), Philippines (277 users).

#### Action triggers
- Score > 75 → prioritize localization investment
- Score 50–75 → translate key content, run geo-targeted ads
- Score < 50 → monitor only, no active investment
- Singapore density anomaly → investigate whether there is a school, community, or influencer driving this

---

### Model 8: Virality Coefficient (k-factor)

**Goal:** Estimate how many new users each existing user brings to the platform. A k-factor > 1 means the platform is viral (each user brings more than one new user, exponential growth). k < 1 means the platform depends on external acquisition.

**Why it matters:** With 96% of users coming from Direct + Organic Search and near-zero social/referral traffic, Upopolis almost certainly has k << 1. Quantifying this shows exactly how far the platform is from viral self-sustaining growth.

#### Formula

```
k = i × c

Where:
  i = average invitations sent per user per cycle (e.g., per month)
  c = conversion rate of those invitations

k > 1 → viral (self-sustaining growth)
k = 1 → replacement only
k < 1 → acquisition-dependent
```

#### Estimation without invitation data (proxy method)

```python
# Proxy: use referral channel share as lower bound on k
referral_new_users = 583      # from GA4 channel data
total_new_users = 36859
referral_rate = referral_new_users / total_new_users  # 1.6%

# Estimate: if avg user lifespan = 14 days, 36,859 users over 1,031 days
# implies ~500 concurrent users on average, each generating 583/500 = 1.2 referrals total
# k_estimate ≈ 1.2 / (1031/14) = 0.016 per cycle → far below 1

# Dark social correction: Direct traffic (56%) likely contains significant dark social
# (WhatsApp, email forwards, Discord shares that register as Direct)
# True k may be 3–5× higher than referral channel suggests
```

#### Improving k-factor: lever analysis

| Lever | Current state | Target | Expected k impact |
|---|---|---|---|
| In-app share button | Unknown | Add with pre-filled message | +0.05–0.10 |
| Referral incentive program | None | 1-month premium for referral | +0.10–0.20 |
| Social proof / leaderboards | Unknown | Add public profiles | +0.05 |
| Shareable output content | Unknown | Add export/share features | +0.10–0.15 |
| Dark social tracking (UTM) | Partial | Full UTM on all shared links | Measurement only |

#### Sensitivity analysis

| k-factor | Monthly growth rate | Time to 10× users |
|---|---|---|
| 0.02 (current est.) | ~2% organic only | Never without paid |
| 0.5 | ~15% combined | ~18 months |
| 0.8 | ~35% combined | ~8 months |
| 1.0 | Viral threshold | — |
| 1.2 | Exponential | ~4 months |

---

## Recommended Implementation Roadmap

### Phase 1 — Instrument (weeks 1–4)
1. Instrument user_id tracking in GA4 (if not already done)
2. Export raw event-level data to BigQuery or Postgres
3. Build the base `user_events` table and `cohort_users` derived table
4. Compute Kaplan-Meier survival curves and basic cohort retention grid

### Phase 2 — Diagnose (weeks 5–8)
5. Run STL decomposition to separate seasonal vs. trend components
6. Deploy RFM segmentation and tag all existing users
7. Begin surge attribution data collection (news, social, academic calendar)
8. Estimate k-factor from referral + dark social proxies

### Phase 3 — Predict (weeks 9–16)
9. Train churn prediction model (XGBoost) on cohort features
10. Deploy weekly scoring pipeline to flag at-risk users
11. A/B test re-engagement campaigns on scored segments
12. Score geographic expansion candidates

### Phase 4 — Grow (weeks 17+)
13. Build referral program to improve k-factor
14. Localize for top expansion markets (priority: Singapore deep-dive, India)
15. Build academic-year content calendar based on seasonal decomposition
16. Monthly model retraining and dashboard refresh

---

## Tooling Recommendations

| Task | Tool |
|---|---|
| Data warehouse | BigQuery (GA4 native export) or Postgres |
| ETL | dbt + Airflow |
| STL decomposition | `statsmodels` (Python) |
| Survival analysis | `lifelines` (Python) |
| Churn model | `lightgbm` + `scikit-learn` |
| RFM scoring | SQL (dbt model) |
| Cross-correlation | `scipy.signal` |
| Dashboarding | Looker Studio (GA4 native) or Metabase |
| Experiment tracking | MLflow or Weights & Biases |

---

*Report generated from GA4 snapshot data. All ML architectures assume user-level event data availability. Current dataset is aggregate-only; models 1, 3, 4, 5 require GA4 BigQuery export or equivalent raw event stream.*
