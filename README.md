# Upopolis GA4 Analysis

This repository analyzes Google Analytics 4 data for Upopolis, a Kids Health
Links Foundation platform.

The work is organized as a simple notebook sequence:

```text
1. notebooks/upoplis_intial_eda.ipynb
2. notebooks/bot_traffic_quality_audit.ipynb
3. notebooks/bot_aware_engagement_baseline.ipynb
4. notebooks/upopolis_final_bot_aware_eda.ipynb
```

The main idea is straightforward:

1. First, understand the raw GA4 traffic.
2. Then, check whether some traffic looks automated or low quality.
3. Then, recompute engagement numbers with those traffic-quality warnings in
   mind.
4. Finally, present the original EDA visuals again using the bot-aware outputs.

This is important because the project goal is not just to count website visits.
The goal is to build trustworthy engagement and retention insight for Upopolis.
If automated traffic is mixed into the numbers, the analysis can make real youth
engagement look weaker or noisier than it actually is.

## The Data

The main data file is:

```text
data/full_data.csv
```

This is a GA4 export covering:

```text
June 1, 2023 to April 13, 2026
```

The file is not one clean table. It is a stack of smaller GA4 reports, such as:

- daily active users
- daily new users
- engagement time
- traffic channels
- countries
- retention cohorts
- page views
- events

The notebooks use the shared parser in:

```text
upopolis/io.py
```

That parser splits the GA4 export into named tables so the notebooks can reuse
the same clean inputs.

## Notebook 1: Initial EDA

File:

```text
notebooks/upoplis_intial_eda.ipynb
```

Purpose:

This notebook answers the basic question:

```text
What does the raw GA4 data say?
```

It looks at:

- daily active users
- new users
- estimated returning users
- monthly traffic
- weekday patterns
- channels
- countries
- page views
- events
- retention cohorts

Important raw findings:

- The dataset has 1,048 days of GA4 history.
- Raw active user-days are 41,913.
- Raw average daily active users are about 40.
- Raw peak DAU is 352 on February 11, 2026.
- Raw new-user activity share is about 88%.
- Raw returning activity share is about 12%.
- GA4 engagement time is almost zero, which may mean tracking is incomplete or
  much of the traffic is shallow.
- Country and retention patterns need traffic-quality review before being used
  for strategy.

Plain-English interpretation:

The EDA gives the first picture of the site, but it should not be the final
answer. Several patterns look unusual enough that the next step must be a
traffic-quality check.

## Notebook 2: Bot / Traffic-Quality Audit

File:

```text
notebooks/bot_traffic_quality_audit.ipynb
```

Output folder:

```text
analysis/bot_traffic_quality_audit/
```

Purpose:

This notebook asks:

```text
Which parts of the GA4 traffic look suspicious or low quality?
```

It does not claim to prove which visits are bots. The current GA4 export is
aggregate data, so it does not include enough detail to identify individual
automated sessions.

Instead, the notebook creates a traffic-quality warning system.

It checks for:

- very high new-user share
- very low engagement time
- traffic spikes
- weak returning activity
- unusual country concentration
- suspicious page-title patterns
- event mix dominated by basic page-load events

It also uses ARIMA/SARIMA-style anomaly detection.

Plain-English ARIMA explanation:

ARIMA is a traffic expectation tool. It learns what normal daily traffic usually
looks like, then compares each real day against that expectation.

If the site usually gets about 30 users but suddenly gets 250, ARIMA flags that
day as unusual.

ARIMA does not prove the traffic is bots. It only says:

```text
This day deserves review.
```

## Tracking Warm-Up Period

The audit now handles the start of GA4 tracking separately.

The first nonzero traffic day is:

```text
June 15, 2023
```

The first 90 days after that are labelled:

```text
tracking_warmup_period
```

This covers:

```text
June 15, 2023 to September 12, 2023
```

Why this matters:

At the start of a tracking window, almost everyone looks like a new user.
Almost nobody has had time to return yet. Rolling averages are also unstable
because the previous days are mostly zero.

So early traffic can look suspicious even when it is just normal startup
behavior.

The notebook now treats those early days as a measurement caveat, not as
bot-suspicious traffic.

## Current Traffic-Quality Results

The updated audit summary is saved here:

```text
analysis/bot_traffic_quality_audit/audit_summary.json
```

Current results:

```text
Total days analyzed:              1,048
Tracking warm-up days:               90
Bot-suspicious days:                278
Uncertain days:                     178
ARIMA anomaly days:                  43
Rule + ARIMA overlap days:           43
```

Other important signals:

```text
Review-country share of users:     40.5%
Suspicious page-title share:        6.2%
Passive/basic event share:         99.8%
```

Plain-English interpretation:

There is enough traffic-quality risk that raw GA4 numbers should not be used
alone for retention, disengagement, or funder reporting.

## Notebook 3: Bot-Aware Engagement Baseline

File:

```text
notebooks/bot_aware_engagement_baseline.ipynb
```

Output folder:

```text
analysis/bot_aware_engagement_baseline/
```

Purpose:

This notebook asks:

```text
How do the main engagement numbers change after suspicious traffic is separated?
```

It compares three views:

| View | Meaning |
|---|---|
| Raw baseline | Every day in GA4 |
| Bot-aware baseline | Excludes days labelled bot-suspicious |
| Conservative baseline | Keeps only the cleanest days |

The bot-aware baseline still includes the early tracking warm-up period. That is
intentional. Warm-up days are not treated as bots; they are treated as early
measurement context.

## Current Bot-Aware Results

The updated summary is saved here:

```text
analysis/bot_aware_engagement_baseline/bot_aware_engagement_summary.json
```

Headline comparison:

| Metric | Raw GA4 | Bot-aware |
|---|---:|---:|
| Days included | 1,048 | 770 |
| Active user-days | 41,913 | 21,115 |
| Average daily active users | 39.99 | 27.42 |
| Median daily active users | 29.0 | 26.5 |
| Peak DAU | 352 | 83 |
| Total new users | 36,998 | 17,208 |
| Returning activity share | 11.8% | 18.5% |

Plain-English interpretation:

The raw data makes Upopolis look larger but also more new-user-heavy. After
removing bot-suspicious days, the typical day is smaller, the peak is less
extreme, and returning activity looks stronger.

That means some of the raw traffic was probably inflating reach and depressing
the apparent quality of engagement.

## Notebook 4: Final Bot-Aware EDA

File:

```text
notebooks/upopolis_final_bot_aware_eda.ipynb
```

Purpose:

This is the final readout notebook. It uses the generated CSV and JSON files
from the traffic-quality audit and bot-aware baseline, then recreates the same
major visualization set as the original EDA.

It includes:

- KPI snapshot
- daily visitors over time
- monthly active user-days
- weekday traffic
- acquisition channels
- country distribution
- 30-day / 7-day / 1-day trend views
- retention heatmaps
- content and event views
- new vs returning users
- correlation matrix
- final bot-aware findings

Important note:

Some GA4 sections do not have true bot-filtered equivalents in the generated
CSV files. For those sections, the final notebook keeps the original
visualization style but clearly says when the chart is still raw GA4 context.
This applies mainly to acquisition channels, event counts, and cohort
retention.

Plain-English interpretation:

This is the notebook to use when presenting the current project state. It keeps
the familiar EDA flow but makes the bot-aware caveats visible throughout.

## What We Can Trust Right Now

Higher confidence:

- the raw GA4 export has enough data for trend exploration
- traffic grew strongly during parts of 2025 and early 2026
- there are traffic-quality risks that must be handled
- bot-aware average DAU is more defensible than raw average DAU
- single-day peaks should not be used without review

Medium confidence:

- country mix is useful for review, but not proof of real users in those
  countries
- content/page analysis is useful, but crawler-like titles need to be separated
- returning activity share improves after suspicious days are removed

Low confidence until better data is available:

- clinical disengagement conclusions
- individual churn prediction
- exact user-level retention
- definitive bot classification

## What This Analysis Does Not Prove

The notebooks do not prove that a specific user or session is a bot.

To do that properly, the project would need more detailed data, such as:

- GA4 BigQuery export
- session-level events
- user-level return paths
- user agent
- IP or network information
- full page paths
- server logs

The current work should be described as:

```text
bot-suspicion and traffic-quality analysis
```

not:

```text
confirmed bot detection
```

## Recommended Next Step

The next analytical step is to define meaningful engagement with the Upopolis /
KHLF team.

Questions to answer:

- What should count as meaningful engagement?
- Is one visit enough, or should a user return?
- Which pages represent mission-aligned engagement?
- Which events show real interaction?
- When is non-return concerning?
- When might non-return mean recovery, discharge, or one-time information use?

After those definitions are agreed on, the project can move into retention and
disengagement analysis.

Recommended order:

```text
EDA
-> traffic-quality audit
-> bot-aware engagement baseline
-> define meaningful engagement
-> define possible disengagement
-> build retention/disengagement analysis
-> update dashboard/reporting
```

## How To Run

Install dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install pandas numpy matplotlib seaborn scipy statsmodels \
    scikit-learn jupyter pyarrow streamlit plotly pytest
```

Run parser checks:

```bash
.venv/bin/python -m upopolis validate
.venv/bin/python -m upopolis sections
```

Open the notebooks:

```bash
jupyter notebook notebooks/upoplis_intial_eda.ipynb
jupyter notebook notebooks/bot_traffic_quality_audit.ipynb
jupyter notebook notebooks/bot_aware_engagement_baseline.ipynb
jupyter notebook notebooks/upopolis_final_bot_aware_eda.ipynb
```

Run the Streamlit app:

```bash
PYTHONPATH=. .venv/bin/streamlit run streamlit_app.py
```

## Key Files

```text
data/full_data.csv
notebooks/upoplis_intial_eda.ipynb
notebooks/bot_traffic_quality_audit.ipynb
notebooks/bot_aware_engagement_baseline.ipynb
notebooks/upopolis_final_bot_aware_eda.ipynb
analysis/bot_traffic_quality_audit/
analysis/bot_aware_engagement_baseline/
upopolis/io.py
streamlit_app.py
```

## Bottom Line

The EDA is complete. The traffic-quality audit is complete. The bot-aware
engagement baseline is complete. The final bot-aware EDA notebook is complete
and has been executed end to end.

The project is now ready for the next decision step:

```text
agree on what meaningful engagement and possible disengagement mean for Upopolis
```

Once that is defined, retention and disengagement analysis can be built on a
cleaner and more defensible foundation.
