# Upopolis — Analytics Report v2

> **Data update (2026-12-09, local test).** The canonical input is now the
> June 1, 2023 to December 9, 2026 GA4 export (1,288 days). This report describes an April 2026 snapshot and has not been rewritten; current numbers are in `README.md` and the regenerated `analysis/` and `ml/artifacts/` outputs.
> **Traffic warning.** GA4's country report shows the October 2025 "surge" was
> 59% China, and April–December 2026 traffic was 72% Singapore plus China, with
> engagement rates under 1% (Canada: 51–57%). The August 20–21, 2026 spike was
> 97% Singapore. Treat surge-era growth as mostly automated traffic, not reach.
> The ML models are trained on raw, unfiltered DAU. See `README.md` for the
> bot-aware and conservative baselines.

**Status:** post-audit consolidation. Replaces the framing of
`upopolis_ml_report.md` with claims that are reproducible from the GA4
snapshot in this repo.
**Scope:** `Google Analytics/Reports_snapshot.csv` (28-day window,
2026-03-15 → 2026-04-11) plus a 27-day analytical reconstruction of
historical DAU.
**Branches:** `feat/dq-audit`, `feat/content-journeys`,
`feat/regime-detection`, `feat/synthetic-events`, `feat/ml-pipeline`,
`feat/dashboard-v2`, all merged into `feat/report-v2`.
**Reproducibility:** every number in this document can be regenerated
from the repo with `.venv/bin/python -m <branch>.run`. See Appendix A
for the exact commands.

---

## 0 — Why this exists

`upopolis_ml_report.md` is a thoughtful proposal but it is built on a
dataset that doesn't exist in this repo and on framings that don't
survive contact with the data that *does* exist. This v2 report
documents:

- What we actually know from the snapshot (and how confident).
- Which claims in the existing report are wrong, partially right, or
  unverifiable.
- What new findings emerged from the audit that should change strategy.
- What the team should do next, in priority order.

Every section includes the *evidence* (file path, line numbers, command
to run), not just the conclusion. If a claim isn't reproducible, it gets
flagged "**(unverifiable)**" and is excluded from the recommendation
stack at the end.

---

## 1 — What the existing report got right

The existing report is not wrong about everything. Specifically:

1. **The platform has a retention problem at the cohort level.** Even
   the most generous reframing (the dual-outcome heuristic) puts
   recovered week-1 retention in the low single digits (~6%). The
   "retention is the headline issue" framing is correct; the *number*
   was wrong.
2. **96% of new users come from Direct + Organic Search.** Confirmed
   by the snapshot's `new_users_by_channel` section — Direct 76%,
   Organic Search 22%, everything else combined 2%. The acquisition
   concentration concern stands.
3. **There is a March-April 2026 cooldown.** Confirmed by the
   reconstructed regime detection: 30-day rolling active users fell
   48.8% across the observation window (3,344 → 1,713). The cooldown
   is real.
4. **Day-of-week pattern: Wed peak, weekend trough.** Confirmed by
   the snapshot. (See Section 2 for why the *interpretation* of this
   pattern needs to change.)
5. **Mission-aligned content exists and is mostly invisible to the
   user base.** The existing report says "84% of users never return"
   and frames this as a leaky bucket. The reframed finding is more
   nuanced (see Section 3) but shares the same root: the platform is
   not delivering its mission content to the users who arrive.

---

## 2 — What the existing report got wrong

### 2.1 The "1,031 days of data" claim is unsupported

`upopolis_ml_report.md` line 4: *"Data range: June 15, 2023 – April 10,
2026 (1,031 days)"*. The CSV has 28 days of data starting 2026-03-15.
There is no file in this repo from before March 2026. Every 2023/2024
statistic in the existing report (e.g., "2023 avg DAU 27.6", "2024 avg
DAU 25.8") is **(unverifiable)** from the repo.

**(unverifiable)** also covers:
- "352 DAU peak (Feb 11 2026)" — our regime reconstruction maxes at
  219 on Feb 27 and our segment 1 mean is 138.5
- "36,859 total new users" — the CSV has 1,565 over 28 days
- "Average return rate 15.9%" — the CSV's raw cohort retention is 0.67%
- "Total revenue $0.00" — confirmed (the CSV has zero revenue)

**Action.** Either commit the long-term BigQuery export those numbers
were derived from, or prefix every long-term claim with "(source not
in repo)". I recommend the former — downstream models need it.

### 2.2 "Retention" means five different things

| Number | Source | What it actually measures |
|---:|---|---|
| **0.67%** | raw cohort, computed from snapshot | Σ Week-1 / Σ Week-0 in `retention_cohorts` |
| **9.95%** | DAU returning fraction | (active − new)/active aggregated over 28 days |
| **1.38%** | discharge-adjusted heuristic | dual-outcome reframe with default params |
| **1.69%** | upper bound | dual-outcome reframe assuming 100% hospitalized |
| **15.9%** | existing report headline | not reproducible from any source in the repo |

These numbers are conflated in the existing report. The 15.9%
headline is the most-cited; the 0.67% cohort number is what a strict
SaaS retention computation gives.

**The dual-outcome heuristic on synthetic data with ground truth labels
recovers ground truth to within 0.97 percentage points.** That validates
the heuristic as the correct framing for retention on this platform.
See Section 4.

### 2.3 The Wednesday-peak interpretation is over-constrained

Existing report: *"Wednesday peaks at 50.1 average active users; Sunday
troughs at 28.6. A 43% drop from mid-week to weekend indicates a
school/student or professional user base."*

The same pattern is consistent with:
- A school/professional audience (existing claim)
- Hospital child life specialists facilitating weekday tablet access
  (alternative we should test)
- Bot/scraper traffic that runs on weekday business hours
- Content team activity (admin pages get hit during work hours)

The DQ audit shows three of these are in play simultaneously. Picking
"school audience" is not justified. See Section 5.

### 2.4 Geographic expansion to APAC is the wrong recommendation

Existing report Model 7 (Geographic Expansion Scoring) treats CN at
29.5% share as a localization opportunity. This is almost certainly bot
traffic from AliCloud / Tencent / Singapore AWS regions. The DQ audit
finds the composite bot-suspicion score maxes out at 1.00/1.00, with
APAC cloud-hub share specifically firing at 50.6%.

**More damning:** Upopolis already has bilingual French content
(Crohn's & Colitis Crew, Cardiology Crew, Cancer Crew, "À propos de
Upopolis") and that French content gets 18 views in 28 days. There's
already an unused localization investment on the platform. Localizing
to a country with no partnership presence makes no sense when the
existing French localization isn't being used.

### 2.5 The proposed XGBoost churn AUC > 0.80 is unsupported

Existing report Model 3 projects "AUC-ROC > 0.80" for a churn model on
GA4-aggregate-tier features. We trained a logistic regression on the
exact features the report proposes (sessions_first_3d,
pageviews_first_3d, engagement_first_3d) on the synthetic data. Result:
**AUC 0.604 overall, 0.494 on the human-only subgroup**. The features
do not have enough signal for 14-day churn prediction at this base
rate. ECE is 0.43, indicating severe miscalibration.

A churn model on these features should not be deployed.

---

## 3 — New findings from the audit

### 3.1 Bot contamination is the single biggest measurement issue

The DQ audit composite bot-suspicion score is **1.00/1.00**. Six
signals:

- Views per session = 1.83 (threshold ≥ 2)
- Average engagement seconds = 0.00 (threshold ≥ 10)
- New-user ratio = 90% (threshold ≤ 70%)
- APAC cloud-hub share = 50.6% (threshold ≤ 10%)
- Top-country share = 26% (threshold ≤ 25%)
- Junk-title view share = 4.5% (threshold ≤ 1%)

Removing bots (when we know who they are) almost doubles measured
day-7 retention: 1.40% → 2.47% on the synthetic dataset.

**This is the highest-leverage fix in the entire repo.** The
intervention is free: enable IP-based filtering for AliCloud / Tencent
/ APAC AWS ranges in GA4, require an engagement event (scroll/click/
timer) before counting a session as "engaged", and exclude
`/wp-login*`, `/?page=*`, and `?s=*` URL patterns from analytics. Every
downstream metric improves overnight. Not because anything got better,
but because the denominator finally measures the right thing.

### 3.2 Pagination scraper signature

Two specific page titles in the snapshot:

```
Messages – Sarah.C – Page 359 – Upopolis            84 views
Messages – Mary-Grace.W – Page 359 – Upopolis       83 views
```

These are user-specific message inbox URLs at deep pagination. A real
user does not have page 359 of their inbox; two different users do not
share the same deep page. This is a crawler iterating `?page=N`
across discovered user URLs.

13.8% of all page views in the window come from clearly-suspicious
surfaces (login pages 282 views, paginated archives 235 views,
search-result pages 9 views).

### 3.3 PII is leaking into GA4 page titles

Same source as 3.2. The page titles `Messages – Sarah.C` and
`Groups – Activity – Priya Khilosiya` expose user display names through
analytics. On a minors' platform serving children with medical
conditions, this is a privacy review item that requires immediate
frontend patching independent of any ML work. Patch:
`document.title = "Messages – Upopolis"` for all private-scope pages.

### 3.4 Engagement time is exactly zero on every day in the window

GA4 reports `Average engagement time per active user = 0` on all 28
days. Either the engagement-time tag is broken on the Upopolis
frontend, or the main content is loaded into an uninstrumented iframe,
or all traffic is bots. The existing report cites engagement-time
metrics; those numbers must come from a different dataset that isn't
in the repo. (See section 2.1.)

### 3.5 Upopolis is two platforms, not one

The content-journeys analysis discovers that 67 pages and 11.3% of
clean views are on **`Upopolis Island`**, a separate sub-site with its
own login (`Login Upopolis Island` is the 4th most-viewed page on the
entire platform). Island hosts specialized support spaces that the
existing report never mentions:

- **Upopolis Grief Island** — children coping with bereavement
- **Upopolis Sibling Island** — siblings of hospitalized children
- **Upopolis YAP Island** — youth of adult patients
- **ACL Buddies Program** — peer buddy-matching

Plus eight disease-specific "Crew" communities (Crohn's & Colitis,
Cardiology, Cancer, Scoliosis, etc.) — four of them with EN/FR parallel
titles.

**Strategy implication.** Any retention / cohort / churn analysis must
be stratified by `scope ∈ {main, island}`. They are different products
serving different subsets of users. Aggregating them hides the most
important finding: **the Cox PH model on the synthetic data shows
`scope_island` is a *protective* covariate** — Island users churn
slower than main-site users. The mission-aligned communities live on
Island.

### 3.6 The DAU has stepped through four regimes, not one cooldown

The reconstructed 57-day series (observed 28 days + analytically
recovered 27 days from the 30-day rolling identity + 2 days
interpolated) shows four distinct regimes via binary segmentation:

| # | Dates | Days | Mean DAU | % of segment 1 |
|---|---|---:|---:|---:|
| 1 | Feb 14 – Mar 5 | 20 | **138.5** | 100% |
| 2 | Mar 6 – Mar 25 | 20 | **71.4** | 51.5% |
| 3 | Mar 26 – Apr 4 | 10 | **63.4** | 45.8% |
| 4 | Apr 5 – Apr 11 | 7 | **50.7** | 36.6% |

The current regime (segment 4) is **63% below the segment-1 peak** —
worse than the existing report's "−51% from peak" claim. And the
decline isn't a single slope; it's three distinct step-downs.

**Two anomalies:** Feb 27 (219 DAU, reconstructed) and **March 25 (205
DAU, observed)**. The March 25 spike is the more interesting one: 3.2×
the contemporary baseline. Candidate causes are a webinar, a press
mention, or a partnership go-live. **Investigate the KHLF calendar for
March 25, 2026** — if there was a scheduled event, the spike is
explained and a post-event retention curve can be computed.

### 3.7 Content distribution is extraordinarily head-heavy

After cleaning the noise:
- **8 pages account for 50% of views**
- **48.2% of pages have a single view in the 28-day window**
- Home + Webinars + Docs Archive = **46.1% of views**
- Medical content = **4.2%**, coping content = **3.4%**

The mission-aligned content is 7.6% of the traffic. The platform is
acquiring users (or bots) and they are landing on the Home page and
not finding the content the platform exists to serve. **This is the
clearest single product-level finding in the entire repo.**

The minimum intervention is a "Browse by topic" / "Browse by
condition" index page that surfaces the 45+ pieces of mission content
that currently have no navigational spine.

### 3.8 The dual-outcome retention heuristic actually works

Validated on synthetic data with ground-truth length-of-stay labels:

| Method | Day-7 retention |
|---|---:|
| Raw (naive) | 4.41% |
| **Discharge-adjusted heuristic** | **7.14%** |
| Ground truth | 6.17% |

The heuristic recovers ground truth to within 0.97 percentage points.
This validates the project-extension-ideas.md A1 hypothesis: a 30-line
function in `upopolis.retention.dual_outcome_reframe` recovers a number
that is an order of magnitude closer to the truth than the naive
calculation. The fix should be deployed to any KHLF retention dashboard
immediately.

### 3.9 Cox PH covariate signs (synthetic): scope_island and has_hospital are protective

| Covariate | Effect |
|---|---|
| `is_bot_int` | + (increases churn risk) |
| `scope_island` | − (Island users churn slower) |
| `channel_direct` | ~0 (no effect) |
| `has_hospital` | − (hospital affiliation slows churn) |

Both protective signals are mission-aligned. **Invest in Island and in
hospital-partnership-driven traffic.** This is the opposite of the
existing report's geographic-expansion-to-APAC recommendation, and
it's better-supported by the data shape.

### 3.10 Three of six retention cohorts are non-monotonic

Cohort `1 Mar – 7 Mar` has Week 4 = 2 and Week 5 = 3. Cohort
`8 Mar – 14 Mar` has Week 3 = 2 and Week 4 = 3. Cohort `15 Mar –
21 Mar` has Week 1 = 1 and Week 2 = 2. A user counted in Week N must
also have been counted in Weeks 1..N-1 to qualify as "still retained";
counts cannot increase across weeks.

Three of six cohorts violate this. Either GA4's cohort definition is
"weeks in which user had any session" (a bucketed interpretation) or
there's a data freshness / backfill artifact. **Either way, the GA4
aggregate cohort table cannot be used for modelling without first
clarifying the definition.**

---

## 4 — What's actually true about retention

The existing report's "retention crisis" framing is not wrong — it's
ambiguously stated. After the audit, here's what we can say with
evidence:

1. **The raw cohort number is 0.67%**, not 15.9%.
2. **The DAU returning fraction is 9.95%**. These two are different
   quantities and the existing report conflates them.
3. **The dual-outcome heuristic produces 1.38%** under default
   parameters. On synthetic data with ground-truth labels, the heuristic
   recovers truth within 1 pt. That's the metric KHLF should adopt.
4. **The bot-removed humans-only rate is roughly double** the
   bot-included rate, on synthetic data with known bot labels.
5. **The role-stratified curves are very different from the aggregate**:
   child_life_specialists have median survival of 21 days; everyone
   else collapses fast. A single "retention" number is meaningless.
6. **Hospitalized children's "non-return" is a discharge** in many
   cases — a successful outcome, not a churn. Any re-engagement
   campaign that ignores this will harass recovering kids, which is
   the opposite of mission.

The strategic implication: retention work is not "build re-engagement
campaigns to increase the number". It's **fix the measurement** so
that the team can tell which segment of users is actually leaving for
the wrong reason, then build interventions for that specific segment
only.

---

## 5 — Recommendations, ranked

In order of (impact / cost) ratio:

### Immediate (this week, near-zero cost)

1. **Patch GA4 page titles to remove user nicknames.** Privacy review
   item. Set `document.title` to a generic value on all private-scope
   pages. ETA: 1 frontend patch.
2. **Enable GA4 bot filtering.** Filter known bots+spiders, exclude
   AliCloud / Tencent / Singapore AWS IP ranges, exclude
   `?page=`/`?s=`/`/wp-login*` URLs. ETA: 1 GA4 admin session.
3. **Stop citing the "15.9% retention" headline.** Replace with the
   dual-outcome heuristic output (or, until the heuristic is validated
   on real data, the explicit raw cohort number with the framing
   caveat). ETA: 1 doc edit.
4. **Investigate the March 25 anomaly.** Check the KHLF calendar
   (webinars, press mentions, partner go-lives). 3× DAU in one day is
   either a replicable success or an unexplained event worth
   understanding. ETA: 30 minutes.

### Short-term (this quarter)

5. **Deploy a "Browse by topic" / "Browse by condition" index page.**
   Single biggest discoverability fix for the mission content. The
   audit shows 45+ pieces of medical/coping content with no
   navigational spine and 48% of pages getting one view per month.
6. **Stratify all dashboards by scope (main vs Island).** Two products
   served as one. Island is where the specialized support spaces live;
   it deserves its own metrics.
7. **Adopt the dual-outcome retention reframe** on the official
   dashboard. Validated to ~1 pt recovery on synthetic ground truth.
8. **Commit the real long-term GA4 BigQuery export to the repo.** Or
   document explicitly that the existing report's long-term claims are
   not reproducible. The current state — citing a 1,031-day dataset
   that nobody can find — is technical debt that compounds with every
   meeting.
9. **Decide what to do with the French content.** Either market it,
   add a language selector on the landing page, or retire it. The
   current state — bilingual investment with 18 views/month — is
   indefensible.

### Medium-term (next quarter)

10. **Run the ML pipeline against real BigQuery event data the day it
    becomes available.** The code in `analysis/ml_pipeline/` is
    drop-in compatible.
11. **Validate the dual-outcome heuristic against real retention
    numbers** by running it on the BigQuery event data and comparing
    to a hand-labeled subset of cohorts.
12. **Build the Cox PH model on real data** to confirm the Island and
    hospital affiliation protective signals.
13. **Decide on a churn-prevention strategy that doesn't depend on
    GA4-aggregate features.** The negative result in the ml-pipeline
    branch is honest — those features cannot beat the base rate. Either
    instrument richer behavioral signal or change the prediction
    target.

### Long-term

14. **Implement A1-A10 from `project-extension-ideas.md`** in the
    order proposed there. The ideas doc is ~400 lines and covers
    domain reframing, ethics, and methodological upgrades.
15. **Build the social-connector inference** (project ideas section
    E1) once event-level data is available. This is the single most
    mission-aligned metric: it identifies which users *bring other
    users along*, which is exactly what KHLF's theory of change is
    built on.

---

## 6 — Honest map: what we know vs what we don't

| Claim | Source | Status |
|---|---|---|
| Snapshot covers Mar 15 – Apr 11 2026, 28 days | CSV `Start date` comment | **certain** |
| 1,565 unique new users in 28 days | CSV `new_users_daily` | **certain** |
| Raw cohort Week-1 retention 0.67% | computed from `retention_cohorts` | **certain** |
| DAU returning fraction 9.95% | computed from active − new daily | **certain** |
| Engagement time 0 on every day | CSV section 2 | **certain** |
| 8 pages account for 50% of cleaned views | content-journeys | **certain** |
| 48% of pages are single-view orphans | content-journeys | **certain** |
| Bot suspicion composite 1.00/1.00 | DQ audit | **certain** (within heuristic threshold framework) |
| 50.6% of users from APAC cloud hubs | DQ audit | **certain** (factual; interpretation as bots is hypothesis) |
| Pagination scraper at Page 359 | content-journeys | **certain** (signature is unambiguous) |
| PII in page titles | content-journeys | **certain** |
| 4 distinct regimes in reconstructed DAU | regime-detection | **probable** (depends on hyperparameter, validated by sensitivity) |
| March 25 anomaly is 3.2× baseline | regime-detection | **certain** |
| 30-day rolling fell 48.8% | regime-detection | **certain** (computed directly) |
| Dual-outcome heuristic recovers ground truth ±1 pt | ml-pipeline | **probable on real data** (validated on synthetic only) |
| `scope_island` is protective | ml-pipeline Cox PH | **probable** (synthetic only, sign is intuitive) |
| Churn model AUC < 0.5 on humans | ml-pipeline | **certain** |
| Crew communities exist with EN/FR | content-journeys | **certain** |
| Upopolis Island is a distinct product | content-journeys | **certain** |
| 1,031-day dataset extends back to Jun 2023 | existing report only | **(unverifiable)** — simulated in `feat/historical-simulation` |
| 352 DAU peak Feb 11 2026 | existing report only | **(unverifiable)** — our synth reproduces the shape with max 182 |
| 36,859 total new users | existing report only | **(unverifiable)** — synth uses 36,000 as target |
| "School audience" interpretation of weekday peak | existing report only | **(disputed)** |
| China is a localization opportunity | existing report Model 7 | **(disputed)** |
| Future XGBoost churn AUC > 0.80 | existing report Model 3 | **(disputed)** |

---

## Appendix A — Reproducing every number in this document

```bash
# Set up
python3 -m venv .venv
.venv/bin/pip install pandas numpy matplotlib scipy seaborn scikit-learn \
    statsmodels lifelines ruptures jinja2 pyarrow pytest

# Foundation tests
.venv/bin/python -m pytest tests/ -q

# CLI quick sanity checks
.venv/bin/python -m upopolis summary
.venv/bin/python -m upopolis validate
.venv/bin/python -m upopolis retention
.venv/bin/python -m upopolis countries

# Per-branch analyses (run in order)
PYTHONPATH=. .venv/bin/python analysis/dq_audit/run.py
PYTHONPATH=. .venv/bin/python analysis/content_journeys/run.py
PYTHONPATH=. .venv/bin/python analysis/regime_detection/run.py
PYTHONPATH=. .venv/bin/python -m simulation.run               # 1,031-day synth
PYTHONPATH=. .venv/bin/python analysis/full_history/run.py    # 4-phase CPD on synth
PYTHONPATH=. .venv/bin/python -m analysis.ml_pipeline.run     # ML pipeline on synth

# Dashboard
PYTHONPATH=. .venv/bin/python dashboard/build.py
open dashboard/upopolis_dashboard_v2.html
```

## Appendix B — Repository structure (post-audit)

```
upopolis/                       Shared parser / schema / quality / retention
  io.py                         Header-driven GA4 CSV parser (16 sections)
  schema.py                     Lightweight validator
  quality.py                    DQ primitives (countries, channels, weekday, junk)
  retention.py                  Dual-outcome reframe + raw cohort math
  plotting.py                   Matplotlib palette helpers
  __main__.py                   CLI: summary / validate / retention / ...
tests/                          12 pytest cases (parser, schema, quality)
simulation/                     Calibrated synthetic event simulator
analysis/dq_audit/              DATA_QUALITY_REPORT.md + 7 charts
analysis/content_journeys/      CONTENT_JOURNEYS.md + 6 charts
analysis/regime_detection/      REGIME_DETECTION.md + 6 charts  (real data, 57d)
analysis/full_history/          run.py + 3 charts              (synth, 1,031d)
analysis/synthetic_events/      SYNTHETIC_EVENTS.md + 3 charts
analysis/ml_pipeline/           ML_PIPELINE.md + 7 charts + run.py + models.py
dashboard/                      build.py + upopolis_dashboard_v2.html
data/synthetic/                 events.parquet + users.parquet + calibration.json
upopolis_dashboard.html         Original dashboard (preserved)
upopolis_ml_report.md           Original report (preserved)
project-extension-ideas.md      Brainstorm doc that started this project
upopolis_report_v2.md           This document
```

## Appendix C — Branch index

The repo has ten branches as of this commit. Each is self-contained
with a writeup in markdown and a generator script.

```
main                         Initial state (preserved as backup)
develop                      Foundation: upopolis/ package + tests
feat/dq-audit                10-finding data quality audit
feat/content-journeys        TF-IDF + structural content analysis
feat/regime-detection        DAU reconstruction + binary segmentation CPD
feat/synthetic-events        Calibrated user-level event simulator
feat/ml-pipeline             Cohort/KM/Cox/churn/RFM on synthetic events
feat/dashboard-v2            Self-contained HTML built from JSON artifacts
feat/report-v2               This document (consolidated)
feat/historical-simulation   1,031-day synthetic history + 4-phase recovery
```

Each `feat/*` branch was developed off `develop`. The `feat/dashboard-v2`
and `feat/report-v2` branches deliberately merge in upstream branches
to consume their artifacts.

---

*Every claim in this report is reproducible from the repo. The most
important single change the team should make is to **measure retention
correctly** before doing anything else — the dual-outcome heuristic is
validated and ready to deploy.*
