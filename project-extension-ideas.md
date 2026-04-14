# Upopolis — Project Extension Ideas

Companion document to `upopolis_ml_report.md`. The existing report proposes eight
growth-focused ML models (cohort retention, STL, churn, survival, RFM, surge
attribution, geographic expansion, k-factor). Those are reasonable SaaS baselines,
but they inherit a framing that does not fit Upopolis's actual mission: a
Kids Health Links Foundation (KHLF) platform whose users are hospitalized children
and their social circles. This document lists extensions that are either
(a) higher leverage for the real mission, (b) buildable from today's data without
waiting on a BigQuery export, or (c) close specific methodological gaps in the
original report.

Organized roughly in descending order of impact-per-effort.

---

## Part A — Domain Reframing (the most important section)

### A1. Dual-outcome retention: "discharged" vs "churned"

**Problem with existing approach.** Every model in the current report treats
non-return as churn. On a platform for hospitalized children, the most common
reason a user stops logging in is the one we *want*: the child went home. A
standard churn model will flag healthy discharges as high-risk users and
recommend the team spend re-engagement budget trying to drag recovering kids
back onto a hospital-bed platform. That is the opposite of the mission.

**Reframing.** Split the survival event `E` from the existing report's Model 4
into three states instead of one:

| State | Definition | Desired action |
|---|---|---|
| `returned` | Logged in again within N days | Nothing — healthy |
| `discharged` | Stopped logging in AND session pattern suggests recovery | Celebrate, offer alumni community |
| `churned` | Stopped logging in AND pattern suggests disengagement | Investigate, re-engage carefully |

Without medical records, the three states are latent. Use a two-component
**mixture-of-survival** model (`lifelines` + custom likelihood, or a PyMC
model) where each user's latent state is inferred from features we *can*
observe: session duration trajectory (shortening → discharge; flat-low → disengagement),
weekday regularity (regular → in-program use; erratic → opportunistic use),
and final-session depth.

**Why it matters more than any model in the existing report.** Every downstream
intervention (email nudges, notifications, "we miss you" campaigns) rests on
correctly classifying users. Getting this wrong harasses children who are
recovering at home. This is not a nice-to-have — it is a precondition for any
retention-driven tactic being ethical.

**Minimum deliverable.** A labelled subset of ~200 users hand-reviewed with KHLF
clinical staff's input, used to validate a weakly-supervised classifier over the
full base. Two-state latent classes are enough to start; three is a stretch goal.

---

### A2. Hospital partnership as natural experiment (interrupted time series)

**Observation.** Upopolis's DAU curve shows a dramatic Oct 2025 → Feb 2026
surge. Model 6 in the existing report proposes cross-correlating against *news
mentions and social media*. The far more likely driver, for a hospital-network
platform, is a **new hospital partnership going live.** KHLF knows exactly when
each partnership starts — this is treatment-timing data most causal analysts
would kill for.

**Method.** Build an **Interrupted Time Series (ITS)** or **Bayesian Structural
Time Series (CausalImpact)** model with one intervention point per partnership:

```python
from causalimpact import CausalImpact
import pandas as pd

# daily DAU, with external synthetic controls (e.g. similar non-partner days)
data = pd.read_csv("dau_daily.csv", parse_dates=["Date"]).set_index("Date")
pre_period  = ["2025-08-01", "2025-09-30"]
post_period = ["2025-10-01", "2025-11-30"]

ci = CausalImpact(data, pre_period, post_period)
ci.plot()
print(ci.summary())  # absolute and relative effect with 95% CI
```

**Why this dominates cross-correlation.** Granger / cross-correlation asks
"does signal X predict DAU at some lag?" ITS asks "given no other change, what
would DAU have been, and how much above that did we actually observe?" For
small-N single events (and Upopolis has maybe 3–5 real partnership events in
1,031 days, not enough for Granger), ITS is the right tool.

**Output.** Per-partnership effect size with credible interval, counterfactual
DAU curve, decay-to-baseline rate. That directly answers "should we invest in
more hospital partnerships vs digital marketing?"

---

### A3. China traffic: data-quality audit before expansion investment

**Flag.** The existing report shows China at 29.5% of active users (10,756
users) and the geographic expansion model (Model 7) uses this as a signal to
consider localization. This is almost certainly wrong. KHLF is a
Canadian-founded foundation partnering with North American pediatric hospitals.
A 30% share from a region with zero partnership footprint, no localized content,
and a Mandarin-language user base is overwhelmingly likely to be one of:

1. **Bot/scraper traffic** — GA4 reports identified bots but not sophisticated
   ones using residential proxies.
2. **Referral misattribution** — a specific Chinese-language blog, forum, or
   academic paper linked to Upopolis and traffic landed briefly.
3. **VPN/routing noise** — users elsewhere appearing to originate in CN.
4. **School / university research traffic** — genuine but non-mission-aligned.

**Audit pipeline.**

| Check | Method | What it tells us |
|---|---|---|
| Session depth distribution (CN vs CA) | Histogram + KS test | Bots have ~1 page, ~0s duration |
| Referrer domain breakdown for CN sessions | GA4 referrer report | Reveals the specific driver |
| Bounce rate spike on CN-heavy days | Correlation with daily CN share | Confirms non-human pattern |
| Engagement events per CN session | event-level count | Real users trigger >2 events |
| Time-of-day distribution | hourly histogram, UTC+8 | Real CN users cluster 17:00–22:00 local |

**Why this ships before any model.** If half of the user base is junk traffic,
every retention, churn, and k-factor calculation is contaminated. Fixing the
denominator is worth more than any model refinement.

---

### A4. Weekday pattern is NOT "school/professional" — it's hospital activity time

**Existing claim.** Report states the Wednesday peak / Sunday trough indicates
"school / professional audience." This is likely wrong for Upopolis.

**Alternative hypothesis.** Pediatric hospitals run structured weekday
programming: Child Life specialists, play therapy, school-on-the-unit,
activities coordinators — all weekday-staffed. Weekends have skeleton staff and
family visits (offline engagement). The weekday peak reflects **when staff
facilitate tablet/computer access for kids**, not self-directed student use.

**Test.** After zero-party data collection (A6), correlate DAU by day-of-week
with partner hospital staffing schedules. If confirmed, the strategy implication
flips entirely:

- **Under existing framing:** "build more weekday content, run Wed campaigns."
- **Under correct framing:** "train Child Life specialists on how to use
  Upopolis in their Monday morning sessions; schedule content around therapy
  slot times; the Sunday trough is fine — kids are with their families."

**Why it matters.** The report proposes product decisions downstream of a
framing that may be entirely wrong. Document this hypothesis explicitly so the
wrong conclusions don't propagate.

---

## Part B — Models Buildable From Today's Snapshot (No BigQuery Required)

The existing report leans heavily on "this requires user-level event data
export." That is true for churn, survival, and RFM. But the current CSV
snapshot already has **page-level and event-level aggregates** that nobody has
modeled yet. The following extensions ship today.

---

### B1. Content-journey Markov chain over `page_views`

**Data available now.** Section 12 of `Reports_snapshot.csv` has "Views by page
title and screen class." With no extra export, we can approximate page-to-page
transition probabilities by weighting adjacent rows' views and using session
co-occurrence from the Events table.

**Better method, if we can get GA4 `page_referrer` reports.** Build a proper
transition matrix `P[i,j] = P(next page = j | current page = i)` from
session-level navigation data. Even the "Landing Page report" + "Exit Page
report" in GA4 gives us enough for a first-order chain.

```python
import numpy as np
import pandas as pd

# P is an N×N matrix, N = number of pages
# P[i,j] = probability a user on page i goes to page j next
transitions = pd.read_csv("ga4_page_referrer.csv")
P = transitions.pivot_table(index="from_page", columns="to_page",
                            values="sessions", aggfunc="sum").fillna(0)
P = P.div(P.sum(axis=1), axis=0)  # row-normalize

# Stationary distribution = long-run time share per page
eigvals, eigvecs = np.linalg.eig(P.T.values)
stationary = np.real(eigvecs[:, np.argmax(eigvals)])
stationary = stationary / stationary.sum()
```

**Outputs.**

1. **Dead-end pages** — pages with high exit probability → content gap or UX
   issue.
2. **Hub pages** — pages with high in-degree and high onward probability →
   navigation anchors, protect and invest.
3. **Orphan pages** — reachable but rarely visited → broken internal linking.
4. **Expected path length before exit** — mean session depth conditional on
   landing page. A landing page with very short expected depth is an acquisition
   trap (users arrive but leave fast).

**Why it matters.** The existing report's retention section treats retention
as a time-based phenomenon. But retention is fundamentally a *content-journey*
phenomenon: users leave because they ran out of things to do on this session,
not because time passed. The Markov chain reveals where sessions collapse.

---

### B2. BERTopic clustering on page titles to find content gaps

**Motivation.** Upopolis has thousands of page titles visible in the snapshot.
Manual review doesn't scale. Topic modeling gives a structural view of the
content catalogue — what topics exist, what share each gets, and what topics
have high traffic but few pages (content gaps).

```python
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

titles = page_views["Page title and screen class"].dropna().tolist()
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(titles, show_progress_bar=True)

topic_model = BERTopic(embedding_model=model, min_topic_size=10)
topics, probs = topic_model.fit_transform(titles, embeddings)

topic_model.get_topic_info()
topic_model.visualize_barchart()
```

**Outputs.** Topic list, per-topic aggregate view counts, per-topic average
session duration. Cross-reference against the content team's publishing
calendar to spot topics with high demand but stale supply.

**Why it matters.** This is the first step toward a content recommendation
system. Even without recommendation deployment, the descriptive output helps
KHLF prioritize content investment.

---

### B3. Bursty-engagement Hawkes process

**Motivation.** Hospital-based usage is probably bursty, not uniform. A child
logs in, a friend at a different hospital sees a post and logs in, a family
member joins. STL (Model 2 in the report) models smooth seasonality but misses
short-term self-excitation.

**Model.** A univariate **Hawkes process** with exponential kernel:

```
λ(t) = μ + Σ_{t_i < t} α · exp(-β · (t - t_i))
```

```python
from tick.hawkes import HawkesExpKern

model = HawkesExpKern(decays=0.1)
model.fit([event_timestamps])  # list of session start times in days
print("baseline rate:", model.baseline)
print("branching ratio:", model.adjacency)
```

**Output.** Branching ratio α/β — if > 0.3, the platform shows meaningful
cascade behavior (one login triggers others). Combined with k-factor (Model 8),
this distinguishes *within-day viral bursts* from *lifetime viral coefficient*.
Very different levers for each.

---

## Part C — Ethical & Privacy Layer (Non-Negotiable for This Domain)

The existing report has zero discussion of privacy, consent, or vulnerable-user
ethics. For a platform serving minors with medical conditions, this is a gap
that needs closing before any model goes near a production recommendation.

---

### C1. Differential privacy for clinical stakeholder reports

Pediatric hospital partners will ask for per-hospital engagement reports. Small
cohort sizes (a single hospital ward may have 5–20 children active at once)
mean that standard aggregation risks **reidentification** — "three girls at
BC Children's used the photo-sharing feature last Tuesday" is potentially
identifying.

**Approach.** Apply Laplace or Gaussian noise with a calibrated privacy budget
(ε ~ 1.0 per report) using the OpenDP or diffprivlib library. Publish only
aggregates where the noised count exceeds a k-anonymity threshold (k ≥ 5).

```python
from diffprivlib.mechanisms import Laplace

mech = Laplace(epsilon=1.0, sensitivity=1.0)
noised_count = mech.randomise(true_count)
if noised_count < 5:
    report_value = "suppressed (k<5)"
else:
    report_value = round(noised_count)
```

**Why.** Hospital data-governance review boards will ask for this before they
approve partnership reports. Building it in from the start prevents
retroactive firefighting.

---

### C2. Model-governance audit of any re-engagement intervention

Before deploying the churn-prediction re-engagement campaigns proposed in Model 3
of the existing report, run a **harm audit**:

| Question | Method |
|---|---|
| Does the model disproportionately target younger users? | Subgroup AUC by age band |
| Does it target users in a specific hospital / region? | Subgroup prevalence check |
| Does "re-engagement" include push notifications that could wake sick children? | Channel design review |
| Is there an opt-out path that isn't buried? | UX review |
| Does the campaign continue after a discharge signal? | Guardrail: auto-stop after N days of no login + A1 discharge classifier |

**Deliverable.** A two-page ethics review doc that accompanies any production
model, signed off by a KHLF clinical lead.

---

### C3. Bias audit across bandwidth / device / hospital tier

Upopolis is free, but *access* to it is not equal. Kids in well-funded urban
hospitals with fast Wi-Fi get a better experience than kids in smaller
community hospitals on shared tablets. If the retention model learns patterns
that are really access patterns, it will recommend investing more in the
already-advantaged users.

**Check.** Stratify the churn model's performance and prevalence by device
class and estimated bandwidth (page-load time is a proxy). If the model's
positive predictions skew toward low-bandwidth users, it is effectively
punishing the kids with the worst infrastructure — the opposite of the mission.

---

## Part D — Methodological Upgrades to the Existing Report

### D1. Change-point detection instead of eyeballing the surge

The report manually identifies Oct 2025 as the surge start. Replace this with
unsupervised change-point detection over the full 1,031-day series:

```python
import ruptures as rpt

signal = active_users_daily["Active users"].values
algo = rpt.Pelt(model="rbf").fit(signal)
change_points = algo.predict(pen=10)  # tune penalty

# Bayesian online CPD alternative (better for uncertainty quantification):
from changepoint_detection.bayesian_online_cpd import BOCPD
bocpd = BOCPD(hazard=1/100, mu0=signal.mean(), kappa0=1, alpha0=1, beta0=1)
run_lengths, probs = bocpd.fit_predict(signal)
```

**Why.** The surge is probably not the only regime shift. CPD finds all of
them — giving a much richer narrative ("the platform had 4 phases, not 3") and
removes the bias of only investigating the surge that the analyst noticed.

---

### D2. Power analysis for any proposed A/B test

The report proposes A/B testing re-engagement campaigns (Model 3, action
triggers). With average DAU of 40 and a presumed baseline return rate of 16%,
the **minimum detectable effect** for a 2-week experiment is approximately:

```python
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

analysis = NormalIndPower()
effect = proportion_effectsize(0.16, 0.20)  # baseline vs. target
n = analysis.solve_power(effect_size=effect, power=0.8, alpha=0.05)
print(f"Required n per arm: {n:.0f}")
```

**Expected result.** Several hundred users per arm for a 4-point lift. With
current DAU this takes weeks to months to power. **Report this honestly** —
the growth team will otherwise run underpowered tests and over-interpret noise
as signal.

---

### D3. Calibration reporting, not just discrimination

The report uses AUC and Brier score for the churn model. Add:

- **Expected Calibration Error (ECE)** — is a predicted 0.7 actually 70%?
- **Reliability diagram** — visual calibration plot.
- **Decision curve analysis** — at what threshold does the model beat
  "treat everyone" and "treat nobody"?

Small cohort sizes in subgroups (per-hospital, per-country) also warrant
reporting **bootstrapped confidence intervals on subgroup AUC**, not point
estimates. With 40 DAU baselines, subgroup AUCs are noisy.

---

### D4. Leakage-proof time-based cross-validation protocol

The report mentions `TimeSeriesSplit`. Not enough — there are two leakage
vectors specific to user-level models on GA4 data:

1. **User leakage across folds** — a user appearing in both train and test
   inflates metrics. Use **grouped** time-based splits with `user_id` as the
   grouping key.
2. **Feature computation leakage** — if `sessions_last_30d` is computed over
   the whole dataset before splitting, it contains future information at
   training time. Features must be computed *as of each snapshot date* using a
   point-in-time join pattern.

```python
from sklearn.model_selection import GroupKFold
# combined with time ordering manually — there is no GroupTimeSeriesSplit in sklearn
```

**Deliverable.** A small diagram in the report showing the training/testing
windows and the feature computation cutoff for each.

---

## Part E — Social Graph & Network Effects (Mission-Aligned)

### E1. Inferred social-connector detection

**Motivation.** KHLF's core theory of change is social connection for isolated
children. The highest-mission-value users are not "power users" in the RFM
sense but **connectors** — kids whose engagement brings other kids along.

**Approach (without access to private messaging data).** Use GA4 co-session
patterns: if user A's logins are frequently followed within N minutes by
logins from set of users B, treat A as a connector candidate for B. Build a
weighted directed graph; rank nodes by out-strength.

```python
import networkx as nx

G = nx.DiGraph()
for a, b, weight in cosession_pairs:  # (anchor, follower, count)
    G.add_edge(a, b, weight=weight)

connectors = nx.pagerank(G, alpha=0.85, weight="weight")
top_connectors = sorted(connectors.items(), key=lambda x: -x[1])[:50]
```

**Why it matters.** This replaces RFM's implicit "champions = high
engagement" with "champions = high social impact." Entirely different set of
users; entirely different support strategy. This is the metric KHLF should
report to its grant funders.

---

### E2. Page-graph embeddings for content recommendation (long horizon)

Once the content-journey Markov chain (B1) is built, train node2vec or a simple
graph auto-encoder over the page graph to produce page embeddings. Use
cosine similarity to suggest next-pages. Keep it *assistive, not automated* —
a deployed recommender on a minors' platform needs human-in-the-loop moderation.

---

## Part F — Operational & Reporting Layer

### F1. Anomaly-detection alerting on DAU drop

Unsupervised anomaly detection (`prophet` + residual z-score, or a simple
rolling-median + MAD) on the daily DAU series. Trigger a KHLF operational alert
on drops > 2σ that persist for > 24h. This catches partner-hospital outages
(their Wi-Fi died, the shared tablet broke, the Child Life specialist is on
leave) faster than quarterly reporting would.

### F2. Grant-ready impact dashboard

Translate engagement metrics into the vocabulary grant reviewers actually use:

| Metric | Definition |
|---|---|
| Children served | Unique active users over reporting period |
| Hospitals reached | Partner-hospital count with non-zero active users |
| Social connection minutes delivered | Σ engagement time |
| Content accessed per child | Avg page views per user session |
| Continuity of care | % of users engaged in ≥3 separate sessions |

This lives as a view in the same dashboard but with a different audience
framing. Low technical cost, high fundraising impact.

### F3. dbt project for reproducible transforms

The current notebook parses `Reports_snapshot.csv` imperatively with string
splitting on blank lines. This will break the next time GA4 changes the export
format. Lift the parsing + cleaning into a small dbt project (or plain SQL in
DuckDB) with:

- Source freshness checks on the CSV
- Column contracts / schema tests
- Docs generation

This also removes the subtle bug where the section-index comment in the
notebook hardcodes "Section 0 = Active users by Nth day" — one extra blank line
in a future export shifts every index.

---

## Part G — Data Quality & Engineering Foundations

### G1. Schema contract with Pandera or Great Expectations

```python
import pandera as pa

schema = pa.DataFrameSchema({
    "Date": pa.Column(pa.DateTime, nullable=False),
    "Active users": pa.Column(pa.Int, checks=pa.Check.ge(0)),
})
schema.validate(active_users_daily)
```

Add one schema per parsed section. Run on every notebook execution.

### G2. Deterministic CSV parsing

Replace `raw.split('\n\n')` with a stateful parser that reads section headers
(`# ----`) explicitly. The current split is fragile to trailing-newline
differences between OSes.

### G3. Synthetic data generator for development

Release a `fake_upopolis.py` that produces a snapshot CSV with the same schema
but fake data (and an obvious watermark). Lets future contributors run the
notebook offline, and removes any risk of real data leaking into notebook
output cells committed to git.

---

## Priority stack (my recommendation)

If KHLF can only fund three of these in the next quarter:

1. **A3 — China traffic audit.** Cheapest, highest certainty of surprising
   finding, unblocks every downstream percentage in the existing report.
2. **A1 — Dual-outcome retention.** Most important strategic reframing.
   Everything in the current report downstream of "retention crisis" depends on
   this being correct.
3. **B1 — Content-journey Markov chain.** Buildable today, actionable output,
   the first thing the KHLF content team can use directly.

Second wave:

4. A2 (ITS for partnerships) — once partnership dates are compiled.
5. E1 (social connector detection) — once event-level data is available.
6. D2 + D3 + D4 (statistical rigor upgrades) — before any production A/B test.

Everything in Part C (ethics / privacy) is not optional — it runs in parallel
with every other workstream, not as a separate phase.

---

*This document is additive to `upopolis_ml_report.md`. Where they conflict, the
framing here should take precedence for any intervention that touches
individual users: Upopolis is a social-impact platform for hospitalized
children, not a growth-SaaS product.*
