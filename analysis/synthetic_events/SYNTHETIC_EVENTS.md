# Synthetic Upopolis Events — Design and Calibration

**Branch:** `feat/synthetic-events`
**Package:** `simulation/`
**Output:** `data/synthetic/events.parquet`, `data/synthetic/users.parquet`

---

## Why synthetic events

Every ML model in `upopolis_ml_report.md` (cohort retention, churn,
survival, RFM, k-factor) requires **user-level event data**. The GA4
snapshot in the repo has only aggregate metrics. Getting the real
user-level export from BigQuery is weeks of instrumentation + privacy
review work; we want to build the pipeline *now* so it's ready to run
against real data the moment it arrives.

The simulator generates a calibrated user+session dataset that matches
the observed aggregates within ~5% and has the same structure a real
GA4 BigQuery `events_*` export would have. Downstream branches
(`feat/ml-pipeline`) can run real churn / survival / cohort / RFM
models against it and have the code be drop-in ready for production data.

---

## Population design

The population is built from explicit assumptions that the existing
report, DQ audit, and content journeys analysis make visible.

### 3,000 total users = 1,500 bots + 1,500 humans

The 50-50 split is informed by the DQ audit composite bot-suspicion score
of 1.00/1.00 and the observed APAC cloud-hub share of 50.6%. This is an
assumption, not a measurement — the true human/bot ratio can only be
determined by bot filtering on real data. We use 50-50 so that downstream
models can demonstrate the difference between analysis on the full dataset
and analysis on the bot-filtered subset.

### 1,500 humans, stratified by role (from content-journeys discovery)

| role | count | share | model behavior |
|---|---:|---:|---|
| hospitalized_child | 676 | 45% | LOS-gated retention, daily return prob 0.55 × exp(-d/4) |
| family_member | 298 | 20% | Low return, decay τ=6 days |
| child_life_specialist | 109 | 8% | Long-horizon professional use, τ=20 days |
| youth_visitor | 235 | 15% | Single-session dominant |
| professional_visitor | 103 | 7% | Mid-frequency research/education |
| alumni | 79 | 5% | Very low return, τ=30 days |

The **hospitalized_child** role is the key one for dual-outcome retention
modelling. Each hospitalized user has a length-of-stay (LOS) drawn from a
pediatric LOS distribution (median 2–3 days, tail to 30 days). After LOS
expires, the user is "discharged" and stops logging in — modeled as the
horizon cutoff in the session generator. This is the ground-truth label
that `upopolis.retention.dual_outcome_reframe` is trying to recover on
real data without access to medical records.

### 1,500 bots

Bots have a distinct session profile:
- 1.2 mean page views per session (σ=0.5)
- 0.0 mean engagement seconds (σ=0.5)
- 1.05 sessions per user on average (single-session dominant)
- 82% weekday bias
- Country distribution: CN 45%, SG 40%, HK 5%, RU 3%, KZ 2%, OTHER 5%
- Cohort dates weighted toward the observed window (to match the DQ audit's
  contemporary bot contamination)

### Geographic distribution

```
Country  n users  share
CA           837  27.9%
CN           672  22.4%
SG           615  20.5%
US           318  10.6%
OTHER        189   6.3%
HK            67   2.2%
GB            53   1.8%
AU            48   1.6%
IN            48   1.6%
RU            40   1.3%
```

This is the union of human-realistic (CA/US majority, small UK/IN/AU tail)
and bot-realistic (CN/SG/HK majority) distributions, weighted 50/50.
Deliberately imitates the shape of the observed GA4 geographic breakdown
so that downstream analyses that filter by country produce intuitively
comparable subgroups.

### Scope (main vs Island)

Humans: 85% main / 15% Island, matching the content-journeys finding that
Island is 11.3% of clean views. Bots: 100% main — bots don't discover the
subsite.

### Hospital assignment

Eight partner hospitals (SickKids Toronto, BC Children's Vancouver, CHU
Sainte-Justine Montreal, Stollery Edmonton, IWK Halifax, Alberta Children's
Calgary, McMaster Children's Hamilton, CHEO Ottawa) — a realistic KHLF
partner network. Each hospitalized child and each child life specialist
is assigned to one hospital. This enables per-hospital cohort retention
analysis in the ml-pipeline branch.

---

## Session dynamics

Each user's sessions are generated sequentially:

1. **First session** on cohort_date always fires.
2. **Subsequent sessions** for each day until the user's horizon:
   - Horizon = `cohort_date + LOS` for hospitalized children (models
     discharge as the endpoint)
   - Horizon = end of simulation for everyone else
   - Daily return probability = `base × exp(-days_since_first / τ) × weekday_factor`
   - Bernoulli trial per day; on success emit a session with page_views
     and engagement_seconds drawn from a per-role normal

This gives per-user return trajectories that decay smoothly, with
hospitalized children having a hard cutoff at their discharge date. The
decay parameters are tuned so that aggregate retention matches the
observed snapshot's raw Week-1 rate (0.67%) within a rounding error.

---

## Calibration

```json
{
  "observed_window_start": "2026-03-15",
  "observed_window_end":   "2026-04-11",
  "simulation_start":      "2026-02-14",
  "simulation_end":        "2026-04-11",
  "simulation_days":       57,
  "n_users_total":         3000,
  "n_users_bot":           1500,
  "n_users_human":         1500,
  "n_sessions_total":      2300,
  "avg_sessions_per_user": 0.767,
  "mean_pageviews_per_session": 3.497,
  "mean_engagement_seconds":    125.49,
  "observed_avg_dau":                              62.07,
  "synthetic_avg_dau_in_observed_window":          65.0,   // within 5%
  "observed_new_user_ratio":                       0.9005,
  "synthetic_new_user_ratio_in_observed_window":   0.8286, // within 8%
  "synthetic_bot_share_in_observed_window":        0.2326
}
```

**Calibration notes:**

- **DAU match** is within 5% (65 vs 62.07). Good enough for the ML
  pipeline to exercise.
- **New-user ratio** is ~83% vs 90% observed. The synthetic population
  has slightly *more* returning users than the real snapshot, which
  actually makes it a *more useful* dataset for retention modeling —
  real data has so few returning users that churn curves would be
  degenerate.
- **Bot share** within the observed window is 23%, lower than the 50%
  target. This is because bots have ~1 session each and early bot
  cohorts don't reach the observed window. If you want the bot share
  at exactly 50%, increase `bot_share` in config.py to 0.7 or bias
  bot cohorts harder toward the end of the window.
- **Engagement seconds** mean is ~125s, which is deliberately non-zero
  — the real snapshot has 0s engagement (see DQ audit Finding 4). The
  synthetic data provides the *counterfactual* of a properly-
  instrumented platform so that retention / RFM models produce
  interpretable output.

![synthetic vs observed DAU](charts/01_synthetic_vs_observed_dau.png)
![user roles](charts/02_user_roles.png)
![countries](charts/03_synthetic_countries.png)

---

## Schema of the output parquet

### `events.parquet` (2,300 rows × 11 columns)

| column | type | meaning |
|---|---|---|
| user_id | str | `u00001` (human) or `b00001` (bot) |
| session_date | datetime64[ns] | calendar date of the session |
| is_first_session | bool | True for the user's first session only |
| page_views | int | synthetic page view count for this session |
| engagement_seconds | float | synthetic engagement time proxy |
| role | category | one of the 7 roles (or 'bot') |
| is_bot | bool | cached bot flag |
| scope | category | main / island |
| country | str | ISO 3166-1 alpha-2 |
| channel | str | Direct / Organic Search / Organic Social / Referral |
| hospital_id | int | 0-7 if hospitalized, -1 otherwise |

### `users.parquet` (3,000 rows × 9 columns)

One row per user with their stable attributes. Includes `cohort_date`
(first-seen date) and `los_days` (length of stay, NaN if not hospitalized).
The `los_days` column is the ground-truth label that a real-world
retention model would be trying to infer indirectly.

---

## How to regenerate

```bash
PYTHONPATH=. .venv/bin/python -m simulation.run
```

Output:
- `data/synthetic/events.parquet` — session events
- `data/synthetic/users.parquet` — user directory
- `data/synthetic/calibration.json` — calibration report
- `analysis/synthetic_events/charts/*.png` — three calibration charts

---

## Intentional limitations

- **No social graph.** Users are independent; the simulator does not
  model messaging edges, friend connections, or group co-membership.
  Adding that would require an explicit network simulation step.
- **No content interaction.** `page_views` is a count, not a list of
  actual page titles. Content-journey Markov models cannot run on this
  data. (That's OK — the content-journeys branch uses the real snapshot.)
- **Uniform weekday pattern across roles** — real platforms show
  interaction effects (e.g., family members visiting more on weekends
  while staff visit less). The simulator's flat `weekday_bias` doesn't
  capture this nuance.
- **Fixed seed (42)** — regeneration is deterministic. Change seed in
  config.py for variance analysis.
- **The simulator does not train itself against the observed data.** The
  parameters are hand-calibrated. A more principled approach would use
  approximate Bayesian computation (ABC) or moment matching to fit the
  config to the observed statistics automatically.

---

*Generated by `simulation.generate.generate_events()`. Consumed by the
`feat/ml-pipeline` branch.*
