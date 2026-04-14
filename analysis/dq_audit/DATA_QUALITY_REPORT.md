# Upopolis GA4 Snapshot — Data Quality Audit

**Scope:** `Google Analytics/Reports_snapshot.csv`
**Window (actual):** 2026-03-15 → 2026-04-11 (28 days)
**Audit run:** `analysis/dq_audit/run.py`
**Branch:** `feat/dq-audit`

---

## Executive summary

The snapshot has **ten distinct data-quality issues**, several of which invalidate
specific claims in `upopolis_ml_report.md`. In descending order of impact:

1. **The snapshot covers 28 days, not 1,031 days.** The existing report's
   "Jun 2023 – Apr 2026" framing and every 2023/2024 statistic in it cannot be
   derived from this repo's data. Any downstream conclusion that depends on
   long-term trends is unsupported until the real long-term export is committed
   to the repo.
2. **Five different numbers are called "retention" across the existing report
   and notebook, all different and mostly unreconciled.** They range from
   0.67% (raw Week-1 cohort) to 15.9% (the "retention crisis" headline). Four
   of those five numbers are in the single-digit percent range — the 15.9%
   headline is an outlier we cannot reproduce from the CSV.
3. **Every single bot-plausibility signal triggers. Composite suspicion score:
   1.00 / 1.00.** Views/session = 1.83, average engagement time = 0.00 seconds,
   new-user ratio = 90%, APAC cloud-hub share = 50.6%, top-country share = 26%,
   junk-title view share = 4.5%. Five of six thresholds that individually
   should fire rarely are all firing simultaneously.
4. **GA4 reports zero seconds of average engagement time on every single day
   in the window.** Either the engagement-time event handlers are broken on
   the Upopolis tag, or there is no human scroll/click engagement happening,
   or the aggregate report is censoring the value. Any "engagement" claim in
   the existing report is unsupported.
5. **Pagination-scraper signature in the page-title data.** Two different
   users' message inbox `Page 359` endpoints received 84 and 83 views. A real
   user does not have page 359 of their inbox, and two different users do not
   both land on the same deep page. This is a crawler iterating a pagination
   URL pattern.
6. **GA4 page titles contain PII.** The titles `Messages – Sarah.C – Page 359 –
   Upopolis` and `Groups – Activity – Priya Khilosiya – Upopolis` expose real
   user display names through analytics. On a minors' platform this is a
   privacy review item independent of any ML work.
7. **Retention cohorts are non-monotonic.** Cohort `1 Mar – 7 Mar` has Week 4 =
   2 and Week 5 = 3 — the same user cannot return at Week 5 without also
   being counted at Week 4, so counts cannot strictly increase. Three of six
   cohorts are affected.
8. **The production page catalogue contains 10 obvious junk/test titles**
   (`fghfghfg`, `test - Upopolis`, `second document - Upopolis`, etc.)
   accounting for 187 views (4.5% of total).
9. **The geographic distribution looks like cloud-hub traffic, not
   population-weighted human traffic.** China (25.97%) + Singapore (24.23%)
   together account for 50.6% of active users on a Canadian pediatric-hospital
   platform with no Asian partnerships.
10. **The Wednesday peak / Sunday trough is not necessarily evidence of a
    school audience.** The same pattern is produced by weekday-business-hour
    bot traffic. Until signal #3 is resolved, this claim from the existing
    report cannot be trusted.

All of these are fixable. The rest of this report documents each finding,
cites specific numbers, and lists the minimum action needed to resolve it.

---

## Finding 1 — The 1,031-day claim is unsupported

`upopolis_ml_report.md` opens with:

> Data range: June 15, 2023 – April 10, 2026 (1,031 days)

The CSV in the repo has 28 rows in every Nth-day section, and every
`# Start date:` comment is `20260315`. There is no data in this repo from
before March 2026. Every number in the existing report that references a
2023, 2024, or early-2025 value (e.g. "2023 avg DAU 27.6", "2024 avg DAU 25.8",
"1,031 days tracked") cannot be recomputed from the repo.

**Action.** Either commit the long-term BigQuery export that those numbers
were derived from, or prefix every long-term claim in the existing report with
"(source not in repo)". I recommend the former — downstream ML work will want
the full series anyway.

---

## Finding 2 — "Retention" means five different things

The single most cited number in the existing report is "15.9% retention". The
snapshot supports several very different numbers all plausibly labeled
"retention":

| Metric | Value | Definition | Source |
|---|---:|---|---|
| Raw Week-1 cohort return | **0.67%** | Σ Week 1 / Σ Week 0 across non-censored cohorts | computed from `retention_cohorts` |
| DAU returning fraction | **9.95%** | (active – new) / active, aggregate over window | from `active_users_daily` + `new_users_daily` |
| Discharge-adjusted Week-1 | **1.38%** | Dual-outcome reframe: exclude 60% hospitalized users × (1 – Pr(LOS ≥ 7)) from denominator | `upopolis.retention.dual_outcome_reframe` |
| Upper-bound Week-1 | **1.69%** | Assumes every hospitalized user is still admitted at Week 1 | same |
| Existing report claim | **15.9%** | not reproducible from the CSV | `upopolis_ml_report.md` |

![retention framings](charts/04_retention_framings.png)

The existing report conflates these. Every strategic recommendation in the
report ("fix onboarding because D1 retention is low", "the retention crisis
is the priority", "run re-engagement campaigns") cites a number in the
"retention" basket. Which number, at what layer, is the actionable one?

**Action.** Replace every occurrence of "retention: X%" in the report with
the specific metric name. Pick a single headline (I recommend the raw cohort
number, unadjusted, because it's closest to the CSV ground truth) and then
compute everything else relative to it.

**Deeper issue.** Even the 0.67% raw number is 24× worse than the report's
15.9%. If the report's 15.9% came from a different dataset, that dataset's
retention is fundamentally different from this snapshot's. That's a red flag
about which dataset the team is planning strategy from.

---

## Finding 3 — Composite bot-suspicion score maxes out at 1.00

![bot plausibility signals](charts/02_bot_signals.png)

The audit computes a six-signal composite suspicion score. Every signal
triggers:

| Signal | Observed | Threshold | Direction |
|---|---:|---|---|
| Views per session | 1.83 | ≥ 2.0 | below |
| Avg engagement seconds | 0.00 | ≥ 10 | below |
| New-user ratio | 90.0% | ≤ 70% | above |
| APAC cloud-hub share (CN, SG, HK, RU, KZ) | 50.6% | ≤ 10% | above |
| Top-country share | 26.0% | ≤ 25% | above |
| Junk-title view share | 4.5% | ≤ 1% | above |

Any single one of these could be explained. All six firing simultaneously is
characteristic of heavy bot contamination.

**What this does NOT prove.** That Upopolis has no real users. It proves that
the aggregate numbers in the snapshot cannot be interpreted as "humans doing
things on a social platform" without first partitioning out the bot component.

**Action.** Implement GA4's bot-filtering more aggressively: enable "Filter
known bots and spiders", add IP exclusion for known cloud ranges (AliCloud,
Tencent Cloud, GCP Singapore, AWS Singapore), and require at least one
engagement event (`scroll`, `click`, or time > 10s) before a session counts
as "engaged" for downstream metrics.

---

## Finding 4 — Engagement time is zero on every single day

![engagement time zero](charts/06_engagement_time.png)

GA4 section 2 (`Average engagement time per active user`) reads **zero** on
all 28 days. This is extraordinary. Three candidate explanations:

1. **Instrumentation bug.** The Upopolis GA4 tag isn't firing
   `user_engagement` events, so GA4 has no way to accrue engagement time even
   for real sessions. Fix: verify the global site tag fires `page_view` with
   `engagement_time_msec` on unload.
2. **iframe or SPA loader.** The main content is loaded into an iframe or a
   SPA shell that isn't instrumented, so GA4 sees only the shell page view
   (which immediately becomes hidden as the iframe takes focus).
3. **All traffic is bots.** Bots don't trigger scroll, click, or timer
   events, so engagement accrual is always zero. Consistent with Finding 3.

**The existing report cites engagement-time metrics.** Those numbers must be
coming from a different dataset. They are not in this CSV.

---

## Finding 5 — Pagination-scraper signature

Sorted by views in section 10 (`page_views`), after the normal landing pages,
two rows stand out:

```
Messages – Sarah.C – Page 359 – Upopolis            84 views
Messages – Mary-Grace.W – Page 359 – Upopolis       83 views
```

These are per-user message-inbox pagination URLs at **page 359**. A real user
cannot have page 359 of their inbox (that would be ~7,000 messages). Two
different users having their exact page 359 URL hit 80+ times each in a 28-day
window is characteristic of:

- A crawler iterating a `?page=N` pattern across discovered user URLs.
- A failed de-duplication inside the GA4 tag (same URL being counted multiple
  times on an SPA re-render).

Both explanations contaminate the data. The first is more likely — see the
`Docs Archive - Page 17 of 18` pattern that also appears with suspiciously
uniform view counts (6, 5, 4, 3, 3, 3, 3, 3, …).

More broadly, **13.8% of all page views in the window come from three clearly
suspicious surfaces**: Login pages (282 views), paginated archives (235 views),
and search-result pages (9 views). That's 526 of 3,803 total views.

**Action.** Add `?page=\d+` to GA4's `Exclude URL query parameters` list, add
`/messages/` and `/wp-login.php` equivalents to the exclude-path list, and
file a bug on the Upopolis GA4 tag to de-duplicate SPA view events.

---

## Finding 6 — PII in GA4 page titles

The titles above (`Sarah.C`, `Mary-Grace.W`) are user display names leaking
from the private-message UI into page title strings, which then flow into GA4
reports. Section 10 also contains:

```
Groups – Activity – Mary-Grace.W – Upopolis            65 views
Groups – Activity – Priya Khilosiya – Upopolis         43 views
Friends & Groups – Activity – Priya Khilosiya – Upopolis 43 views
Groups – Activity – Claire.S (UPal) – Upopolis          19 views
```

For a platform serving minors in pediatric hospital settings, exposing real
(even if abbreviated) display names through analytics is a
privacy-review-board item independent of any ML modeling. Google's GA4 data-
processing terms do not permit PII in page titles.

**Action (urgent).** Patch the Upopolis frontend to set `document.title =
"Messages – Upopolis"` (without the user identifier) for every private-scope
page, and configure GA4 to use a custom `page_title` dimension rather than the
raw DOM title. Audit historical GA4 data for PII; request deletion from
Google's support if any is found.

This finding is not an ML deliverable. It is a privacy-ops deliverable.
Flagging it here because the audit surfaced it and it is more urgent than any
model improvement.

---

## Finding 7 — Retention cohorts are non-monotonic

![cohort heatmap](charts/07_cohort_heatmap.png)

Cohort counts should monotonically decrease across weeks: a user counted in
Week 5 must also have been counted in Weeks 1-4 to still be "retained". The
snapshot has:

| Cohort | Week 0 | Week 1 | Week 2 | Week 3 | Week 4 | Week 5 | Violation |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 Mar – 7 Mar | 622 | 5 | 3 | 2 | **2** | **3** | W5 > W4 |
| 8 Mar – 14 Mar | 507 | 4 | 3 | 2 | **3** | −1 | W4 > W3 |
| 15 Mar – 21 Mar | 308 | 1 | **2** | 1 | −1 | −1 | W2 > W1 |

Three of six cohorts violate monotonicity. Possible explanations:

1. **GA4 reporting uses a bucket-based cohort definition** (number of weeks
   in which the user had *any* session, not strictly return-after-absence).
   Under that definition a user can "reappear" in Week 5 having been absent
   from Week 4.
2. **Cohort definitions shift mid-report.** If user_id is based on client
   cookie and the cookie expires, a user can be re-cohorted.
3. **Data freshness**: the `-1` censoring may interact with delayed data
   backfills.

Under any explanation, the `upopolis_ml_report.md` Model 1 "D1/D7/D30/D90"
cohort curves cannot be directly computed from this data without first
clarifying which definition GA4 is actually using.

**Action.** Stop using the GA4 aggregate cohort table for modelling. Either
(a) compute cohorts from user-level events in BigQuery under a single
definition or (b) document the non-monotonic behavior as a known feature of
the data source and exclude it from retention modeling.

---

## Finding 8 — Junk page titles in production data

```
fghfghfg - Upopolis                    1 view
test - Upopolis                        1 view
second document - Upopolis             1 view
second document - Upopolis Island      1 view
Test - Upopolis                        167 views
```

The `Test` page with 167 views is the most interesting — it's listed as the
5th most-viewed page on the entire platform. That's either (a) a page literally
titled "Test" that someone forgot to rename, or (b) a testing endpoint that
crawlers and dev traffic are hitting repeatedly.

All ten junk titles collectively account for 187 views (4.5% of the 3,803
total). Not a huge share, but enough to distort per-page views in any content
model.

**Action.** Delete the junk pages from production or mark them `noindex` +
exclude from GA4. Recompute content-journey models after exclusion.

---

## Finding 9 — Geographic distribution looks like bot traffic

![country distribution](charts/01_country_distribution.png)

```
CN     417 users   25.97%
SG     389 users   24.23%
US     335 users   20.86%
CA     270 users   16.81%
IN      38 users    2.37%
MX      16 users    1.00%
DE      14 users    0.87%
GB      14 users    0.87%
```

This is suspicious for three reasons:

1. **APAC dominance on a Canadian platform with no APAC partnerships.** China
   and Singapore combined = 50.6%. KHLF operates Upopolis primarily in Canada.
   No partnership, localization, or marketing presence in either country.
2. **Singapore specifically is a major AWS/GCP Asia-Pacific region.** A lot
   of residual GA4 traffic from Asia gets geolocated to Singapore because the
   routing is through SG datacenters.
3. **China bots are well-known on wide-open GA4 sites.** Alibaba Cloud and
   Tencent Cloud scraper traffic has been a persistent problem for GA4 tags
   without IP filtering since 2019.

The `upopolis_ml_report.md` Model 7 (geographic expansion scoring) uses this
data as a signal to invest in localization for China and Singapore. **That
recommendation is almost certainly wrong** — the "Chinese users" are probably
not Upopolis's audience.

**Action.** Before any localization investment, split the CN + SG cohorts by
at least these criteria: average session duration, `user_engagement` event
presence, and referrer domain. Real hospitalized children in China would show
very different session fingerprints than scraper traffic. If after splitting
there is still a non-trivial human-seeming population, then and only then
investigate outreach.

---

## Finding 10 — Weekday pattern is not proof of a school audience

![weekday pattern](charts/05_weekday_pattern.png)

| Day | Avg active users |
|---|---:|
| Monday | 63.8 |
| Tuesday | 77.5 |
| Wednesday | **100.2** |
| Thursday | 78.2 |
| Friday | 60.0 |
| Saturday | 47.3 |
| Sunday | **47.0** |

This is the Wednesday peak / weekend trough pattern. The existing report
calls it "consistent with a school / professional audience" and draws
product recommendations from it.

**Alternative explanation.** This exact pattern is produced by *any*
weekday-business-hour-concentrated activity — including:

- Scraper fleets running only during business hours (to avoid saturating
  bandwidth and to match when their targets are online).
- Content teams publishing and reviewing during work hours.
- Hospital Child Life specialists facilitating weekday tablet access (the
  corrected hypothesis I proposed in `project-extension-ideas.md` section A4).
- School-year student use (the existing report's claim).

All four produce an indistinguishable aggregate pattern. Picking "school
audience" out of this list without further evidence is unjustified.

**Action.** Overlay the DAU time series on hospital partner staffing schedules
when available. If the peak matches hospital activity hours, the Child Life
hypothesis wins. If it matches 9–5 PST/EST specifically, the content-team /
bot-fleet hypothesis wins. Do not assume.

---

## Appendix A — Raw metrics summary

```json
```

See `artifacts.json` for the full audit output. Key numbers:

```
window:          2026-03-15 → 2026-04-11 (28 days)
active users:    1,738 (28-day sum, not unique)
new users:       1,565 unique
new/active:      90.0%
sessions:        2,073
page views:      3,803
unique titles:   441
countries:       51
top country:     CN (25.97%)
engagement avg:  0.00 seconds
bot suspicion:   1.00 / 1.00
schema problems: 3 (cohort non-monotonic)
junk titles:     10 rows, 187 views (4.5%)
```

## Appendix B — Charts index

| File | Subject |
|---|---|
| `charts/01_country_distribution.png` | Top 15 countries, cloud hubs highlighted |
| `charts/02_bot_signals.png` | Six-signal composite suspicion score |
| `charts/03_cohort_retention.png` | Raw Week-1 cohort return rates |
| `charts/04_retention_framings.png` | Five numbers all called "retention" |
| `charts/05_weekday_pattern.png` | Day-of-week average |
| `charts/06_engagement_time.png` | Engagement-time = 0 every day |
| `charts/07_cohort_heatmap.png` | Cohort retention heatmap |

## Appendix C — Reproducing this audit

```bash
.venv/bin/python -m upopolis validate    # schema problems
.venv/bin/python -m upopolis summary     # key numbers
.venv/bin/python -m upopolis retention   # retention framings
.venv/bin/python -m upopolis countries   # country table with investigate flag

PYTHONPATH=. .venv/bin/python analysis/dq_audit/run.py   # full audit + charts
.venv/bin/python -m pytest tests/ -q                      # unit tests
```

---

*Generated by `analysis/dq_audit/run.py`. See `artifacts.json` for the
machine-readable form. This audit is the prerequisite for every downstream
ML branch in this repo — fixing these 10 issues (or at minimum documenting
which ones are accepted limitations) must precede any retention, churn,
survival, or geographic-expansion modelling.*
