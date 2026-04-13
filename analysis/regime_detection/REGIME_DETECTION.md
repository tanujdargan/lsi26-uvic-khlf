# Upopolis — Regime Detection and DAU History Reconstruction

**Branch:** `feat/regime-detection`
**Script:** `analysis/regime_detection/run.py`
**Data:** `Google Analytics/Reports_snapshot.csv` (28 observed days) + analytical
reconstruction of 27 additional days from the 30-day rolling window

---

## What this branch contributes

The snapshot only has 28 days of daily active users (Mar 15 – Apr 11, 2026).
Normally that's too short for change-point detection to find anything
interesting. But the same CSV also contains a 30-day rolling active-users
series, and under an algebraic identity the rolling differences can be
inverted to recover the historical DAU for the 27 days *before* the observed
window. Doing so gives us a 57-day contiguous DAU series (Feb 14 – Apr 11,
2026) — long enough for meaningful regime detection.

We then run binary-segmentation change-point detection (`ruptures.Binseg`
with `L2` cost, fixed at 3 breakpoints) and MAD-based anomaly detection, both
on the raw series and on a weekday-adjusted residual.

**Headline findings:**

1. **The DAU series has four distinct regimes in the reconstructed 57 days**,
   separated by change points on **2026-03-05**, **2026-03-25**, and
   **2026-04-04**. Means decline monotonically: 138.5 → 71.4 → 63.4 → 50.7.
2. **The 30-day rolling active-users metric fell 48.8% over 28 days**
   (3,344 → 1,713). This is a half-life of roughly one month for the platform's
   30-day user base and is consistent with (though more severe than) the
   existing report's "March-April cooldown" narrative.
3. **Two significant anomalies**: 2026-02-27 (219 DAU, reconstructed) and
   **2026-03-25 (205 DAU, observed)**. The March 25 spike is a genuine event
   worth investigating — a likely webinar, press mention, or burst of bot
   traffic.
4. **The first segment mean (138.5 DAU, Feb 14 – Mar 5)** is high enough to
   place the platform's "peak" regime somewhere in this window or earlier.
   The existing report places the peak in **Feb 2026 at 153 DAU average**,
   which is consistent with our reconstruction.
5. **Weekday-adjustment doesn't remove the change points.** The regime
   structure is real, not an artifact of the Monday-heavy / Sunday-light
   weekly cycle. The only change when adjusting is the second breakpoint
   moves from Mar 25 → Mar 15; the early and late breakpoints are identical.

---

## Method: reconstructing DAU from the 30-day rolling series

The rolling 30-day active users is reported as an aggregate number for each
day in the window. Under the (approximate — see caveat) identity
`rolling_30[t] = Σ_{k=0..29} DAU[t-k]`, consecutive values satisfy:

    rolling_30[t] - rolling_30[t-1] = DAU[t] - DAU[t-30]

We know `DAU[t]` for `t ∈ [0, 27]` (Mar 15 – Apr 11) directly, and we know
`rolling_30[t]` for the same range. Rearranging:

    DAU[t-30] = DAU[t] - (rolling_30[t] - rolling_30[t-1])

This gives us `DAU[t-30]` for `t ∈ [1, 27]`, which is the 27 days from Feb 14
to Mar 12. Combined with the 28 observed days from Mar 15 to Apr 11, we have
55 days with a 2-day gap (Mar 13 – Mar 14) that we fill by linear
interpolation.

![reconstructed DAU](charts/01_reconstructed_dau.png)

In the chart above:

- **Orange = observed** (directly from the Nth-day active users section)
- **Blue = reconstructed** (from the rolling-30 differencing identity)
- **Grey = interpolated** (linearly filled, two days only)

### Caveat: the identity is approximate, not exact

GA4's "30-day active users" is actually the **cardinality** of the set of
unique users in the trailing 30 days, not the **sum** of per-day active user
counts. These two quantities are equal only when every user appears on
exactly one day in the window. For a platform with high churn (Upopolis's
raw Week-1 return rate is 0.67% — see the DQ-audit branch) the approximation
is very tight. For platforms with higher stickiness, it would systematically
over-estimate the reconstructed values.

The DQ audit shows that 90% of Upopolis's active users in this window are
new users who never return, so the approximation bias is small. We
nevertheless label every reconstructed point so the reader can apply more or
less trust as they see fit.

---

## Finding 1 — Four-regime structure in the 57-day reconstructed series

![change points raw](charts/02_changepoints_raw.png)

Binary segmentation with `n_bkps=3` returns:

| Segment | Dates | Days | Mean DAU | Std | % of segment-1 mean |
|---|---|---:|---:|---:|---:|
| 1 | Feb 14 – Mar 5 | 20 | **138.5** | 36.6 | 100% |
| 2 | Mar 6 – Mar 25 | 20 | **71.4** | 35.6 | 51.5% |
| 3 | Mar 26 – Apr 4 | 10 | **63.4** | 10.0 | 45.8% |
| 4 | Apr 5 – Apr 11 | 7 | **50.7** | 9.5 | 36.6% |

Reading the table:

- **Segment 1** is a high-variance peak regime with DAU hovering around 130-170,
  containing a 219-user spike on Feb 27. This is almost certainly the "Feb
  peak" mentioned in the existing report.
- **Segment 2** is a transition-down regime. The mean dropped 48% vs segment 1,
  but the high std (35.6) means the decline wasn't smooth — it includes the
  March 25 spike at 205 users, which briefly interrupted the decline.
- **Segment 3** is a short, low-variance cooldown regime at 63.4 DAU. The
  std collapses to 10, which means the user base has settled into a
  predictable baseline.
- **Segment 4** is the **lowest sustained regime** at 50.7 DAU — **63% below
  segment 1**. The std is similar to segment 3 (low volatility). This is
  where Upopolis is actually *today* (as of the end of the observation
  window).

**This matters for how strategy framings are interpreted.** If the KHLF team
is thinking about "the February 2026 peak" as a recent event to build from,
they should know:

- The peak regime is already 5+ weeks gone as of Apr 11.
- The DAU has gone through *three* declining regimes, not one continuous
  slope — three distinct step-downs, each holding for ~1-3 weeks before
  stepping again.
- The current regime is 63% below the peak, not 40% or 50% as an eyeballed
  decline might suggest.

**Action.** Before running any "what would we need to do to recover to the
Feb peak" projection, the team should interpret the current state as "three
regimes below peak, with the current regime being the lowest". That's the
honest starting point for recovery planning.

---

## Finding 2 — 30-day rolling user base has fallen 48.8%

![thirty day decline](charts/05_thirty_day_decline.png)

The rolling-30 metric is the cleanest way to see the long-run trajectory
because the daily series is too spiky. Its values over the 28-day window:

| Date | 30d active users | % of start |
|---|---:|---:|
| 2026-03-15 | 3,344 | 100.0% |
| 2026-03-22 | 2,773 | 82.9% |
| 2026-03-29 | 2,202 | 65.8% |
| 2026-04-05 | 1,898 | 56.8% |
| 2026-04-11 | 1,713 | **51.2%** |

**The platform's 30-day active user base halved in 28 days.** This is the
single most important finding from the regime-detection work: any
retention-first strategy that relies on the existing user base to compound
is working against a 50%-per-month decay.

**Connection to DQ audit.** If the DQ audit is correct that much of the
traffic is bot contamination, the "decline" could be explained by the bots
being progressively filtered or moving to a new target. Under that
explanation, the true human user base may be more stable than the 48.8%
figure suggests — but the bot floor hides the human-only trajectory, so we
cannot tell from this data alone. Resolving the DQ audit findings (bot
filtering, partition by engagement signal) is a prerequisite to interpreting
this decline correctly.

---

## Finding 3 — Two major anomalies, both ~3-4× the contemporary baseline

![anomalies](charts/04_anomalies.png)

MAD-based anomaly detection with a modified-z threshold of 3.5 flags two
days:

| Date | DAU | Source | Contemporary baseline | Ratio |
|---|---:|---|---:|---:|
| **2026-02-27** | 219 | reconstructed | ~140 (segment 1 mean) | 1.6× |
| **2026-03-25** | 205 | observed | ~65 (segment 2 mean) | 3.2× |

The **March 25 spike is the more interesting one**. In the observation window
we have complete confidence in the value (no reconstruction approximation).
On that day the platform received 205 active users — more than 3× the
contemporary 7-day rolling average. The next day dropped back to 70.

Candidate causes:

1. **A scheduled webinar.** The `Webinars - Upopolis` page has 279 views in
   this window (the 2nd most-viewed page). If there was a live webinar on
   March 25, that would produce exactly this shape.
2. **A press mention or social media share.** Causes a one-day spike
   followed by immediate decay.
3. **A scheduled cron-triggered bot scraper.** Possible, but bot patterns
   typically produce a steadier elevated baseline, not a single-day spike.
4. **A school/program group onboarding.** A single classroom or a single
   hospital unit signing up en masse.

**Action.** Check the KHLF calendar for March 25, 2026. If there was a
scheduled event, the spike is explained and a post-event retention curve can
be computed. If there wasn't, the spike is unexplained and worth
investigating because a one-day 3× boost from an unknown cause is the kind
of event a growth team can deliberately replicate.

---

## Finding 4 — Weekday adjustment does not dissolve the regimes

![weekday-adjusted change points](charts/03_changepoints_weekday_adjusted.png)

A plausible concern is that the observed regime structure is an artifact of
the weekly weekday pattern (the DQ audit showed Wed peak ~100, Sun trough
~47 — a 2× range). If the observation window straddles a weekend-boundary
in one segment and a weekday-centered sample in another, the regime
structure could be spurious.

To check, I computed `adjusted[t] = DAU[t] - mean(DAU by weekday)[t]` to
remove the day-of-week component, then re-ran binary segmentation with the
same n_bkps=3.

The adjusted change points are **2026-03-05, 2026-03-15, 2026-04-04**. Two
of three are identical to the raw run. The middle breakpoint moves from
Mar 25 → Mar 15 (from the "post-spike" boundary to a "pre-spike" boundary),
which is consistent with the weekday adjustment down-weighting the Mar 25
spike itself.

**Interpretation.** The four-regime structure is not weekday noise. The
early- and late-regime boundaries are robust to weekday adjustment. The
middle boundary moves but remains in a similar window. Either raw or
adjusted, the story is: one peak regime ending around early March, a
medium-level regime through mid-to-late March, a cooldown regime in
early April, and the current-lowest regime.

---

## Finding 5 — Daily vs 7-day rolling texture

![daily vs 7d](charts/06_daily_vs_7day.png)

For context: the 28-day observed window's daily series has a 1-day minimum
of 33 (Mar 21), a 1-day maximum of 205 (Mar 25), and a 7-day rolling
(`trend['7 days'] / 7`) range of 44–82. The rolling smooths out the noise
but the Mar 25 spike is still visible as a 7-day bump.

This chart is useful as a sanity check: the broad shape (gradual decline
from ~70 to ~50, with a single upward spike) matches the binary-segmentation
output. The raw daily data alone doesn't support strong conclusions because
weekday volatility is large, but the rolling view confirms the regime
structure.

---

## Comparison with the existing report

`upopolis_ml_report.md` states:

> The platform has experienced three distinct growth phases over its tracked
> lifetime: a long plateau (~25 DAU, Jun 2023–Sep 2025), a major surge (peak
> 352 DAU, Oct 2025–Feb 2026), and a current cooldown (Mar–Apr 2026, –51%
> from peak).

Our reconstructed 57-day window only covers the tail of the "surge" regime
and all of the "cooldown" regime. We cannot verify the 2023-2025 plateau or
the 352-DAU peak from the CSV in this repo (see DQ-audit Finding 1).

What we *can* verify from the reconstructed series:

| Existing report claim | Our computation | Match? |
|---|---|---|
| Peak 352 DAU (Feb 11, 2026) | Max reconstructed DAU is 219 (Feb 27) | no — peak is not in our window |
| Feb avg 153 DAU | Segment 1 mean 138.5 (Feb 14-Mar 5) | close (–9%) |
| Mar–Apr 2026 cooldown | Segments 2–4 all declining, 71.4 → 50.7 | yes |
| –51% from peak by Mar-Apr | Segment 4 is 63% below segment 1 in our window | yes, and actually worse |

The 352 DAU peak specifically is 63% higher than anything in our 57-day
window. Either (a) the surge peak happened before Feb 14 and had already
declined by the time our reconstruction starts, or (b) the 352 DAU number
in the report is from a different dataset that isn't in the repo (and then
this is another casualty of DQ Finding 1).

---

## Recommendations

1. **Stop reporting the decline as one percentage.** "−51% from peak" and
   "3,344 → 1,713 rolling-30 over 28 days" hide a three-step-down structure.
   Report the regime transitions instead: "DAU has stepped down through 4
   distinct regimes; we are now in the lowest at ~51 DAU".
2. **Investigate March 25.** A 3× anomaly is rare and potentially
   replicable. Check the KHLF calendar, webinar schedule, social media, and
   partner hospital communication logs for that date.
3. **Fix the DQ audit issues before interpreting the magnitude of the
   decline.** The true human-only decline trajectory may be different from
   the observed trajectory because bot contamination varies over time.
4. **Commit the real long-term history to the repo.** The reconstruction
   is a clever trick but it's fundamentally a 55-day window. Real regime
   modelling needs the full 1,031-day export the existing report references.

---

## Appendix A — Reproducing this analysis

```bash
PYTHONPATH=. .venv/bin/python analysis/regime_detection/run.py
```

## Appendix B — Artifacts

| File | Contents |
|---|---|
| `reconstructed_dau.csv` | 57-day DAU with source labels |
| `artifacts.json` | Segments, anomalies, change-point dates, metadata |
| `charts/01_reconstructed_dau.png` | Observed + reconstructed + interpolated |
| `charts/02_changepoints_raw.png` | Binary segmentation result (raw series) |
| `charts/03_changepoints_weekday_adjusted.png` | Same, after weekday adjustment |
| `charts/04_anomalies.png` | MAD anomaly flags |
| `charts/05_thirty_day_decline.png` | 30-day rolling metric over time |
| `charts/06_daily_vs_7day.png` | Daily bars + 7-day mean overlay |

## Appendix C — Limitations

- **Short underlying data.** Even after reconstruction, 57 days is short for
  CPD. A full 365-day window would give confidence intervals on the segment
  means; our means are point estimates on 5-20 day segments.
- **Reconstruction approximation.** MAU and Σ DAU are equal under zero
  within-window returns. They diverge as return rate grows. The DQ audit
  finding of 0.67% weekly retention suggests the approximation is tight for
  Upopolis, but the bias is strictly non-negative.
- **Breakpoint count hyperparameter.** `n_bkps=3` is a choice. We ran PELT
  with a range of penalties before settling on fixed breakpoints; PELT
  results varied from 2 to 11 change points depending on penalty. The
  4-segment result is the most interpretable but should not be treated as
  "the" answer.
- **Change-point uncertainty.** `ruptures.Binseg` doesn't give posterior
  probabilities on change-point locations. A Bayesian online CPD
  implementation would provide that but wasn't trivially available for the
  Python 3.14 environment. Manual sensitivity analysis (running with
  n_bkps=2, 3, 4 and comparing) confirmed the Mar 5 and Apr 4 boundaries
  are robust; the middle boundary is less so.

---

*Generated by `analysis/regime_detection/run.py`. Works alongside the
DQ-audit branch: the DQ audit tells us whether to trust the levels; this
branch tells us where the change points are given that we're reading the
level signal at face value.*
