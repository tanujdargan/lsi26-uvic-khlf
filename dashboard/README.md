# Upopolis Analytics Dashboard v2

The original `upopolis_dashboard.html` (in the repo root) was built from
the existing report's narrative and proposes a "growth-SaaS" view of the
platform. **Dashboard v2 is built from the audit findings**: every number
on it is reproducible from the GA4 snapshot in this repo by running the
analysis branches in order.

## What's on it

A single self-contained HTML file (`upopolis_dashboard_v2.html`, ~36KB
including embedded data) with six sections:

1. **Data quality audit summary.** Composite bot-suspicion score + the
   ten findings from `analysis/dq_audit/`.
2. **Five (and a half) numbers all called "retention".** A side-by-side
   chart that finally puts the conflicting retention metrics next to each
   other so the team can pick a single canonical metric.
3. **Four-regime DAU view.** The reconstructed 57-day series from
   `analysis/regime_detection/` with binary-segmentation change points.
4. **Content discoveries.** The `Crew` and `Island` communities the
   existing report misses, plus the head-tail content distribution.
5. **ML pipeline output.** Dual-outcome retention validation,
   bot-removal impact, KM survival medians, RFM segmentation — all from
   `analysis/ml_pipeline/` running on the synthetic events.
6. **Geographic distribution.** Top 12 countries with cloud-hub
   highlighting, replacing the existing report's "expand to APAC"
   recommendation with the data-quality framing.

## How to rebuild

```bash
PYTHONPATH=. .venv/bin/python dashboard/build.py
```

The build script reads:
- `analysis/dq_audit/artifacts.json`
- `analysis/dq_audit/country_distribution.csv`
- `analysis/content_journeys/taxonomy.json`
- `analysis/regime_detection/artifacts.json`
- `analysis/regime_detection/reconstructed_dau.csv`
- `analysis/ml_pipeline/artifacts.json`
- `data/synthetic/calibration.json`

…and writes a single `upopolis_dashboard_v2.html` with the JSON
embedded inline. Open it in any browser. No server required.

## Why two dashboards?

The original dashboard is preserved as-is for comparison. The new one is
deliberately positioned as a *successor* — the kind of dashboard the team
should be looking at *after* the audit is taken seriously. They live
side-by-side so a reviewer can see exactly which numbers changed and
why.
