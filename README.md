# lsi26-uvic-khlf

Upopolis (Kids Health Links Foundation) GA4 analytics — audit, rebuild,
and ML pipeline.

## What this project is

This repository audits and rebuilds the analytics story for the Upopolis
platform using a GA4 snapshot. It combines:

- a small reusable Python toolkit (`upopolis/`) for parsing and validating
  GA4 exports,
- reproducible analysis pipelines (`analysis/`) for data quality, retention,
  regime detection, and content behavior,
- forecasting and experimentation modules (`ml/`) for scenario modeling,
- dashboards/reports (`dashboard/`, `upopolis_report_v2.md`) that turn the
  outputs into stakeholder-ready findings.

In short: it is an end-to-end analytics + ML evidence package for deciding
which growth/retention conclusions are trustworthy and which are artifacts.

## Where to start

- **`upopolis_report_v2.md`** (on `feat/report-v2`) — single-document
  consolidation. Read this first.
- **`BRANCHES.md`** (this branch) — index of all 9 branches with one-line
  summaries.
- **`dashboard/upopolis_dashboard_v2.html`** (on `feat/dashboard-v2`) —
  interactive dashboard. Open in any browser.
- **`upopolis_ml_report.md`** (preserved on `main`) — original report
  the audit work responds to.
- **`project-extension-ideas.md`** — original brainstorm doc that
  started this project.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install pandas numpy matplotlib scipy seaborn scikit-learn \
    statsmodels lifelines ruptures jinja2 pyarrow pytest
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m upopolis summary
.venv/bin/python -m upopolis validate
```

## Repository layout (develop branch)

```
upopolis/                    Shared analytics toolkit
  io.py                      Header-driven GA4 CSV parser
  schema.py                  Lightweight schema validator
  quality.py                 DQ primitives
  retention.py               Cohort math + dual-outcome reframe
  plotting.py                Matplotlib palette
  __main__.py                CLI: summary / validate / countries / etc
tests/                       12 pytest cases
Google Analytics/            Source CSV
upopolis_dashboard.html      Original dashboard (preserved as-is)
upopolis_ml_report.md        Original report (preserved as-is)
project-extension-ideas.md   Brainstorm doc
BRANCHES.md                  Branch index
README.md                    This file
```

The other branches add `analysis/`, `simulation/`, `dashboard/`,
`data/`, and `upopolis_report_v2.md`. See `BRANCHES.md` for the full
layout.

## Headline finding

The dual-outcome retention heuristic in `upopolis.retention.dual_outcome_reframe`
recovers ground-truth retention to within **0.97 percentage points** on
synthetic data with known length-of-stay labels. That's a 30-line
function that fixes the most-cited (and most-conflated) number in the
existing report.

KHLF should adopt it before doing anything else with retention data.
