# Branch Layout

The repository is organized as a tree of feature branches, each
exploring one part of the Upopolis analytics work. Every branch is
self-contained with its own writeup, charts, and reproducible script.
They're designed to be reviewed independently or read in order.

## How to navigate

If you want the **single document that summarizes everything**, read
`upopolis_report_v2.md` on the `feat/report-v2` branch. It cites every
finding in the other branches and links back to source files.

If you want the **interactive dashboard**, check out `feat/dashboard-v2`
and open `dashboard/upopolis_dashboard_v2.html` in a browser. It's a
36KB self-contained file with embedded JSON and Chart.js.

If you want to **review the analyses individually**, each `feat/*`
branch has a markdown report at `analysis/<branch>/<NAME>.md` and
charts under `analysis/<branch>/charts/`.

## Branch index

```
main                             Original state — preserved as backup
develop                          Foundation: upopolis/ package + tests
├── feat/dq-audit                Data-quality audit (10 findings)
├── feat/content-journeys        Page taxonomy + structural analysis
├── feat/regime-detection        57-day DAU reconstruction + CPD (real data)
├── feat/synthetic-events        Calibrated user-level event simulator
│   └── feat/ml-pipeline         Retention/Survival/Cox/Churn/RFM on synth
└── feat/dashboard-v2            HTML dashboard (merges all upstream)
    └── feat/report-v2           Consolidated report v2 (merges all upstream)
        └── feat/historical-simulation
                                 1,031-day synthetic history + 4-phase recovery
```

The `develop` branch contains the shared `upopolis/` package that every
analysis branch depends on:
- `upopolis.io.parse_ga4_export` — header-driven GA4 CSV parser
- `upopolis.schema.validate_ga4_export` — lightweight schema contract
- `upopolis.quality` — DQ primitives (countries, channels, weekday,
  junk titles, daily series checks)
- `upopolis.retention` — raw cohort math + dual-outcome reframe
- `upopolis.plotting` — matplotlib palette helpers
- `upopolis.__main__` — CLI: summary / validate / countries / etc

## Branch dependencies

```
develop  →  feat/dq-audit                          (DATA_QUALITY_REPORT.md)
develop  →  feat/content-journeys                  (CONTENT_JOURNEYS.md)
develop  →  feat/regime-detection                  (REGIME_DETECTION.md)
develop  →  feat/synthetic-events                  (data/synthetic/*.parquet)
        feat/synthetic-events  →  feat/ml-pipeline (ML_PIPELINE.md)
develop  →  feat/dashboard-v2 ←⊕ all 5 above       (upopolis_dashboard_v2.html)
develop  →  feat/report-v2    ←⊕ all 6 above       (upopolis_report_v2.md)
feat/report-v2 →  feat/historical-simulation       (all-days view, full history)
```

⊕ = merged in, not just dependency. The dashboard and report branches
deliberately consume the upstream artifacts.

## Reproducing everything from scratch

Each branch can be run independently after checking out. Or do them all
in sequence on `feat/report-v2` (which has everything merged in):

```bash
# Set up the environment once
python3 -m venv .venv
.venv/bin/pip install pandas numpy matplotlib scipy seaborn scikit-learn \
    statsmodels lifelines ruptures jinja2 pyarrow pytest

# Run the full pipeline (regenerates all charts and JSONs)
.venv/bin/python -m pytest tests/ -q
PYTHONPATH=. .venv/bin/python analysis/dq_audit/run.py
PYTHONPATH=. .venv/bin/python analysis/content_journeys/run.py
PYTHONPATH=. .venv/bin/python analysis/regime_detection/run.py
PYTHONPATH=. .venv/bin/python -m simulation.run                # 1,031-day synth
PYTHONPATH=. .venv/bin/python analysis/full_history/run.py     # 4-phase CPD on synth
PYTHONPATH=. .venv/bin/python -m analysis.ml_pipeline.run      # ML on synth
PYTHONPATH=. .venv/bin/python dashboard/build.py
open dashboard/upopolis_dashboard_v2.html
```

## What each branch contributes — one-line summary

| Branch | Summary |
|---|---|
| `develop` | Header-driven GA4 parser, schema contract, retention math, 12 tests |
| `feat/dq-audit` | 10 DQ findings; bot suspicion 1.00/1.00; PII leak; pagination scraper |
| `feat/content-journeys` | 8-page head; Crew + Island discoveries; bilingual French content |
| `feat/regime-detection` | 57-day DAU reconstruction; 4 regimes; March 25 anomaly |
| `feat/synthetic-events` | 3,000 calibrated users + sessions matching observed aggregates |
| `feat/ml-pipeline` | Cohort/KM/Cox/Churn/RFM end-to-end; dual-outcome heuristic validated |
| `feat/dashboard-v2` | 7-section self-contained HTML dashboard (48KB) with real/synth tags |
| `feat/report-v2` | 600-line consolidated report with 24-claim certainty map |
| `feat/historical-simulation` | 1,031-day phase-matched synth; BinSeg recovers 4 phases cleanly |

## Headline finding (across all branches)

The dual-outcome retention heuristic in `upopolis.retention.dual_outcome_reframe`
recovers ground-truth retention to within **0.97 percentage points** on the
synthetic dataset. That's the most important single result: a 30-line
function that fixes the most-cited (and most-conflated) number in the
existing report.

KHLF should adopt this heuristic before doing anything else with retention
data.
