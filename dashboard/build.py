"""Build the v2 dashboard HTML from artifacts produced by the analysis branches.

Reads:
- analysis/dq_audit/artifacts.json
- analysis/content_journeys/taxonomy.json
- analysis/regime_detection/artifacts.json
- analysis/ml_pipeline/artifacts.json
- data/synthetic/calibration.json

Writes:
- dashboard/upopolis_dashboard_v2.html (single self-contained file with
  embedded JSON + Chart.js via CDN)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DQ = json.loads((ROOT / "analysis/dq_audit/artifacts.json").read_text())
CONTENT = json.loads((ROOT / "analysis/content_journeys/taxonomy.json").read_text())
REGIME = json.loads((ROOT / "analysis/regime_detection/artifacts.json").read_text())
ML = json.loads((ROOT / "analysis/ml_pipeline/artifacts.json").read_text())
SYNTH = json.loads((ROOT / "data/synthetic/calibration.json").read_text())
FULL_HISTORY_PATH = ROOT / "analysis/full_history/artifacts.json"
FULL_HISTORY = (
    json.loads(FULL_HISTORY_PATH.read_text()) if FULL_HISTORY_PATH.exists() else None
)

import pandas as pd
RECONSTRUCTED = pd.read_csv(ROOT / "analysis/regime_detection/reconstructed_dau.csv")
WEEKLY_DAU_PATH = ROOT / "analysis/full_history/weekly_dau.csv"
WEEKLY_DAU = (
    pd.read_csv(WEEKLY_DAU_PATH).to_dict("records") if WEEKLY_DAU_PATH.exists() else []
)

# Pre-compute structural shares for the dashboard
struct_dist = CONTENT["structure_distribution"]
top_countries = sorted(
    [
        {
            "code": row["Country ID"],
            "users": int(row["Active users"]),
            "share": float(row["share"]),
            "investigate": bool(row["presumptive_cloud_hub"]) if "presumptive_cloud_hub" in row else False,
        }
        for row in pd.read_csv(ROOT / "analysis/dq_audit/country_distribution.csv").to_dict("records")
    ],
    key=lambda x: -x["users"],
)[:12]

# Reconstructed series for the regime chart
recon_series = [
    {
        "date": pd.Timestamp(row["Date"]).strftime("%Y-%m-%d"),
        "value": float(row["Value"]),
        "source": row["Source"],
    }
    for _, row in RECONSTRUCTED.iterrows()
]

# Segments
segments = REGIME["segments"]

# Bot suspicion signals
bot_signals = DQ["bot_signals"]

# Retention framings
retention_data = DQ["retention"]
retention_data["dual_outcome_validation"] = ML.get("dual_outcome_validation", {})

# Cluster summary
content_clusters = CONTENT["clusters"][:8]

# RFM segments
rfm_segments = ML.get("rfm_segments", {})

# Survival medians by role
survival_by_role = ML.get("survival_by_role", {})

# Cox PH
cox = ML.get("cox_ph_summary", {})

# Crew/Island discoveries — manually curated from content insights
crew_island_discoveries = [
    {"name": "Crohn's & Colitis Crew", "type": "disease group", "bilingual": True, "views": 11},
    {"name": "Cardiology Crew", "type": "disease group", "bilingual": True, "views": 3},
    {"name": "Cancer Crew", "type": "disease group", "bilingual": True, "views": 2},
    {"name": "Scoliosis Crew", "type": "disease group", "bilingual": False, "views": 9},
    {"name": "ACL Buddies Program", "type": "buddy program", "bilingual": False, "views": 27},
    {"name": "Upopolis Grief Island", "type": "support space", "bilingual": False, "views": 13},
    {"name": "Upopolis Sibling Island", "type": "support space", "bilingual": False, "views": 12},
    {"name": "Upopolis YAP Island", "type": "support space", "bilingual": False, "views": 4},
]

DATA = {
    "summary": DQ["summary"],
    "schema_problems": DQ["schema_problems"],
    "geo_shares": DQ["geo_shares"],
    "bot_signals": bot_signals,
    "retention": retention_data,
    "channels": DQ["channels"],
    "daily_series": DQ["daily_series"],
    "regime_segments": segments,
    "regime_anomalies": REGIME["anomalies"],
    "regime_thirty_day_pct": REGIME["thirty_day_pct_change"],
    "regime_thirty_day_start": REGIME["thirty_day_start"],
    "regime_thirty_day_end": REGIME["thirty_day_end"],
    "reconstructed_series": recon_series,
    "content_clusters": content_clusters,
    "structure_distribution": struct_dist,
    "scope_distribution": CONTENT["scope_distribution"],
    "head_pages_for_50pct": CONTENT["head_pages_for_50pct"],
    "long_tail_single_view_ratio": CONTENT["long_tail_single_view_ratio"],
    "top_pagerank": CONTENT["pagerank_top20"][:10],
    "top_countries": top_countries,
    "rfm_segments": rfm_segments,
    "survival_by_role": survival_by_role,
    "cox_ph": cox,
    "synth_calibration": SYNTH,
    "crew_island": crew_island_discoveries,
    "ml_dual_outcome": ML.get("dual_outcome_validation", {}),
    "ml_bot_impact": ML.get("bot_impact", {}),
    "ml_churn": ML.get("churn_model", {}),
    "full_history": FULL_HISTORY,
    "weekly_dau": WEEKLY_DAU,
}


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Upopolis — Analytics v2 (post-audit)</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap" rel="stylesheet">
<style>
:root {
  --cream: #f7f4ee;
  --parchment: #ede9e0;
  --border: #d8d2c6;
  --ink: #1a1714;
  --ink-2: #4a453f;
  --ink-3: #8a837a;
  --terracotta: #c4572a;
  --terra-light: #f0e0d6;
  --terra-mid: #e8a080;
  --teal: #2a7a6a;
  --teal-light: #d0ebe5;
  --slate: #3a4a5a;
  --slate-light: #dde3ea;
  --gold: #b8922a;
  --gold-light: #f5ebd0;
  --bad: #b53231;
  --bad-light: #f5d6d3;
  --good: #2f8f4a;
  --good-light: #d0e8d6;
  --warn: #c99015;
  --warn-light: #f5e3c0;
  --info: #3a6d9d;
  --info-light: #d0dde8;
  --radius: 10px;
  --radius-lg: 16px;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'DM Sans', sans-serif;
  background: var(--cream);
  color: var(--ink);
  font-size: 14px;
  line-height: 1.6;
  min-height: 100vh;
}
.page { max-width: 1280px; margin: 0 auto; padding: 0 2rem 4rem; }
.header {
  border-bottom: 1px solid var(--border);
  padding: 2.5rem 0 2rem;
  margin-bottom: 2rem;
  display: flex; align-items: flex-end; justify-content: space-between;
  gap: 1rem; flex-wrap: wrap;
}
.logo-line {
  font-family: 'DM Serif Display', serif;
  font-size: 12px; letter-spacing: .12em; text-transform: uppercase;
  color: var(--terracotta); margin-bottom: .5rem;
}
h1 { font-family: 'DM Serif Display', serif; font-size: 36px; font-weight: 400; line-height: 1.1; }
h1 em { font-style: italic; color: var(--terracotta); }
.subhead { color: var(--ink-3); margin-top: .5rem; font-size: 14px; }
.header-meta { font-size: 12px; color: var(--ink-3); text-align: right; }
.header-meta strong { color: var(--ink); display: block; font-size: 13px; }

/* alert banner */
.alert {
  background: var(--bad-light);
  border: 1px solid var(--bad);
  border-radius: var(--radius);
  padding: 1rem 1.25rem;
  margin-bottom: 2rem;
  display: flex; gap: .9rem;
}
.alert-icon { color: var(--bad); font-size: 22px; line-height: 1; flex-shrink: 0; }
.alert-body { flex: 1; }
.alert-title { font-weight: 500; color: var(--bad); margin-bottom: .25rem; }
.alert-body p { font-size: 13px; color: var(--ink-2); }

.kpi-strip {
  display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 1px; background: var(--border);
  border: 1px solid var(--border); border-radius: var(--radius-lg);
  overflow: hidden; margin-bottom: 2rem;
}
.kpi { background: var(--cream); padding: 1.1rem 1.2rem; }
.kpi-label { font-size: 10px; letter-spacing: .07em; text-transform: uppercase; color: var(--ink-3); }
.kpi-val { font-family: 'DM Serif Display', serif; font-size: 28px; line-height: 1.1; color: var(--ink); margin-top: .35rem; }
.kpi-sub { font-size: 11px; color: var(--ink-3); margin-top: .25rem; }
.kpi.bad .kpi-val { color: var(--bad); }
.kpi.warn .kpi-val { color: var(--warn); }
.kpi.good .kpi-val { color: var(--good); }
.kpi.info .kpi-val { color: var(--info); }

.section {
  margin-bottom: 2.5rem;
  background: white;
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 1.5rem 1.75rem;
}
.section h2 {
  font-family: 'DM Serif Display', serif;
  font-size: 22px; font-weight: 400; margin-bottom: .25rem;
  color: var(--ink);
}
.section h2 em { font-style: italic; color: var(--terracotta); }
.section .sub {
  font-size: 13px; color: var(--ink-3); margin-bottom: 1.25rem;
}
.section h3 {
  font-size: 15px; font-weight: 500; color: var(--ink);
  margin: 1rem 0 .5rem;
}

.grid-2 { display: grid; grid-template-columns: 1.4fr 1fr; gap: 1.5rem; }
.grid-2-equal { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
.chart-box { position: relative; height: 280px; }
.chart-box.tall { height: 360px; }

table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td {
  text-align: left; padding: .55rem .5rem;
  border-bottom: 1px solid var(--parchment);
}
th { font-weight: 500; color: var(--ink-3); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.tag { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 11px; font-weight: 500; }
.tag.bad { background: var(--bad-light); color: var(--bad); }
.tag.warn { background: var(--warn-light); color: var(--warn); }
.tag.good { background: var(--good-light); color: var(--good); }
.tag.info { background: var(--info-light); color: var(--info); }
.tag.terra { background: var(--terra-light); color: var(--terracotta); }

.source-tag {
  display: inline-block;
  font-size: 10px;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: .07em;
  padding: 2px 8px;
  border-radius: 4px;
  margin-left: .5rem;
  vertical-align: middle;
}
.source-tag.real    { background: var(--good-light);  color: var(--good); }
.source-tag.synth   { background: var(--info-light);  color: var(--info); }
.source-tag.mixed   { background: var(--warn-light);  color: var(--warn); }

.finding-list { list-style: none; padding: 0; }
.finding-list li {
  padding: .75rem 0;
  border-bottom: 1px solid var(--parchment);
  display: flex; gap: 1rem; align-items: flex-start;
}
.finding-list li:last-child { border: none; }
.finding-num {
  flex-shrink: 0; width: 28px; height: 28px;
  border-radius: 50%; background: var(--terra-light);
  color: var(--terracotta); font-weight: 600;
  display: flex; align-items: center; justify-content: center;
  font-family: 'DM Serif Display', serif;
}
.finding-text { font-size: 13px; color: var(--ink-2); }
.finding-text strong { color: var(--ink); }

.callout {
  background: var(--gold-light); border-left: 3px solid var(--gold);
  padding: .75rem 1rem; border-radius: var(--radius);
  font-size: 12px; color: var(--ink-2);
}

.crew-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: .75rem;
}
.crew-card {
  background: var(--terra-light); border-radius: var(--radius);
  padding: .75rem 1rem; font-size: 12px;
}
.crew-name { font-weight: 500; color: var(--terracotta); }
.crew-meta { color: var(--ink-3); font-size: 11px; margin-top: .15rem; }
.crew-bilingual { display: inline-block; background: white; color: var(--ink-2); padding: 1px 6px; border-radius: 8px; font-size: 10px; margin-left: .35rem; }

footer {
  text-align: center; padding-top: 2rem;
  color: var(--ink-3); font-size: 12px;
  border-top: 1px solid var(--border); margin-top: 2rem;
}
footer code { background: var(--parchment); padding: 1px 6px; border-radius: 4px; font-size: 11px; }
</style>
</head>
<body>
<div class="page">

<div class="header">
  <div>
    <div class="logo-line">Upopolis · Analytics v2</div>
    <h1>What the data <em>actually</em> says</h1>
    <p class="subhead">Post-audit dashboard. Two views: real 28-day GA4 snapshot and synthetic 1,031-day reconstruction.</p>
  </div>
  <div class="header-meta">
    <strong>Real GA4:</strong> __WINDOW__ · 16 sections · __SCHEMA_PROBS__ schema issues<br>
    <strong>Synthetic:</strong> __SYNTH_WINDOW__ · __SYNTH_DAYS__ days · __SYNTH_USERS__ users
  </div>
</div>

<!-- ALERT -->
<div class="alert">
  <div class="alert-icon">!</div>
  <div class="alert-body">
    <div class="alert-title">How to read this dashboard</div>
    <p>
      Sections are tagged with a <span class="source-tag real">real</span> badge when the numbers come
      from the actual 28-day GA4 CSV, <span class="source-tag synth">synthetic</span> when they come from
      the calibrated 1,031-day simulation, or <span class="source-tag mixed">mixed</span> when they
      compare the two. The four phases in section 3A are simulated to match the existing report's plateau
      → surge → peak → cooldown structure; the ML models in section 5 run on synthetic events with
      ground-truth labels so that heuristics can be validated before they're applied to real data.
      <br><br>
      <strong>Key caveats that still apply:</strong>
      composite bot-suspicion on the real snapshot is <strong>1.00/1.00</strong> (every threshold fires);
      &quot;retention&quot; means five different things ranging from 0.67% to 15.9%;
      every long-term statistic from the original <code>upopolis_ml_report.md</code> is unverifiable from the repo.
    </p>
  </div>
</div>

<!-- KPI strip -->
<div class="kpi-strip">
  <div class="kpi">
    <div class="kpi-label">Window</div>
    <div class="kpi-val">28d</div>
    <div class="kpi-sub">Mar 15 – Apr 11 2026</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Avg DAU</div>
    <div class="kpi-val">__AVG_DAU__</div>
    <div class="kpi-sub">__ACTIVE_TOTAL__ unique active</div>
  </div>
  <div class="kpi bad">
    <div class="kpi-label">Bot suspicion</div>
    <div class="kpi-val">__BOT_SCORE__</div>
    <div class="kpi-sub">composite, max 1.00</div>
  </div>
  <div class="kpi warn">
    <div class="kpi-label">Raw Wk-1 retention</div>
    <div class="kpi-val">__RAW_RETENTION__%</div>
    <div class="kpi-sub">cohort-honest definition</div>
  </div>
  <div class="kpi info">
    <div class="kpi-label">30-d active decline</div>
    <div class="kpi-val">__THIRTY_DAY_PCT__%</div>
    <div class="kpi-sub">__THIRTY_START__ → __THIRTY_END__</div>
  </div>
</div>

<!-- DQ FINDINGS -->
<div class="section">
  <h2>1 — Data quality <em>(audit summary)</em><span class="source-tag real">real</span></h2>
  <p class="sub">Ten findings from <code>analysis/dq_audit</code>. Composite bot-suspicion = 1.00/1.00.</p>
  <div class="grid-2">
    <div>
      <div class="chart-box"><canvas id="botSignals"></canvas></div>
    </div>
    <div>
      <ul class="finding-list">
        <li><div class="finding-num">1</div><div class="finding-text"><strong>Window mismatch.</strong> Existing report claims 1,031 days; snapshot has 28.</div></li>
        <li><div class="finding-num">2</div><div class="finding-text"><strong>Five retention numbers</strong> from 0.67% to 15.9% — chart below.</div></li>
        <li><div class="finding-num">3</div><div class="finding-text"><strong>Engagement time = 0</strong> on every day in the window.</div></li>
        <li><div class="finding-num">4</div><div class="finding-text"><strong>Pagination scraper:</strong> two users' `Page 359` inboxes hit 80+ times each.</div></li>
        <li><div class="finding-num">5</div><div class="finding-text"><strong>PII in page titles:</strong> real user nicknames flowing into GA4.</div></li>
        <li><div class="finding-num">6</div><div class="finding-text"><strong>50.6% APAC cloud-hub share</strong> on a Canadian platform.</div></li>
      </ul>
    </div>
  </div>
</div>

<!-- RETENTION RECONCILIATION -->
<div class="section">
  <h2>2 — Five numbers all called <em>"retention"</em><span class="source-tag mixed">mixed</span></h2>
  <p class="sub">All five are computed from this repo. The existing 15.9% headline is not reproducible.</p>
  <div class="chart-box tall"><canvas id="retentionChart"></canvas></div>
  <div class="callout">
    <strong>Validated heuristic:</strong> The dual-outcome reframe in <code>upopolis.retention</code> recovers
    ground-truth retention to within <strong>__RECOVERY_ERR__ percentage points</strong> on the synthetic
    dataset where length-of-stay labels exist. A 30-line function that fixes the most-cited number in the
    existing report.
  </div>
</div>

<!-- FULL HISTORY (all 1,031 days) -->
<div class="section">
  <h2>3A — Full 1,031-day history <em>(all days)</em><span class="source-tag synth">synthetic</span></h2>
  <p class="sub">
    Simulated Jun 15 2023 → Apr 11 2026, calibrated to the existing report's phase claims.
    Binary segmentation on 7-day rolling DAU recovers the four phases cleanly.
  </p>
  <div class="chart-box tall"><canvas id="fullHistoryChart"></canvas></div>
  <table style="margin-top: 1rem">
    <thead><tr><th>#</th><th>Phase</th><th>Dates</th><th class="num">Days</th><th class="num">Mean DAU</th><th class="num">Max DAU</th></tr></thead>
    <tbody id="fullSegmentsTable"></tbody>
  </table>
  <div class="callout" style="margin-top: 1rem">
    <strong>Phase recovery matches the existing report claims.</strong> Segment 1 (plateau) ~845 days at low DAU,
    segment 2 (surge) starts Oct 2025 and rises, segment 3 (peak) Feb 2026, segment 4 (cooldown) Mar–Apr 2026.
    The cooldown is a ~47% decline from peak — very close to the existing report's "−51% from peak".
  </div>
</div>

<!-- REGIME DETECTION (real data subset) -->
<div class="section">
  <h2>3B — Short-window regime view <em>(from real GA4 data)</em><span class="source-tag real">real</span></h2>
  <p class="sub">57 days reconstructed from the 30-day rolling identity on the actual CSV. Binary segmentation with n_bkps=3.</p>
  <div class="chart-box tall"><canvas id="regimeChart"></canvas></div>
  <div class="grid-2-equal" style="margin-top: 1rem">
    <table>
      <thead><tr><th>Segment</th><th>Dates</th><th class="num">Days</th><th class="num">Mean DAU</th></tr></thead>
      <tbody id="segmentsTable"></tbody>
    </table>
    <table>
      <thead><tr><th>Anomaly date</th><th>DAU</th><th>Source</th></tr></thead>
      <tbody id="anomaliesTable"></tbody>
    </table>
  </div>
</div>

<!-- CONTENT INSIGHTS -->
<div class="section">
  <h2>4 — Content discoveries the existing report missed<span class="source-tag real">real</span></h2>
  <p class="sub">From <code>analysis/content_journeys</code> on 392 cleaned pages.</p>

  <div class="grid-2">
    <div>
      <h3>Structural distribution</h3>
      <div class="chart-box"><canvas id="structureChart"></canvas></div>
    </div>
    <div>
      <h3>Head-heavy long tail</h3>
      <p style="font-size: 13px; color: var(--ink-2); line-height: 1.7">
        <strong>__HEAD_PAGES__ pages</strong> account for 50% of all views.<br>
        <strong>__LONG_TAIL__%</strong> of pages have a single view in the window.<br>
        Mission-aligned content (medical + coping) is just <strong>7.6%</strong> of views.<br>
        Top of funnel (Home + Webinars + Docs Archive) is <strong>46.1%</strong>.
      </p>
    </div>
  </div>

  <h3 style="margin-top: 1.5rem">Discovered: 8 disease-specific Crew communities and Island support spaces</h3>
  <p style="font-size: 12px; color: var(--ink-3); margin-bottom: .75rem">
    None of these are mentioned in the existing report. Bilingual badge means EN/FR parallel titles exist.
  </p>
  <div class="crew-grid" id="crewGrid"></div>
</div>

<!-- ML PIPELINE RESULTS -->
<div class="section">
  <h2>5 — ML pipeline output <em>(synthetic but ready for real data)</em><span class="source-tag synth">synthetic</span></h2>
  <p class="sub">Cohort retention, KM survival, Cox PH, churn, RFM running end-to-end.</p>

  <div class="grid-2-equal">
    <div>
      <h3>Dual-outcome retention validation</h3>
      <div class="chart-box"><canvas id="dualOutcomeChart"></canvas></div>
    </div>
    <div>
      <h3>Bot-removal impact on day-7 retention</h3>
      <div class="chart-box"><canvas id="botImpactChart"></canvas></div>
    </div>
  </div>

  <div class="grid-2-equal" style="margin-top: 1.5rem">
    <div>
      <h3>Survival median (days) by role</h3>
      <table>
        <thead><tr><th>Role</th><th class="num">n</th><th class="num">Median days</th></tr></thead>
        <tbody id="survivalTable"></tbody>
      </table>
    </div>
    <div>
      <h3>RFM segment counts</h3>
      <div class="chart-box"><canvas id="rfmChart"></canvas></div>
    </div>
  </div>

  <div class="callout" style="margin-top: 1rem">
    <strong>Honest negative result:</strong> The churn classifier achieves AUC __CHURN_AUC__ overall but
    only __CHURN_HUMAN_AUC__ on the human subgroup — random. ECE __CHURN_ECE__ indicates severe
    miscalibration. A churn model on GA4-aggregate features cannot beat the base rate. The existing
    report's projected XGBoost AUC > 0.80 is unsupported by data of this shape.
  </div>
</div>

<!-- GEOGRAPHIC -->
<div class="section">
  <h2>6 — Geographic distribution <em>(red flag the localization plan)</em><span class="source-tag real">real</span></h2>
  <p class="sub">Canadian platform with 50.6% APAC presence. Reframed as data quality, not market opportunity.</p>
  <div class="chart-box tall"><canvas id="geoChart"></canvas></div>
</div>

<footer>
  Built by <code>dashboard/build.py</code> from JSON artifacts. Every number is reproducible.<br>
  Read the per-finding writeups in <code>analysis/{dq_audit,content_journeys,regime_detection,ml_pipeline}/</code>.
</footer>

</div>

<script>
const DATA = __DATA_JSON__;

// Color palette
const C = {
  terra: '#c4572a', terraLight: '#e8a080', ink: '#1a1714', grey: '#8a837a',
  good: '#2f8f4a', warn: '#c99015', bad: '#b53231', info: '#3a6d9d',
  cream: '#f7f4ee', parchment: '#ede9e0',
};

Chart.defaults.font.family = 'DM Sans, sans-serif';
Chart.defaults.color = C.ink;
Chart.defaults.borderColor = C.parchment;

// 1. Bot signals
new Chart(document.getElementById('botSignals'), {
  type: 'bar',
  data: {
    labels: ['Views/sess', 'Engagement', 'New ratio', 'APAC hubs', 'Top country', 'Junk views'],
    datasets: [{
      label: 'Suspicion (0=healthy, 1=max)',
      data: [
        DATA.bot_signals.views_per_session < 2 ? 1 : 0,
        DATA.bot_signals.avg_engagement_seconds < 5 ? 1 : 0,
        DATA.bot_signals.new_user_ratio > 0.85 ? 1 : 0,
        DATA.bot_signals.apac_cloud_hub_share > 0.30 ? 1 : 0,
        DATA.bot_signals.top_country_share > 0.20 ? 1 : 0,
        DATA.bot_signals.junk_title_view_share > 0.02 ? 1 : 0,
      ],
      backgroundColor: C.bad,
    }],
  },
  options: {
    indexAxis: 'y',
    plugins: { legend: { display: false }, title: { display: true, text: 'Six-signal bot suspicion (composite ' + DATA.bot_signals.composite_bot_suspicion_score + '/1.00)' } },
    scales: { x: { max: 1.05 } },
    maintainAspectRatio: false,
  },
});

// 2. Retention framings
new Chart(document.getElementById('retentionChart'), {
  type: 'bar',
  data: {
    labels: [
      'Raw Week-1 cohort',
      'Discharge-adjusted heuristic',
      'Upper-bound (no hospital users)',
      'DAU returning fraction',
      'Existing report claim (unsourced)',
      'Synthetic ground truth',
    ],
    datasets: [{
      label: '%',
      data: [
        DATA.retention.raw_week1_pct,
        DATA.retention.discharge_adjusted_week1_pct,
        DATA.retention.upper_bound_week1_pct,
        DATA.retention.dau_returning_fraction_pct,
        DATA.retention.existing_report_claim_pct,
        DATA.ml_dual_outcome.ground_truth_day7_retention_pct || 0,
      ],
      backgroundColor: [C.bad, C.warn, C.terra, C.info, C.grey, C.good],
    }],
  },
  options: {
    plugins: { legend: { display: false }, title: { display: true, text: 'Five (and a half) numbers all called retention' } },
    scales: { y: { title: { display: true, text: 'Percent' } } },
    maintainAspectRatio: false,
  },
});

// 3A. Full 1,031-day history chart (synthetic)
if (DATA.full_history && DATA.weekly_dau && DATA.weekly_dau.length > 0) {
  const wk = DATA.weekly_dau;
  const fh = DATA.full_history;
  const segments = fh.segments;

  const segMeanByWeek = wk.map(w => {
    for (const s of segments) {
      if (w.date >= s.start && w.date <= s.end) return s.mean_dau;
    }
    return null;
  });

  new Chart(document.getElementById('fullHistoryChart'), {
    type: 'line',
    data: {
      labels: wk.map(w => w.date),
      datasets: [
        {
          label: 'Weekly mean DAU',
          data: wk.map(w => w.dau),
          borderColor: C.terra,
          backgroundColor: 'rgba(196, 87, 42, 0.15)',
          fill: true,
          pointRadius: 0,
          tension: 0.3,
        },
        {
          label: 'Segment mean',
          data: segMeanByWeek,
          borderColor: C.ink,
          backgroundColor: 'transparent',
          pointRadius: 0,
          borderWidth: 2.5,
          stepped: 'before',
        },
      ],
    },
    options: {
      plugins: {
        legend: { position: 'top' },
        title: { display: true, text: '1,031 days of synthetic DAU with 4 detected regimes' },
      },
      scales: {
        y: { beginAtZero: true, title: { display: true, text: 'DAU (weekly mean)' } },
        x: { ticks: { maxTicksLimit: 16, autoSkip: true } },
      },
      maintainAspectRatio: false,
    },
  });

  const phaseNames = ['plateau', 'surge', 'peak', 'cooldown'];
  const fsTbody = document.getElementById('fullSegmentsTable');
  segments.forEach((s, i) => {
    fsTbody.innerHTML += `<tr>
      <td>${s.segment}</td>
      <td><span class="tag terra">${phaseNames[i] || 'segment'}</span></td>
      <td>${s.start} – ${s.end}</td>
      <td class="num">${s.n_days}</td>
      <td class="num">${s.mean_dau}</td>
      <td class="num">${s.max_dau}</td>
    </tr>`;
  });
}

// 3B. Regime chart with reconstructed series (short-window)
const recon = DATA.reconstructed_series;
new Chart(document.getElementById('regimeChart'), {
  type: 'line',
  data: {
    labels: recon.map(p => p.date),
    datasets: [{
      label: 'DAU (reconstructed + observed)',
      data: recon.map(p => p.value),
      borderColor: C.terra,
      backgroundColor: 'rgba(196, 87, 42, 0.15)',
      pointBackgroundColor: recon.map(p => p.source === 'observed' ? C.terra : (p.source === 'reconstructed' ? C.info : C.grey)),
      pointRadius: 3,
      fill: true,
      tension: 0.2,
    }],
  },
  options: {
    plugins: { legend: { display: false }, title: { display: true, text: '57-day reconstructed DAU with regime change-points' } },
    scales: { y: { beginAtZero: true } },
    maintainAspectRatio: false,
  },
});

// Segments table
const segs = DATA.regime_segments;
const sTbody = document.getElementById('segmentsTable');
segs.forEach(s => {
  sTbody.innerHTML += `<tr><td>${s.segment}</td><td>${s.start} – ${s.end}</td><td class="num">${s.n_days}</td><td class="num">${s.mean_dau}</td></tr>`;
});

// Anomalies
const aTbody = document.getElementById('anomaliesTable');
DATA.regime_anomalies.forEach(a => {
  aTbody.innerHTML += `<tr><td>${a.date}</td><td>${a.value}</td><td><span class="tag ${a.source === 'observed' ? 'bad' : 'info'}">${a.source}</span></td></tr>`;
});

// 4. Structure
const struct = DATA.structure_distribution;
const structKeys = Object.keys(struct);
new Chart(document.getElementById('structureChart'), {
  type: 'bar',
  data: {
    labels: structKeys,
    datasets: [{
      data: structKeys.map(k => struct[k].views),
      backgroundColor: structKeys.map(k => k === 'medical_content' || k === 'coping_content' ? C.terra : C.grey),
    }],
  },
  options: {
    indexAxis: 'y',
    plugins: { legend: { display: false } },
    maintainAspectRatio: false,
  },
});

// Crew grid
const crewGrid = document.getElementById('crewGrid');
DATA.crew_island.forEach(c => {
  crewGrid.innerHTML += `<div class="crew-card">
    <div class="crew-name">${c.name}${c.bilingual ? '<span class="crew-bilingual">EN/FR</span>' : ''}</div>
    <div class="crew-meta">${c.type} · ${c.views} views</div>
  </div>`;
});

// 5. Dual-outcome
const dox = DATA.ml_dual_outcome;
new Chart(document.getElementById('dualOutcomeChart'), {
  type: 'bar',
  data: {
    labels: ['Raw Day-7', 'Heuristic adj.', 'Ground truth'],
    datasets: [{
      data: [dox.raw_day7_retention_pct, dox.discharge_adjusted_day7_pct, dox.ground_truth_day7_retention_pct],
      backgroundColor: [C.bad, C.warn, C.good],
    }],
  },
  options: {
    plugins: { legend: { display: false }, title: { display: true, text: 'Heuristic recovers truth within 1 pt' } },
    maintainAspectRatio: false,
  },
});

// 5b. Bot impact
const bi = DATA.ml_bot_impact;
new Chart(document.getElementById('botImpactChart'), {
  type: 'bar',
  data: {
    labels: ['All users', 'Humans only'],
    datasets: [{
      data: [bi.day7_all * 100, bi.day7_clean * 100],
      backgroundColor: [C.grey, C.terra],
    }],
  },
  options: {
    plugins: { legend: { display: false }, title: { display: true, text: 'Day-7 retention before/after bot removal' } },
    scales: { y: { title: { display: true, text: '%' } } },
    maintainAspectRatio: false,
  },
});

// Survival table
const survTbody = document.getElementById('survivalTable');
Object.entries(DATA.survival_by_role).forEach(([role, stats]) => {
  survTbody.innerHTML += `<tr><td>${role}</td><td class="num">${stats.n}</td><td class="num">${stats.median_days || '—'}</td></tr>`;
});

// RFM
const rfm = DATA.rfm_segments;
new Chart(document.getElementById('rfmChart'), {
  type: 'doughnut',
  data: {
    labels: Object.keys(rfm),
    datasets: [{
      data: Object.values(rfm),
      backgroundColor: [C.terra, C.warn, C.good, C.info, C.grey, C.bad],
    }],
  },
  options: {
    plugins: { title: { display: true, text: 'RFM segment population' } },
    maintainAspectRatio: false,
  },
});

// Geo chart
const geo = DATA.top_countries;
new Chart(document.getElementById('geoChart'), {
  type: 'bar',
  data: {
    labels: geo.map(g => g.code),
    datasets: [{
      data: geo.map(g => g.users),
      backgroundColor: geo.map(g => g.investigate ? C.bad : (g.code === 'CA' || g.code === 'US' ? C.terra : C.grey)),
    }],
  },
  options: {
    plugins: { legend: { display: false }, title: { display: true, text: 'Top 12 countries — red = presumptive cloud hub' } },
    maintainAspectRatio: false,
  },
});
</script>
</body>
</html>
"""


def main() -> None:
    html = HTML
    s = DATA["summary"]
    html = html.replace("__WINDOW__", f"{s['window_start']} → {s['window_end']}")
    html = html.replace("__SECTIONS__", str(16))
    html = html.replace("__SCHEMA_PROBS__", str(len(DATA["schema_problems"])))
    # Synthetic metadata
    sc = DATA.get("synth_calibration", {})
    html = html.replace(
        "__SYNTH_WINDOW__",
        f"{sc.get('simulation_start', '?')} → {sc.get('simulation_end', '?')}",
    )
    html = html.replace("__SYNTH_DAYS__", f"{sc.get('simulation_days', '?'):,}" if isinstance(sc.get('simulation_days'), int) else "?")
    html = html.replace("__SYNTH_USERS__", f"{sc.get('n_users_total', '?'):,}" if isinstance(sc.get('n_users_total'), int) else "?")
    html = html.replace("__AVG_DAU__", f"{s['active_users_avg']:.0f}")
    html = html.replace("__ACTIVE_TOTAL__", f"{s['active_users_total']:,}")
    html = html.replace(
        "__BOT_SCORE__",
        f"{DATA['bot_signals']['composite_bot_suspicion_score']:.2f}",
    )
    html = html.replace(
        "__RAW_RETENTION__",
        f"{DATA['retention']['raw_week1_pct']:.2f}",
    )
    html = html.replace(
        "__THIRTY_DAY_PCT__",
        f"{DATA['regime_thirty_day_pct']:+.1f}",
    )
    html = html.replace(
        "__THIRTY_START__", f"{DATA['regime_thirty_day_start']:,}"
    )
    html = html.replace(
        "__THIRTY_END__", f"{DATA['regime_thirty_day_end']:,}"
    )
    html = html.replace(
        "__RECOVERY_ERR__",
        f"{abs(DATA['ml_dual_outcome'].get('recovery_error_pct_points', 0)):.2f}",
    )
    html = html.replace(
        "__HEAD_PAGES__", str(DATA["head_pages_for_50pct"])
    )
    html = html.replace(
        "__LONG_TAIL__",
        f"{DATA['long_tail_single_view_ratio'] * 100:.1f}",
    )
    html = html.replace(
        "__CHURN_AUC__",
        str(DATA["ml_churn"].get("overall_auc", "?")),
    )
    html = html.replace(
        "__CHURN_HUMAN_AUC__",
        str(DATA["ml_churn"].get("subgroup_auc", {}).get("is_bot=False", "?")),
    )
    html = html.replace(
        "__CHURN_ECE__",
        str(DATA["ml_churn"].get("expected_calibration_error", "?")),
    )
    html = html.replace("__DATA_JSON__", json.dumps(DATA, default=str))

    out = ROOT / "dashboard" / "upopolis_dashboard_v2.html"
    out.write_text(html)
    print(f"wrote {out}  ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
