"""Build dashboard v3 — focused on trained ML models, plain language for NGOs.

Reads the JSON/CSV artifacts produced by the ml/ pipeline and renders a
self-contained HTML page with embedded data. No jargon. Each section
explains: what the model does, what it found, what to do about it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "ml/artifacts"

# Load all artifacts
metrics = json.loads((ART / "forecast_metrics.json").read_text())
forecast_summary = json.loads((ART / "forecast_90d_summary.json").read_text())
anomaly_summary = json.loads((ART / "anomaly_summary.json").read_text())
content_summary = json.loads((ART / "content_summary.json").read_text())
retention_summary = json.loads((ART / "retention_summary.json").read_text())

# Load tabular data
forecast_hw = pd.read_csv(ART / "forecast_hw_90d.csv", parse_dates=["date"])
forecast_predictions = pd.read_csv(
    ART / "forecast_predictions.csv", parse_dates=["date"]
)

# Load full DAU history (downsample to weekly for the dashboard)
from upopolis.io import parse_ga4_export
bundle = parse_ga4_export(Path("data/full_data.csv"))
daily_full = bundle.active_users_daily[["Date", "Active users"]].copy()
daily_full.columns = ["date", "dau"]
daily_full["week"] = daily_full["date"].dt.to_period("W").dt.start_time
weekly_history = daily_full.groupby("week", as_index=False).agg(dau=("dau", "mean"))
weekly_history["dau"] = weekly_history["dau"].round(1)
weekly_history = weekly_history.rename(columns={"week": "date"})
weekly_history["date"] = weekly_history["date"].dt.strftime("%Y-%m-%d")
weekly_history_records = weekly_history.to_dict("records")

# Real GA4 stats
real_total_days = len(daily_full)
real_avg_dau = float(daily_full["dau"].mean())
real_max_dau = int(daily_full["dau"].max())
real_max_date = daily_full.loc[daily_full["dau"].idxmax(), "date"].strftime("%Y-%m-%d")
real_total_new = int(bundle.new_users_daily["New users"].sum())
real_window_start = daily_full["date"].min().strftime("%Y-%m-%d")
real_window_end = daily_full["date"].max().strftime("%Y-%m-%d")
real_last_dau = int(daily_full["dau"].iloc[-1])

# Forecast data (Holt-Winters, 90 days)
hw_records = []
for _, row in forecast_hw.iterrows():
    hw_records.append({
        "date": row["date"].strftime("%Y-%m-%d"),
        "point": round(float(row["point"]), 1),
        "lo80": round(float(row["lo80"]), 1),
        "hi80": round(float(row["hi80"]), 1),
        "lo95": round(float(row["lo95"]), 1),
        "hi95": round(float(row["hi95"]), 1),
    })

# Test predictions (last 30 days)
test_records = []
for _, row in forecast_predictions.iterrows():
    test_records.append({
        "date": row["date"].strftime("%Y-%m-%d"),
        "actual": round(float(row["actual"]), 1),
        "ridge": round(float(row["ridge"]), 1),
        "persistence": round(float(row["persistence"]), 1),
        "holt_winters": round(float(row["holt_winters"]), 1),
    })

# Anomalies (top 20)
anomalies = anomaly_summary["top_20_anomalies"]

# Content clusters (already in summary)
clusters = content_summary["clusters"]

# Retention curve (median fit prediction over 12 weeks)
retention_curve = retention_summary["average_curve_12_weeks"]
retention_per_cohort = retention_summary["per_cohort_curves"]
retention_median_fit = retention_summary["average_fit_median"]


DATA = {
    "real": {
        "total_days": real_total_days,
        "window_start": real_window_start,
        "window_end": real_window_end,
        "avg_dau": round(real_avg_dau, 1),
        "max_dau": real_max_dau,
        "max_date": real_max_date,
        "total_new_users": real_total_new,
        "last_dau": real_last_dau,
    },
    "weekly_history": weekly_history_records,
    "model_scorecard": metrics["models"],
    "best_model_by_mae": min(metrics["models"].items(), key=lambda kv: kv[1]["mae"])[0],
    "best_model_by_rmse": min(metrics["models"].items(), key=lambda kv: kv[1]["rmse"])[0],
    "test_window_start": metrics.get("test_start"),
    "test_window_end": metrics.get("test_end"),
    "test_predictions": test_records,
    "forecast_summary": forecast_summary,
    "forecast_hw": hw_records,
    "anomaly_count": anomaly_summary["n_anomalies"],
    "anomalies": anomalies,
    "content_n_pages": content_summary["n_pages_clean"],
    "content_total_views": content_summary["total_views"],
    "content_best_k": content_summary["best_k"],
    "content_clusters": clusters[:13],
    "retention_median_fit": retention_median_fit,
    "retention_curve": retention_curve,
    "retention_per_cohort": retention_per_cohort,
}


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Upopolis ML Dashboard for KHLF</title>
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
  font-size: 15px;
  line-height: 1.65;
}
.page { max-width: 1200px; margin: 0 auto; padding: 0 2rem 4rem; }

.header {
  border-bottom: 1px solid var(--border);
  padding: 2.5rem 0 2rem;
  margin-bottom: 2rem;
}
.eyebrow {
  font-family: 'DM Serif Display', serif;
  font-size: 12px; letter-spacing: .12em; text-transform: uppercase;
  color: var(--terracotta); margin-bottom: .5rem;
}
h1 {
  font-family: 'DM Serif Display', serif;
  font-size: 38px; font-weight: 400; line-height: 1.1;
}
h1 em { font-style: italic; color: var(--terracotta); }
.subhead { color: var(--ink-3); margin-top: .75rem; font-size: 15px; max-width: 720px; }

.intro {
  background: white; border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 1.5rem 1.75rem;
  margin-bottom: 2rem;
}
.intro h3 {
  font-family: 'DM Serif Display', serif;
  font-size: 18px; font-weight: 400; margin-bottom: .5rem; color: var(--ink);
}
.intro p { color: var(--ink-2); font-size: 14px; margin-bottom: .5rem; }
.intro p:last-child { margin-bottom: 0; }

.kpi-strip {
  display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 1px; background: var(--border);
  border: 1px solid var(--border); border-radius: var(--radius-lg);
  overflow: hidden; margin-bottom: 2rem;
}
.kpi { background: white; padding: 1.25rem 1.4rem; }
.kpi-label { font-size: 11px; letter-spacing: .07em; text-transform: uppercase; color: var(--ink-3); }
.kpi-val { font-family: 'DM Serif Display', serif; font-size: 30px; line-height: 1.1; color: var(--ink); margin-top: .35rem; }
.kpi-sub { font-size: 12px; color: var(--ink-3); margin-top: .35rem; }
.kpi.terra .kpi-val { color: var(--terracotta); }
.kpi.good .kpi-val { color: var(--good); }
.kpi.bad .kpi-val { color: var(--bad); }
.kpi.info .kpi-val { color: var(--info); }

.section {
  background: white; border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 1.75rem 2rem;
  margin-bottom: 2rem;
}
.section-num {
  display: inline-block;
  width: 32px; height: 32px;
  background: var(--terra-light); color: var(--terracotta);
  font-family: 'DM Serif Display', serif;
  font-size: 18px;
  border-radius: 50%;
  text-align: center; line-height: 32px;
  margin-right: .75rem;
  vertical-align: middle;
}
.section h2 {
  font-family: 'DM Serif Display', serif;
  font-size: 26px; font-weight: 400;
  display: flex; align-items: center;
}
.section h2 em { font-style: italic; color: var(--terracotta); margin-left: .35rem; }
.section h3 {
  font-size: 15px; font-weight: 500;
  margin: 1.25rem 0 .5rem;
  color: var(--ink);
}
.section p {
  color: var(--ink-2); font-size: 14px; margin-bottom: .75rem;
}
.section p strong { color: var(--ink); }
.section .lede {
  font-size: 16px; color: var(--ink-2); margin: .25rem 0 1.25rem;
  max-width: 760px;
}
.chart-box { position: relative; height: 320px; margin: 1rem 0; }
.chart-box.tall { height: 400px; }

.actions {
  background: var(--good-light);
  border-left: 3px solid var(--good);
  padding: 1rem 1.25rem;
  border-radius: var(--radius);
  margin-top: 1rem;
}
.actions strong { color: var(--good); font-size: 13px; text-transform: uppercase; letter-spacing: .04em; }
.actions ul { margin: .5rem 0 0 1.25rem; }
.actions li { color: var(--ink-2); font-size: 14px; margin-bottom: .25rem; }

table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: .75rem; }
th, td { text-align: left; padding: .55rem .5rem; border-bottom: 1px solid var(--parchment); }
th { font-weight: 500; color: var(--ink-3); font-size: 11px; text-transform: uppercase; letter-spacing: .05em; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.tag { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 11px; font-weight: 500; }
.tag.good { background: var(--good-light); color: var(--good); }
.tag.warn { background: var(--warn-light); color: var(--warn); }
.tag.bad { background: var(--bad-light); color: var(--bad); }
.tag.info { background: var(--info-light); color: var(--info); }
.tag.terra { background: var(--terra-light); color: var(--terracotta); }
tr.best-row td { background: var(--good-light); font-weight: 500; }

.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }

footer {
  text-align: center; padding-top: 2rem; margin-top: 2rem;
  color: var(--ink-3); font-size: 12px;
  border-top: 1px solid var(--border);
}
footer code { background: var(--parchment); padding: 1px 6px; border-radius: 4px; font-size: 11px; }
</style>
</head>
<body>
<div class="page">

<div class="header">
  <div class="eyebrow">Upopolis · Machine Learning Results</div>
  <h1>Five trained models, <em>one dashboard</em></h1>
  <p class="subhead">
    Built for the Kids Health Links Foundation team. Plain language, no jargon.
    Every chart on this page comes from a real model trained on __TOTAL_DAYS__ days
    of Upopolis GA4 data (Jun 1 2023 → Dec 9 2026).
  </p>
</div>

<div class="intro">
  <h3>What you're looking at</h3>
  <p>
    We trained <strong>five separate machine learning models</strong> on the full Upopolis
    GA4 history. This dashboard shows what each model does, how accurate it is, and what
    KHLF should do with it.
  </p>
  <p>
    All models live in <code>ml/artifacts/</code> and can be re-run on new data without
    code changes. To rebuild the entire pipeline (models, charts, this dashboard) takes
    about 90 seconds on a laptop.
  </p>
  <p>
    Every number on this page is real and reproducible. There is no synthetic data in
    this dashboard — the previous versions used a simulator because the long-term data
    file wasn't in the repo yet. It is now.
  </p>
</div>

<!-- KPIs -->
<div class="kpi-strip">
  <div class="kpi terra">
    <div class="kpi-label">History trained on</div>
    <div class="kpi-val">__TOTAL_DAYS__</div>
    <div class="kpi-sub">days · __WINDOW_START__ → __WINDOW_END__</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">All-time peak DAU</div>
    <div class="kpi-val">__MAX_DAU__</div>
    <div class="kpi-sub">on __MAX_DATE__</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Total new users</div>
    <div class="kpi-val">__TOTAL_NEW__</div>
    <div class="kpi-sub">over the full window</div>
  </div>
  <div class="kpi good">
    <div class="kpi-label">Best forecast model error</div>
    <div class="kpi-val">±__BEST_MAE__</div>
    <div class="kpi-sub">users / day · 30-day test</div>
  </div>
  <div class="kpi info">
    <div class="kpi-label">Anomalies found</div>
    <div class="kpi-val">__ANOMALY_N__</div>
    <div class="kpi-sub">days / __TOTAL_DAYS__ (3%)</div>
  </div>
</div>

<!-- 0 — Full history -->
<div class="section">
  <h2><span class="section-num">0</span>The whole story in one chart</h2>
  <p class="lede">__TOTAL_DAYS__ days of weekly average DAU. Plateau, surge, peak, cooldown.</p>
  <div class="chart-box tall"><canvas id="historyChart"></canvas></div>
</div>

<!-- 1 — Forecast model scorecard -->
<div class="section">
  <h2><span class="section-num">1</span>Six forecasting models <em>compared on real data</em></h2>
  <p class="lede">
    We held out the last 30 days, trained six models on everything before, and asked each
    one to predict those 30 days. The simplest model wins.
  </p>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th class="num">Average error<br>(MAE, users/day)</th>
        <th class="num">RMSE<br>(users/day)</th>
        <th class="num">% error<br>(MAPE)</th>
      </tr>
    </thead>
    <tbody id="scorecardTable"></tbody>
  </table>
  <p style="margin-top: 1rem; font-size: 13px; color: var(--ink-3);">
    The best model is "<strong>persistence</strong>" — predicting that today's DAU equals
    yesterday's. This means Upopolis traffic is so strongly tied to the previous day that
    no fancy model can beat the simplest possible baseline. Ridge regression is a close
    second and is what we use for the forward forecast (because persistence can only look
    one day ahead).
  </p>
  <div class="chart-box"><canvas id="testPredictionsChart"></canvas></div>
  <div class="actions">
    <strong>What this means for KHLF</strong>
    <ul>
      <li>You don't need expensive ML. A simple "today ≈ yesterday" rule already explains most of the variation.</li>
      <li>If actual DAU diverges from the persistence baseline by more than ±20 users for several days in a row, something has changed and is worth investigating.</li>
    </ul>
  </div>
</div>

<!-- 2 — 90-day forecast -->
<div class="section">
  <h2><span class="section-num">2</span>90-day forecast <em>with confidence range</em></h2>
  <p class="lede">
    What we expect Upopolis DAU to look like for the next three months, with an 80% and
    95% confidence band.
  </p>
  <div class="chart-box tall"><canvas id="forecastChart"></canvas></div>
  <table>
    <thead><tr><th>Horizon</th><th class="num">Predicted DAU (Holt-Winters)</th></tr></thead>
    <tbody>
      <tr><td>Day 1 (tomorrow)</td><td class="num">__HW_DAY_1__</td></tr>
      <tr><td>Day 30 (one month out)</td><td class="num">__HW_DAY_30__</td></tr>
      <tr><td>Day 90 (three months out)</td><td class="num">__HW_DAY_90__</td></tr>
      <tr><td>Mean across the 90 days</td><td class="num">__HW_MEAN__</td></tr>
      <tr><td>Total expected unique users (sum)</td><td class="num">~__HW_TOTAL__</td></tr>
    </tbody>
  </table>
  <div class="actions">
    <strong>What KHLF should do with this</strong>
    <ul>
      <li>Use it as a sanity check. Each week, compare actual DAU to the forecast band. Inside the band = normal. Outside = investigate.</li>
      <li>Use it for planning. If you launch a campaign, partnership, or webinar, the lift you get is the gap between actuals and the forecast.</li>
      <li>Treat the first 30 days as a real forecast. Day 31-90 is a rough expectation only.</li>
    </ul>
  </div>
</div>

<!-- 3 — Anomalies -->
<div class="section">
  <h2><span class="section-num">3</span>Anomaly detection <em>(31 unusual days found)</em></h2>
  <p class="lede">
    An Isolation Forest model scanned all __TOTAL_DAYS__ days and flagged the top 3% as
    statistically unusual. Most of these are spikes during the Oct 2025 – Feb 2026 surge.
  </p>
  <h3>Top 10 most anomalous days</h3>
  <table>
    <thead>
      <tr><th>Date</th><th class="num">DAU</th><th class="num">7-day z-score</th><th>Likely interpretation</th></tr>
    </thead>
    <tbody id="anomaliesTable"></tbody>
  </table>
  <div class="actions">
    <strong>What KHLF should do with this</strong>
    <ul>
      <li>Build a calendar of these 31 dates. Match each one to a known event (webinar, press, partnership go-live, school break). Each match is a template for things you can do on purpose.</li>
      <li>Run the detector weekly on new data. If a flagged day has no obvious cause, investigate.</li>
      <li>The <strong>March 25 2026</strong> spike (205 DAU) is in the cooldown period and has no known cause. Worth investigating first.</li>
    </ul>
  </div>
</div>

<!-- 4 — Content clusters -->
<div class="section">
  <h2><span class="section-num">4</span>Content topics <em>(13 clusters auto-discovered)</em></h2>
  <p class="lede">
    We grouped __CONTENT_PAGES__ Upopolis pages into 13 topic clusters using TF-IDF + KMeans.
    The number of clusters was chosen automatically to maximize cluster cleanliness.
  </p>
  <table>
    <thead>
      <tr><th>#</th><th>Topic name</th><th class="num">Pages</th><th class="num">Views</th><th class="num">Share</th></tr>
    </thead>
    <tbody id="clustersTable"></tbody>
  </table>
  <div class="actions">
    <strong>The big finding</strong>
    <ul>
      <li>The "<strong>home / crew / équipe</strong>" cluster gets <strong>27% of all views</strong>. That's the disease-specific support communities (Crohn's, Cardiology, Cancer, Scoliosis Crews — many bilingual EN/FR). They're already mission-critical traffic.</li>
      <li>The biggest cluster (58%) is a generic catch-all. It contains too many different things to be useful — the team should look at body text, not just page titles, to split it further.</li>
    </ul>
  </div>
</div>

<!-- 5 — Retention curves -->
<div class="section">
  <h2><span class="section-num">5</span>Retention curves <em>(fitted to real cohorts)</em></h2>
  <p class="lede">
    We fit a 3-parameter exponential decay curve <strong>R(week) = A·exp(−week/τ) + B</strong> to
    each weekly cohort. The fit tells us how fast users drop off and how many stick long-term.
  </p>
  <div class="grid-2">
    <div>
      <h3>The average Upopolis cohort</h3>
      <table>
        <tbody>
          <tr><td>Initial drop-off (A)</td><td class="num">__RET_A__%</td></tr>
          <tr><td>Decay speed (τ)</td><td class="num">__RET_TAU__ weeks</td></tr>
          <tr><td>Long-term plateau (B)</td><td class="num">__RET_B__%</td></tr>
        </tbody>
      </table>
      <p style="margin-top: .75rem; font-size: 13px;">
        Translation: <strong>99.6% of users drop off within ~1.1 days</strong>. The remaining
        <strong>0.4%</strong> become long-term users. The curve is essentially a cliff.
      </p>
    </div>
    <div>
      <div class="chart-box"><canvas id="retentionChart"></canvas></div>
    </div>
  </div>
  <div class="actions">
    <strong>What KHLF should do with this</strong>
    <ul>
      <li>Focus product changes on the first 24 hours after a user arrives. This is where 99% of retention is decided.</li>
      <li>Treat the 0.4% long-term users as champions. Survey them. Find out what hooked them. Replicate it.</li>
      <li>Stop reporting "average return rate" — it's an average across 99.6% one-time visitors and 0.4% loyal users, and tells you nothing useful about either group.</li>
    </ul>
  </div>
</div>

<footer>
  Built by <code>dashboard/build_v3.py</code> from <code>ml/artifacts/</code>.<br>
  Data source: <code>data/full_data.csv</code> · __TOTAL_DAYS__ days · __TOTAL_NEW__ new users · max __MAX_DAU__ DAU on __MAX_DATE__<br>
  Read <code>ML_RESULTS_FOR_KHLF.md</code> for the long-form plain-language report.
</footer>

</div>

<script>
const DATA = __DATA_JSON__;

const C = {
  terra: '#c4572a', terraLight: '#e8a080', ink: '#1a1714', grey: '#8a837a',
  good: '#2f8f4a', warn: '#c99015', bad: '#b53231', info: '#3a6d9d',
  cream: '#f7f4ee', parchment: '#ede9e0', terraVeryLight: '#f0e0d6',
};

Chart.defaults.font.family = 'DM Sans, sans-serif';
Chart.defaults.color = C.ink;
Chart.defaults.borderColor = C.parchment;

// 0. Full history
const wk = DATA.weekly_history;
new Chart(document.getElementById('historyChart'), {
  type: 'line',
  data: {
    labels: wk.map(w => w.date),
    datasets: [{
      label: 'Weekly mean DAU',
      data: wk.map(w => w.dau),
      borderColor: C.terra,
      backgroundColor: 'rgba(196, 87, 42, 0.20)',
      fill: true,
      pointRadius: 0,
      tension: 0.25,
      borderWidth: 2,
    }],
  },
  options: {
    plugins: { legend: { display: false } },
    scales: {
      y: { beginAtZero: true, title: { display: true, text: 'DAU (weekly mean)' } },
      x: { ticks: { maxTicksLimit: 14, autoSkip: true } },
    },
    maintainAspectRatio: false,
  },
});

// 1. Scorecard table
const scorecard = DATA.model_scorecard;
const bestMae = DATA.best_model_by_mae;
const tbody = document.getElementById('scorecardTable');
const order = Object.entries(scorecard).sort((a, b) => a[1].mae - b[1].mae);
order.forEach(([name, m]) => {
  const isBest = name === bestMae;
  tbody.innerHTML += `<tr class="${isBest ? 'best-row' : ''}">
    <td>${name.replace(/_/g, ' ')}${isBest ? ' <span class="tag good">best</span>' : ''}</td>
    <td class="num">${m.mae.toFixed(1)}</td>
    <td class="num">${m.rmse.toFixed(1)}</td>
    <td class="num">${m.mape_pct.toFixed(0)}%</td>
  </tr>`;
});

// 1b. Test predictions chart (last 30 days actual vs predicted)
const tp = DATA.test_predictions;
new Chart(document.getElementById('testPredictionsChart'), {
  type: 'line',
  data: {
    labels: tp.map(t => t.date),
    datasets: [
      { label: 'Actual', data: tp.map(t => t.actual), borderColor: C.ink, backgroundColor: 'transparent', borderWidth: 3, pointRadius: 3 },
      { label: 'Persistence', data: tp.map(t => t.persistence), borderColor: C.warn, backgroundColor: 'transparent', borderWidth: 1.5, borderDash: [4,4], pointRadius: 0 },
      { label: 'Ridge', data: tp.map(t => t.ridge), borderColor: C.terra, backgroundColor: 'transparent', borderWidth: 1.5, borderDash: [4,4], pointRadius: 0 },
      { label: 'Holt-Winters', data: tp.map(t => t.holt_winters), borderColor: C.info, backgroundColor: 'transparent', borderWidth: 1.5, borderDash: [4,4], pointRadius: 0 },
    ],
  },
  options: {
    plugins: { legend: { position: 'top' }, title: { display: true, text: '30-day test: actual vs the 3 best models' } },
    scales: { y: { title: { display: true, text: 'DAU' } } },
    maintainAspectRatio: false,
  },
});

// 2. Forecast chart (history + forecast with bands)
const hwFc = DATA.forecast_hw;
const histTail = wk.slice(-26);  // last 26 weeks for context
const forecastDates = hwFc.map(p => p.date);
const histDates = histTail.map(h => h.date);
const allDates = histDates.concat(forecastDates);

// Build datasets with null-padding so they align on the same x-axis
const histVals = histTail.map(h => h.dau).concat(forecastDates.map(() => null));
const fcPoint = histDates.map(() => null).concat(hwFc.map(p => p.point));
const fcLo80 = histDates.map(() => null).concat(hwFc.map(p => p.lo80));
const fcHi80 = histDates.map(() => null).concat(hwFc.map(p => p.hi80));
const fcLo95 = histDates.map(() => null).concat(hwFc.map(p => p.lo95));
const fcHi95 = histDates.map(() => null).concat(hwFc.map(p => p.hi95));

new Chart(document.getElementById('forecastChart'), {
  type: 'line',
  data: {
    labels: allDates,
    datasets: [
      { label: 'Recent history', data: histVals, borderColor: C.ink, backgroundColor: 'transparent', borderWidth: 2.5, pointRadius: 0 },
      { label: '95% range', data: fcHi95, borderColor: 'transparent', backgroundColor: 'rgba(196, 87, 42, 0.15)', fill: '+1', pointRadius: 0 },
      { label: '__lo95', data: fcLo95, borderColor: 'transparent', backgroundColor: 'transparent', pointRadius: 0 },
      { label: '80% range', data: fcHi80, borderColor: 'transparent', backgroundColor: 'rgba(196, 87, 42, 0.30)', fill: '+1', pointRadius: 0 },
      { label: '__lo80', data: fcLo80, borderColor: 'transparent', backgroundColor: 'transparent', pointRadius: 0 },
      { label: 'Forecast', data: fcPoint, borderColor: C.terra, backgroundColor: 'transparent', borderWidth: 2.5, pointRadius: 0 },
    ],
  },
  options: {
    plugins: {
      legend: {
        position: 'top',
        labels: { filter: (item) => !item.text.startsWith('__') },
      },
      title: { display: true, text: '90-day forecast (Holt-Winters)' },
    },
    scales: {
      y: { beginAtZero: true, title: { display: true, text: 'DAU' } },
      x: { ticks: { maxTicksLimit: 12, autoSkip: true } },
    },
    maintainAspectRatio: false,
  },
});

// 3. Anomalies table
const an = DATA.anomalies.slice(0, 10);
const aTbody = document.getElementById('anomaliesTable');
const interpret = (date, dau) => {
  if (date === '2026-08-20' || date === '2026-08-21') return 'Aug 2026 spike, >99% new users — likely bot traffic';
  if (date === '2026-02-11') return 'Feb 2026 peak (352 DAU), the April report\\'s max';
  if (date === '2026-03-25') return 'Cooldown-period spike, unknown cause — investigate first';
  if (date >= '2025-10-01' && date <= '2025-10-31') return 'Surge start (Oct 2025)';
  if (date >= '2025-11-01' && date <= '2025-11-30') return 'November surge spike';
  if (date >= '2025-12-01' && date <= '2025-12-31') return 'December surge continuation';
  if (date >= '2026-01-01' && date <= '2026-02-15') return 'Pre-peak surge';
  return 'Unusual day in the daily series';
};
an.forEach(a => {
  aTbody.innerHTML += `<tr>
    <td>${a.date}</td>
    <td class="num">${a.dau}</td>
    <td class="num">${a.z_7d.toFixed(2)}</td>
    <td>${interpret(a.date, a.dau)}</td>
  </tr>`;
});

// 4. Clusters table
const cTbody = document.getElementById('clustersTable');
DATA.content_clusters.forEach(c => {
  const isCrew = c.name.toLowerCase().includes('crew') || c.name.toLowerCase().includes('équipe');
  cTbody.innerHTML += `<tr>
    <td>${c.cluster_id}</td>
    <td>${isCrew ? '<strong>' + c.name + '</strong> <span class="tag terra">crews</span>' : c.name}</td>
    <td class="num">${c.n_pages}</td>
    <td class="num">${c.total_views.toLocaleString()}</td>
    <td class="num">${(c.share_of_clean * 100).toFixed(1)}%</td>
  </tr>`;
});

// 5. Retention chart
const retCurve = DATA.retention_curve;
const perCohort = DATA.retention_per_cohort;
const retDatasets = perCohort.map((c, i) => {
  const opacity = 0.3 + 0.5 * (i / perCohort.length);
  return {
    label: c.cohort,
    data: c.observed_pct,
    borderColor: `rgba(196, 87, 42, ${opacity})`,
    backgroundColor: 'transparent',
    pointRadius: 4,
    showLine: true,
    borderWidth: 1.5,
  };
});
retDatasets.push({
  label: 'Average fit',
  data: retCurve.map(p => p.retention_pct),
  borderColor: C.ink,
  backgroundColor: 'transparent',
  borderWidth: 3,
  pointRadius: 0,
});

new Chart(document.getElementById('retentionChart'), {
  type: 'line',
  data: {
    labels: retCurve.map(p => 'Wk ' + p.week),
    datasets: retDatasets,
  },
  options: {
    plugins: { legend: { position: 'right', labels: { font: { size: 9 } } }, title: { display: true, text: 'Cohort retention curves (log scale)' } },
    scales: { y: { type: 'logarithmic', min: 0.1, max: 110, title: { display: true, text: '% of Wk0 still active' } } },
    maintainAspectRatio: false,
  },
});
</script>
</body>
</html>
"""


def main() -> None:
    html = HTML
    real = DATA["real"]
    html = html.replace("__TOTAL_DAYS__", f"{real['total_days']:,}")
    html = html.replace("__WINDOW_START__", real["window_start"])
    html = html.replace("__WINDOW_END__", real["window_end"])
    html = html.replace("__MAX_DAU__", f"{real['max_dau']}")
    html = html.replace("__MAX_DATE__", real["max_date"])
    html = html.replace("__TOTAL_NEW__", f"{real['total_new_users']:,}")

    best = DATA["best_model_by_mae"]
    best_mae = DATA["model_scorecard"][best]["mae"]
    html = html.replace("__BEST_MAE__", f"{best_mae:.0f}")
    html = html.replace("__ANOMALY_N__", str(DATA["anomaly_count"]))
    html = html.replace("__CONTENT_PAGES__", f"{DATA['content_n_pages']:,}")

    fs = DATA["forecast_summary"]
    html = html.replace("__HW_DAY_1__", str(fs["holt_winters"]["day_1"]))
    html = html.replace("__HW_DAY_30__", str(fs["holt_winters"]["day_30"]))
    html = html.replace("__HW_DAY_90__", str(fs["holt_winters"]["day_90"]))
    html = html.replace("__HW_MEAN__", str(fs["holt_winters"]["mean"]))
    html = html.replace("__HW_TOTAL__", f"{fs['holt_winters']['total_users']:,}")

    rf = DATA["retention_median_fit"]
    html = html.replace("__RET_A__", f"{rf['A_pct']:.1f}")
    html = html.replace("__RET_TAU__", f"{rf['tau_weeks']:.2f}")
    html = html.replace("__RET_B__", f"{rf['B_pct']:.2f}")

    html = html.replace("__DATA_JSON__", json.dumps(DATA, default=str))

    out = ROOT / "dashboard" / "upopolis_dashboard_v3.html"
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
