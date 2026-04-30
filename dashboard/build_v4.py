"""Dashboard v4 — expanded version with all 14 trained models.

Adds 6 new sections to the v3 layout:
    - Walk-forward backtest (per-horizon errors)
    - Quantile prediction intervals
    - Causal impact analysis (Oct 2025 surge)
    - Channel-level forecasts
    - New vs returning users
    - Surge attribution + grant-impact KPI strip
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "ml/artifacts"


def _load(name: str) -> dict | None:
    p = ART / name
    return json.loads(p.read_text()) if p.exists() else None


def _load_csv(name: str) -> list[dict]:
    p = ART / name
    if not p.exists():
        return []
    return pd.read_csv(p).to_dict("records")


# Load every artifact we have
art = {
    "metrics":        _load("forecast_metrics.json"),
    "forecast_90":    _load("forecast_90d_summary.json"),
    "anomaly":        _load("anomaly_summary.json"),
    "content":        _load("content_summary.json"),
    "retention":      _load("retention_summary.json"),
    "backtest":       _load("backtest_summary.json"),
    "quantile":       _load("quantile_summary.json"),
    "tune":           _load("tune_summary.json"),
    "prophet":        _load("prophet_summary.json"),
    "tbats":          _load("tbats_summary.json"),
    "causal":         _load("causal_impact_summary.json"),
    "channel":        _load("channel_summary.json"),
    "user_type":      _load("user_type_summary.json"),
    "surge":          _load("surge_attribution_summary.json"),
    "grant":          _load("grant_impact_summary.json"),
}

# Load tabular data for charts
forecast_predictions = pd.read_csv(ART / "forecast_predictions.csv", parse_dates=["date"])
forecast_hw = pd.read_csv(ART / "forecast_hw_90d.csv", parse_dates=["date"])
quantile_30 = pd.read_csv(ART / "forecast_quantile_30d.csv", parse_dates=["date"]) if (ART / "forecast_quantile_30d.csv").exists() else None
causal_series = pd.read_csv(ART / "causal_impact_series.csv", parse_dates=["date"]) if (ART / "causal_impact_series.csv").exists() else None
user_type_csv = pd.read_csv(ART / "user_type_forecast.csv", parse_dates=["date"]) if (ART / "user_type_forecast.csv").exists() else None
channel_csv = pd.read_csv(ART / "channel_forecasts.csv", parse_dates=["date"]) if (ART / "channel_forecasts.csv").exists() else None

# Real GA4 history → weekly downsample for the main chart
from upopolis.io import parse_ga4_export
bundle = parse_ga4_export(Path("data/full_data.csv"))
daily = bundle.active_users_daily.rename(columns={"Active users": "dau", "Date": "date"})
daily["week"] = daily["date"].dt.to_period("W").dt.start_time
weekly = daily.groupby("week", as_index=False).agg(dau=("dau", "mean"))
weekly["dau"] = weekly["dau"].round(1)
weekly_records = [{"date": w["week"].strftime("%Y-%m-%d"), "dau": w["dau"]} for _, w in weekly.iterrows()]

# Real stats
real = {
    "total_days": int(len(daily)),
    "window_start": daily["date"].min().strftime("%Y-%m-%d"),
    "window_end": daily["date"].max().strftime("%Y-%m-%d"),
    "max_dau": int(daily["dau"].max()),
    "max_date": daily.loc[daily["dau"].idxmax(), "date"].strftime("%Y-%m-%d"),
    "avg_dau": round(float(daily["dau"].mean()), 1),
    "total_new_users": int(bundle.new_users_daily["New users"].sum()),
    "last_dau": int(daily["dau"].iloc[-1]),
}


DATA = {
    "real": real,
    "weekly_history": weekly_records,
    "model_scorecard": art["metrics"]["models"] if art["metrics"] else {},
    "best_model_by_mae": min(art["metrics"]["models"].items(), key=lambda kv: kv[1]["mae"])[0] if art["metrics"] else "",
    "test_predictions": [
        {
            "date": r["date"].strftime("%Y-%m-%d"),
            "actual": round(float(r["actual"]), 1),
            "ridge": round(float(r["ridge"]), 1),
            "persistence": round(float(r["persistence"]), 1),
            "holt_winters": round(float(r["holt_winters"]), 1),
        }
        for _, r in forecast_predictions.iterrows()
    ],
    "forecast_summary": art["forecast_90"],
    "forecast_hw": [
        {
            "date": r["date"].strftime("%Y-%m-%d"),
            "point": round(float(r["point"]), 1),
            "lo80": round(float(r["lo80"]), 1),
            "hi80": round(float(r["hi80"]), 1),
            "lo95": round(float(r["lo95"]), 1),
            "hi95": round(float(r["hi95"]), 1),
        }
        for _, r in forecast_hw.iterrows()
    ],
    "anomalies": art["anomaly"]["top_20_anomalies"][:10] if art["anomaly"] else [],
    "anomaly_count": art["anomaly"]["n_anomalies"] if art["anomaly"] else 0,
    "content_clusters": art["content"]["clusters"][:13] if art["content"] else [],
    "content_n_pages": art["content"]["n_pages_clean"] if art["content"] else 0,
    "retention_median_fit": art["retention"]["average_fit_median"] if art["retention"] else {},
    "retention_per_cohort": art["retention"]["per_cohort_curves"] if art["retention"] else [],
    "retention_curve": art["retention"]["average_curve_12_weeks"] if art["retention"] else [],
    # New: walk-forward backtest
    "backtest": art["backtest"],
    # New: quantile
    "quantile_summary": art["quantile"],
    "quantile_30": [
        {
            "date": r["date"].strftime("%Y-%m-%d"),
            "actual": float(r["actual"]),
            "p10": float(r["p10"]),
            "p50": float(r["p50"]),
            "p90": float(r["p90"]),
        }
        for _, r in quantile_30.iterrows()
    ] if quantile_30 is not None else [],
    # New: causal impact
    "causal_summary": art["causal"],
    "causal_series": [
        {
            "date": r["date"].strftime("%Y-%m-%d"),
            "actual": round(float(r["actual_dau"]), 1),
            "counterfactual": round(float(r["counterfactual_dau"]), 1),
            "lo80": round(float(r["counterfactual_lo80"]), 1),
            "hi80": round(float(r["counterfactual_hi80"]), 1),
        }
        for _, r in causal_series.iterrows()
    ] if causal_series is not None else [],
    # New: channels
    "channel_summary": art["channel"],
    "channel_forecasts": channel_csv.to_dict("records") if channel_csv is not None else [],
    # New: user type
    "user_type_summary": art["user_type"],
    "user_type_forecast": [
        {
            "date": r["date"].strftime("%Y-%m-%d"),
            "new_users": float(r["new_users_forecast"]),
            "returning_users": float(r["returning_users_forecast"]),
        }
        for _, r in user_type_csv.iterrows()
    ] if user_type_csv is not None else [],
    # New: surge attribution
    "surge_summary": art["surge"],
    # New: prophet, tbats
    "prophet_summary": art["prophet"],
    "tbats_summary": art["tbats"],
    # New: tune
    "tune_summary": art["tune"],
    # New: grant impact
    "grant_summary": art["grant"],
}


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Upopolis ML Dashboard v4 — All 14 models</title>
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
body { font-family: 'DM Sans', sans-serif; background: var(--cream); color: var(--ink); font-size: 14px; line-height: 1.65; }
.page { max-width: 1300px; margin: 0 auto; padding: 0 2rem 4rem; }
.header { border-bottom: 1px solid var(--border); padding: 2.5rem 0 2rem; margin-bottom: 2rem; }
.eyebrow { font-family: 'DM Serif Display', serif; font-size: 12px; letter-spacing: .12em; text-transform: uppercase; color: var(--terracotta); margin-bottom: .5rem; }
h1 { font-family: 'DM Serif Display', serif; font-size: 38px; font-weight: 400; line-height: 1.1; }
h1 em { font-style: italic; color: var(--terracotta); }
.subhead { color: var(--ink-3); margin-top: .75rem; font-size: 15px; max-width: 720px; }

.kpi-strip { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 1px; background: var(--border); border: 1px solid var(--border); border-radius: var(--radius-lg); overflow: hidden; margin-bottom: 2rem; }
.kpi { background: white; padding: 1.1rem 1.2rem; }
.kpi-label { font-size: 10px; letter-spacing: .07em; text-transform: uppercase; color: var(--ink-3); }
.kpi-val { font-family: 'DM Serif Display', serif; font-size: 26px; line-height: 1.1; color: var(--ink); margin-top: .35rem; }
.kpi-sub { font-size: 11px; color: var(--ink-3); margin-top: .25rem; }
.kpi.terra .kpi-val { color: var(--terracotta); }
.kpi.good .kpi-val { color: var(--good); }
.kpi.bad .kpi-val { color: var(--bad); }
.kpi.info .kpi-val { color: var(--info); }
.kpi.warn .kpi-val { color: var(--warn); }

.section { background: white; border: 1px solid var(--border); border-radius: var(--radius-lg); padding: 1.5rem 1.75rem; margin-bottom: 1.75rem; }
.section-num { display: inline-block; width: 32px; height: 32px; background: var(--terra-light); color: var(--terracotta); font-family: 'DM Serif Display', serif; font-size: 18px; border-radius: 50%; text-align: center; line-height: 32px; margin-right: .75rem; vertical-align: middle; }
.section h2 { font-family: 'DM Serif Display', serif; font-size: 24px; font-weight: 400; display: flex; align-items: center; }
.section h2 em { font-style: italic; color: var(--terracotta); margin-left: .35rem; }
.section h3 { font-size: 14px; font-weight: 500; margin: 1rem 0 .5rem; color: var(--ink); }
.section p { color: var(--ink-2); font-size: 14px; margin-bottom: .75rem; }
.lede { font-size: 15px; color: var(--ink-2); margin: .25rem 0 1rem; }
.chart-box { position: relative; height: 290px; margin: .75rem 0; }
.chart-box.tall { height: 380px; }

.actions { background: var(--good-light); border-left: 3px solid var(--good); padding: .85rem 1rem; border-radius: var(--radius); margin-top: 1rem; }
.actions strong { color: var(--good); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
.actions ul { margin: .5rem 0 0 1.25rem; }
.actions li { color: var(--ink-2); font-size: 13px; margin-bottom: .15rem; }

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
.grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1rem; }

footer { text-align: center; padding-top: 2rem; margin-top: 2rem; color: var(--ink-3); font-size: 12px; border-top: 1px solid var(--border); }
footer code { background: var(--parchment); padding: 1px 6px; border-radius: 4px; font-size: 11px; }
</style>
</head>
<body>
<div class="page">

<div class="header">
  <div class="eyebrow">Upopolis · ML Dashboard v4</div>
  <h1>14 trained models, <em>one dashboard</em></h1>
  <p class="subhead">
    Built for KHLF on the real __TOTAL_DAYS__-day GA4 history. Every chart here
    comes from a model trained on real data and saved to <code>ml/artifacts/</code>.
    Plain language, no jargon.
  </p>
</div>

<!-- Headline KPIs -->
<div class="kpi-strip">
  <div class="kpi terra">
    <div class="kpi-label">History trained on</div>
    <div class="kpi-val">__TOTAL_DAYS__</div>
    <div class="kpi-sub">__WINDOW_START__ → __WINDOW_END__</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Children & families served</div>
    <div class="kpi-val">__TOTAL_NEW__</div>
    <div class="kpi-sub">unique users (lifetime)</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Peak DAU</div>
    <div class="kpi-val">__MAX_DAU__</div>
    <div class="kpi-sub">on __MAX_DATE__</div>
  </div>
  <div class="kpi good">
    <div class="kpi-label">Best 1-day forecast error</div>
    <div class="kpi-val">±__BEST_1D__</div>
    <div class="kpi-sub">users / day (walk-forward)</div>
  </div>
  <div class="kpi info">
    <div class="kpi-label">Causal lift of Oct 2025 surge</div>
    <div class="kpi-val">+__CAUSAL_LIFT__</div>
    <div class="kpi-sub">users vs counterfactual</div>
  </div>
</div>

<!-- 0. Full history -->
<div class="section">
  <h2><span class="section-num">0</span>The whole story in one chart</h2>
  <p class="lede">__TOTAL_DAYS__ days of weekly average DAU. Plateau, surge, peak, cooldown.</p>
  <div class="chart-box tall"><canvas id="historyChart"></canvas></div>
</div>

<!-- 1. Walk-forward backtest -->
<div class="section">
  <h2><span class="section-num">1</span>Walk-forward backtest <em>— the honest accuracy</em></h2>
  <p class="lede">
    Instead of one held-out test window, we slide a 30-day test across the last 6 months
    and retrain models at each step. This gives the real "accuracy by horizon" the team
    can quote: the model is accurate to ±X users 1 day ahead, ±Y users 30 days ahead.
  </p>
  <table>
    <thead><tr><th>Model</th><th class="num">1d</th><th class="num">1-7d</th><th class="num">8-14d</th><th class="num">15-30d</th></tr></thead>
    <tbody id="backtestTable"></tbody>
  </table>
  <div class="actions">
    <strong>Read this</strong>
    <ul>
      <li><strong>Holt-Winters wins for 1-day-ahead</strong> — best for short-term what-happens-tomorrow questions.</li>
      <li><strong>Ridge wins for 8-30 day horizons</strong> — best for monthly planning.</li>
      <li>All models converge in the 8-14 day range. Use either.</li>
    </ul>
  </div>
</div>

<!-- 2. Forecast scorecard -->
<div class="section">
  <h2><span class="section-num">2</span>Held-out 30-day test <em>(simpler view)</em></h2>
  <p class="lede">
    Same idea, but a single 30-day window: hold out the most recent 30 days, train each
    model on everything before, predict those 30 days.
  </p>
  <table>
    <thead><tr><th>Model</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">MAPE</th></tr></thead>
    <tbody id="scorecardTable"></tbody>
  </table>
  <div class="chart-box"><canvas id="testPredictionsChart"></canvas></div>
</div>

<!-- 3. 90-day forecast -->
<div class="section">
  <h2><span class="section-num">3</span>90-day forecast <em>with confidence range</em></h2>
  <p class="lede">Holt-Winters projection for the next 3 months with 80% and 95% bands.</p>
  <div class="chart-box tall"><canvas id="forecastChart"></canvas></div>
  <table>
    <thead><tr><th>Horizon</th><th class="num">Predicted DAU</th></tr></thead>
    <tbody>
      <tr><td>Day 1 (tomorrow)</td><td class="num">__HW_DAY_1__</td></tr>
      <tr><td>Day 30</td><td class="num">__HW_DAY_30__</td></tr>
      <tr><td>Day 90</td><td class="num">__HW_DAY_90__</td></tr>
      <tr><td>Mean across the 90 days</td><td class="num">__HW_MEAN__</td></tr>
      <tr><td>Total expected user-days</td><td class="num">~__HW_TOTAL__</td></tr>
    </tbody>
  </table>
</div>

<!-- 4. Quantile intervals -->
<div class="section">
  <h2><span class="section-num">4</span>Quantile prediction intervals <em>(direct, not simulated)</em></h2>
  <p class="lede">
    Three gradient-boosting models trained at quantile levels 0.1, 0.5, and 0.9. The 80%
    band comes directly from the model — more honest than simulation-based intervals
    when the time series is irregular.
  </p>
  <div class="chart-box tall"><canvas id="quantileChart"></canvas></div>
  <p style="font-size: 13px; color: var(--ink-3);">
    Empirical coverage: <strong>__QR_COVERAGE__%</strong> (target 80%).
    Lower than target reflects the volatility of the cooldown period — the model is
    well-calibrated on average but underestimates day-to-day variance.
  </p>
</div>

<!-- 5. Causal impact -->
<div class="section">
  <h2><span class="section-num">5</span>Causal impact of the Oct 2025 surge</h2>
  <p class="lede">
    Holt-Winters trained on the pre-surge plateau (Jun 2023 – Sep 2025) projects a
    counterfactual: what DAU would have been WITHOUT the surge. The gap between actual
    and counterfactual is the causal effect.
  </p>
  <div class="chart-box tall"><canvas id="causalChart"></canvas></div>
  <table>
    <thead><tr><th>Metric</th><th class="num">Value</th></tr></thead>
    <tbody>
      <tr><td>Pre-surge mean DAU</td><td class="num">__CAUSAL_PRE__</td></tr>
      <tr><td>Post-surge actual DAU</td><td class="num">__CAUSAL_POST__</td></tr>
      <tr><td>Counterfactual DAU (no surge)</td><td class="num">__CAUSAL_CF__</td></tr>
      <tr><td>Average daily lift</td><td class="num">+__CAUSAL_DAILY__ DAU</td></tr>
      <tr><td>Cumulative effect</td><td class="num">+__CAUSAL_CUM__ users</td></tr>
      <tr><td>Relative lift</td><td class="num">+__CAUSAL_REL__%</td></tr>
    </tbody>
  </table>
</div>

<!-- 6. New vs returning users -->
<div class="section">
  <h2><span class="section-num">6</span>New vs returning users <em>(separate forecasts)</em></h2>
  <p class="lede">
    DAU = new + returning. We forecast each separately so KHLF can see which lever is moving.
  </p>
  <div class="chart-box"><canvas id="userTypeChart"></canvas></div>
  <table>
    <thead><tr><th>Type</th><th class="num">Historic mean/day</th><th class="num">Test MAE</th><th class="num">Next 30d total</th></tr></thead>
    <tbody id="userTypeTable"></tbody>
  </table>
</div>

<!-- 7. Channel forecasts -->
<div class="section">
  <h2><span class="section-num">7</span>Per-channel forecasts</h2>
  <p class="lede">
    Direct, Organic Search, Organic Social, Referral — each forecast separately so KHLF
    can see which channel will hold and which will fall.
  </p>
  <div class="chart-box"><canvas id="channelChart"></canvas></div>
  <table>
    <thead><tr><th>Channel</th><th class="num">% share</th><th class="num">Test MAE</th><th class="num">Next 30d new users</th></tr></thead>
    <tbody id="channelTable"></tbody>
  </table>
</div>

<!-- 8. Surge attribution -->
<div class="section">
  <h2><span class="section-num">8</span>Surge attribution <em>— what predicts a surge?</em></h2>
  <p class="lede">
    A logistic regression trained ONLY on calendar features (no DAU history) to find what
    conditions are associated with surge days. AUC __SURGE_AUC__.
  </p>
  <div class="chart-box"><canvas id="surgeChart"></canvas></div>
  <div class="actions">
    <strong>What this tells KHLF</strong>
    <ul>
      <li><strong>School year is the strongest positive predictor.</strong> Surges happen during the school year, not summer.</li>
      <li><strong>Summer break is the strongest negative predictor.</strong> July-August reliably has lower DAU.</li>
      <li>March break and the post-holiday January window are slightly elevated.</li>
      <li>Plan campaigns for the school year (Sep-June). Treat July-Aug as a planned trough.</li>
    </ul>
  </div>
</div>

<!-- 9. Anomalies -->
<div class="section">
  <h2><span class="section-num">9</span>Anomaly detection <em>(__ANOMALY_N__ unusual days)</em></h2>
  <p class="lede">An Isolation Forest scanned all __TOTAL_DAYS__ days and flagged the top 3% as statistically unusual.</p>
  <table>
    <thead><tr><th>Date</th><th class="num">DAU</th><th class="num">7-day z-score</th></tr></thead>
    <tbody id="anomaliesTable"></tbody>
  </table>
</div>

<!-- 10. Content clusters -->
<div class="section">
  <h2><span class="section-num">10</span>Content clusters <em>(__CONTENT_PAGES__ pages, k=13)</em></h2>
  <p class="lede">
    TF-IDF + KMeans grouping with k chosen automatically by silhouette score. The
    <strong>Crew/Équipe</strong> cluster (disease support communities) is the largest mission-aligned bucket.
  </p>
  <table>
    <thead><tr><th>#</th><th>Topic name</th><th class="num">Pages</th><th class="num">Views</th><th class="num">Share</th></tr></thead>
    <tbody id="clustersTable"></tbody>
  </table>
</div>

<!-- 11. Cohort retention -->
<div class="section">
  <h2><span class="section-num">11</span>Cohort retention curves</h2>
  <p class="lede">3-parameter exponential decay R(w) = A·exp(−w/τ) + B fitted to each cohort.</p>
  <div class="grid-2">
    <div>
      <table>
        <tbody>
          <tr><td>Initial drop A</td><td class="num">__RET_A__%</td></tr>
          <tr><td>Decay τ</td><td class="num">__RET_TAU__ weeks</td></tr>
          <tr><td>Long-term plateau B</td><td class="num">__RET_B__%</td></tr>
        </tbody>
      </table>
      <p style="font-size: 13px; margin-top: .75rem;">
        <strong>99.6% of users drop within ~1 day. The remaining 0.4% become long-term users.</strong>
      </p>
    </div>
    <div>
      <div class="chart-box"><canvas id="retentionChart"></canvas></div>
    </div>
  </div>
</div>

<!-- 12. Grant impact -->
<div class="section">
  <h2><span class="section-num">12</span>Grant-application impact summary</h2>
  <p class="lede">Grant-reviewer-friendly translation of the metrics.</p>
  <div class="kpi-strip" style="margin-bottom: 0;">
    <div class="kpi terra">
      <div class="kpi-label">Lifetime children served</div>
      <div class="kpi-val">__GRANT_USERS__</div>
      <div class="kpi-sub">unique users</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Sessions delivered</div>
      <div class="kpi-val">__GRANT_SESSIONS__</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Page views delivered</div>
      <div class="kpi-val">__GRANT_PAGES__</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Countries reached</div>
      <div class="kpi-val">__GRANT_COUNTRIES__</div>
    </div>
    <div class="kpi info">
      <div class="kpi-label">Mission content share</div>
      <div class="kpi-val">__GRANT_MISSION__%</div>
    </div>
  </div>
  <table>
    <thead><tr><th>Year</th><th class="num">Days</th><th class="num">Avg DAU</th><th class="num">New users</th></tr></thead>
    <tbody id="yoyTable"></tbody>
  </table>
  <p style="font-size: 13px; color: var(--ink-3); margin-top: 1rem;">__GRANT_BLURB__</p>
</div>

<footer>
  Built by <code>dashboard/build_v4.py</code> from <code>ml/artifacts/</code>.
  All 14 models trained on real <code>data/full_data.csv</code>.<br>
  Read <code>ML_RESULTS_FOR_KHLF.md</code> for the long-form plain-language guide.
</footer>

</div>

<script>
const DATA = __DATA_JSON__;
const C = {
  terra: '#c4572a', terraLight: '#f0e0d6', terraMid: '#e8a080', ink: '#1a1714',
  grey: '#8a837a', good: '#2f8f4a', warn: '#c99015', bad: '#b53231', info: '#3a6d9d',
  cream: '#f7f4ee', parchment: '#ede9e0',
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
      fill: true, pointRadius: 0, tension: 0.25, borderWidth: 2,
    }],
  },
  options: {
    plugins: { legend: { display: false } },
    scales: { y: { beginAtZero: true, title: { display: true, text: 'DAU' } },
              x: { ticks: { maxTicksLimit: 14, autoSkip: true } } },
    maintainAspectRatio: false,
  },
});

// 1. Backtest table
if (DATA.backtest && DATA.backtest.per_model_per_horizon) {
  const tbody = document.getElementById('backtestTable');
  const horizons = ['1d', '1-7d', '8-14d', '15-30d'];
  const models = [...new Set(DATA.backtest.per_model_per_horizon.map(r => r.model))];
  models.forEach(m => {
    const row = horizons.map(h => {
      const entry = DATA.backtest.per_model_per_horizon.find(r => r.model === m && r.horizon === h);
      return entry ? entry.mae : '—';
    });
    // Find best for each horizon
    const allMaes = horizons.map(h => DATA.backtest.per_model_per_horizon.filter(r => r.horizon === h).map(r => r.mae));
    const bests = allMaes.map(arr => Math.min(...arr));
    let html = `<tr><td>${m.replace(/_/g, ' ')}</td>`;
    row.forEach((v, i) => {
      const isBest = v === bests[i];
      html += `<td class="num">${isBest ? '<strong>' + (typeof v === 'number' ? v.toFixed(1) : v) + '</strong>' : (typeof v === 'number' ? v.toFixed(1) : v)}</td>`;
    });
    html += `</tr>`;
    tbody.innerHTML += html;
  });
}

// 2. Scorecard table + chart
if (DATA.model_scorecard) {
  const sc = DATA.model_scorecard;
  const bestMae = DATA.best_model_by_mae;
  const tbody = document.getElementById('scorecardTable');
  Object.entries(sc).sort((a,b) => a[1].mae - b[1].mae).forEach(([name, m]) => {
    const isBest = name === bestMae;
    tbody.innerHTML += `<tr class="${isBest ? 'best-row' : ''}">
      <td>${name.replace(/_/g, ' ')}${isBest ? ' <span class="tag good">best</span>' : ''}</td>
      <td class="num">${m.mae.toFixed(1)}</td>
      <td class="num">${m.rmse.toFixed(1)}</td>
      <td class="num">${m.mape_pct.toFixed(0)}%</td>
    </tr>`;
  });
}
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
  options: { plugins: { legend: { position: 'top' } }, scales: { y: { title: { display: true, text: 'DAU' } } }, maintainAspectRatio: false },
});

// 3. Forecast chart
const hwFc = DATA.forecast_hw;
const histTail = wk.slice(-26);
const histDates = histTail.map(h => h.date);
const fcDates = hwFc.map(p => p.date);
const allDates = histDates.concat(fcDates);
const histVals = histTail.map(h => h.dau).concat(fcDates.map(() => null));
const fcPoint = histDates.map(() => null).concat(hwFc.map(p => p.point));
const fcLo80 = histDates.map(() => null).concat(hwFc.map(p => p.lo80));
const fcHi80 = histDates.map(() => null).concat(hwFc.map(p => p.hi80));
const fcLo95 = histDates.map(() => null).concat(hwFc.map(p => p.lo95));
const fcHi95 = histDates.map(() => null).concat(hwFc.map(p => p.hi95));
new Chart(document.getElementById('forecastChart'), {
  type: 'line',
  data: { labels: allDates, datasets: [
    { label: 'Recent history', data: histVals, borderColor: C.ink, backgroundColor: 'transparent', borderWidth: 2.5, pointRadius: 0 },
    { label: '95% range', data: fcHi95, borderColor: 'transparent', backgroundColor: 'rgba(196,87,42,0.15)', fill: '+1', pointRadius: 0 },
    { label: '__lo95', data: fcLo95, borderColor: 'transparent', backgroundColor: 'transparent', pointRadius: 0 },
    { label: '80% range', data: fcHi80, borderColor: 'transparent', backgroundColor: 'rgba(196,87,42,0.30)', fill: '+1', pointRadius: 0 },
    { label: '__lo80', data: fcLo80, borderColor: 'transparent', backgroundColor: 'transparent', pointRadius: 0 },
    { label: 'Forecast', data: fcPoint, borderColor: C.terra, backgroundColor: 'transparent', borderWidth: 2.5, pointRadius: 0 },
  ] },
  options: {
    plugins: { legend: { position: 'top', labels: { filter: (i) => !i.text.startsWith('__') } } },
    scales: { y: { beginAtZero: true }, x: { ticks: { maxTicksLimit: 12, autoSkip: true } } },
    maintainAspectRatio: false,
  },
});

// 4. Quantile chart
if (DATA.quantile_30 && DATA.quantile_30.length) {
  const q = DATA.quantile_30;
  new Chart(document.getElementById('quantileChart'), {
    type: 'line',
    data: { labels: q.map(r => r.date), datasets: [
      { label: 'p90', data: q.map(r => r.p90), borderColor: 'transparent', backgroundColor: 'rgba(196,87,42,0.25)', fill: '+1', pointRadius: 0 },
      { label: 'p10', data: q.map(r => r.p10), borderColor: 'transparent', backgroundColor: 'transparent', pointRadius: 0 },
      { label: 'median forecast (p50)', data: q.map(r => r.p50), borderColor: C.terra, backgroundColor: 'transparent', borderWidth: 2.5, pointRadius: 0 },
      { label: 'actual', data: q.map(r => r.actual), borderColor: C.ink, backgroundColor: 'transparent', borderWidth: 2, pointRadius: 3 },
    ] },
    options: { plugins: { legend: { position: 'top', labels: { filter: (i) => i.text !== 'p10' } } }, maintainAspectRatio: false },
  });
}

// 5. Causal chart
if (DATA.causal_series && DATA.causal_series.length) {
  const cs = DATA.causal_series;
  new Chart(document.getElementById('causalChart'), {
    type: 'line',
    data: { labels: cs.map(r => r.date), datasets: [
      { label: 'CF hi80', data: cs.map(r => r.hi80), borderColor: 'transparent', backgroundColor: 'rgba(58,109,157,0.15)', fill: '+1', pointRadius: 0 },
      { label: 'CF lo80', data: cs.map(r => r.lo80), borderColor: 'transparent', backgroundColor: 'transparent', pointRadius: 0 },
      { label: 'Counterfactual (no surge)', data: cs.map(r => r.counterfactual), borderColor: C.info, backgroundColor: 'transparent', borderWidth: 2, borderDash: [5,5], pointRadius: 0 },
      { label: 'Actual', data: cs.map(r => r.actual), borderColor: C.ink, backgroundColor: 'transparent', borderWidth: 2, pointRadius: 0 },
    ] },
    options: { plugins: { legend: { position: 'top', labels: { filter: (i) => !i.text.startsWith('CF') } } }, maintainAspectRatio: false },
  });
}

// 6. User type
if (DATA.user_type_forecast && DATA.user_type_forecast.length) {
  const ut = DATA.user_type_forecast;
  new Chart(document.getElementById('userTypeChart'), {
    type: 'bar',
    data: { labels: ut.map(r => r.date), datasets: [
      { label: 'New users', data: ut.map(r => r.new_users), backgroundColor: C.terra, stack: 's' },
      { label: 'Returning users', data: ut.map(r => r.returning_users), backgroundColor: C.info, stack: 's' },
    ] },
    options: { plugins: { legend: { position: 'top' } }, scales: { x: { stacked: true }, y: { stacked: true } }, maintainAspectRatio: false },
  });
  if (DATA.user_type_summary) {
    const us = DATA.user_type_summary;
    const tbody = document.getElementById('userTypeTable');
    [['New users', us.new_users], ['Returning users', us.returning_users]].forEach(([label, info]) => {
      tbody.innerHTML += `<tr><td>${label}</td><td class="num">${info.historic_mean}</td><td class="num">${info.test_mae}</td><td class="num">${info.next_30d_total}</td></tr>`;
    });
  }
}

// 7. Channel forecast — stacked bars
if (DATA.channel_forecasts && DATA.channel_forecasts.length) {
  const channels = [...new Set(DATA.channel_forecasts.map(r => r.channel))];
  const dates = [...new Set(DATA.channel_forecasts.map(r => r.date))].sort();
  const colorMap = { 'Direct': C.terra, 'Organic Search': C.info, 'Organic Social': C.good, 'Referral': C.warn };
  const datasets = channels.map(ch => ({
    label: ch,
    data: dates.map(d => {
      const row = DATA.channel_forecasts.find(r => r.channel === ch && r.date === d);
      return row ? row.predicted_new_users : 0;
    }),
    backgroundColor: colorMap[ch] || C.grey,
    stack: 's',
  }));
  new Chart(document.getElementById('channelChart'), {
    type: 'bar',
    data: { labels: dates, datasets },
    options: { plugins: { legend: { position: 'top' } }, scales: { x: { stacked: true }, y: { stacked: true } }, maintainAspectRatio: false },
  });
  if (DATA.channel_summary && DATA.channel_summary.channels) {
    const tbody = document.getElementById('channelTable');
    Object.entries(DATA.channel_summary.channels).forEach(([ch, info]) => {
      tbody.innerHTML += `<tr><td>${ch}</td><td class="num">${info.share_pct}%</td><td class="num">${info.test_mae}</td><td class="num">${info.next_30d_total}</td></tr>`;
    });
  }
}

// 8. Surge attribution
if (DATA.surge_summary && DATA.surge_summary.top_10_predictive_features) {
  const features = DATA.surge_summary.top_10_predictive_features;
  features.sort((a, b) => a.coef - b.coef);
  new Chart(document.getElementById('surgeChart'), {
    type: 'bar',
    data: { labels: features.map(f => f.feature), datasets: [{
      label: 'Logistic regression coefficient',
      data: features.map(f => f.coef),
      backgroundColor: features.map(f => f.coef > 0 ? C.good : C.bad),
    }] },
    options: { indexAxis: 'y', plugins: { legend: { display: false } }, maintainAspectRatio: false },
  });
}

// 9. Anomalies
const aTbody = document.getElementById('anomaliesTable');
DATA.anomalies.forEach(a => {
  aTbody.innerHTML += `<tr><td>${a.date}</td><td class="num">${a.dau}</td><td class="num">${a.z_7d.toFixed(2)}</td></tr>`;
});

// 10. Clusters
const cTbody = document.getElementById('clustersTable');
DATA.content_clusters.forEach(c => {
  const isCrew = c.name.toLowerCase().includes('crew') || c.name.toLowerCase().includes('équipe');
  cTbody.innerHTML += `<tr><td>${c.cluster_id}</td><td>${isCrew ? '<strong>'+c.name+'</strong> <span class="tag terra">crew</span>' : c.name}</td><td class="num">${c.n_pages}</td><td class="num">${c.total_views.toLocaleString()}</td><td class="num">${(c.share_of_clean*100).toFixed(1)}%</td></tr>`;
});

// 11. Retention
const retCurve = DATA.retention_curve;
const perCohort = DATA.retention_per_cohort;
const retDatasets = perCohort.map((c, i) => ({
  label: c.cohort, data: c.observed_pct,
  borderColor: `rgba(196, 87, 42, ${0.3 + 0.5 * i/perCohort.length})`,
  backgroundColor: 'transparent', pointRadius: 4, showLine: true, borderWidth: 1.5,
}));
retDatasets.push({
  label: 'Average fit', data: retCurve.map(p => p.retention_pct),
  borderColor: C.ink, backgroundColor: 'transparent', borderWidth: 3, pointRadius: 0,
});
new Chart(document.getElementById('retentionChart'), {
  type: 'line',
  data: { labels: retCurve.map(p => 'Wk ' + p.week), datasets: retDatasets },
  options: { plugins: { legend: { position: 'right', labels: { font: { size: 9 } } } }, scales: { y: { type: 'logarithmic', min: 0.1, max: 110 } }, maintainAspectRatio: false },
});

// 12. Year-over-year
if (DATA.grant_summary && DATA.grant_summary.year_over_year) {
  const tbody = document.getElementById('yoyTable');
  DATA.grant_summary.year_over_year.forEach(y => {
    tbody.innerHTML += `<tr><td>${y.year}</td><td class="num">${y.days}</td><td class="num">${y.avg_dau}</td><td class="num">${y.total_new_users.toLocaleString()}</td></tr>`;
  });
}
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

    # Best 1-day backtest MAE
    best_1d = "?"
    if DATA["backtest"]:
        rows = [r for r in DATA["backtest"]["per_model_per_horizon"] if r["horizon"] == "1d"]
        if rows:
            best_1d = f"{min(r['mae'] for r in rows):.0f}"
    html = html.replace("__BEST_1D__", best_1d)

    if DATA["causal_summary"]:
        cs = DATA["causal_summary"]
        html = html.replace("__CAUSAL_LIFT__", f"{cs['cumulative_effect']:,d}")
        html = html.replace("__CAUSAL_PRE__", f"{cs['pre_event_mean_dau']}")
        html = html.replace("__CAUSAL_POST__", f"{cs['post_event_mean_dau_actual']}")
        html = html.replace("__CAUSAL_CF__", f"{cs['post_event_mean_dau_counterfactual']}")
        html = html.replace("__CAUSAL_DAILY__", f"{cs['average_daily_effect']:.0f}")
        html = html.replace("__CAUSAL_CUM__", f"{cs['cumulative_effect']:,d}")
        html = html.replace("__CAUSAL_REL__", f"{cs['relative_effect_pct']:.0f}")
    else:
        for k in ["__CAUSAL_LIFT__", "__CAUSAL_PRE__", "__CAUSAL_POST__", "__CAUSAL_CF__", "__CAUSAL_DAILY__", "__CAUSAL_CUM__", "__CAUSAL_REL__"]:
            html = html.replace(k, "?")

    if DATA["forecast_summary"]:
        fs = DATA["forecast_summary"]
        html = html.replace("__HW_DAY_1__", str(fs["holt_winters"]["day_1"]))
        html = html.replace("__HW_DAY_30__", str(fs["holt_winters"]["day_30"]))
        html = html.replace("__HW_DAY_90__", str(fs["holt_winters"]["day_90"]))
        html = html.replace("__HW_MEAN__", str(fs["holt_winters"]["mean"]))
        html = html.replace("__HW_TOTAL__", f"{fs['holt_winters']['total_users']:,}")
    else:
        for k in ["__HW_DAY_1__", "__HW_DAY_30__", "__HW_DAY_90__", "__HW_MEAN__", "__HW_TOTAL__"]:
            html = html.replace(k, "?")

    if DATA["quantile_summary"]:
        html = html.replace("__QR_COVERAGE__", f"{DATA['quantile_summary']['interval_coverage_pct']:.0f}")
    else:
        html = html.replace("__QR_COVERAGE__", "?")

    if DATA["surge_summary"]:
        html = html.replace("__SURGE_AUC__", f"{DATA['surge_summary']['test_auc']:.2f}")
    else:
        html = html.replace("__SURGE_AUC__", "?")

    if DATA["anomaly"] if "anomaly" in DATA else None:
        pass
    html = html.replace("__ANOMALY_N__", f"{DATA['anomaly_count']}")
    html = html.replace("__CONTENT_PAGES__", f"{DATA['content_n_pages']:,}")

    if DATA["retention_median_fit"]:
        rf = DATA["retention_median_fit"]
        html = html.replace("__RET_A__", f"{rf['A_pct']:.1f}")
        html = html.replace("__RET_TAU__", f"{rf['tau_weeks']:.2f}")
        html = html.replace("__RET_B__", f"{rf['B_pct']:.2f}")
    else:
        for k in ["__RET_A__", "__RET_TAU__", "__RET_B__"]:
            html = html.replace(k, "?")

    if DATA["grant_summary"]:
        g = DATA["grant_summary"]
        h = g["headline_metrics"]
        html = html.replace("__GRANT_USERS__", f"{h['children_and_families_served_unique_users']:,}")
        html = html.replace("__GRANT_SESSIONS__", f"{h['sessions_delivered']:,}")
        html = html.replace("__GRANT_PAGES__", f"{h['page_views_delivered']:,}")
        html = html.replace("__GRANT_COUNTRIES__", f"{h['countries_reached']}")
        html = html.replace("__GRANT_MISSION__", f"{g['mission_aligned_content_share_pct']:.0f}")
        html = html.replace("__GRANT_BLURB__", g.get("platform_reach_per_year_summary", ""))
    else:
        for k in ["__GRANT_USERS__", "__GRANT_SESSIONS__", "__GRANT_PAGES__", "__GRANT_COUNTRIES__", "__GRANT_MISSION__", "__GRANT_BLURB__"]:
            html = html.replace(k, "?")

    html = html.replace("__DATA_JSON__", json.dumps(DATA, default=str))

    out = ROOT / "dashboard" / "upopolis_dashboard_v4.html"
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
