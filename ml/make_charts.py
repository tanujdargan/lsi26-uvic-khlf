"""Generate all ML charts for the dashboard and the NGO report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style
from .features import load_daily_frame

ARTIFACTS = Path("ml/artifacts")
CHARTS = ARTIFACTS / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)


def chart_model_scorecard() -> None:
    metrics = json.loads((ARTIFACTS / "forecast_metrics.json").read_text())
    models = metrics["models"]
    labels = list(models.keys())
    mae = [m["mae"] for m in models.values()]
    rmse = [m["rmse"] for m in models.values()]
    mape = [m["mape_pct"] for m in models.values()]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, data, title in zip(
        axes, [mae, rmse, mape], ["MAE (lower = better)", "RMSE (lower = better)", "MAPE % (lower = better)"]
    ):
        colors = [
            UPOPOLIS_PALETTE["good"] if i == np.argmin(data)
            else UPOPOLIS_PALETTE["terra"]
            for i in range(len(data))
        ]
        ax.barh(labels[::-1], data[::-1], color=colors[::-1])
        ax.set_title(title, fontsize=11)
        for i, v in enumerate(data[::-1]):
            ax.text(v + max(data) * 0.02, i, f"{v:.1f}", va="center", fontsize=9)
    fig.suptitle("6 forecasting models compared on last 30 real days", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS / "01_model_scorecard.png")
    plt.close(fig)


def chart_predictions_vs_actual() -> None:
    df = pd.read_csv(ARTIFACTS / "forecast_predictions.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(df["date"], df["actual"], color=UPOPOLIS_PALETTE["ink"], linewidth=2.5, label="Actual", marker="o", markersize=4)
    ax.plot(df["date"], df["ridge"], color=UPOPOLIS_PALETTE["terra"], linewidth=2, label="Ridge", linestyle="--")
    ax.plot(df["date"], df["holt_winters"], color=UPOPOLIS_PALETTE["info"], linewidth=2, label="Holt-Winters", linestyle="--")
    ax.plot(df["date"], df["persistence"], color=UPOPOLIS_PALETTE["warn"], linewidth=2, label="Persistence", linestyle=":")
    ax.set_title("30-day test: model predictions vs actual DAU")
    ax.set_ylabel("Daily Active Users")
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "02_predictions_vs_actual.png")
    plt.close(fig)


def chart_90day_forecast() -> None:
    hw = pd.read_csv(ARTIFACTS / "forecast_hw_90d.csv", parse_dates=["date"])
    hist = load_daily_frame().tail(120)

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(hist["Date"], hist["dau"], color=UPOPOLIS_PALETTE["ink"], linewidth=2, label="History (last 120 days)")
    ax.fill_between(hw["date"], hw["lo95"], hw["hi95"], color=UPOPOLIS_PALETTE["terra_light"], alpha=0.35, label="95% interval")
    ax.fill_between(hw["date"], hw["lo80"], hw["hi80"], color=UPOPOLIS_PALETTE["terra"], alpha=0.35, label="80% interval")
    ax.plot(hw["date"], hw["point"], color=UPOPOLIS_PALETTE["terra"], linewidth=2.5, label="Forecast (point)")
    ax.axvline(hist["Date"].max(), color=UPOPOLIS_PALETTE["grey"], linestyle="--", alpha=0.7)
    ax.text(
        hist["Date"].max(), ax.get_ylim()[1] * 0.9, "  history | forecast →",
        color=UPOPOLIS_PALETTE["grey"], fontsize=9,
    )
    ax.set_title("90-day DAU forecast (Holt-Winters with simulation intervals)")
    ax.set_ylabel("Daily Active Users")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "03_90day_forecast.png")
    plt.close(fig)


def chart_anomalies() -> None:
    df = load_daily_frame()
    anomalies = pd.read_csv(ARTIFACTS / "anomalies.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(df["Date"], df["dau"], color=UPOPOLIS_PALETTE["grey"], linewidth=1, alpha=0.7)
    ax.fill_between(df["Date"], 0, df["dau"], color=UPOPOLIS_PALETTE["grey"], alpha=0.2)
    # Plot anomalies as red dots sized by how extreme
    sizes = (
        (anomalies["score"].max() - anomalies["score"]) /
        max(anomalies["score"].max() - anomalies["score"].min(), 1e-6)
    ) * 120 + 30
    ax.scatter(
        anomalies["date"], anomalies["dau"],
        c=UPOPOLIS_PALETTE["bad"], s=sizes, zorder=5, alpha=0.85,
        label=f"{len(anomalies)} anomalies",
    )
    # Annotate the top 5 most extreme
    top5 = anomalies.nsmallest(5, "score")
    for _, r in top5.iterrows():
        ax.annotate(
            f"{r['dau']:.0f}",
            (r["date"], r["dau"]),
            xytext=(0, 12), textcoords="offset points",
            ha="center", fontsize=9, color=UPOPOLIS_PALETTE["bad"], weight="bold",
        )
    ax.set_title(f"Anomaly detection across {len(df)} days — top spikes labeled")
    ax.set_ylabel("Daily Active Users")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "04_anomalies.png")
    plt.close(fig)


def chart_content_clusters() -> None:
    summary = json.loads((ARTIFACTS / "content_summary.json").read_text())
    clusters = summary["clusters"]

    fig, ax = plt.subplots(figsize=(13, 6))
    labels = [f"[{c['cluster_id']}] {c['name'][:40]}" for c in clusters]
    views = [c["total_views"] for c in clusters]
    n_pages = [c["n_pages"] for c in clusters]
    colors = [
        UPOPOLIS_PALETTE["terra"] if "crew" in c["name"].lower() or "équipe" in c["name"].lower()
        else UPOPOLIS_PALETTE["info"] if "upal" in c["name"].lower() or "groups" in c["name"].lower()
        else UPOPOLIS_PALETTE["grey"]
        for c in clusters
    ]
    ax.barh(labels[::-1], views[::-1], color=colors[::-1])
    for i, (v, n) in enumerate(zip(views[::-1], n_pages[::-1])):
        ax.text(v + max(views) * 0.01, i, f"{v:,} ({n} pages)", va="center", fontsize=9)
    ax.set_title(f"Content clusters (k=13 chosen by silhouette) — {summary['n_pages_clean']:,} pages")
    ax.set_xlabel("Total views")
    fig.tight_layout()
    fig.savefig(CHARTS / "05_content_clusters.png")
    plt.close(fig)


def chart_retention_curves() -> None:
    summary = json.loads((ARTIFACTS / "retention_summary.json").read_text())
    curves = summary["per_cohort_curves"]
    median_fit = summary["average_fit_median"]
    avg_curve = summary["average_curve_12_weeks"]

    fig, ax = plt.subplots(figsize=(13, 5))
    cmap = plt.cm.OrRd(np.linspace(0.4, 0.85, len(curves)))
    for i, c in enumerate(curves):
        weeks_obs = list(range(len(c["observed_pct"])))
        ax.scatter(weeks_obs, c["observed_pct"], color=cmap[i], s=40, zorder=5)
        ax.plot(c["weeks"], c["predicted_retention_pct"], color=cmap[i], alpha=0.6, linewidth=1.5, label=c["cohort"])

    # Overlay average curve
    avg_x = [p["week"] for p in avg_curve]
    avg_y = [p["retention_pct"] for p in avg_curve]
    ax.plot(avg_x, avg_y, color=UPOPOLIS_PALETTE["ink"], linewidth=3, label="Average fit (median)")

    ax.set_title("Cohort retention curves — fitted R(w) = A·exp(-w/τ) + B")
    ax.set_xlabel("Week since cohort start")
    ax.set_ylabel("% of Week 0 still active")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 110)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS / "06_retention_curves.png")
    plt.close(fig)


def chart_full_history() -> None:
    """Plot the full 1,048-day DAU history for context."""

    df = load_daily_frame()
    rolling7 = df["dau"].rolling(7, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.fill_between(df["Date"], 0, df["dau"], color=UPOPOLIS_PALETTE["terra_light"], alpha=0.5)
    ax.plot(df["Date"], rolling7, color=UPOPOLIS_PALETTE["terra"], linewidth=2, label="7-day rolling mean")
    # Mark the peak
    peak_idx = df["dau"].idxmax()
    peak_date = df["Date"].iloc[peak_idx]
    peak_val = df["dau"].iloc[peak_idx]
    ax.scatter([peak_date], [peak_val], color=UPOPOLIS_PALETTE["bad"], s=80, zorder=5)
    ax.annotate(
        f"peak {peak_val:.0f}\n{peak_date.strftime('%Y-%m-%d')}",
        (peak_date, peak_val),
        xytext=(-40, 15), textcoords="offset points",
        color=UPOPOLIS_PALETTE["bad"], fontsize=10, weight="bold",
    )
    ax.set_title(f"Full DAU history ({len(df)} days, {df['Date'].min().date()} → {df['Date'].max().date()})")
    ax.set_ylabel("Daily Active Users")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / "00_full_history.png")
    plt.close(fig)


def main() -> None:
    apply_style()
    print("generating ML charts...")
    chart_full_history()
    print("  00 full history")
    chart_model_scorecard()
    print("  01 model scorecard")
    chart_predictions_vs_actual()
    print("  02 predictions vs actual")
    chart_90day_forecast()
    print("  03 90-day forecast")
    chart_anomalies()
    print("  04 anomalies")
    chart_content_clusters()
    print("  05 content clusters")
    chart_retention_curves()
    print("  06 retention curves")
    print(f"all charts -> {CHARTS}/")


if __name__ == "__main__":
    main()
