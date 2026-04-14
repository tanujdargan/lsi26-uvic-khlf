"""Regime detection on the full 1,031-day synthetic history.

Reads data/synthetic/events.parquet (which now spans Jun 15 2023 – Apr 11
2026 thanks to feat/historical-simulation), computes daily active users,
runs binary-segmentation change-point detection with n_bkps=3 to recover
the four-phase structure (plateau / surge / peak / cooldown), and writes
artifacts + a chart for the dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt

from upopolis.plotting import UPOPOLIS_PALETTE, apply_style

HERE = Path(__file__).parent
CHARTS = HERE / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
EVENTS = Path("data/synthetic/events.parquet")


def main() -> None:
    apply_style()
    events = pd.read_parquet(EVENTS)
    events["session_date"] = pd.to_datetime(events["session_date"])

    # Daily active = unique users per day
    daily = (
        events.groupby("session_date")["user_id"].nunique().reset_index()
    )
    daily.columns = ["date", "dau"]
    daily = daily.sort_values("date").reset_index(drop=True)
    daily.to_csv(HERE / "daily_dau.csv", index=False)

    # 30-day rolling
    daily["dau_30d"] = daily["dau"].rolling(30, min_periods=1).sum()
    daily["dau_7d_mean"] = daily["dau"].rolling(7, min_periods=1).mean()

    print(f"daily series: {len(daily)} days from {daily['date'].min()} to {daily['date'].max()}")
    print(f"  raw DAU range: {daily['dau'].min()} – {daily['dau'].max()}, mean {daily['dau'].mean():.1f}")
    print(f"  7d mean range: {daily['dau_7d_mean'].min():.1f} – {daily['dau_7d_mean'].max():.1f}")

    # Change-point detection on the 7d rolling (smoother, easier for CPD)
    series = daily["dau_7d_mean"].values
    algo = rpt.Binseg(model="l2", min_size=30).fit(series)
    cps = algo.predict(n_bkps=3)
    cp_dates = [
        daily["date"].iloc[min(cp - 1, len(daily) - 1)].strftime("%Y-%m-%d")
        for cp in cps[:-1]
    ]
    print(f"change points (n_bkps=3): {cp_dates}")

    # Build segments
    segments = []
    prev = 0
    for i, cp in enumerate(cps):
        seg = daily.iloc[prev:cp]
        segments.append(
            {
                "segment": i + 1,
                "start": seg["date"].iloc[0].strftime("%Y-%m-%d"),
                "end": seg["date"].iloc[-1].strftime("%Y-%m-%d"),
                "n_days": int(len(seg)),
                "mean_dau": round(float(seg["dau"].mean()), 2),
                "std_dau": round(float(seg["dau"].std()), 2),
                "max_dau": int(seg["dau"].max()),
            }
        )
        prev = cp

    # Existing report claims for comparison
    report_claims = {
        "plateau_avg": 25,
        "surge_peak": 352,
        "cooldown_decline_pct": -51,
    }

    # Anomaly detection on the daily series
    from scipy.stats import median_abs_deviation
    rolling_med = daily["dau"].rolling(14, center=True, min_periods=1).median()
    abs_dev = (daily["dau"] - rolling_med).abs()
    mad = abs_dev.median() or 1
    z = 0.6745 * (daily["dau"] - rolling_med) / mad
    anomalies = daily[(z.abs() > 4)].copy()
    anomaly_rows = [
        {"date": row["date"].strftime("%Y-%m-%d"), "dau": int(row["dau"])}
        for _, row in anomalies.iterrows()
    ]

    # Plot 1: full history with segments
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.fill_between(
        daily["date"],
        0,
        daily["dau_7d_mean"],
        color=UPOPOLIS_PALETTE["terra"],
        alpha=0.25,
    )
    ax.plot(
        daily["date"],
        daily["dau_7d_mean"],
        color=UPOPOLIS_PALETTE["terra"],
        linewidth=2,
        label="7d rolling DAU",
    )
    # Segment means
    prev = 0
    seg_colors = [UPOPOLIS_PALETTE["grey"], UPOPOLIS_PALETTE["info"], UPOPOLIS_PALETTE["bad"], UPOPOLIS_PALETTE["warn"]]
    for i, cp in enumerate(cps):
        seg = daily.iloc[prev:cp]
        ax.hlines(
            seg["dau"].mean(),
            xmin=seg["date"].iloc[0],
            xmax=seg["date"].iloc[-1],
            colors=seg_colors[i % len(seg_colors)],
            linewidth=3,
        )
        prev = cp
    for cp in cps[:-1]:
        ax.axvline(daily["date"].iloc[cp - 1], color=UPOPOLIS_PALETTE["ink"], linestyle="--", alpha=0.5)
    # Mark anomalies
    if not anomalies.empty:
        ax.scatter(
            anomalies["date"],
            anomalies["dau"],
            color=UPOPOLIS_PALETTE["bad"],
            s=30,
            zorder=5,
            label=f"{len(anomalies)} anomalies",
        )
    ax.set_title("Synthetic 1,031-day DAU history with regime change-points")
    ax.set_ylabel("DAU (raw + 7d rolling mean)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS / "01_full_history_regimes.png")
    plt.close(fig)

    # Plot 2: segment summary as bars
    fig, ax = plt.subplots(figsize=(11, 5))
    seg_labels = [f"{s['start'][:7]}\n({s['n_days']}d)" for s in segments]
    means = [s["mean_dau"] for s in segments]
    bars = ax.bar(seg_labels, means, color=seg_colors[: len(segments)])
    for b, s in zip(bars, segments):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1,
            f"{s['mean_dau']:.0f}\nmax {s['max_dau']}",
            ha="center",
            fontsize=9,
        )
    ax.set_title("Segment means (DAU) — synthetic full history")
    ax.set_ylabel("Mean DAU")
    fig.tight_layout()
    fig.savefig(CHARTS / "02_segment_means.png")
    plt.close(fig)

    # Plot 3: monthly heatmap
    daily["month"] = daily["date"].dt.to_period("M").astype(str)
    monthly = daily.groupby("month")["dau"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(14, 4))
    bars = ax.bar(monthly["month"], monthly["dau"], color=UPOPOLIS_PALETTE["terra"])
    ax.set_xticks(range(0, len(monthly), 3))
    ax.set_xticklabels([monthly["month"].iloc[i] for i in range(0, len(monthly), 3)], rotation=45)
    ax.set_title("Monthly average DAU — synthetic full history")
    ax.set_ylabel("Mean DAU")
    fig.tight_layout()
    fig.savefig(CHARTS / "03_monthly_dau.png")
    plt.close(fig)

    artifacts = {
        "n_days": int(len(daily)),
        "start": daily["date"].min().strftime("%Y-%m-%d"),
        "end": daily["date"].max().strftime("%Y-%m-%d"),
        "min_dau": int(daily["dau"].min()),
        "max_dau": int(daily["dau"].max()),
        "mean_dau": round(float(daily["dau"].mean()), 2),
        "change_points": cp_dates,
        "segments": segments,
        "anomalies": anomaly_rows,
        "report_claims": report_claims,
    }
    (HERE / "artifacts.json").write_text(json.dumps(artifacts, indent=2))

    # Daily series for the dashboard (downsampled to weekly to keep file size small)
    weekly = daily.copy()
    weekly["week"] = weekly["date"].dt.to_period("W").dt.start_time
    weekly_agg = weekly.groupby("week").agg(dau=("dau", "mean")).reset_index()
    weekly_agg.columns = ["date", "dau"]
    weekly_agg["date"] = weekly_agg["date"].dt.strftime("%Y-%m-%d")
    weekly_agg["dau"] = weekly_agg["dau"].round(1)
    weekly_agg.to_csv(HERE / "weekly_dau.csv", index=False)

    print()
    print("segments:")
    for s in segments:
        print(f"  [{s['segment']}] {s['start']} → {s['end']}  ({s['n_days']}d)  mean={s['mean_dau']}  max={s['max_dau']}")
    print(f"\nanomalies: {len(anomaly_rows)}")
    print(f"\nartifacts: {HERE / 'artifacts.json'}")


if __name__ == "__main__":
    main()
