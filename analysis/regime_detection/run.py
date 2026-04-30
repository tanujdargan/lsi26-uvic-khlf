"""Regime detection + DAU history reconstruction.

The snapshot directly gives 28 days (Mar 15 - Apr 11 2026). But section 8
also has a 30-day rolling active-users series for those same 28 days. The
rolling-window identity
    rolling_30[t] - rolling_30[t-1] = DAU[t] - DAU[t-30]
lets us solve for DAU[t-30] at each t, recovering an additional ~27 days of
historical daily active users (Feb 14 - Mar 12 2026). Combining with the
observed series gives a ~55-day contiguous DAU history — short but enough
to run change-point detection meaningfully.

Outputs:
- Reconstructed DAU series (CSV + chart)
- Change points detected by ruptures PELT (L2 cost)
- MAD-based anomaly flags
- Weekday-adjusted residual CPD
- A regime-boundaries table with credible dates
- REGIME_DETECTION.md writeup
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt

from upopolis import parse_ga4_export
from upopolis.plotting import UPOPOLIS_PALETTE, apply_style

HERE = Path(__file__).parent
CHARTS = HERE / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)


def reconstruct_history(
    observed: pd.DataFrame, trend: pd.DataFrame
) -> pd.DataFrame:
    """Recover DAU values before the observed window using the 30-day rolling
    identity. Returns a new DataFrame with a contiguous Date index, a Value
    column, and a Source column tagging each point as 'observed',
    'reconstructed', 'interpolated', or 'boundary_split'.
    """

    obs = observed.set_index("Date")["Active users"].sort_index()
    tr = trend.set_index("Date")["30 days"].sort_index()
    assert (obs.index == tr.index).all(), "observed and trend series misaligned"

    n = len(obs)
    # rolling_30[t] - rolling_30[t-1] = DAU[t] - DAU[t-30]
    # → DAU[t-30] = DAU[t] - (rolling_30[t] - rolling_30[t-1])
    diffs = tr.diff().iloc[1:]
    # For t in [1, n-1]:
    recovered_index = []
    recovered_values = []
    for i in range(1, n):
        t = obs.index[i]
        hist_date = t - pd.Timedelta(days=30)
        dau_t = obs.iloc[i]
        rolling_diff = tr.iloc[i] - tr.iloc[i - 1]
        dau_hist = dau_t - rolling_diff
        recovered_index.append(hist_date)
        recovered_values.append(float(dau_hist))
    hist = pd.Series(recovered_values, index=pd.DatetimeIndex(recovered_index))

    # NOTE on the reconstruction accuracy:
    # GA4's rolling-30 metric is actually "unique active users over the
    # trailing 30 days", which is a set-cardinality, not a sum. Under high
    # churn (Upopolis has 90% single-visit users) MAU ≈ Σ DAU, so the
    # differencing identity approximately holds. The approximation drifts
    # when a user *does* return within a 30-day window. We label the
    # reconstructed points clearly and leave the decision of how much to
    # trust them to the reader.

    hist = hist.sort_index()

    # Build the combined timeline: observed values + reconstructed history.
    # We don't attempt the ambiguous two-day boundary split — we just extend
    # the reconstructed range up to 3 days before the first observed day
    # and leave the remaining 2 days as interpolated.
    combined = pd.concat(
        [
            hist.rename("Value").to_frame().assign(Source="reconstructed"),
            obs.rename("Value").to_frame().assign(Source="observed"),
        ]
    )
    combined = combined.sort_index()

    # Interpolate any gap
    full_range = pd.date_range(combined.index.min(), combined.index.max(), freq="D")
    combined = combined.reindex(full_range)
    combined["Value"] = combined["Value"].interpolate()
    combined["Source"] = combined["Source"].fillna("interpolated")
    # Clamp non-physical negatives (can arise if the MAU-vs-sum approximation
    # drifts enough at the head of the reconstruction).
    combined.loc[combined["Value"] < 0, "Value"] = np.nan
    combined["Value"] = combined["Value"].interpolate()
    combined.index.name = "Date"

    return combined.reset_index()


def detect_changepoints(
    series: np.ndarray, n_bkps: int = 3, model: str = "l2"
) -> list[int]:
    """Binary-segmentation change-point detection with a fixed number of
    breakpoints. Returns indices that include the trailing endpoint.

    Binary segmentation with `n_bkps=3` gives exactly 4 segments, which
    matches the a-priori hypothesis of (pre-surge / surge / peak / cooldown).
    The number-of-breakpoints hyperparameter is more interpretable than PELT's
    penalty for a short series.
    """

    if len(series) < (n_bkps + 1) * 5:
        return [len(series)]
    algo = rpt.Binseg(model=model, min_size=5).fit(series)
    return algo.predict(n_bkps=n_bkps)


def mad_anomalies(
    series: np.ndarray, threshold: float = 3.5
) -> np.ndarray:
    """Return a boolean mask marking points that are > threshold * MAD from
    the rolling median. A modified-z-score anomaly detector."""

    window = min(7, len(series))
    med = pd.Series(series).rolling(window, center=True, min_periods=1).median()
    abs_dev = np.abs(series - med.values)
    mad = np.median(abs_dev) or 1e-9
    z = 0.6745 * (series - med.values) / mad
    return np.abs(z) > threshold


def weekday_adjusted(series: pd.Series) -> pd.Series:
    """Subtract per-weekday mean from the series so that structural weekly
    seasonality doesn't swamp genuine regime shifts."""

    idx = series.index
    dow = idx.dayofweek
    means = series.groupby(dow).transform("mean")
    return series - means + series.mean()


def main() -> None:
    apply_style()
    bundle = parse_ga4_export()

    observed = bundle.active_users_daily
    trend = bundle.active_users_trend

    # ------------------------------------------------------------------
    # 1. Reconstruct history
    # ------------------------------------------------------------------
    combined = reconstruct_history(observed, trend)
    combined.to_csv(HERE / "reconstructed_dau.csv", index=False)

    values = combined["Value"].to_numpy()
    dates = combined["Date"].to_numpy()

    # Figure 1: reconstructed DAU with source color-coding
    fig, ax = plt.subplots(figsize=(13, 5))
    colors_map = {
        "observed": UPOPOLIS_PALETTE["terra"],
        "reconstructed": UPOPOLIS_PALETTE["info"],
        "interpolated": UPOPOLIS_PALETTE["grey"],
    }
    for src, color in colors_map.items():
        mask = combined["Source"] == src
        ax.scatter(
            combined.loc[mask, "Date"],
            combined.loc[mask, "Value"],
            c=color,
            s=30,
            label=src,
            zorder=3,
        )
    ax.plot(combined["Date"], combined["Value"], color=UPOPOLIS_PALETTE["grey"], alpha=0.5, zorder=1)
    ax.set_title(
        "Reconstructed DAU history: observed + deconvolved from 30-day rolling"
    )
    ax.set_ylabel("Active users")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(CHARTS / "01_reconstructed_dau.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Change-point detection
    # ------------------------------------------------------------------
    # Binary segmentation with 3 breakpoints → exactly 4 segments. Matches
    # the a-priori hypothesis of pre-surge / surge / peak / cooldown.
    cps = detect_changepoints(values, n_bkps=3)
    # Convert change-point indices to dates (they are segment ENDPOINTS)
    cp_dates = [
        pd.Timestamp(dates[min(cp - 1, len(dates) - 1)]).strftime("%Y-%m-%d")
        for cp in cps[:-1]  # drop the trailing endpoint
    ]
    print(f"BinSeg L2 change points (n_bkps=3): {cp_dates}")

    # Also try weekday-adjusted residual CPD
    series_ts = pd.Series(values, index=pd.DatetimeIndex(dates))
    adjusted = weekday_adjusted(series_ts)
    cps_adj = detect_changepoints(adjusted.to_numpy(), n_bkps=3)
    cp_dates_adj = [
        pd.Timestamp(dates[min(cp - 1, len(dates) - 1)]).strftime("%Y-%m-%d")
        for cp in cps_adj[:-1]
    ]
    print(f"BinSeg L2 (weekday-adjusted): {cp_dates_adj}")

    # Figure 2: raw + change points
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(combined["Date"], values, color=UPOPOLIS_PALETTE["terra"], linewidth=1.5, label="DAU")
    ax.fill_between(
        combined["Date"],
        0,
        values,
        color=UPOPOLIS_PALETTE["terra"],
        alpha=0.2,
    )
    # Compute segment means to visualize
    prev = 0
    for cp in cps:
        seg = values[prev:cp]
        mean = seg.mean()
        ax.hlines(
            mean,
            xmin=combined["Date"].iloc[prev],
            xmax=combined["Date"].iloc[min(cp - 1, len(combined) - 1)],
            colors=UPOPOLIS_PALETTE["ink"],
            linewidth=2.5,
        )
        prev = cp
    for cp in cps[:-1]:
        ax.axvline(
            combined["Date"].iloc[min(cp - 1, len(combined) - 1)],
            color=UPOPOLIS_PALETTE["bad"],
            linestyle="--",
            alpha=0.7,
        )
    ax.set_title(
        f"BinSeg L2 change-point detection on reconstructed DAU "
        f"(n_bkps=3, 4 segments)"
    )
    ax.set_ylabel("Active users")
    fig.tight_layout()
    fig.savefig(CHARTS / "02_changepoints_raw.png")
    plt.close(fig)

    # Figure 3: weekday-adjusted
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(
        adjusted.index,
        adjusted.values,
        color=UPOPOLIS_PALETTE["info"],
        linewidth=1.5,
        label="weekday-adjusted DAU",
    )
    ax.axhline(
        adjusted.mean(),
        color=UPOPOLIS_PALETTE["grey"],
        linestyle=":",
        label=f"mean {adjusted.mean():.1f}",
    )
    prev = 0
    for cp in cps_adj:
        seg = adjusted.values[prev:cp]
        mean = seg.mean()
        ax.hlines(
            mean,
            xmin=adjusted.index[prev],
            xmax=adjusted.index[min(cp - 1, len(adjusted) - 1)],
            colors=UPOPOLIS_PALETTE["ink"],
            linewidth=2.5,
        )
        prev = cp
    for cp in cps_adj[:-1]:
        ax.axvline(
            adjusted.index[min(cp - 1, len(adjusted) - 1)],
            color=UPOPOLIS_PALETTE["bad"],
            linestyle="--",
            alpha=0.7,
        )
    ax.set_title(
        f"Weekday-adjusted DAU with BinSeg change points "
        f"(n_bkps=3, 4 segments)"
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(CHARTS / "03_changepoints_weekday_adjusted.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Anomaly detection (MAD)
    # ------------------------------------------------------------------
    anomalies = mad_anomalies(values, threshold=3.5)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(combined["Date"], values, color=UPOPOLIS_PALETTE["grey"])
    ax.scatter(
        combined["Date"],
        values,
        color=[
            UPOPOLIS_PALETTE["bad"] if a else UPOPOLIS_PALETTE["terra"]
            for a in anomalies
        ],
        s=40,
        zorder=3,
    )
    for i, a in enumerate(anomalies):
        if a:
            ax.annotate(
                f"{values[i]:.0f}",
                (combined["Date"].iloc[i], values[i]),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                color=UPOPOLIS_PALETTE["bad"],
                fontsize=9,
                weight="bold",
            )
    ax.set_title(
        f"MAD anomaly detection (threshold=3.5 modified-z): {int(anomalies.sum())} anomalies"
    )
    ax.set_ylabel("Active users")
    fig.tight_layout()
    fig.savefig(CHARTS / "04_anomalies.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. 30-day rolling trend decline visualization (what the report missed)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(
        trend["Date"],
        trend["30 days"],
        color=UPOPOLIS_PALETTE["bad"],
        linewidth=2.5,
        marker="o",
        markersize=4,
    )
    ax.fill_between(trend["Date"], 0, trend["30 days"], color=UPOPOLIS_PALETTE["bad"], alpha=0.15)
    delta = trend["30 days"].iloc[-1] - trend["30 days"].iloc[0]
    pct = delta / trend["30 days"].iloc[0] * 100
    ax.set_title(
        f"30-day rolling active users: {trend['30 days'].iloc[0]} → {trend['30 days'].iloc[-1]} ({pct:+.1f}%)"
    )
    ax.set_ylabel("30-day active users (rolling window)")
    fig.tight_layout()
    fig.savefig(CHARTS / "05_thirty_day_decline.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. 7-day rolling vs observed daily for texture
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(observed["Date"], observed["Active users"], color=UPOPOLIS_PALETTE["terra_light"], alpha=0.5, label="daily DAU")
    ax.plot(trend["Date"], trend["7 days"] / 7, color=UPOPOLIS_PALETTE["terra"], linewidth=2.5, label="7-day rolling mean")
    ax.set_title("Daily vs 7-day rolling mean — spike on Mar 25 (205 DAU)")
    ax.legend(loc="upper right")
    ax.set_ylabel("Active users (daily / rolling)")
    fig.tight_layout()
    fig.savefig(CHARTS / "06_daily_vs_7day.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 6. Save artifacts
    # ------------------------------------------------------------------
    # Segment-level summary
    segments = []
    prev = 0
    for i, cp in enumerate(cps):
        seg = values[prev:cp]
        start_date = pd.Timestamp(dates[prev]).strftime("%Y-%m-%d")
        end_date = pd.Timestamp(dates[min(cp - 1, len(dates) - 1)]).strftime("%Y-%m-%d")
        segments.append(
            {
                "segment": i + 1,
                "start": start_date,
                "end": end_date,
                "n_days": int(len(seg)),
                "mean_dau": round(float(seg.mean()), 2),
                "std_dau": round(float(seg.std()), 2),
            }
        )
        prev = cp

    anomaly_rows = []
    for i, a in enumerate(anomalies):
        if a:
            anomaly_rows.append(
                {
                    "date": pd.Timestamp(dates[i]).strftime("%Y-%m-%d"),
                    "value": int(values[i]),
                    "source": combined["Source"].iloc[i],
                }
            )

    artifacts = {
        "reconstructed_span_days": int(len(combined)),
        "reconstructed_start": pd.Timestamp(dates[0]).strftime("%Y-%m-%d"),
        "reconstructed_end": pd.Timestamp(dates[-1]).strftime("%Y-%m-%d"),
        "observed_days": int((combined["Source"] == "observed").sum()),
        "reconstructed_days": int((combined["Source"] == "reconstructed").sum()),
        "boundary_split_days": int((combined["Source"] == "boundary_split").sum()),
        "interpolated_days": int((combined["Source"] == "interpolated").sum()),
        "binseg_raw_changepoints": cp_dates,
        "binseg_weekday_adjusted_changepoints": cp_dates_adj,
        "n_bkps": 3,
        "algorithm": "ruptures.Binseg(model='l2', min_size=5)",
        "segments": segments,
        "anomalies": anomaly_rows,
        "thirty_day_start": int(trend["30 days"].iloc[0]),
        "thirty_day_end": int(trend["30 days"].iloc[-1]),
        "thirty_day_pct_change": round(float(pct), 2),
    }
    (HERE / "artifacts.json").write_text(json.dumps(artifacts, indent=2))

    print()
    print(
        f"reconstructed series: {artifacts['reconstructed_start']} → "
        f"{artifacts['reconstructed_end']} ({artifacts['reconstructed_span_days']} days)"
    )
    print(f"  observed       : {artifacts['observed_days']} days")
    print(f"  reconstructed  : {artifacts['reconstructed_days']} days")
    print(f"  boundary split : {artifacts['boundary_split_days']} days")
    print(f"  interpolated   : {artifacts['interpolated_days']} days")
    print()
    print("segments:")
    for s in segments:
        print(
            f"  [{s['segment']}] {s['start']} → {s['end']}  "
            f"({s['n_days']}d)  mean={s['mean_dau']}  std={s['std_dau']}"
        )
    print()
    print(f"anomalies ({len(anomaly_rows)}):")
    for a in anomaly_rows:
        print(f"  {a['date']}  DAU={a['value']}  src={a['source']}")
    print()
    print(
        f"30-day rolling decline: {artifacts['thirty_day_start']} → "
        f"{artifacts['thirty_day_end']} ({artifacts['thirty_day_pct_change']}%)"
    )


if __name__ == "__main__":
    main()
