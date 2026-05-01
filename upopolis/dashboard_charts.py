"""Plotly figure builders shared across dashboard pages.

Each builder returns a `plotly.graph_objects.Figure` already styled with the
project palette and `style_axes` defaults. Pages call these and `st.plotly_chart`
to render — no chart construction logic should live in page files.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .dashboard_ui import PALETTE, PLOTLY_TEMPLATE, VIEW_COLORS


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

def style_axes(fig: go.Figure, *, height: int = 420, legend_top: bool = True,
               margin_t: int = 60) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=10, r=10, t=margin_t, b=10),
        font=dict(family="Inter, system-ui, -apple-system, sans-serif",
                  size=12, color="#3a3530"),
        title=dict(font=dict(size=15, color="white"),
                   x=0.0, xanchor="left"),
        hoverlabel=dict(bgcolor="white", font_size=12, font_color="black"),
    )
    if legend_top:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom",
                                      y=1.01, xanchor="right", x=1))
    fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.05)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.05)")
    return fig


# ---------------------------------------------------------------------------
# Time-series charts
# ---------------------------------------------------------------------------

def daily_visitors_chart(df: pd.DataFrame, *, smoothing: int = 7,
                         active_col: str = "Active users",
                         new_col: str = "New users",
                         title: str = "Daily Active vs New Users") -> go.Figure:
    """Active (filled) + smoothed trend line + new users."""
    fig = go.Figure()
    if active_col in df.columns:
        smoothed = df[active_col].rolling(smoothing, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=df["Date"], y=df[active_col], name="Active users",
            mode="lines",
            line=dict(color=PALETTE["active"], width=1),
            fill="tozeroy", fillcolor="rgba(196, 87, 42, 0.18)",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Active: %{y:,}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=df["Date"], y=smoothed,
            name=f"Active — {smoothing}-day mean",
            mode="lines",
            line=dict(color=PALETTE["active_dark"], width=2.4),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Smoothed: %{y:,.0f}<extra></extra>",
        ))
    if new_col in df.columns:
        fig.add_trace(go.Scatter(
            x=df["Date"], y=df[new_col], name="New users",
            mode="lines",
            line=dict(color=PALETTE["new"], width=1.3),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>New: %{y:,}<extra></extra>",
        ))
    if active_col in df.columns and df[active_col].sum():
        fig.add_hline(
            y=float(df[active_col].mean()), line_dash="dash",
            line_color=PALETTE["muted"],
            annotation_text=f"Avg ({df[active_col].mean():.1f})",
            annotation_position="top right",
        )
    fig.update_layout(title=title, xaxis_title=None,
                      yaxis_title="Users per day", hovermode="x unified")
    return style_axes(fig, height=460)


def monthly_chart(monthly: pd.DataFrame, *,
                  title: str = "Monthly Active Users") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly["Date"], y=monthly["Active"],
        name="Monthly active (sum)",
        marker=dict(color=PALETTE["active"], opacity=0.78,
                    line=dict(color="white", width=0.5)),
        text=[f"{int(v):,}" for v in monthly["Active"]],
        textposition="outside",
        textfont=dict(color="black", size=11),
        hovertemplate="<b>%{x|%b %Y}</b><br>Active: %{y:,}<extra></extra>",
    ))
    if "Active_3m" in monthly.columns:
        fig.add_trace(go.Scatter(
            x=monthly["Date"], y=monthly["Active_3m"],
            name="3-month rolling avg",
            mode="lines+markers",
            line=dict(color=PALETTE["ink"], width=2.5),
            marker=dict(size=6),
            hovertemplate="<b>%{x|%b %Y}</b><br>3-mo avg: %{y:,.0f}<extra></extra>",
        ))
    fig.update_layout(title=title, xaxis_title=None,
                      yaxis_title="Monthly active users", hovermode="x unified")
    return style_axes(fig, height=420)


def weekday_bar_chart(weekday: pd.Series, *,
                      title: str = "Average active users by day of week"
                      ) -> go.Figure:
    if weekday.empty:
        return style_axes(go.Figure(), height=320)
    peak_idx = int(np.argmax(weekday.values))
    bar_colors = [PALETTE["active"]] * 5 + [PALETTE["muted"]] * 2
    bar_colors[peak_idx] = PALETTE["active_dark"]
    fig = go.Figure(go.Bar(
        x=weekday.index, y=weekday.values,
        marker=dict(color=bar_colors, line=dict(color="white", width=1)),
        text=[f"{v:.1f}" for v in weekday.values],
        textposition="outside",
        textfont=dict(color="black", size=11),
        hovertemplate="<b>%{x}</b><br>Avg: %{y:.1f}<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title=None,
                      yaxis_title="Avg active users", showlegend=False)
    return style_axes(fig, height=380, legend_top=False)


def trend_windows_chart(trend: pd.DataFrame, *,
                        title: str = "Trend Windows — 30d / 7d / 1d"
                        ) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if "30 days" in trend.columns:
        fig.add_trace(go.Scatter(
            x=trend["Date"], y=trend["30 days"], name="30-day active (MAU)",
            mode="lines",
            line=dict(color=PALETTE["muted"], width=2.6),
            fill="tozeroy", fillcolor="rgba(138, 131, 122, 0.12)",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>30-d: %{y:,}<extra></extra>",
        ), secondary_y=False)
    if "7 days" in trend.columns:
        fig.add_trace(go.Scatter(
            x=trend["Date"], y=trend["7 days"], name="7-day active",
            mode="lines",
            line=dict(color=PALETTE["new"], width=1.4, dash="dash"),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>7-d: %{y:,}<extra></extra>",
        ), secondary_y=True)
    if "1 day" in trend.columns:
        fig.add_trace(go.Scatter(
            x=trend["Date"], y=trend["1 day"], name="1-day active (DAU)",
            mode="lines",
            line=dict(color=PALETTE["active"], width=1, dash="dot"),
            opacity=0.85,
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>1-d: %{y:,}<extra></extra>",
        ), secondary_y=True)
    fig.update_layout(title=title, hovermode="x unified")
    fig.update_yaxes(title_text="30-day active users", secondary_y=False,
                     color=PALETTE["muted"])
    fig.update_yaxes(title_text="7-day / 1-day active users",
                     secondary_y=True, color=PALETTE["active"])
    return style_axes(fig, height=460)


def new_vs_returning_chart(daily: pd.DataFrame, *,
                           title: str = "New vs Returning — Daily (stacked)"
                           ) -> go.Figure:
    fig = go.Figure()
    if "Returning users" in daily.columns:
        fig.add_trace(go.Scatter(
            x=daily["Date"], y=daily["Returning users"], name="Returning",
            mode="lines",
            line=dict(width=0.5, color=PALETTE["returning"]),
            fillcolor="rgba(58, 109, 157, 0.55)",
            stackgroup="one",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Returning: %{y:,}<extra></extra>",
        ))
    if "New users" in daily.columns:
        fig.add_trace(go.Scatter(
            x=daily["Date"], y=daily["New users"], name="New",
            mode="lines",
            line=dict(width=0.5, color=PALETTE["active"]),
            fillcolor="rgba(196, 87, 42, 0.78)",
            stackgroup="one",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>New: %{y:,}<extra></extra>",
        ))
    if "Active users" in daily.columns:
        fig.add_trace(go.Scatter(
            x=daily["Date"], y=daily["Active users"], name="Total active",
            mode="lines",
            line=dict(color=PALETTE["ink"], width=1, dash="dash"),
            opacity=0.55,
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Total: %{y:,}<extra></extra>",
        ))
    fig.update_layout(title=title, xaxis_title=None,
                      yaxis_title="Users", hovermode="x unified")
    return style_axes(fig, height=460)


# ---------------------------------------------------------------------------
# Channels & geography
# ---------------------------------------------------------------------------

def channel_donut(df: pd.DataFrame, label_col: str, value_col: str,
                  *, title: str) -> go.Figure:
    palette = [PALETTE["active"], PALETTE["new"], PALETTE["suspicious"],
               PALETTE["muted"], PALETTE["soft"], PALETTE["ink"]]
    fig = go.Figure(go.Pie(
        labels=df[label_col], values=df[value_col],
        hole=0.55,
        marker=dict(colors=palette, line=dict(color="white", width=2)),
        textinfo="label+percent",
        textfont=dict(color="white", size=11),
        hovertemplate="<b>%{label}</b><br>%{value:,} (%{percent})<extra></extra>",
    ))
    fig.update_layout(title=title, showlegend=False)
    return style_axes(fig, height=420, legend_top=False)


def horizontal_bar(df: pd.DataFrame, value_col: str, label_col: str,
                   *, title: str, x_title: str = "",
                   color_above_median: bool = True) -> go.Figure:
    if df.empty:
        return style_axes(go.Figure(), height=320)
    sorted_df = df.sort_values(value_col, ascending=True)
    median = sorted_df[value_col].median()
    if color_above_median:
        bar_colors = [PALETTE["active"] if v > median else PALETTE["muted"]
                      for v in sorted_df[value_col]]
    else:
        bar_colors = PALETTE["active"]
    fig = go.Figure(go.Bar(
        x=sorted_df[value_col], y=sorted_df[label_col],
        orientation="h",
        marker=dict(color=bar_colors, line=dict(color="white", width=1)),
        text=[f"{int(v):,}" for v in sorted_df[value_col]],
        textposition="outside",
        textfont=dict(color="black", size=11),
        hovertemplate="<b>%{y}</b><br>%{x:,}<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=None,
                      showlegend=False)
    return style_axes(fig, height=max(320, 24 * len(sorted_df) + 90),
                      legend_top=False)


def country_choropleth(df: pd.DataFrame, *, country_col: str = "Country ID",
                       value_col: str = "Active users",
                       title: str = "Active users by country") -> go.Figure:
    if df.empty:
        return style_axes(go.Figure(), height=320)
    locationmode = ("ISO-3" if df[country_col].astype(str).str.len().max() == 3
                    else "country names")
    # ISO-2 codes (which our GA4 export uses) aren't natively understood — fall
    # back to country names by mapping a small set inline.
    use = df.copy()
    if df[country_col].astype(str).str.len().max() == 2:
        # leave as ISO-2; Plotly's "ISO-3" mode rejects them. We render a bar
        # chart instead in those cases by keeping the data but in a flat bar.
        fig = go.Figure(go.Bar(
            x=use[country_col], y=use[value_col],
            marker=dict(color=PALETTE["active"]),
            hovertemplate="<b>%{x}</b><br>Active: %{y:,}<extra></extra>",
        ))
        fig.update_layout(title=title + " (ISO-2 codes)",
                          xaxis_title="Country", yaxis_title="Active users")
        return style_axes(fig, height=380, legend_top=False)
    fig = go.Figure(go.Choropleth(
        locations=use[country_col], z=use[value_col],
        locationmode=locationmode,
        colorscale=[[0, PALETTE["soft"]], [0.5, PALETTE["suspicious"]],
                    [1, PALETTE["active_dark"]]],
        marker_line_color="white", marker_line_width=0.4,
        colorbar=dict(title="Active users", thickness=12, len=0.7),
        hovertemplate="<b>%{location}</b><br>Active: %{z:,}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        geo=dict(showframe=False, showcoastlines=True,
                 projection_type="natural earth"),
    )
    return style_axes(fig, height=420, legend_top=False)


# ---------------------------------------------------------------------------
# Retention
# ---------------------------------------------------------------------------

def retention_heatmap(ret: pd.DataFrame, *, percent: bool = False,
                      title: str = "Retention") -> go.Figure:
    if ret is None or ret.empty:
        return style_axes(go.Figure(), height=300)
    z = ret.values
    fig = px.imshow(
        z, x=ret.columns, y=[str(i) for i in ret.index],
        text_auto=".1f" if percent else ".0f",
        color_continuous_scale=("RdYlGn" if percent
                                else [[0, PALETTE["cream"]],
                                      [0.4, PALETTE["suspicious"]],
                                      [1, PALETTE["active_dark"]]]),
        aspect="auto",
        zmin=0, zmax=100 if percent else None,
    )
    fig.update_layout(title=title, xaxis_title=None, yaxis_title=None,
                      coloraxis_colorbar=dict(
                          title="% of W0" if percent else "Users",
                          thickness=10, len=0.7))
    return style_axes(fig, height=420, legend_top=False)


def retention_curve(curve: pd.Series, *,
                    title: str = "Average retention curve") -> go.Figure:
    if curve is None or curve.empty:
        return style_axes(go.Figure(), height=280)
    fig = go.Figure(go.Scatter(
        x=curve.index, y=curve.values,
        mode="lines+markers",
        line=dict(color=PALETTE["active"], width=3),
        marker=dict(size=10, color=PALETTE["active"],
                    line=dict(color="white", width=2)),
        fill="tozeroy", fillcolor="rgba(196, 87, 42, 0.12)",
        hovertemplate="<b>%{x}</b><br>%{y:.2f}%<extra></extra>",
    ))
    fig.update_layout(title=title, yaxis_title="% of Week 0 returning",
                      xaxis_title=None)
    return style_axes(fig, height=320, legend_top=False)


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------

def correlation_heatmap(corr: pd.DataFrame, *,
                        title: str = "Correlation matrix") -> go.Figure:
    if corr is None or corr.empty:
        return style_axes(go.Figure(), height=320)
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        text=np.round(corr.values, 2), texttemplate="%{text}",
        textfont=dict(size=12, color="black"),
        colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
        colorbar=dict(title="r", thickness=10, len=0.7),
        hovertemplate="<b>%{y}</b> ↔ <b>%{x}</b><br>r = %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title=None, yaxis_title=None)
    fig.update_xaxes(tickangle=-30)
    return style_axes(fig, height=460, legend_top=False)


# ---------------------------------------------------------------------------
# Bot suspicion / quality
# ---------------------------------------------------------------------------

def suspicion_score_distribution(quality: pd.DataFrame, *,
                                 title: str = "Distribution of bot-suspicion scores"
                                 ) -> go.Figure:
    if quality is None or "bot_suspicion_score" not in quality.columns:
        return style_axes(go.Figure(), height=320)
    fig = go.Figure(go.Histogram(
        x=quality["bot_suspicion_score"],
        nbinsx=20,
        marker=dict(color=PALETTE["suspicious"],
                    line=dict(color="white", width=0.5)),
        hovertemplate="Score %{x}<br>Days: %{y}<extra></extra>",
    ))
    fig.add_vline(x=0.6, line_dash="dash", line_color=PALETTE["bad"],
                  annotation_text="Bot-suspicious ≥ 0.6",
                  annotation_position="top right")
    fig.add_vline(x=0.3, line_dash="dot", line_color=PALETTE["warn"],
                  annotation_text="Uncertain ≥ 0.3",
                  annotation_position="top right")
    fig.update_layout(title=title, xaxis_title="Score (mean of 5 flags)",
                      yaxis_title="Days", showlegend=False, bargap=0.05)
    return style_axes(fig, height=360, legend_top=False)


def suspicious_days_timeseries(quality: pd.DataFrame, *,
                               title: str = "Bot-suspicion score over time"
                               ) -> go.Figure:
    if quality is None or quality.empty:
        return style_axes(go.Figure(), height=320)
    df = quality.sort_values("Date")
    label_color = df["traffic_quality_label"].map(VIEW_COLORS).fillna(
        PALETTE["muted"])
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["Date"], y=df["bot_suspicion_score"],
        name="Suspicion score",
        marker=dict(color=label_color, line=dict(width=0)),
        hovertemplate=(
            "<b>%{x|%b %d, %Y}</b><br>"
            "Score: %{y:.2f}<br>"
            "Label: %{customdata}<extra></extra>"
        ),
        customdata=df["traffic_quality_label"],
    ))
    fig.add_hline(y=0.6, line_dash="dash", line_color=PALETTE["bad"],
                  annotation_text="bot_suspicious ≥ 0.6",
                  annotation_position="top right")
    fig.update_layout(title=title, xaxis_title=None,
                      yaxis_title="Bot-suspicion score (0–1)",
                      showlegend=False)
    return style_axes(fig, height=380, legend_top=False)


def label_share_pie(distribution: pd.DataFrame, *,
                    title: str = "Days by traffic-quality label") -> go.Figure:
    if distribution is None or distribution.empty:
        return style_axes(go.Figure(), height=320)
    colors = [VIEW_COLORS.get(label, PALETTE["muted"])
              for label in distribution["label"]]
    fig = go.Figure(go.Pie(
        labels=distribution["label"], values=distribution["days"],
        hole=0.55,
        marker=dict(colors=colors, line=dict(color="white", width=2)),
        textinfo="label+percent",
        textfont=dict(color="white", size=11),
        hovertemplate="<b>%{label}</b><br>%{value:,} days (%{percent})<extra></extra>",
    ))
    fig.update_layout(title=title, showlegend=False)
    return style_axes(fig, height=380, legend_top=False)


def arima_anomaly_chart(arima: pd.DataFrame, *,
                        title: str = "ARIMA expected vs actual active users"
                        ) -> go.Figure:
    if arima is None or arima.empty:
        return style_axes(go.Figure(), height=320)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=arima["Date"], y=arima["expected_active_users"],
        name="Expected (ARIMA)",
        mode="lines",
        line=dict(color=PALETTE["new"], width=1.4, dash="dash"),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Expected: %{y:.1f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=arima["Date"], y=arima["actual_active_users"], name="Actual",
        mode="lines",
        line=dict(color=PALETTE["active"], width=1.6),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Actual: %{y:.1f}<extra></extra>",
    ))
    flagged = arima[arima.get("arima_anomaly", 0) == 1]
    if not flagged.empty:
        fig.add_trace(go.Scatter(
            x=flagged["Date"], y=flagged["actual_active_users"],
            mode="markers", name="ARIMA anomaly",
            marker=dict(color=PALETTE["bad"], size=8,
                        line=dict(color="white", width=1)),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Anomaly: %{y:.0f}<extra></extra>",
        ))
    fig.update_layout(title=title, xaxis_title=None,
                      yaxis_title="Active users", hovermode="x unified")
    return style_axes(fig, height=420)


def event_mix_bar(event_df: pd.DataFrame, *,
                  title: str = "Event counts (passive vs interactive)"
                  ) -> go.Figure:
    if event_df is None or event_df.empty:
        return style_axes(go.Figure(), height=320)
    color_map = {"Passive": PALETTE["suspicious"], "Interactive": PALETTE["cleaned"]}
    colors = [color_map.get(c, PALETTE["muted"])
              for c in event_df.get("category", ["Interactive"] * len(event_df))]
    fig = go.Figure(go.Bar(
        x=event_df["Event name"], y=event_df["Event count"],
        marker=dict(color=colors, line=dict(color="white", width=1)),
        text=[f"{int(v):,}" for v in event_df["Event count"]],
        textposition="outside",
        textfont=dict(color="black", size=11),
        hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title=None,
                      yaxis_title="Event count", showlegend=False)
    return style_axes(fig, height=400, legend_top=False)


# ---------------------------------------------------------------------------
# Comparison charts (raw vs bot-aware)
# ---------------------------------------------------------------------------

def raw_vs_bot_aware_chart(daily_quality: pd.DataFrame, *, smoothing: int = 7,
                           title: str = "Raw vs Bot-aware daily traffic"
                           ) -> go.Figure:
    """Show raw active users overlaid with the bot-aware view (suspicious days
    masked to 0). Smoothed lines highlight the difference."""
    if daily_quality is None or daily_quality.empty:
        return style_axes(go.Figure(), height=320)
    df = daily_quality.sort_values("Date").copy()
    df["raw_smoothed"] = df["Active users"].rolling(smoothing, min_periods=1).mean()
    bot_aware_volume = np.where(
        df.get("traffic_quality_label", "") == "bot_suspicious",
        0, df["Active users"])
    df["bot_aware_smoothed"] = (pd.Series(bot_aware_volume, index=df.index)
                                .rolling(smoothing, min_periods=1).mean())
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Active users"], name="Raw (daily)",
        mode="lines",
        line=dict(color=PALETTE["active"], width=0.7),
        opacity=0.45,
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Raw: %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["raw_smoothed"], name=f"Raw — {smoothing}-d avg",
        mode="lines",
        line=dict(color=PALETTE["active_dark"], width=2),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Raw avg: %{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["bot_aware_smoothed"],
        name=f"Bot-aware — {smoothing}-d avg",
        mode="lines",
        line=dict(color=PALETTE["cleaned"], width=2.4),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Bot-aware avg: %{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title=None,
                      yaxis_title="Active users (per day)",
                      hovermode="x unified")
    return style_axes(fig, height=440)


def kpi_comparison_bars(comparison_df: pd.DataFrame,
                        metric: str, *,
                        title: str | None = None) -> go.Figure:
    """Three-bar comparison of a single metric across raw / bot-aware / conservative."""
    if comparison_df is None or metric not in comparison_df.index:
        return style_axes(go.Figure(), height=320)
    row = comparison_df.loc[metric]
    cols = [c for c in ["raw_baseline", "bot_aware_baseline",
                        "conservative_baseline"] if c in row.index]
    labels = {"raw_baseline": "Raw",
              "bot_aware_baseline": "Bot-aware",
              "conservative_baseline": "Conservative"}
    color_map = {"raw_baseline": PALETTE["active"],
                 "bot_aware_baseline": PALETTE["cleaned"],
                 "conservative_baseline": PALETTE["new"]}
    values = [float(row[c]) for c in cols]
    fig = go.Figure(go.Bar(
        x=[labels[c] for c in cols], y=values,
        marker=dict(color=[color_map[c] for c in cols],
                    line=dict(color="white", width=1)),
        text=[f"{v:,.2f}" if abs(v) < 100 else f"{v:,.0f}" for v in values],
        textposition="outside",
        textfont=dict(color="black", size=11),
        hovertemplate="<b>%{x}</b><br>%{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(title=title or metric.replace("_", " ").title(),
                      xaxis_title=None, yaxis_title=None, showlegend=False)
    return style_axes(fig, height=320, legend_top=False)


def country_bar_with_review(df: pd.DataFrame, *, top_n: int = 12,
                            title: str = "Top countries with review status"
                            ) -> go.Figure:
    """Top countries colored by review_status (in_program_region vs requires_validation)."""
    if df is None or df.empty:
        return style_axes(go.Figure(), height=320)
    top = df.head(top_n).copy().sort_values("Active users", ascending=True)
    color_map = {
        "in_program_region": PALETTE["cleaned"],
        "requires_validation": PALETTE["suspicious"],
    }
    colors = [color_map.get(s, PALETTE["muted"])
              for s in top.get("review_status", ["unknown"] * len(top))]
    fig = go.Figure(go.Bar(
        x=top["Active users"], y=top["Country"],
        orientation="h",
        marker=dict(color=colors, line=dict(color="white", width=1)),
        text=[f"{int(v):,}" for v in top["Active users"]],
        textposition="outside",
        textfont=dict(color="black", size=11),
        customdata=top.get("review_status", pd.Series([""] * len(top))),
        hovertemplate=("<b>%{y}</b><br>Active: %{x:,}"
                       "<br>Status: %{customdata}<extra></extra>"),
    ))
    fig.update_layout(title=title, xaxis_title="Active users",
                      yaxis_title=None, showlegend=False)
    return style_axes(fig, height=max(320, 28 * len(top) + 80),
                      legend_top=False)


def content_bar_with_suspicion(df: pd.DataFrame, *, top_n: int = 15,
                               title: str = "Top pages — suspicious flagged"
                               ) -> go.Figure:
    if df is None or df.empty:
        return style_axes(go.Figure(), height=320)
    top = df.head(top_n).copy().sort_values("Views", ascending=True)
    label_col = ("Page title and screen class"
                 if "Page title and screen class" in top.columns else top.columns[0])
    susp = top.get("is_suspicious_title", pd.Series([False] * len(top)))
    colors = [PALETTE["suspicious"] if bool(s) else PALETTE["active"]
              for s in susp]
    short = top[label_col].astype(str).str[:55]
    fig = go.Figure(go.Bar(
        x=top["Views"], y=short,
        orientation="h",
        marker=dict(color=colors, line=dict(color="white", width=1)),
        text=[f"{int(v):,}" for v in top["Views"]],
        textposition="outside",
        textfont=dict(color="black", size=11),
        customdata=susp.astype(str),
        hovertemplate=("<b>%{y}</b><br>Views: %{x:,}"
                       "<br>Suspicious: %{customdata}<extra></extra>"),
    ))
    fig.update_layout(title=title, xaxis_title="Views",
                      yaxis_title=None, showlegend=False)
    return style_axes(fig, height=max(320, 28 * len(top) + 90),
                      legend_top=False)


def sensitivity_chart(comparison_df: pd.DataFrame, *,
                      metrics: list[str] | None = None,
                      title: str = "Sensitivity of KPIs to bot-aware filtering"
                      ) -> go.Figure:
    """Side-by-side bars per metric across the three views.

    Useful to show how each KPI changes as suspicious days are excluded.
    """
    if comparison_df is None or comparison_df.empty:
        return style_axes(go.Figure(), height=320)
    metrics = metrics or [
        "avg_daily_active_users",
        "median_daily_active_users",
        "peak_dau",
        "returning_activity_share",
    ]
    available = [m for m in metrics if m in comparison_df.index]
    cols = [c for c in ["raw_baseline", "bot_aware_baseline",
                        "conservative_baseline"]
            if c in comparison_df.columns]
    label_map = {"raw_baseline": "Raw", "bot_aware_baseline": "Bot-aware",
                 "conservative_baseline": "Conservative"}
    color_map = {"raw_baseline": PALETTE["active"],
                 "bot_aware_baseline": PALETTE["cleaned"],
                 "conservative_baseline": PALETTE["new"]}
    fig = go.Figure()
    for c in cols:
        fig.add_trace(go.Bar(
            name=label_map[c], x=available,
            y=[float(comparison_df.loc[m, c]) for m in available],
            marker=dict(color=color_map[c]),
            hovertemplate="%{x}<br>" + label_map[c] + ": %{y:,.2f}<extra></extra>",
        ))
    fig.update_layout(title=title, barmode="group",
                      xaxis_title=None, yaxis_title="Value")
    fig.update_xaxes(tickangle=-15)
    return style_axes(fig, height=420)


def engagement_framework_chart(baseline_df: pd.DataFrame, *,
                                title: str = "Day classification by engagement framework"
                                ) -> go.Figure:
    """Bar chart of day counts per day_engagement_category.

    Categories: meaningful_engagement / light_engagement / no_reach.
    """
    if baseline_df is None or "day_engagement_category" not in baseline_df.columns:
        return style_axes(go.Figure(), height=320)
    category_order = ["meaningful_engagement", "light_engagement", "no_reach"]
    counts = baseline_df["day_engagement_category"].value_counts()
    counts = counts.reindex([c for c in category_order if c in counts.index]).fillna(0)
    color_map = {
        "meaningful_engagement": PALETTE["cleaned"],
        "light_engagement": PALETTE["suspicious"],
        "no_reach": PALETTE["muted"],
    }
    colors = [color_map.get(c, PALETTE["active"]) for c in counts.index]
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values,
        marker=dict(color=colors, line=dict(color="white", width=1)),
        text=[f"{int(v):,}" for v in counts.values],
        textposition="outside",
        textfont=dict(color="black", size=11),
        hovertemplate="<b>%{x}</b><br>Days: %{y:,}<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title=None,
                      yaxis_title="Days", showlegend=False)
    return style_axes(fig, height=360, legend_top=False)


def rolling_share_chart(daily_q: pd.DataFrame, *, window: int = 30,
                        title: str = "30-day rolling acquisition mix — raw vs bot-aware"
                        ) -> go.Figure:
    """Two-panel chart: rolling new-user share and returning-user share,
    raw vs bot-aware (suspicious days masked to zero before rolling)."""
    if daily_q is None or daily_q.empty:
        return style_axes(go.Figure(), height=320)
    from plotly.subplots import make_subplots as _make_subplots
    df = daily_q.sort_values("Date").copy()
    min_p = max(5, window // 3)

    raw_roll_active = df["Active users"].rolling(window, min_periods=min_p).sum()
    raw_roll_new = df["New users"].rolling(window, min_periods=min_p).sum()
    raw_new_share = (raw_roll_new / raw_roll_active.replace(0, np.nan)) * 100
    raw_ret_share = 100 - raw_new_share

    is_sus = (df.get("traffic_quality_label",
                     pd.Series([""] * len(df), index=df.index))
              == "bot_suspicious")
    bot_active = df["Active users"].where(~is_sus, 0)
    bot_new = df["New users"].where(~is_sus, 0)
    bot_roll_active = bot_active.rolling(window, min_periods=min_p).sum()
    bot_roll_new = bot_new.rolling(window, min_periods=min_p).sum()
    bot_new_share = (bot_roll_new / bot_roll_active.replace(0, np.nan)) * 100
    bot_ret_share = 100 - bot_new_share

    fig = _make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=["New-user share (30-day rolling)",
                        "Returning-user share (30-day rolling)"],
        vertical_spacing=0.12,
    )
    fig.add_trace(go.Scatter(
        x=df["Date"], y=raw_new_share, name="New share — raw",
        mode="lines", line=dict(color=PALETTE["active"], width=2),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Raw new: %{y:.1f}%<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df["Date"], y=bot_new_share, name="New share — bot-aware",
        mode="lines", line=dict(color=PALETTE["cleaned"], width=2, dash="dash"),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Bot-aware new: %{y:.1f}%<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df["Date"], y=raw_ret_share, name="Returning share — raw",
        mode="lines", line=dict(color=PALETTE["returning"], width=2),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Raw returning: %{y:.1f}%<extra></extra>",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df["Date"], y=bot_ret_share, name="Returning share — bot-aware",
        mode="lines", line=dict(color=PALETTE["new"], width=2, dash="dash"),
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Bot-aware returning: %{y:.1f}%<extra></extra>",
    ), row=2, col=1)
    fig.update_yaxes(title_text="% of active users", ticksuffix="%")
    fig.update_layout(title=title, hovermode="x unified")
    return style_axes(fig, height=600)


# ---------------------------------------------------------------------------
# Aggregate user journey charts
# ---------------------------------------------------------------------------

# Stage colour map — consistent across all journey charts.
_STAGE_COLORS: dict[str, str] = {
    "Entry / Orientation": "#c4572a",
    "Medical Information": "#2a7a6a",
    "Coping / Emotional Support": "#7a5a2a",
    "Peer / Community Support": "#3a6d9d",
    "Program / Event": "#8a4a9d",
    "Browse / Directory": "#2a7a3a",
    "Professional / Caregiver": "#9d6a2a",
    "Account / Login": "#6a8a9d",
    "Admin / Noise": "#8a837a",
    "Unclassified": "#b0a898",
}

_ATTENTION_COLORS: dict[str, str] = {
    "Strong attention": "#2f8f4a",
    "Some attention": "#2a7a6a",
    "Low attention": "#b8922a",
    "Needs review": "#b53231",
}


def aggregate_journey_scatter(
    df: pd.DataFrame,
    *,
    stage_filter: list[str] | None = None,
    scope_filter: list[str] | None = None,
    top_n_labels: int = 15,
    title: str = "Aggregate Content Journey Map",
) -> go.Figure:
    """Scatter plot of pages in 2-D embedding space.

    Colour = journey_stage. Size = views (scaled). Top-N pages by view
    count get a text label.
    """
    if df is None or df.empty:
        return style_axes(go.Figure(), height=560)

    plot_df = df.copy()
    if stage_filter:
        plot_df = plot_df[plot_df["journey_stage"].isin(stage_filter)]
    if scope_filter:
        plot_df = plot_df[plot_df["scope"].isin(scope_filter)]

    if plot_df.empty:
        return style_axes(go.Figure(), height=560)

    # Normalise marker size — use sqrt so big pages don't dominate.
    max_views = max(plot_df["views"].max(), 1)
    plot_df = plot_df.copy()
    plot_df["_size"] = (np.sqrt(plot_df["views"] / max_views) * 28 + 4).clip(4, 32)

    # Label top-N by views.
    top_titles = set(
        plot_df.nlargest(top_n_labels, "views")["canonical_title"].tolist()
    )
    plot_df["_label"] = plot_df["canonical_title"].where(
        plot_df["canonical_title"].isin(top_titles), ""
    )

    fig = go.Figure()
    for stage, grp in plot_df.groupby("journey_stage"):
        color = _STAGE_COLORS.get(str(stage), PALETTE["muted"])
        fig.add_trace(go.Scatter(
            x=grp["x"],
            y=grp["y"],
            mode="markers+text",
            name=str(stage),
            text=grp["_label"],
            textposition="top center",
            textfont=dict(size=9, color="white"),
            marker=dict(
                size=grp["_size"],
                color=color,
                opacity=0.80,
                line=dict(color="white", width=0.5),
            ),
            customdata=np.stack([
                grp["canonical_title"],
                grp["views"],
                grp["scope"] if "scope" in grp.columns else [""] * len(grp),
            ], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Views: %{customdata[1]:,}<br>"
                "Scope: %{customdata[2]}<br>"
                "Stage: " + str(stage) + "<extra></extra>"
            ),
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Embedding dim 1",
        yaxis_title="Embedding dim 2",
        legend_title="Journey stage",
    )
    return style_axes(fig, height=580, legend_top=False)


def journey_stage_bar(
    df: pd.DataFrame,
    *,
    title: str = "Page views by journey stage",
) -> go.Figure:
    """Horizontal bar chart of total views per journey stage."""
    if df is None or df.empty:
        return style_axes(go.Figure(), height=400)

    sorted_df = df.sort_values("total_views", ascending=True)
    colors = [_STAGE_COLORS.get(str(s), PALETTE["muted"])
              for s in sorted_df["journey_stage"]]

    fig = go.Figure(go.Bar(
        x=sorted_df["total_views"],
        y=sorted_df["journey_stage"],
        orientation="h",
        marker=dict(color=colors, opacity=0.85,
                    line=dict(color="white", width=0.4)),
        text=[f"{int(v):,}" for v in sorted_df["total_views"]],
        textposition="outside",
        textfont=dict(color="white", size=11),
        hovertemplate=(
            "<b>%{y}</b><br>Views: %{x:,}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Total page views",
        yaxis_title=None,
        margin=dict(l=160, r=40, t=60, b=20),
    )
    return style_axes(fig, height=max(320, len(df) * 38 + 80), legend_top=False)


def ideal_journey_stage_chart(
    df: pd.DataFrame,
    journey_name: str,
    *,
    title: str | None = None,
) -> go.Figure:
    """Horizontal bar chart showing per-stage attention for one ideal journey."""
    if df is None or df.empty:
        return style_axes(go.Figure(), height=320)

    journey_df = df[df["ideal_journey"] == journey_name].copy()
    if journey_df.empty:
        return style_axes(go.Figure(), height=320)

    journey_df = journey_df.sort_values("step_order")
    colors = [_ATTENTION_COLORS.get(str(f), PALETTE["muted"])
              for f in journey_df["attention_flag"]]

    fig = go.Figure(go.Bar(
        x=journey_df["stage_views_share"] * 100,
        y=journey_df["stage"],
        orientation="h",
        marker=dict(color=colors, opacity=0.85,
                    line=dict(color="white", width=0.4)),
        text=[f"{v:.1f}%" for v in journey_df["stage_views_share"] * 100],
        textposition="outside",
        textfont=dict(color="white", size=11),
        customdata=np.stack([
            journey_df["attention_flag"],
            journey_df["stage_pages"],
            journey_df["stage_views"],
        ], axis=-1),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Share of total views: %{x:.1f}%<br>"
            "Attention: %{customdata[0]}<br>"
            "Pages in stage: %{customdata[1]:,}<br>"
            "Views: %{customdata[2]:,}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=title or journey_name,
        xaxis_title="Share of total views (%)",
        xaxis_ticksuffix="%",
        yaxis_title=None,
        margin=dict(l=200, r=60, t=60, b=20),
    )
    return style_axes(fig, height=max(280, len(journey_df) * 44 + 80),
                      legend_top=False)


def ideal_journey_overview_chart(
    df: pd.DataFrame,
    *,
    title: str = "Ideal journey stages — aggregate attention per step",
) -> go.Figure:
    """Block chart mirroring the notebook's Step 10 output.

    Rows = ideal journeys. Columns = step number. Each block is coloured
    by the attention flag for that stage in that journey.
    """
    if df is None or df.empty:
        return style_axes(go.Figure(), height=400)

    journeys = df["ideal_journey"].unique().tolist()
    max_steps = int(df["step_order"].max())

    fig = go.Figure()

    # Draw coloured rectangular blocks via shapes.
    for _, r in df.iterrows():
        ji = journeys.index(r["ideal_journey"])
        step = int(r["step_order"])
        flag = str(r["attention_flag"])
        color = _ATTENTION_COLORS.get(flag, PALETTE["muted"])
        fig.add_shape(
            type="rect",
            x0=step - 0.94, x1=step - 0.06,
            y0=ji - 0.42, y1=ji + 0.42,
            fillcolor=color,
            line=dict(color="white", width=2.5),
        )

    # Text + hover via scatter (mode="text" for in-block labels).
    scatter_x, scatter_y, labels, hovers = [], [], [], []
    for _, r in df.iterrows():
        ji = journeys.index(r["ideal_journey"])
        step = int(r["step_order"])
        short_stage = r["stage"].replace(" / ", "/").replace("Orientation", "Orientation")
        scatter_x.append(step - 0.5)
        scatter_y.append(ji)
        labels.append(
            f"<b>{short_stage}</b><br>"
            f"{r['attention_flag']}"
        )
        hovers.append(
            f"<b>{r['ideal_journey']}</b><br>"
            f"Step {step}: {r['stage']}<br>"
            f"Attention: <b>{r['attention_flag']}</b><br>"
            f"View share: {float(r['stage_views_share']) * 100:.1f}%<br>"
            f"Views: {int(r['stage_views']):,}<br>"
            f"Pages in stage: {int(r['stage_pages']):,}"
        )

    fig.add_trace(go.Scatter(
        x=scatter_x,
        y=scatter_y,
        mode="text",
        text=labels,
        textfont=dict(size=8.5, color="white"),
        hovertext=hovers,
        hoverinfo="text",
        showlegend=False,
    ))

    # Legend swatches.
    for flag, color in _ATTENTION_COLORS.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(size=13, color=color, symbol="square"),
            name=flag,
            showlegend=True,
        ))

    fig.update_xaxes(
        tickvals=[s - 0.5 for s in range(1, max_steps + 1)],
        ticktext=[f"Step {i}" for i in range(1, max_steps + 1)],
        range=[0, max_steps],
        showgrid=False,
        zeroline=False,
    )
    fig.update_yaxes(
        tickvals=list(range(len(journeys))),
        ticktext=[j.split(". ", 1)[-1] if ". " in j else j for j in journeys],
        autorange="reversed",
        showgrid=False,
        zeroline=False,
    )
    fig.update_layout(
        title=title,
        margin=dict(l=180, r=20, t=60, b=40),
    )
    return style_axes(
        fig,
        height=max(320, len(journeys) * 90 + 120),
        legend_top=False,
    )
