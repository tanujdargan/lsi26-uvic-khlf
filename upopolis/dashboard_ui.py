"""Shared Streamlit UI helpers and visual constants for the Upopolis dashboard.

Keeps every page on the same palette, headings, callouts, and section structure
so the dashboard reads as a single product rather than a stack of notebooks.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


PALETTE: dict[str, str] = {
    # Brand-aligned, restrained palette. The "active" / "new" / "returning"
    # roles are stable across pages so colors mean the same thing everywhere.
    "active": "#c4572a",         # terracotta — active users
    "active_dark": "#8b3a1a",
    "new": "#2a7a6a",            # teal — new users
    "new_light": "#3fa18d",
    "returning": "#3a6d9d",      # blue — returning users
    "suspicious": "#b8922a",     # amber — bot-suspicious / traffic-quality risk
    "cleaned": "#2f8f4a",        # green — bot-aware / cleaned
    "uncertain": "#8a837a",      # grey — uncertain / warmup
    "ink": "#1a1714",
    "muted": "#8a837a",
    "soft": "#d8d2c6",
    "cream": "#f5efe6",
    "panel": "#fafaf7",
    "good": "#2f8f4a",
    "warn": "#b8922a",
    "bad": "#b53231",
}

# View-aligned shorthand used by chart builders.
VIEW_COLORS: dict[str, str] = {
    "raw": PALETTE["active"],
    "bot_aware": PALETTE["cleaned"],
    "conservative": PALETTE["new"],
    "suspicious": PALETTE["suspicious"],
    "uncertain": PALETTE["uncertain"],
    "warmup": PALETTE["muted"],
    "likely_human_or_normal": PALETTE["cleaned"],
    "bot_suspicious": PALETTE["suspicious"],
    "tracking_warmup_period": PALETTE["uncertain"],
}

PLOTLY_TEMPLATE = "plotly_white"

GLOBAL_CSS = f"""
<style>
:root {{
    --upo-active: {PALETTE['active']};
    --upo-new: {PALETTE['new']};
    --upo-cleaned: {PALETTE['cleaned']};
    --upo-suspicious: {PALETTE['suspicious']};
    --upo-ink: {PALETTE['ink']};
    --upo-soft: {PALETTE['soft']};
}}

.block-container {{
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}}

[data-testid="stMetric"] {{
    background: rgba(196, 87, 42, 0.05);
    padding: 0.85rem 1.1rem;
    border-radius: 10px;
    border: 1px solid rgba(196, 87, 42, 0.14);
}}
[data-testid="stMetricLabel"] {{ opacity: 0.78; font-weight: 500; }}
[data-testid="stMetricValue"] {{ color: var(--upo-active) !important; font-weight: 700; }}

.upo-page-title {{
    border-left: 4px solid var(--upo-active);
    padding: 0.1rem 0 0.1rem 0.9rem;
    margin: 0.2rem 0 0.4rem 0;
}}
.upo-page-title h1 {{ margin: 0; font-size: 1.7rem; color: #ffffff; }}
.upo-page-title .sub {{ color: rgba(255, 255, 255, 0.82); font-size: 0.95rem; margin-top: 0.15rem; }}

.upo-section-title {{
    border-left: 3px solid var(--upo-active);
    padding: 0.05rem 0 0.05rem 0.7rem;
    margin: 0.3rem 0 0.4rem 0;
}}
.upo-section-title h2 {{ margin: 0; font-size: 1.25rem; color: #ffffff; }}
.upo-section-title .sub {{ color: rgba(255, 255, 255, 0.78); font-size: 0.9rem; }}

h1, h2, h3, h4, h5, h6 {{
    color: #ffffff !important;
}}

[data-baseweb="tab-list"] {{
    gap: 0.15rem;
    border-bottom: 1px solid rgba(196, 87, 42, 0.18);
}}
[data-baseweb="tab"] {{
    background: transparent;
    border-radius: 6px 6px 0 0;
    padding: 0.45rem 0.9rem;
    font-weight: 500;
}}
[data-baseweb="tab"][aria-selected="true"] {{
    background: rgba(196, 87, 42, 0.10);
    color: var(--upo-active) !important;
    font-weight: 700;
}}

.upo-callout {{
    background: rgba(58, 109, 157, 0.07);
    border-left: 3px solid {PALETTE['returning']};
    color: rgba(255, 255, 255, 0.9);
    padding: 0.75rem 1rem;
    border-radius: 4px;
    margin: 0.6rem 0;
    font-size: 0.94rem;
    line-height: 1.5;
}}
.upo-callout.warn {{
    background: rgba(184, 146, 42, 0.10);
    border-left-color: {PALETTE['warn']};
}}
.upo-callout.danger {{
    background: rgba(181, 50, 49, 0.08);
    border-left-color: {PALETTE['bad']};
}}
.upo-callout.good {{
    background: rgba(47, 143, 74, 0.08);
    border-left-color: {PALETTE['good']};
}}
.upo-callout strong {{
    color: #ffffff;
    font-weight: 800;
}}

.stMarkdown strong {{
    color: #ffffff;
}}
</style>
"""


def configure_page(title: str) -> None:
    """Set page config + inject global CSS. Safe to call once per page."""
    st.set_page_config(
        page_title=f"Upopolis · {title}",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    try:
        st.logo("images/KHLF Logo.webp", size="large")
    except Exception:
        pass
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    from .dashboard_data import ensure_fresh_caches  # local: avoids import cycle
    ensure_fresh_caches()


def page_header(title: str, subtitle: str | None = None) -> None:
    sub = f'<div class="sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="upo-page-title"><h1>{title}</h1>{sub}</div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str | None = None) -> None:
    sub = f'<div class="sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="upo-section-title"><h2>{title}</h2>{sub}</div>',
        unsafe_allow_html=True,
    )


def callout(text: str, kind: str = "info") -> None:
    cls = {"info": "upo-callout", "warn": "upo-callout warn",
           "danger": "upo-callout danger", "good": "upo-callout good"}.get(
        kind, "upo-callout")
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


@dataclass
class Filters:
    """Shared state from sidebar filters. Each page may use a subset."""
    date_min: object
    date_max: object
    smoothing: int = 7
    view: str = "raw"
    top_n: int = 15


def sidebar_filters(
    date_min,
    date_max,
    *,
    show_view: bool = True,
    show_smoothing: bool = True,
    show_top_n: bool = False,
    page_label: str | None = None,
) -> Filters:
    """Render shared sidebar controls and return the selections.

    Pages call this once near the top. Filters that aren't relevant to a page
    can be hidden via the `show_*` flags.
    """
    st.sidebar.markdown("### Filters")
    if page_label:
        st.sidebar.caption(page_label)

    date_range = st.sidebar.date_input(
        "Date range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        d0, d1 = date_range
    else:
        d0, d1 = date_min, date_max

    smoothing = 7
    if show_smoothing:
        smoothing = st.sidebar.slider(
            "Rolling smoothing window (days)", 1, 30, 7,
            help="Applies a moving-average smoothing to daily series.")

    view = "raw"
    if show_view:
        view = st.sidebar.radio(
            "Traffic view",
            options=["raw", "bot_aware", "conservative", "suspicious"],
            format_func=lambda s: {
                "raw": "Raw (all days)",
                "bot_aware": "Bot-aware (drop suspicious)",
                "conservative": "Conservative (only likely_human)",
                "suspicious": "Suspicious only",
            }[s],
            index=0,
            help=(
                "Raw uses every day. Bot-aware drops days flagged as "
                "bot_suspicious. Conservative keeps only days labeled "
                "likely_human_or_normal. Suspicious shows just the flagged days."
            ),
        )

    top_n = 15
    if show_top_n:
        top_n = st.sidebar.slider("Top-N for ranked charts", 5, 30, 15)

    st.sidebar.divider()
    st.sidebar.caption(
        "**Data:** `data/full_data.csv`  \n"
        "**Pages:** Use the navigation above to jump between sections."
    )

    return Filters(date_min=d0, date_max=d1, smoothing=smoothing,
                   view=view, top_n=top_n)


def metric_row(metrics: list[tuple[str, str, str | None]]) -> None:
    """Render a horizontal row of `st.metric` widgets.

    Each tuple is (label, value, help_text|None).
    """
    cols = st.columns(len(metrics))
    for col, (label, value, help_text) in zip(cols, metrics):
        col.metric(label, value, help=help_text)
