"""Matplotlib helpers with a consistent Upopolis palette.

Matches the color language used in the existing notebook/dashboard (terracotta
`#c4572a`, warm black `#1a1714`, warm grey `#8a837a`, cream `#d8d2c6`) so that
new charts slot into the existing visual system without looking bolted on.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

UPOPOLIS_PALETTE = {
    "terra": "#c4572a",
    "terra_light": "#e08a5f",
    "ink": "#1a1714",
    "grey": "#8a837a",
    "cream": "#d8d2c6",
    "good": "#2f8f4a",
    "warn": "#c99015",
    "bad": "#b53231",
    "info": "#3a6d9d",
}

SEQUENTIAL = [
    "#f4e9df",
    "#e8c8a7",
    "#dca370",
    "#c4572a",
    "#8a2e0e",
]


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.figsize": (12, 6),
            "figure.dpi": 110,
            "savefig.dpi": 140,
            "savefig.bbox": "tight",
            "axes.facecolor": "#fafaf7",
            "figure.facecolor": "#fafaf7",
            "axes.edgecolor": UPOPOLIS_PALETTE["grey"],
            "axes.labelcolor": UPOPOLIS_PALETTE["ink"],
            "axes.titlecolor": UPOPOLIS_PALETTE["ink"],
            "axes.titleweight": "semibold",
            "axes.titlepad": 14,
            "axes.grid": True,
            "grid.color": UPOPOLIS_PALETTE["cream"],
            "grid.alpha": 0.6,
            "grid.linewidth": 0.8,
            "xtick.color": UPOPOLIS_PALETTE["ink"],
            "ytick.color": UPOPOLIS_PALETTE["ink"],
            "font.size": 10,
            "font.family": "sans-serif",
            "legend.frameon": False,
        }
    )


@contextmanager
def figure(
    title: str,
    subtitle: str | None = None,
    figsize: tuple[float, float] = (12, 6),
    out_path: Path | str | None = None,
):
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    try:
        yield fig, ax
    finally:
        if title:
            fig.suptitle(title, fontsize=14, weight="bold", color=UPOPOLIS_PALETTE["ink"])
        if subtitle:
            ax.set_title(subtitle, fontsize=10, color=UPOPOLIS_PALETTE["grey"])
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path)
        plt.close(fig)
