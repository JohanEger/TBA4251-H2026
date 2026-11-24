"""Publication-quality map helpers for the facade project."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Categorical colours (validated for colour-vision deficiency, all pairs, max 3 slots).
# Order is fixed: the same class always gets the same colour in every figure.
CLASS_COLORS: dict[str, str] = {
    "Tre": "#2a78d6",
    "Puss/sement": "#eb6834",
    "Stein/tegl": "#1baf7a",
}
OTHER_COLOR = "#a8a69e"   # neutral grey for excluded / other, not a categorical slot
OTHER_LABEL = "Annet/utelatt"


def set_publication_style() -> None:
    """Font sizes and output settings for figures at A4 text width (~16 cm)."""
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "legend.fontsize": 7,
        "legend.title_fontsize": 7.5,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,          # embed fonts as text, not outlines
    })


def plot_classes(ax, gdf, column: str, markersize: float = 6) -> None:
    """Points coloured by class. Other/excluded drawn first, rare classes last (on top)."""
    other = gdf[~gdf[column].isin(CLASS_COLORS)]
    if len(other):
        other.plot(ax=ax, color=OTHER_COLOR, markersize=markersize * 0.6,
                   linewidth=0, zorder=2)
    counts = gdf[column].value_counts()
    for name in sorted(CLASS_COLORS, key=lambda c: -counts.get(c, 0)):
        sub = gdf[gdf[column] == name]
        if len(sub):
            sub.plot(ax=ax, color=CLASS_COLORS[name], markersize=markersize,
                     edgecolor="white", linewidth=0.3, zorder=3)


def class_legend(fig, gdf, column: str, title: str | None = None) -> None:
    """Shared legend below the panels, with counts per class in the fixed class order."""
    counts = gdf[column].value_counts()
    handles = [Line2D([], [], marker="o", linestyle="", markersize=5,
                      markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.4,
                      label=f"{name} (n = {counts.get(name, 0):,})".replace(",", " "))
               for name, color in CLASS_COLORS.items()]
    n_other = int((~gdf[column].isin(CLASS_COLORS)).sum())
    if n_other:
        handles.append(Line2D([], [], marker="o", linestyle="", markersize=4,
                              markerfacecolor=OTHER_COLOR, markeredgewidth=0,
                              label=f"{OTHER_LABEL} (n = {n_other})"))
    fig.legend(handles=handles, title=title, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.0), frameon=False)


def add_scalebar(ax, length_m: float, label: str, loc=(0.05, 0.05)) -> None:
    """Simple scale bar for axes in a metric CRS."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x = x0 + loc[0] * (x1 - x0)
    y = y0 + loc[1] * (y1 - y0)
    h = 0.008 * (y1 - y0)
    ax.add_patch(Rectangle((x, y), length_m, h, facecolor="black", edgecolor="none", zorder=5))
    ax.text(x + length_m / 2, y + 2.5 * h, label, ha="center", va="bottom", fontsize=7, zorder=5)


def add_north_arrow(ax, xy=(0.95, 0.93)) -> None:
    ax.annotate("N", xy=xy, xytext=(xy[0], xy[1] - 0.08), xycoords="axes fraction",
                ha="center", va="center", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1))


def mark_extent(ax, xlim, ylim, label: str | None = None) -> None:
    """Outline a sub-area (e.g. the extent of a zoomed panel)."""
    ax.add_patch(Rectangle((xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0],
                           fill=False, edgecolor="black", linewidth=0.8, zorder=6))
    if label:
        ax.text(xlim[1], ylim[1], f" {label}", ha="left", va="bottom", fontsize=8,
                fontweight="bold", zorder=6)


def panel_label(ax, label: str) -> None:
    ax.text(0.02, 0.98, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=10, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9), zorder=7)