"""Publication-quality map helpers for the facade project."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Categorical colours (validated for colour-vision deficiency, all pairs, max 3 slots).
# Order is fixed: the same class always gets the same colour in every figure.
# Keys are the Norwegian class names used in the labelled data, so the class column
# passed to the plotting functions must use these exact strings; other values are
# drawn as OTHER_LABEL.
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
    """North arrow with its tip at `xy` (axes fraction) and an "N" just below it."""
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
    """Bold panel letter (e.g. "a") in the top-left corner, on a white box."""
    ax.text(0.02, 0.98, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=10, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9), zorder=7)

def flow_chart(steps, side=None, width_cm: float = 16, row_cm: float = 1.5):
    """Vertical flow chart of the method. `steps` are (title, detail, code) tuples, with the
    code that does the step right-aligned in each box. `side` is an optional
    (row, title, detail) box to the right that feeds into that row."""
    from matplotlib.patches import FancyBboxPatch

    n = len(steps)
    fig, ax = plt.subplots(figsize=(width_cm / 2.54, n * row_cm / 2.54))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-n + 0.35, 0.65)
    ax.set_axis_off()
    x0, bw, bh = 0.05, 7.4, 0.74
    box = dict(boxstyle="round,pad=0.02,rounding_size=0.08", linewidth=0.8)
    main, accent = CLASS_COLORS["Tre"], CLASS_COLORS["Puss/sement"]
    for k, (title, detail, code) in enumerate(steps):
        y = -k
        ax.add_patch(FancyBboxPatch((x0, y - bh / 2), bw, bh, facecolor="#eef3fb", edgecolor=main, **box))
        ax.text(x0 + 0.15, y + 0.14, title, fontsize=7.5, fontweight="bold", va="center")
        ax.text(x0 + 0.15, y - 0.16, detail, fontsize=6.5, va="center", color="#333333")
        ax.text(x0 + bw - 0.12, y if "\n" in code else y + 0.14, code, fontsize=5.5, va="center",
                ha="right", family="monospace", color="#666666", linespacing=1.3)
        if k < n - 1:
            ax.annotate("", xy=(x0 + bw / 2, y - 1 + bh / 2), xytext=(x0 + bw / 2, y - bh / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.8))
    if side:
        row, title, detail = side
        sx, sw, y = 7.85, 2.5, -row + 1
        ax.add_patch(FancyBboxPatch((sx, y - bh / 2), sw, bh, facecolor="#fdf0e8", edgecolor=accent, **box))
        ax.text(sx + 0.12, y + 0.14, title, fontsize=7, fontweight="bold", va="center")
        ax.text(sx + 0.12, y - 0.16, detail, fontsize=6, va="center", color="#333333")
        ax.annotate("", xy=(x0 + bw + 0.03, -row), xytext=(sx + sw / 2, y - bh / 2),
                    arrowprops=dict(arrowstyle="-|>", color=accent, lw=0.8,
                                    connectionstyle="angle,angleA=-90,angleB=180,rad=0"))
    return fig
