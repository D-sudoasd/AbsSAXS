"""Shared Matplotlib style presets for SAXSAbs figures.

The presets are intentionally small and dependency-free.  They standardize
fonts, line weights, figure size, DPI, color choices, live theme styling, and
export behavior without changing any scientific calculation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Iterable, Mapping

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np


@dataclass(frozen=True)
class PlotPreset:
    label: str
    figsize: tuple[float, float]
    dpi: int
    font_size: float
    label_size: float
    tick_size: float
    legend_size: float
    linewidth: float
    marker_size: float
    axes_linewidth: float
    constrained_layout: bool = True


PLOT_PRESETS: dict[str, PlotPreset] = {
    "single_column": PlotPreset(
        "Single-column figure", (3.45, 2.55), 600, 7.5, 8.0, 7.0, 7.0, 1.15, 3.6, 0.85
    ),
    "double_column": PlotPreset(
        "Double-column figure", (7.10, 4.40), 600, 8.5, 9.5, 7.8, 7.8, 1.3, 4.2, 0.9
    ),
    "presentation": PlotPreset(
        "Presentation", (10.0, 5.8), 300, 12.0, 13.5, 11.0, 11.0, 1.9, 5.8, 1.15
    ),
    "raw_inspection": PlotPreset(
        "Raw inspection", (7.2, 5.0), 150, 9.0, 10.0, 8.5, 8.5, 1.45, 4.6, 0.9
    ),
    "publication": PlotPreset(
        "Publication", (6.8, 4.2), 600, 8.5, 9.5, 8.0, 8.0, 1.35, 4.4, 0.9
    ),
}

PRESET_LABELS = {key: preset.label for key, preset in PLOT_PRESETS.items()}

# Colorblind-safe scientific palette harmonized with the AbsSAXS workbench theme.
SCIENCE_COLORS = {
    "blue": "#0f5bb5",
    "orange": "#d95f02",
    "green": "#1b7f5a",
    "red": "#c53030",
    "purple": "#6d4aff",
    "gray": "#64748b",
    "black": "#142133",
    "teal": "#0d7a78",
    "amber": "#b45309",
    "sky": "#3b82f6",
    "band": "#dbeafe",
    "grid": "#cbd5e1",
}


def _font_family() -> list[str]:
    return [
        "Segoe UI",
        "Arial",
        "Helvetica",
        "DejaVu Sans",
        "Microsoft YaHei",
        "sans-serif",
    ]


def apply_nature_style(preset: str = "publication") -> None:
    """Apply a clean publication-oriented Matplotlib rc style globally."""
    p = PLOT_PRESETS.get(preset, PLOT_PRESETS["publication"])
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": _font_family(),
            "font.size": p.font_size,
            "axes.labelsize": p.label_size,
            "axes.titlesize": p.label_size + 0.5,
            "axes.titleweight": "semibold",
            "axes.titlepad": 8.0,
            "axes.labelpad": 5.0,
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#142133",
            "text.color": "#142133",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.labelsize": p.tick_size,
            "ytick.labelsize": p.tick_size,
            "legend.fontsize": p.legend_size,
            "lines.linewidth": p.linewidth,
            "lines.markersize": p.marker_size,
            "axes.linewidth": p.axes_linewidth,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": "#cbd5e1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.45,
            "figure.dpi": p.dpi,
            "savefig.dpi": p.dpi,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "image.cmap": "viridis",
        }
    )


def create_figure(preset: str = "raw_inspection", **kwargs) -> Figure:
    """Create a Figure using one of the shared presets."""
    p = PLOT_PRESETS.get(preset, PLOT_PRESETS["raw_inspection"])
    options = {
        "figsize": p.figsize,
        "dpi": p.dpi,
        "constrained_layout": p.constrained_layout,
    }
    options.update(kwargs)
    return Figure(**options)


def style_axes(
    ax,
    preset: str = "publication",
    xlabel: str | None = None,
    ylabel: str | None = None,
    *,
    grid: bool = False,
):
    """Apply consistent axis styling without touching plotted data."""
    p = PLOT_PRESETS.get(preset, PLOT_PRESETS["publication"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(p.axes_linewidth)
        ax.spines[side].set_color("#334155")
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=p.tick_size,
        width=p.axes_linewidth,
        length=4.0,
        direction="out",
        colors="#334155",
    )
    ax.tick_params(
        axis="both",
        which="minor",
        width=max(p.axes_linewidth * 0.7, 0.5),
        length=2.2,
        direction="out",
        colors="#64748b",
    )
    if grid:
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.35, color="#94a3b8")
        ax.grid(True, which="minor", linestyle=":", linewidth=0.45, alpha=0.18, color="#cbd5e1")
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=5.0)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=5.0)
    ax.margins(x=0.03, y=0.07)
    return ax


def style_legend(ax, preset: str = "publication", loc: str = "best"):
    p = PLOT_PRESETS.get(preset, PLOT_PRESETS["publication"])
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    legend = ax.legend(
        loc=loc,
        fontsize=p.legend_size,
        frameon=False,
        handlelength=2.2,
        handletextpad=0.6,
        labelspacing=0.45,
        borderaxespad=0.5,
    )
    return legend


def style_colorbar(colorbar, preset: str = "publication", label: str | None = None):
    p = PLOT_PRESETS.get(preset, PLOT_PRESETS["publication"])
    if label:
        colorbar.set_label(label, fontsize=p.label_size, labelpad=6.0)
    colorbar.ax.tick_params(labelsize=p.tick_size, width=p.axes_linewidth, length=3.2)
    try:
        colorbar.outline.set_linewidth(p.axes_linewidth)
        colorbar.outline.set_edgecolor("#334155")
    except Exception:
        pass
    return colorbar


def style_canvas_for_theme(
    fig: Figure,
    colors: Mapping[str, str],
    *,
    is_dark: bool = False,
) -> Figure:
    """Apply live light/dark workbench colors to an on-screen Tk figure."""
    surface = colors.get("surface", "#1c222e" if is_dark else "#ffffff")
    ink = colors.get("text", "#eef2f8" if is_dark else "#142133")
    muted = colors.get("muted", "#94a3b8" if is_dark else "#566880")
    border = colors.get("border", "#334155" if is_dark else "#cbd5e1")
    spine_color = "#64748b" if is_dark else "#334155"

    fig.set_facecolor(surface)
    for axes in fig.get_axes():
        axes.set_facecolor(surface)
        axes.tick_params(axis="both", which="major", colors=muted)
        axes.tick_params(axis="both", which="minor", colors=border)
        for side, spine in axes.spines.items():
            if side in ("left", "bottom"):
                spine.set_color(spine_color)
            else:
                spine.set_color(border)
        axes.title.set_color(ink)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        for text in axes.texts:
            role = getattr(text, "_saxs_placeholder_role", None)
            if role == "body":
                text.set_color(muted)
            else:
                text.set_color(ink)
        for patch in axes.patches:
            role = getattr(patch, "_saxs_placeholder_role", None)
            if role == "card":
                patch.set_facecolor(colors.get("well", "#161b25" if is_dark else "#f6f9fc"))
                patch.set_edgecolor(border)
        legend = axes.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_color(ink)
    return fig


def render_empty_calibration_placeholder(
    ax,
    title: str,
    subtitle: str,
    colors: Mapping[str, str],
    *,
    font_family: str = "DejaVu Sans",
):
    """Draw a subtle, scientific empty-state canvas before calibration runs."""
    from matplotlib.patches import FancyBboxPatch

    ax.clear()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()

    well = colors.get("well", "#f6f9fc")
    border = colors.get("border", "#d8e1ec")
    accent = colors.get("accent", SCIENCE_COLORS["blue"])
    ink = colors.get("text", SCIENCE_COLORS["black"])
    muted = colors.get("muted", SCIENCE_COLORS["gray"])

    card = FancyBboxPatch(
        (0.05, 0.04),
        0.90,
        0.92,
        boxstyle="round,pad=0.015,rounding_size=0.035",
        facecolor=well,
        edgecolor=border,
        linewidth=1.1,
        linestyle="--",
        transform=ax.transAxes,
        zorder=1,
    )
    card._saxs_placeholder_role = "card"
    ax.add_patch(card)

    # Subtle schematic SAXS curve motif (clearly illustrative, not measured data).
    x_curve = np.linspace(0.24, 0.76, 80)
    y_curve = 0.76 + 0.10 * np.exp(-((x_curve - 0.24) * 3.2) ** 1.35)
    y_net = y_curve - 0.045
    ax.plot(
        x_curve,
        y_net,
        color=muted,
        linestyle="--",
        linewidth=1.0,
        alpha=0.20,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.plot(
        x_curve,
        y_curve,
        color=accent,
        linewidth=1.6,
        alpha=0.26,
        transform=ax.transAxes,
        zorder=2,
    )
    pts = np.linspace(0.28, 0.72, 7)
    y_pts = 0.76 + 0.10 * np.exp(-((pts - 0.24) * 3.2) ** 1.35)
    ax.scatter(
        pts,
        y_pts,
        s=20,
        facecolors="none",
        edgecolors=SCIENCE_COLORS["orange"],
        linewidths=1.15,
        alpha=0.32,
        transform=ax.transAxes,
        zorder=3,
    )

    # Use point-offset annotations so title and subtitle maintain a clean gap
    # regardless of canvas aspect ratio or compact 900x600 window height.
    title_artist = ax.annotate(
        title,
        xy=(0.5, 0.48),
        xycoords="axes fraction",
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=10.0,
        fontweight="bold",
        fontfamily=font_family,
        color=ink,
        zorder=4,
    )
    title_artist._saxs_placeholder_role = "title"
    body_artist = ax.annotate(
        subtitle,
        xy=(0.5, 0.48),
        xycoords="axes fraction",
        xytext=(0, -5),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.5,
        linespacing=1.35,
        fontfamily=font_family,
        color=muted,
        zorder=4,
    )
    body_artist._saxs_placeholder_role = "body"
    return title_artist, body_artist


def apply_figure_preset(fig: Figure, preset: str = "publication") -> Figure:
    """Restyle an existing figure for publication-white export."""
    p = PLOT_PRESETS.get(preset, PLOT_PRESETS["publication"])
    fig.set_size_inches(*p.figsize, forward=True)
    fig.set_dpi(p.dpi)
    fig.set_facecolor("white")
    for ax in fig.get_axes():
        is_colorbar = (
            getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>"
        )
        if is_colorbar:
            ax.set_facecolor("white")
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(p.axes_linewidth)
                spine.set_edgecolor("#334155")
            ax.tick_params(
                axis="both",
                which="major",
                labelsize=p.tick_size,
                width=p.axes_linewidth,
                length=3.2,
                colors="#334155",
            )
            ax.title.set_fontsize(p.label_size + 0.5)
            ax.title.set_color("#142133")
            ax.xaxis.label.set_fontsize(p.label_size)
            ax.xaxis.label.set_color("#142133")
            ax.yaxis.label.set_fontsize(p.label_size)
            ax.yaxis.label.set_color("#142133")
            for text in ax.texts:
                text.set_color("#142133")
            continue

        if not ax.axison:
            ax.set_facecolor("white")
            for patch in ax.patches:
                if getattr(patch, "_saxs_placeholder_role", None) == "card":
                    patch.set_facecolor("#f6f9fc")
                    patch.set_edgecolor("#cbd5e1")
            for text in ax.texts:
                role = getattr(text, "_saxs_placeholder_role", None)
                text.set_color("#566880" if role == "body" else "#142133")
            continue

        has_image = bool(ax.images)
        saved_limits = (ax.get_xlim(), ax.get_ylim()) if has_image else None
        ax.set_facecolor("white")
        style_axes(ax, preset=preset)
        if saved_limits is not None:
            ax.margins(0.0)
            ax.set_xlim(saved_limits[0])
            ax.set_ylim(saved_limits[1])
        legend = ax.get_legend()
        if legend is not None:
            legend.set_frame_on(False)
            for text in legend.get_texts():
                text.set_fontsize(p.legend_size)
                text.set_color("#142133")
        ax.title.set_fontsize(p.label_size + 0.5)
        ax.title.set_color("#142133")
        ax.xaxis.label.set_fontsize(p.label_size)
        ax.xaxis.label.set_color("#142133")
        ax.yaxis.label.set_fontsize(p.label_size)
        ax.yaxis.label.set_color("#142133")
        for text in ax.texts:
            text.set_color("#142133")
    return fig


def save_figure(fig: Figure, path: str | Path, preset: str = "publication") -> Path:
    """Save a figure with the selected preset and tight bounding box.

    The live Tk figure must not be restyled during export; otherwise the GUI
    canvas changes size/DPI after the user saves a publication preset.
    """
    path = Path(path)
    p = PLOT_PRESETS.get(preset, PLOT_PRESETS["publication"])
    export_fig = pickle.loads(pickle.dumps(fig))
    apply_figure_preset(export_fig, preset=preset)
    export_fig.savefig(path, dpi=p.dpi, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    return path


def preset_choices() -> Iterable[tuple[str, str]]:
    return PRESET_LABELS.items()
