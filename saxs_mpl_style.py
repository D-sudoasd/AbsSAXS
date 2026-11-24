"""Backwards-compatible root shim for :mod:`saxsabs.workbench.style`."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from saxsabs.workbench.style import (  # noqa: E402
    PLOT_PRESETS,
    PRESET_LABELS,
    SCIENCE_COLORS,
    PlotPreset,
    apply_figure_preset,
    apply_nature_style,
    create_figure,
    preset_choices,
    render_empty_calibration_placeholder,
    save_figure,
    style_axes,
    style_canvas_for_theme,
    style_colorbar,
    style_legend,
)

__all__ = [
    "PLOT_PRESETS",
    "PRESET_LABELS",
    "SCIENCE_COLORS",
    "PlotPreset",
    "apply_figure_preset",
    "apply_nature_style",
    "create_figure",
    "preset_choices",
    "render_empty_calibration_placeholder",
    "save_figure",
    "style_axes",
    "style_canvas_for_theme",
    "style_colorbar",
    "style_legend",
]
