"""Backwards-compatible root shim for :mod:`saxsabs.workbench.help`."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from saxsabs.workbench.help import (  # noqa: E402
    ATTRIBUTE_HELP,
    CONTROL_HELP,
    HELP_TEXT,
    INTERACTIVE_CLASSES,
    OPTION_HELP,
    TOOLBAR_HELP,
    VARIABLE_HELP,
    ContextToolTip,
    HelpController,
    apply_help_text,
    install_context_help,
    option_help,
    place_help,
)

__all__ = [
    "ATTRIBUTE_HELP",
    "CONTROL_HELP",
    "HELP_TEXT",
    "INTERACTIVE_CLASSES",
    "OPTION_HELP",
    "TOOLBAR_HELP",
    "VARIABLE_HELP",
    "ContextToolTip",
    "HelpController",
    "apply_help_text",
    "install_context_help",
    "option_help",
    "place_help",
]
