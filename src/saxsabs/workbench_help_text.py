"""Backwards-compatible re-export shim for :mod:`saxsabs.workbench.help_text`."""

from __future__ import annotations

from .workbench.help_text import (
    EXTRA_HELP,
    HELP_TEXT,
    OPTION_HELP,
    apply_help_text,
)

__all__ = ["EXTRA_HELP", "HELP_TEXT", "OPTION_HELP", "apply_help_text"]
