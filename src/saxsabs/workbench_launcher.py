"""Backwards-compatible module alias for :mod:`saxsabs.workbench.launcher`."""

from __future__ import annotations

import sys

from .workbench import launcher as _launcher
from .workbench.launcher import (
    APP_NAME,
    APP_VERSION,
    GUI_DEPENDENCIES,
    SUPPORTED_LANGUAGES,
    main,
    run_with_error_handling,
)

__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "GUI_DEPENDENCIES",
    "SUPPORTED_LANGUAGES",
    "main",
    "run_with_error_handling",
]

sys.modules[__name__] = _launcher

if __name__ == "__main__":
    run_with_error_handling()
