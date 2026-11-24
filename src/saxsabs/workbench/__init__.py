"""Desktop workbench package for SAXSAbs.

Imports GUI/plotting submodules lazily so lightweight consumers such as
``saxsabs.workbench.launcher`` and ``saxsabs.workbench.help_text`` work without
requiring ``tkinter`` or optional GUI dependencies at import time.
"""

from __future__ import annotations

from typing import Any

from .. import __version__

APP_NAME = "SAXSAbs Workbench"
APP_VERSION = __version__
SUPPORTED_LANGUAGES = ("en", "zh")

__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "BL19B2_RobustApp",
    "I18N",
    "SAXSAbsWorkbenchApp",
    "SUPPORTED_LANGUAGES",
    "main",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SAXSAbsWorkbenchApp": (".app", "SAXSAbsWorkbenchApp"),
    "BL19B2_RobustApp": (".app", "BL19B2_RobustApp"),
    "main": (".app", "main"),
    "I18N": (".i18n", "I18N"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
