"""Workflow-level helpers for beamline-specific SAXS processing.

Exports are resolved lazily via :pep:`562` ``__getattr__`` so importing
``saxsabs.workflows`` never pulls in optional scientific or detector
dependencies eagerly.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BL19B2Abs2DConfig": ("saxsabs.workflows.bl19b2_abs2d", "BL19B2Abs2DConfig"),
    "run_bl19b2_abs2d": ("saxsabs.workflows.bl19b2_abs2d", "run_bl19b2_abs2d"),
    "Integrate1DConfig": ("saxsabs.workflows.bl19b2_integrate1d", "Integrate1DConfig"),
    "run_bl19b2_integrate1d": (
        "saxsabs.workflows.bl19b2_integrate1d",
        "run_bl19b2_integrate1d",
    ),
}

__all__ = [
    "BL19B2Abs2DConfig",
    "run_bl19b2_abs2d",
    "Integrate1DConfig",
    "run_bl19b2_integrate1d",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
