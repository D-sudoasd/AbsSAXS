"""Backwards-compatible root facade for the SAXSAbs desktop workbench.

Canonical implementation lives under :mod:`saxsabs.workbench`.
All public symbols and test-patchable runtime dependencies are re-exported
from here, and monkeypatches applied to this module mirror transparently into
:mod:`saxsabs.workbench._runtime`.
"""

from __future__ import annotations

from pathlib import Path as _BootstrapPath
import sys
import types

_REPO_ROOT = _BootstrapPath(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from saxsabs.workbench import (  # noqa: E402
    APP_NAME,
    APP_VERSION,
    SUPPORTED_LANGUAGES,
    _runtime as _rt,
)
from saxsabs.workbench.app import (  # noqa: E402
    BL19B2_RobustApp,
    SAXSAbsWorkbenchApp,
    main,
)
from saxsabs.workbench.i18n import I18N  # noqa: E402

# Ensure saxs_mpl_style resolves to the shared root shim whenever available,
# even if a caller popped sys.modules["saxs_mpl_style"] prior to loading SASAbs.
if sys.modules.get("saxs_mpl_style") is None:
    _rt.saxs_mpl_style = _rt._load_saxs_mpl_style()
else:
    _rt.saxs_mpl_style = sys.modules["saxs_mpl_style"]
saxs_mpl_style = _rt.saxs_mpl_style

_EXPORTED_RUNTIME_NAMES = (
    "APP_NAME",
    "APP_VERSION",
    "DEFAULT_LEGACY_RESUME_ENABLED",
    "DEFAULT_SAMPLE_MU_CM_INV",
    "DEFAULT_SAMPLE_THICKNESS_MODE",
    "DEFAULT_STANDARD_THICKNESS_MM",
    "EXTERNAL_1D_FILE_PATTERN",
    "FLOAT_PATTERN",
    "HC_KEV_A",
    "MAX_BATCH_WORKERS",
    "MAX_OUTPUT_STEM_LENGTH",
    "MONITOR_NORM_MODES",
    "NIST_SRM3600_DATA",
    "OUTPUT_FORMAT_TOKENS",
    "STANDARD_REGISTRY",
    "SUPPORTED_LANGUAGES",
    "WORKBENCH_FORMULA_VERSION",
    "WORKBENCH_MIN_SIZE",
    "CALIBRATION_RECORD_SCHEMA",
    "_read_package_version",
    "logger",
    *sorted(_rt._PATCHABLE_NAMES),
)

for _export_name in _EXPORTED_RUNTIME_NAMES:
    globals()[_export_name] = getattr(_rt, _export_name)


class _WorkbenchFacadeModule(types.ModuleType):
    """Propagate monkeypatches on the SASAbs facade into saxsabs.workbench._runtime."""

    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, value)
        if name in _rt._PATCHABLE_NAMES:
            setattr(_rt, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name in _rt._PATCHABLE_NAMES and hasattr(_rt, name):
            delattr(_rt, name)


_self_module = sys.modules.get(__name__)
if _self_module is not None:
    _self_module.__class__ = _WorkbenchFacadeModule

__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "BL19B2_RobustApp",
    "I18N",
    "SAXSAbsWorkbenchApp",
    "SUPPORTED_LANGUAGES",
    "main",
    "saxs_mpl_style",
]

if __name__ == "__main__":
    main()
