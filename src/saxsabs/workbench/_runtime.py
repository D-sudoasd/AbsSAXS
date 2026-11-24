"""Shared runtime imports, constants, theme backend, and detector/Cal2D helpers.

All workbench submodules access patchable runtime dependencies through this
module (``from . import _runtime as _rt``) so monkeypatches applied on the root
``SASAbs`` facade propagate cleanly without global duplication.
"""

from __future__ import annotations

import argparse  # noqa: F401
import concurrent.futures  # noqa: F401
import datetime  # noqa: F401
import hashlib  # noqa: F401
import importlib.metadata as importlib_metadata
import importlib.util as _importlib_util
from io import StringIO  # noqa: F401
import json
import logging
import math  # noqa: F401
import os  # noqa: F401
from pathlib import Path
import re
import sys
import threading  # noqa: F401
import tkinter as tk  # noqa: F401
import tkinter.font as tkfont  # noqa: F401
from tkinter import filedialog, messagebox, ttk  # noqa: F401
import traceback  # noqa: F401
from types import SimpleNamespace  # noqa: F401
import unicodedata  # noqa: F401
import uuid  # noqa: F401

import fabio
import matplotlib  # noqa: F401
from matplotlib.backends.backend_tkagg import (  # noqa: F401
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)
import numpy as np
import pandas as pd  # noqa: F401
import pyFAI  # noqa: F401

from ..constants import (  # noqa: F401
    NIST_SRM3600_DATA,
    STANDARD_REGISTRY,
    get_reference_data,
    water_dsdw,
)
from ..core.buffer_subtraction import subtract_buffer  # noqa: F401
from ..core.calibration import estimate_k_factor_robust  # noqa: F401
from ..core.calibration_context import (  # noqa: F401
    CalibrationContext,
    builtin_reference_identity,
    canonical_reference_sha256,
    normalize_standard_key,
    sha256_file,
)
from ..core.calibration_profile import (  # noqa: F401
    CALIBRATION_PROFILE_SCHEMA as _CORE_CALIBRATION_PROFILE_SCHEMA,
    CalibrationProfile as _CoreCalibrationProfile,
)
from ..core.calibration_record import (  # noqa: F401
    CALIBRATION_RECORD_SCHEMA,
    build_calibration_uncertainty_payload as _core_build_calibration_uncertainty_payload,
    read_calibration_record as _core_read_calibration_record,
    resolve_sample_thickness_config as _core_resolve_sample_thickness_config,
    write_calibration_record as _core_write_calibration_record,
)
from ..core.detector_reduction import (  # noqa: F401
    normalize_detector_frame,
    validate_blank_transmission,
)
from ..core.discovery import discover_dataset as _core_discover_dataset  # noqa: F401
from ..core.execution_policy import (  # noqa: F401
    parse_run_policy,
    resolve_output_path_for_write,
    should_skip_all_existing,
)
from ..core.fluorescence_subtraction import (  # noqa: F401
    combine_sequential_standard_uncertainties,
    parse_fluorescence_method,
    subtract_fluorescence,
)
from ..core.intensity_state import (  # noqa: F401
    require_absolute_input_for_buffer_subtraction,
    require_absolute_input_for_fluorescence_subtraction,
    require_relative_input_for_absolute_scaling,
    serialize_correction_ledger,
)
from ..core.material_attenuation import (  # noqa: F401
    NIST_30_KEV_TABLE,
    NOMINAL_MATERIALS,
    WT_FRACTION_BASIS,
    calculate_material_attenuation,
    calculate_nominal_material_attenuation,
    identify_nominal_material,
    parse_weight_composition_string,
    provenance_sha256,
)
from ..core.normalization import (  # noqa: F401
    compute_norm_factor as _core_compute_norm_factor,
)
from ..core.preflight import evaluate_preflight_gate  # noqa: F401
from ..core.reference_matching import (  # noqa: F401
    build_reference_library as _core_build_reference_library,
    reference_score as _core_reference_score,
    select_best_reference as _core_select_best_reference,
)
from ..core.session_grouper import (  # noqa: F401
    AcquisitionGroup as _CoreAcquisitionGroup,
    cluster_by_acquisition_time as _core_cluster_by_acquisition_time,
)
from ..core.workbench_preflight_gate import (  # noqa: F401
    approve_preflight,
    choose_initial_window_geometry,
    format_mu_for_batch,
    require_current_preflight,
)
from ..io.calibrated2d import (  # noqa: F401
    SCHEMA_VERSION as CALIBRATED2D_SCHEMA_VERSION,
    Calibrated2DExportConfig,
    build_absolute_detector_image,
    make_sample_id,
    write_calibrated2d_package,
)
from ..io.detector_images import (
    load_detector_header as _core_load_detector_header,
    load_detector_image as _core_load_detector_image,
)
from ..io.parsers import (  # noqa: F401
    canonicalize_q_unit as _core_canonicalize_q_unit,
    parse_header_values as _core_parse_header_values,
    profile_intensity as _core_profile_intensity,
    profile_uncertainty as _core_profile_uncertainty,
    q_axis_kind as _core_q_axis_kind,
    read_external_1d_profile as _core_read_external_1d_profile,
)
from ..io.writers import write_cansas1d_xml, write_nxcansas_h5  # noqa: F401
from .help import ContextToolTip, apply_help_text, install_context_help  # noqa: F401

# Optional xraydb-backed universal mu calculator
try:
    from ..core.mu_calculator import (  # noqa: F401
        MATERIAL_PRESETS,
        XRAYDB_VERSION,
        calculate_mu,
        mu_rho_single,
        parse_composition_string,
    )
except ImportError:
    XRAYDB_VERSION = "unavailable"
    calculate_mu = None
    mu_rho_single = None
    parse_composition_string = None
    MATERIAL_PRESETS = None

# Optional Sun-Valley Win11 theme backend
try:
    import sv_ttk as _sv_ttk
except ImportError:
    _sv_ttk = None

APP_NAME = "SAXSAbs Workbench"


def _read_package_version() -> str:
    """Keep the workbench version aligned with the packaged library version."""
    version_file = Path(__file__).resolve().parent.parent / "__init__.py"
    try:
        text = version_file.read_text(encoding="utf-8")
    except OSError:
        text = ""
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match:
        return match.group(1)
    try:
        metadata_version = importlib_metadata.version("saxsabs")
        if metadata_version:
            return metadata_version
    except Exception:
        pass
    try:
        import saxsabs

        package_version = getattr(saxsabs, "__version__", None)
    except Exception:
        package_version = None
    return str(package_version) if package_version else "unknown"


APP_VERSION = _read_package_version()
DEFAULT_STANDARD_THICKNESS_MM = 1.055
DEFAULT_SAMPLE_MU_CM_INV = None
DEFAULT_SAMPLE_THICKNESS_MODE = "fixed"
WORKBENCH_FORMULA_VERSION = "v3_nist_blank_exposure_matched"
MAX_BATCH_WORKERS = 32
MAX_OUTPUT_STEM_LENGTH = 120
DEFAULT_LEGACY_RESUME_ENABLED = False
WORKBENCH_MIN_SIZE = (900, 600)
OUTPUT_FORMAT_TOKENS = ("tsv", "csv", "cansas_xml", "nxcansas_h5")
EXTERNAL_1D_FILE_PATTERN = "*.dat *.txt *.chi *.csv *.xml *.h5 *.hdf5 *.hdf *.nxs"

logger = logging.getLogger("saxsabs.workbench")
SUPPORTED_LANGUAGES = ("en", "zh")
FLOAT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
HC_KEV_A = 12.398419843320025  # E(keV) * lambda(A)
MONITOR_NORM_MODES = ("rate", "integrated")

ToolTip = ContextToolTip


def _load_saxs_mpl_style():
    """Return the shared ``saxs_mpl_style`` module preserving module identity."""
    existing = sys.modules.get("saxs_mpl_style")
    if existing is not None:
        return existing
    try:
        import saxs_mpl_style as _style_mod

        return _style_mod
    except ImportError:
        pass

    pkg_dir = Path(__file__).resolve().parent.parent
    candidates = [pkg_dir.parent / "saxs_mpl_style.py"]
    if pkg_dir.parent.name.casefold() == "src":
        candidates.append(pkg_dir.parent.parent / "saxs_mpl_style.py")
    for candidate in candidates:
        if candidate.is_file():
            spec = _importlib_util.spec_from_file_location("saxs_mpl_style", candidate)
            if spec is not None and spec.loader is not None:
                mod = _importlib_util.module_from_spec(spec)
                sys.modules["saxs_mpl_style"] = mod
                try:
                    spec.loader.exec_module(mod)
                except Exception:
                    sys.modules.pop("saxs_mpl_style", None)
                    raise
                return mod

    from . import style as _style_mod

    return _style_mod


saxs_mpl_style = _load_saxs_mpl_style()


def theme_backend_available() -> bool:
    return _sv_ttk is not None


def apply_ios_theme(root) -> bool:
    if _sv_ttk is not None:
        _sv_ttk.set_theme("light")
        return True
    if root is not None:
        try:
            root._saxsabs_theme_unavailable = True
        except Exception:
            pass
    return False


def promote_primary_buttons(_root):
    return None  # sv_ttk handles Accent.TButton natively


def toggle_theme(root) -> bool:
    if _sv_ttk is None:
        app = getattr(root, "_app_ref", None)
        if app is not None:
            callback = getattr(app, "_report_theme_unavailable", None)
            if callback is not None:
                callback()
        else:
            try:
                root._saxsabs_theme_unavailable = True
            except Exception:
                pass
        return False
    _sv_ttk.toggle_theme()
    app = getattr(root, "_app_ref", None)
    if app is not None:
        app._sync_native_widget_colors()
    return True


def load_session(path):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return _validate_session_payload(payload)


def session_geometry(session_payload):
    if not isinstance(session_payload, dict):
        return {}
    geom = session_payload.get("geometry", {})
    return geom if isinstance(geom, dict) else {}


def _validate_session_payload(payload):
    """Validate session fields before they can mutate Workbench state.

    Session files are user-authored provenance inputs.  Missing optional fields
    remain backward compatible, while present schema, numeric, and geometry
    values are rejected explicitly instead of being coerced to NaN or silently
    interpreted relative to the process CWD.
    """
    if not isinstance(payload, dict):
        raise ValueError("session payload must be a JSON object")
    schema = payload.get("schema")
    if schema is not None and str(schema).strip() not in {
        "saxsabs.session.v1",
        "saxsabs.workbench.session.v1",
    }:
        raise ValueError(f"unsupported session schema: {schema!r}")
    geometry = payload.get("geometry")
    if geometry is not None:
        if not isinstance(geometry, dict):
            raise ValueError("session geometry must be an object")
        for key in ("px_mm", "wl_A", "dist_mm"):
            if key not in geometry or geometry[key] is None:
                continue
            try:
                value = float(geometry[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"session geometry {key} must be numeric") from exc
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"session geometry {key} must be finite and > 0")
    calibration = payload.get("calibration", {})
    if calibration is not None and not isinstance(calibration, dict):
        raise ValueError("session calibration must be an object")
    calibration = calibration if isinstance(calibration, dict) else {}
    k_value = calibration.get("k_factor", payload.get("k_factor"))
    if k_value is not None:
        try:
            k_numeric = float(k_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("session k_factor must be numeric") from exc
        if not np.isfinite(k_numeric) or k_numeric <= 0:
            raise ValueError("session k_factor must be finite and > 0")
    path_fields = {
        "data_path",
        "poni_path",
        "bg_path",
        "dark_path",
        "std_path",
        "calibration_record_path",
        "record_path",
    }
    for key in path_fields:
        value = payload.get(key)
        if value is not None and not isinstance(value, (str, Path)):
            raise ValueError(f"session {key} must be a path string")
    for key in path_fields:
        value = calibration.get(key)
        if value is not None and not isinstance(value, (str, Path)):
            raise ValueError(f"session calibration {key} must be a path string")
    return payload


def _profile_intensity(profile):
    return _core_profile_intensity(profile)


def _profile_uncertainty(profile):
    return _core_profile_uncertainty(profile)


def _workbench_load_detector_image(path, *, dtype=np.float64):
    """Copy pixels/header through the shared loader, keeping fabio.open patchable."""
    return _core_load_detector_image(path, dtype=dtype, open_image_fn=fabio.open)


def _workbench_load_detector_header(path):
    return _core_load_detector_header(path, open_image_fn=fabio.open)


def _workbench_load_detector_pixels(path, *, dtype=np.float64):
    return _workbench_load_detector_image(path, dtype=dtype).data


def _calibrated2d_package_paths(root_dir, sample_id):
    root = Path(root_dir)
    return {
        "image": root / "images" / f"{sample_id}_cal2d.edf",
        "mask_npy": root / "masks" / f"{sample_id}_mask.npy",
        "mask_edf": root / "masks" / f"{sample_id}_mask.edf",
        "poni": root / "geometry" / f"{sample_id}.poni",
        "metadata": root / "metadata" / f"{sample_id}_cal2d.json",
    }


_CAL2D_EXPECTED_UNSET = object()


def _cal2d_contract_value(value):
    if isinstance(value, dict):
        return {str(key): _cal2d_contract_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_cal2d_contract_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _allocate_calibrated2d_rerun_id(root_dir, sample_id, max_attempts=9999):
    """Allocate one collision-free package ID without touching an existing five-file set."""
    if not any(path.exists() for path in _calibrated2d_package_paths(root_dir, sample_id).values()):
        return sample_id
    for index in range(1, int(max_attempts) + 1):
        candidate = f"{sample_id}_rerun{index}"
        paths = _calibrated2d_package_paths(root_dir, candidate)
        if not any(path.exists() for path in paths.values()):
            return candidate
    raise FileExistsError(
        f"could not allocate calibrated 2D rerun package after {max_attempts} attempts: {sample_id}"
    )


def _validate_existing_calibrated2d_package(
    root_dir,
    sample_id,
    *,
    expected_image=None,
    expected_mask=_CAL2D_EXPECTED_UNSET,
    expected_poni_path=None,
    expected_metadata=None,
):
    paths = _calibrated2d_package_paths(root_dir, sample_id)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError(
            "incomplete existing calibrated 2D package; missing files: " + "; ".join(missing)
        )

    for label, package_path in paths.items():
        try:
            size = package_path.stat().st_size
        except OSError as exc:
            raise ValueError(
                f"unreadable existing calibrated 2D package file ({label}): {package_path}: {exc}"
            ) from exc
        if size <= 0:
            raise ValueError(
                f"truncated existing calibrated 2D package file ({label}): {package_path} is empty"
            )

    metadata_path = paths["metadata"]
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        raise ValueError(
            f"invalid existing calibrated 2D metadata: {metadata_path}: {exc}"
        ) from exc
    if metadata.get("schema") != CALIBRATED2D_SCHEMA_VERSION:
        raise ValueError(
            "invalid existing calibrated 2D metadata schema: "
            f"{metadata.get('schema')!r}"
        )

    try:
        image_data = np.asarray(_workbench_load_detector_pixels(paths["image"], dtype=None))
    except Exception as exc:
        raise ValueError(f"unreadable calibrated 2D EDF image: {paths['image']}: {exc}") from exc
    if image_data.ndim != 2 or image_data.size == 0 or not np.any(np.isfinite(image_data)):
        raise ValueError("invalid calibrated 2D EDF image: expected a non-empty finite 2D array")

    try:
        mask_npy = np.asarray(np.load(paths["mask_npy"], allow_pickle=False))
    except Exception as exc:
        raise ValueError(f"unreadable calibrated 2D NPY mask: {paths['mask_npy']}: {exc}") from exc
    try:
        mask_edf = np.asarray(_workbench_load_detector_pixels(paths["mask_edf"], dtype=None))
    except Exception as exc:
        raise ValueError(f"unreadable calibrated 2D EDF mask: {paths['mask_edf']}: {exc}") from exc
    if mask_npy.ndim != 2 or mask_edf.ndim != 2:
        raise ValueError("invalid calibrated 2D masks: expected 2D arrays")
    if image_data.shape != mask_npy.shape or image_data.shape != mask_edf.shape:
        raise ValueError(
            "calibrated 2D package shape mismatch: "
            f"image={image_data.shape}, mask_npy={mask_npy.shape}, mask_edf={mask_edf.shape}"
        )
    for label, mask_data in (("mask_npy", mask_npy), ("mask_edf", mask_edf)):
        try:
            is_binary = bool(np.all(np.isin(mask_data, (0, 1))))
        except (TypeError, ValueError):
            is_binary = False
        if not is_binary:
            raise ValueError(f"invalid calibrated 2D {label}: mask values must be 0 or 1")
    if not np.array_equal(mask_npy, mask_edf):
        raise ValueError("calibrated 2D mask content mismatch between mask_npy and mask_edf")

    try:
        poni_text = paths["poni"].read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"unreadable calibrated 2D PONI: {paths['poni']}: {exc}") from exc
    if "poni_version:" not in poni_text.lower() or "detector:" not in poni_text.lower():
        raise ValueError("invalid calibrated 2D PONI: missing poni_version or Detector")

    qc = metadata.get("qc")
    if isinstance(qc, dict):
        expected_image_shape = qc.get("image_shape")
        expected_mask_shape = qc.get("mask_shape")
        if expected_image_shape is not None and tuple(expected_image_shape) != image_data.shape:
            raise ValueError("calibrated 2D metadata/image shape mismatch")
        if expected_mask_shape is not None and tuple(expected_mask_shape) != mask_npy.shape:
            raise ValueError("calibrated 2D metadata/mask shape mismatch")

    files = metadata.get("files")
    if not isinstance(files, dict):
        raise ValueError("invalid existing calibrated 2D metadata: missing files mapping")
    expected_refs = {
        "calibrated_image": paths["image"],
        "mask_npy": paths["mask_npy"],
        "mask_edf": paths["mask_edf"],
        "poni": paths["poni"],
    }
    for key, expected in expected_refs.items():
        reference = files.get(key)
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"invalid existing calibrated 2D metadata: missing files.{key}")
        resolved = (metadata_path.parent / reference).resolve()
        if resolved != expected.resolve():
            raise ValueError(
                f"invalid existing calibrated 2D metadata reference for {key}: {reference}"
            )

    if expected_image is not None:
        expected_image_data = np.asarray(expected_image)
        if expected_image_data.shape != image_data.shape:
            raise ValueError(
                "calibrated 2D current image shape mismatch: "
                f"existing={image_data.shape}, current={expected_image_data.shape}"
            )
        dtype_name = (
            (expected_metadata or {}).get("source", {}).get("cal2d_dtype")
            if isinstance(expected_metadata, dict)
            else None
        )
        try:
            expected_image_data = expected_image_data.astype(
                np.dtype(dtype_name or image_data.dtype),
                copy=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid current calibrated 2D dtype: {dtype_name!r}") from exc
        if not np.array_equal(image_data, expected_image_data, equal_nan=True):
            raise ValueError("calibrated 2D image content mismatch with current calculation")

    if expected_mask is not _CAL2D_EXPECTED_UNSET:
        if expected_mask is None:
            current_mask = np.zeros(image_data.shape, dtype=np.uint8)
        else:
            current_mask = np.asarray(expected_mask)
            if current_mask.shape != image_data.shape:
                raise ValueError(
                    "calibrated 2D current mask shape mismatch: "
                    f"existing={image_data.shape}, current={current_mask.shape}"
                )
            current_mask = np.where(current_mask != 0, 1, 0).astype(np.uint8)
        if not np.array_equal(mask_npy, current_mask):
            raise ValueError("calibrated 2D mask content mismatch with current mask")

    if expected_poni_path is not None:
        current_poni = Path(expected_poni_path)
        if not current_poni.is_file():
            raise ValueError(f"current calibrated 2D PONI is not a regular file: {current_poni}")
        try:
            poni_matches = paths["poni"].read_bytes() == current_poni.read_bytes()
        except OSError as exc:
            raise ValueError(f"unable to compare current calibrated 2D PONI: {exc}") from exc
        if not poni_matches:
            raise ValueError("calibrated 2D PONI content mismatch with current geometry")

    if expected_metadata is not None:
        if not isinstance(expected_metadata, dict):
            raise ValueError("current calibrated 2D metadata contract must be a mapping")
        binding_keys = (
            "calibration_context_fingerprint",
            "normalization",
            "background",
            "integration_policy",
            "flat_path",
            "source",
        )
        for key in binding_keys:
            if key not in expected_metadata:
                raise ValueError(f"current calibrated 2D metadata contract is missing {key}")
            if _cal2d_contract_value(metadata.get(key)) != _cal2d_contract_value(
                expected_metadata[key]
            ):
                raise ValueError(f"calibrated 2D metadata binding mismatch for {key}")
    return paths


# Runtime globals that tests or callers may monkeypatch on the root SASAbs facade.
_PATCHABLE_NAMES: frozenset[str] = frozenset(
    {
        "Path",
        "importlib_metadata",
        "tk",
        "tkfont",
        "ttk",
        "filedialog",
        "messagebox",
        "os",
        "fabio",
        "pyFAI",
        "matplotlib",
        "saxs_mpl_style",
        "_sv_ttk",
        "get_reference_data",
        "water_dsdw",
        "estimate_k_factor_robust",
        "subtract_buffer",
        "subtract_fluorescence",
        "combine_sequential_standard_uncertainties",
        "parse_fluorescence_method",
        "parse_run_policy",
        "resolve_output_path_for_write",
        "should_skip_all_existing",
        "evaluate_preflight_gate",
        "approve_preflight",
        "choose_initial_window_geometry",
        "format_mu_for_batch",
        "require_current_preflight",
        "require_absolute_input_for_buffer_subtraction",
        "require_absolute_input_for_fluorescence_subtraction",
        "require_relative_input_for_absolute_scaling",
        "serialize_correction_ledger",
        "write_cansas1d_xml",
        "write_nxcansas_h5",
        "write_calibrated2d_package",
        "build_absolute_detector_image",
        "make_sample_id",
        "Calibrated2DExportConfig",
        "CALIBRATED2D_SCHEMA_VERSION",
        "_core_canonicalize_q_unit",
        "_core_q_axis_kind",
        "_core_parse_header_values",
        "_core_profile_intensity",
        "_core_profile_uncertainty",
        "_core_read_external_1d_profile",
        "_core_load_detector_image",
        "_core_load_detector_header",
        "_core_compute_norm_factor",
        "normalize_detector_frame",
        "validate_blank_transmission",
        "CalibrationContext",
        "builtin_reference_identity",
        "canonical_reference_sha256",
        "normalize_standard_key",
        "sha256_file",
        "_core_build_calibration_uncertainty_payload",
        "_core_read_calibration_record",
        "_core_resolve_sample_thickness_config",
        "_core_write_calibration_record",
        "_core_build_reference_library",
        "_core_reference_score",
        "_core_select_best_reference",
        "_core_cluster_by_acquisition_time",
        "_CoreAcquisitionGroup",
        "_core_discover_dataset",
        "_CORE_CALIBRATION_PROFILE_SCHEMA",
        "_CoreCalibrationProfile",
        "_workbench_load_detector_image",
        "_workbench_load_detector_header",
        "_workbench_load_detector_pixels",
        "_profile_intensity",
        "_profile_uncertainty",
        "_calibrated2d_package_paths",
        "_allocate_calibrated2d_rerun_id",
        "_validate_existing_calibrated2d_package",
        "load_session",
        "session_geometry",
        "_validate_session_payload",
        "install_context_help",
        "apply_help_text",
        "ContextToolTip",
        "ToolTip",
        "theme_backend_available",
        "apply_ios_theme",
        "promote_primary_buttons",
        "toggle_theme",
        "XRAYDB_VERSION",
        "calculate_mu",
        "mu_rho_single",
        "parse_composition_string",
        "MATERIAL_PRESETS",
        "NIST_30_KEV_TABLE",
        "NOMINAL_MATERIALS",
        "WT_FRACTION_BASIS",
        "calculate_material_attenuation",
        "calculate_nominal_material_attenuation",
        "identify_nominal_material",
        "parse_weight_composition_string",
        "provenance_sha256",
    }
)
