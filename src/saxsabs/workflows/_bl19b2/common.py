"""Shared data structures, constants, hashing, and atomic I/O for BL19B2 workflows."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from saxsabs.constants import get_reference_data
from saxsabs.core.calibration_context import normalize_standard_key


SCHEMA_VERSION = "saxsabs.bl19b2_abs2d.v4"
FORMULA_VERSION = "v3_monitor_mode_background_i0_only"
INTENSITY_UNIT = "cm^-1"
UNCERTAINTY_MASK_POLICY = "masked_pixels_zeroed_excluded_from_summaries_v1"
SRM3600_THICKNESS_CM = 0.1055
BACKGROUND_TRANSMISSION_TOLERANCE = 0.02
DEFAULT_MAX_BEER_LAMBERT_TRANSMISSION = 0.999
DEFAULT_MIN_BEER_LAMBERT_TRANSMISSION = 0.001
INSTRUMENT_RELATIVE_TOLERANCE = 0.005
BEAM_CENTER_TOLERANCE_PX = 1.0
EXCLUDED_SAMPLE_PARTS = {"reference_saxs", "csv_output", "sum", "test"}
EXCLUDED_PREFIXES = ("processed_",)

K_STD_SEMANTICS = "inlier ratio scatter; not combined K uncertainty"
_K_CALIBRATION_KEYS = (
    "k_factor",
    "k_std",
    "k_std_semantics",
    "k_statistical_standard_uncertainty",
    "k_standard_uncertainty",
    "k_expanded_uncertainty",
    "coverage_factor",
    "reference_coverage_factor",
    "uncertainty_status",
    "expanded_uncertainty_status",
    "k_independent_standard_uncertainty",
    "k_alpha_relative_sensitivity",
    "k_calibration_background_monitor_relative_sensitivity",
    "uncertainty_components",
    "uncertainty_unknown_components",
    "parallelism_max_relative_deviation",
    "parallelism_relative_tolerance",
    "parallelism_check_passed",
)
_UNCERTAINTY_DATASETS = {
    "statistical": "statistical",
    "k": "k",
    "standard": "standard",
    "transmission": "transmission",
    "monitor": "monitor",
    "thickness": "thickness",
    "mu": "mu",
    "alpha": "alpha",
    "combined_standard": "combined_standard_uncertainty",
    "expanded": "expanded_uncertainty",
}
_K_ESTIMATION_DIAGNOSTIC_KEYS = (
    "parallelism_qc_method",
    "parallelism_tolerance_source",
    "k_statistical_standard_uncertainty_method",
    "k_statistical_standard_uncertainty_assumptions",
    "k_standard_uncertainty_scope",
    "k_standard_uncertainty_assumes_independent_components",
)


@dataclass(frozen=True)
class BL19B2Header:
    exposure_s: float | None = None
    monitor: float | None = None
    transmission: float | None = None
    energy_kev: float | None = None
    distance_mm: float | None = None
    beam_x_px: float | None = None
    beam_y_px: float | None = None
    pixel_size_m: float | None = None
    raw_fields: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FrameClassification:
    status: str
    reason: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class OutputPaths:
    h5: Path
    edf: Path
    metadata: Path
    preview: Path


@dataclass(frozen=True)
class ReferencePaths:
    dark: Path
    background: Path
    standard: Path
    direct: Path | None = None
    mask: Path | None = None


class SourceChangedDuringReadError(RuntimeError):
    """Raised when a detector source is not stable across one logical read."""


class _PreMutationValidationError(ValueError):
    """Validation error raised before any package output has been modified."""


@dataclass(frozen=True)
class DetectorSourceSnapshot:
    """Pixels, header, and identity captured from the same stable source state."""

    path: Path
    image: np.ndarray
    header: BL19B2Header
    identity: dict[str, Any]


@dataclass(frozen=True)
class PydidasCalibration:
    source_path: Path
    detector_name: str
    distance_m: float
    poni1_m: float
    poni2_m: float
    pixel1_m: float
    pixel2_m: float
    rot1: float
    rot2: float
    rot3: float
    wavelength_m: float
    mask_path: Path | None = None


@dataclass(frozen=True)
class BL19B2Abs2DConfig:
    input_root: Path
    poni_path: Path | None = None
    pydidas_cali_yaml: Path | None = None
    mask_path: Path | None = None
    dark_path: Path | None = None
    background_path: Path | None = None
    standard_path: Path | None = None
    direct_path: Path | None = None
    output_root: Path | None = None
    mu_cm_inv: float | None = None
    sample_thickness_cm: float | None = None
    monitor_mode: str | None = None
    transmission_abs_uncertainty: float | None = None
    monitor_relative_standard_uncertainty: float | None = None
    sample_thickness_relative_standard_uncertainty: float | None = None
    standard_thickness_relative_standard_uncertainty: float | None = None
    mu_relative_standard_uncertainty: float | None = None
    alpha_standard_uncertainty: float | None = None
    alpha: float = 1.0
    q_window: tuple[float, float] = (0.01, 0.2)
    npt: int = 1000
    dtype: str = "float32"
    dry_run: bool = False
    max_frames: int | None = None
    overwrite: bool = False
    write_preview: bool = True
    standard_thickness_cm: float | None = None
    standard_key: str = "SRM3600"
    correct_solid_angle_for_k: bool = True
    polarization_factor: float | None = None
    dark_hot_pixel_threshold: float = 10.0
    standard_transmission_abs_uncertainty: float | None = None
    standard_monitor_relative_standard_uncertainty: float | None = None
    calibration_background_monitor_relative_standard_uncertainty: float | None = None
    system_coverage_factor: float | None = None
    include_manifest_path: Path | None = None
    thickness_derivation_path: Path | None = None

    def resolved_output_root(self) -> Path:
        if self.output_root is not None:
            return Path(self.output_root)
        return Path(self.input_root).parent / f"{Path(self.input_root).name}_absolute_corrected_2D"


@dataclass(frozen=True)
class StandardCalibration:
    k_factor: float
    k_std: float
    q_min_overlap: float
    q_max_overlap: float
    points_used: int
    points_total: int
    standard_thickness_cm: float
    norm_standard: float
    norm_background: float
    bg_transmission_used: float
    standard_thickness_source: str
    warnings: tuple[str, ...] = ()
    k_statistical_standard_uncertainty: float | None = None
    k_standard_uncertainty: float | None = None
    k_expanded_uncertainty: float | None = None
    coverage_factor: float | None = None
    reference_coverage_factor: float | None = None
    uncertainty_status: str = "partial"
    expanded_uncertainty_status: str = "unavailable"
    k_independent_standard_uncertainty: float | None = None
    k_alpha_relative_sensitivity: float | None = None
    k_calibration_background_monitor_relative_sensitivity: float | None = None
    uncertainty_components: dict[str, float | None] = field(default_factory=dict)
    uncertainty_unknown_components: tuple[str, ...] = ()
    parallelism_max_relative_deviation: float | None = None
    parallelism_relative_tolerance: float | None = None
    parallelism_check_passed: bool | None = None
    parallelism_qc_method: str | None = None
    parallelism_tolerance_source: str | None = None
    k_statistical_standard_uncertainty_method: str | None = None
    k_statistical_standard_uncertainty_assumptions: tuple[str, ...] | None = None
    k_standard_uncertainty_scope: str | None = None
    k_standard_uncertainty_assumes_independent_components: bool | None = None


@dataclass(frozen=True)
class MaskInfo:
    mask: np.ndarray
    npy_path: Path
    edf_path: Path
    checksum_sha256: str
    user_mask_path: Path | None
    user_mask_pixels: int
    detector_mask_pixels: int
    dark_hot_pixels: int
    combined_mask_pixels: int
    dark_hot_pixel_threshold: float


@dataclass(frozen=True)
class ProvenancePaths:
    run_command: Path
    processing_environment: Path
    code_state: Path
    provenance_summary: Path


@dataclass(frozen=True)
class IncludeManifestInfo:
    source_path: Path
    sha256: str
    relative_paths: tuple[Path, ...]
    content: bytes = field(repr=False)
    copied_path: Path | None = None


@dataclass(frozen=True)
class ThicknessDerivationInfo:
    source_path: Path
    sha256: str
    fixed_thickness_cm: float
    payload: dict[str, Any]
    content: bytes = field(repr=False)
    copied_path: Path | None = None


@dataclass(frozen=True)
class RunControlInputs:
    include_manifest: IncludeManifestInfo | None = None
    thickness_derivation: ThicknessDerivationInfo | None = None


def _facade_attr(name: str, default: Any) -> Any:
    """Resolve an attribute through ``bl19b2_abs2d`` so test monkeypatches apply."""
    facade = sys.modules.get("saxsabs.workflows.bl19b2_abs2d")
    if facade is None:
        return default
    return getattr(facade, name, default)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _is_finite_positive(value: float | None) -> bool:
    return value is not None and math.isfinite(float(value)) and float(value) > 0


def natural_key(path: str | Path) -> list[Any]:
    text = str(path)
    parts = re.split(r"(\d+)", text)
    return [int(part) if part.isdigit() else part.casefold() for part in parts]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _array_sha256(image: np.ndarray) -> str:
    arr = np.asarray(image)
    canonical = np.ascontiguousarray(arr.astype(arr.dtype.name, copy=False))
    h = hashlib.sha256()
    h.update(str(canonical.shape).encode("ascii"))
    h.update(canonical.dtype.name.encode("ascii"))
    h.update(canonical.tobytes(order="C"))
    return h.hexdigest()


def _mask_checksum(mask: np.ndarray) -> str:
    arr = np.asarray(mask, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def _canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _processing_signature_digest(payload: dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        raise ValueError("processing_signature_payload must be an object")
    return _canonical_hash(payload)


def _package_version(distribution_name: str) -> str | None:
    try:
        return importlib_metadata.version(distribution_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _stable_file_fingerprint(path: str | Path) -> dict[str, int | str]:
    """Hash a file while verifying that its size and mtime stay unchanged."""
    source = Path(path)
    try:
        before = source.stat()
        sha256 = _file_sha256(source)
        after = source.stat()
    except OSError as exc:
        raise SourceChangedDuringReadError(
            f"detector source became unavailable while being read: {source}"
        ) from exc
    before_stat = (int(before.st_size), int(before.st_mtime_ns))
    after_stat = (int(after.st_size), int(after.st_mtime_ns))
    if before_stat != after_stat:
        raise SourceChangedDuringReadError(
            f"detector source changed while being hashed: {source}"
        )
    return {
        "sha256": sha256,
        "size_bytes": after_stat[0],
        "mtime_ns": after_stat[1],
    }


def _read_stable_control_file(path: str | Path, *, label: str) -> tuple[bytes, str]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"{label} not found or not a regular file: {source}")
    before = source.stat()
    content = source.read_bytes()
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise SourceChangedDuringReadError(f"{label} changed while being read: {source}")
    return content, hashlib.sha256(content).hexdigest()


def _header_identity(header: BL19B2Header) -> dict[str, Any]:
    return {
        "exposure_s": header.exposure_s,
        "monitor": header.monitor,
        "transmission": header.transmission,
        "energy_kev": header.energy_kev,
        "distance_mm": header.distance_mm,
        "beam_x_px": header.beam_x_px,
        "beam_y_px": header.beam_y_px,
        "pixel_size_m": header.pixel_size_m,
        "raw_fields": dict(sorted(header.raw_fields.items())),
    }


def _frame_signature(processing_signature: str, source_identity: dict[str, Any]) -> str:
    return _canonical_hash(
        {
            "processing_signature": processing_signature,
            "source_identity": source_identity,
        }
    )


def _staged_frame_path(path: Path) -> Path:
    return path.with_name(f".saxsabs-stage-{path.name}")


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _discard_interrupted_write(path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        # All calls are protected by the package lock. This is an interrupted
        # private write, never a published scientific output.
        if temporary.is_symlink() or not temporary.is_file():
            raise FileExistsError(f"invalid temporary integration artifact: {temporary}")
        temporary.unlink()


def _write_new_or_verify(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _discard_interrupted_write(path)
    temporary = path.with_name(f".{path.name}.tmp")
    if path.exists():
        if not path.is_file() or path.read_bytes() != data:
            raise ValueError(f"existing integration artifact differs; refusing overwrite: {path}")
        return
    temporary.write_bytes(data)
    temporary.replace(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _write_csv(
    path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        ordered: list[str] = []
        for row in rows:
            for key in row.keys():
                if key not in ordered:
                    ordered.append(key)
        fieldnames = ordered
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _write_edf_array(path: Path, data: np.ndarray, header: dict[str, str] | None = None) -> None:
    try:
        from fabio.edfimage import EdfImage
    except ImportError as exc:  # pragma: no cover
        raise ImportError("fabio is required for BL19B2 EDF output") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    EdfImage(data=data, header=header or {}).write(str(path))


def _optional_path_text(value: str | Path | None) -> str:
    return "" if value is None else str(Path(value))


def _resolve_standard_reference_data(
    standard_key: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    canonical_key = normalize_standard_key(standard_key)
    if canonical_key == "SRM3600":
        return None, None
    return get_reference_data(canonical_key)


def _resolve_standard_thickness_cm(config: BL19B2Abs2DConfig) -> tuple[float, str]:
    is_srm3600 = normalize_standard_key(config.standard_key) == "SRM3600"
    if is_srm3600:
        if config.standard_thickness_cm is not None and not math.isclose(
            float(config.standard_thickness_cm),
            SRM3600_THICKNESS_CM,
            rel_tol=0.0,
            abs_tol=np.finfo(np.float64).eps,
        ):
            raise ValueError(
                "SRM 3600 standard_thickness_cm must equal the certified 0.1055 cm"
            )
        return SRM3600_THICKNESS_CM, "nist_srm3600_certificate"
    if config.standard_thickness_cm is None:
        raise ValueError(
            "standard_thickness_cm is required for standards other than SRM 3600"
        )
    return float(config.standard_thickness_cm), "user_config"
