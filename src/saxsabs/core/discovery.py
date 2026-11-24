"""Smart dataset asset discovery, session grouping, and reference pairing.

Provides fast, deterministic classification of 2D SAXS detector frames,
calibration references (standard, background/blank, dark, direct beam),
geometry/mask/flat files, 1D profiles, and saved calibration profiles.

All optional detector I/O dependencies (``tifffile``, ``fabio``) are imported
lazily so this module remains usable in minimal installations.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from saxsabs.core._validation import coerce_nonnegative_float, coerce_strict_int
from saxsabs.core.reference_matching import (
    DEFAULT_MAX_SCORE_THRESHOLD,
    DEFAULT_MIN_MATCHED_FIELDS,
    NO_USABLE_REFERENCE_SCORE,
    score_reference_candidate,
)
from saxsabs.core.session_grouper import AcquisitionGroup, cluster_by_acquisition_time
from saxsabs.io.detector_images import load_detector_header, load_detector_image
from saxsabs.io.parsers import parse_header_values_with_meta


DETECTOR_IMAGE_EXTENSIONS = frozenset({".tif", ".tiff", ".edf", ".cbf"})
PROFILE_1D_EXTENSIONS = frozenset({".dat", ".txt", ".chi", ".csv", ".tsv", ".xml"})
GEOMETRY_YAML_EXTENSIONS = frozenset({".yaml", ".yml"})
ARRAY_AUX_EXTENSIONS = frozenset({".npy", ".edf", ".tif", ".tiff", ".cbf"})

_IGNORED_DIR_PARTS = frozenset(
    {
        "__pycache__",
        ".git",
        "csv_output",
        "previews",
        "images_h5",
        "images_edf",
        "integration",
        "logs",
        "manifests",
        "qc",
    }
)
_IGNORED_DIR_PREFIXES = ("processed_",)

_REPORT_CSV_MARKERS = (
    "manifest",
    "batch_report",
    "inventory",
    "frame_qc",
    "rejected",
    "warning",
    "checksum",
    "reference_selection",
    "standard_k_report",
    "pydidas_pyfai_index",
    "profiles_matrix",
    "mean_profile",
)

_BL19B2_FIELD_RE = re.compile(
    r"#\s*([^=#:\r\n]+?)\s*(?:=|:)\s*([^#\r\n]+)"
    r"|#\s*(Exposure_time|Exposure_period|Pixel_size)\s+([^#\r\n]+)",
    re.IGNORECASE,
)
_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

_MASK_NAME_RE = re.compile(r"(?:^|[^a-z0-9])mask(?:$|[^a-z0-9])", re.IGNORECASE)
_FLAT_NAME_RE = re.compile(r"(?:^|[^a-z0-9])(?:flat|flatfield|flat_field)(?:$|[^a-z0-9])", re.IGNORECASE)
_DARK_NAME_RE = re.compile(r"(?:^|[^a-z0-9])dark(?:$|[^a-z0-9]|\d)", re.IGNORECASE)
_DIRECT_NAME_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:drt|direct|directbeam|direct_beam)(?:$|[^a-z0-9]|\d)",
    re.IGNORECASE,
)
_BG_NAME_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:bg|bkg|background|blank|empty|air|buffer|solvent|capillary)(?:$|[^a-z0-9]|\d)",
    re.IGNORECASE,
)
_STD_NAME_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:gc|glassy|glassycarbon|srm3600|srm_3600|std|standard|water|h2o|lupolen)(?:$|[^a-z0-9]|\d)",
    re.IGNORECASE,
)
_Q_CAL_STD_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:agbh|agbeh|behenate|lab6|ceO2|ceo2)(?:$|[^a-z0-9]|\d)",
    re.IGNORECASE,
)

INSTRUMENT_RELATIVE_TOLERANCE = 0.005
BEAM_CENTER_TOLERANCE_PX = 1.0


class AssetRole(str, Enum):
    """Classified scientific role of a discovered dataset file."""

    SAMPLE = "sample"
    STANDARD = "standard"
    BACKGROUND = "background"
    DARK = "dark"
    DIRECT_BEAM = "direct_beam"
    GEOMETRY = "geometry"
    MASK = "mask"
    FLAT = "flat"
    PROFILE_1D = "profile_1d"
    CALIBRATION_PROFILE = "calibration_profile"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class DiscoveredAsset:
    """Metadata and classification evidence for one discovered file."""

    path: Path
    role: AssetRole
    confidence: float
    reasons: tuple[str, ...] = ()
    shape: tuple[int, ...] | None = None
    exposure_s: float | None = None
    monitor: float | None = None
    transmission: float | None = None
    energy_kev: float | None = None
    distance_mm: float | None = None
    beam_x_px: float | None = None
    beam_y_px: float | None = None
    pixel_size_m: float | None = None
    acq_timestamp: float | None = None
    group_id: str | None = None
    size_bytes: int | None = None

    def to_reference_meta(self) -> dict[str, Any]:
        """Convert to the plain metadata dict consumed by reference matching."""
        return {
            "path": str(self.path),
            "shape": self.shape,
            "exp": self.exposure_s,
            "mon": self.monitor,
            "trans": self.transmission,
            "mtime": self.acq_timestamp,
            "group_id": self.group_id,
            "energy_kev": self.energy_kev,
            "distance_mm": self.distance_mm,
            "beam_x_px": self.beam_x_px,
            "beam_y_px": self.beam_y_px,
            "pixel_size_m": self.pixel_size_m,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "role": self.role.value,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "shape": list(self.shape) if self.shape is not None else None,
            "exposure_s": self.exposure_s,
            "monitor": self.monitor,
            "transmission": self.transmission,
            "energy_kev": self.energy_kev,
            "distance_mm": self.distance_mm,
            "beam_x_px": self.beam_x_px,
            "beam_y_px": self.beam_y_px,
            "pixel_size_m": self.pixel_size_m,
            "acq_timestamp": self.acq_timestamp,
            "group_id": self.group_id,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class DatasetDiscoverySummary:
    """Structured inventory and smart recommendations for a dataset folder."""

    root: Path
    samples: tuple[DiscoveredAsset, ...]
    standards: tuple[DiscoveredAsset, ...]
    backgrounds: tuple[DiscoveredAsset, ...]
    darks: tuple[DiscoveredAsset, ...]
    direct_beams: tuple[DiscoveredAsset, ...]
    geometries: tuple[DiscoveredAsset, ...]
    masks: tuple[DiscoveredAsset, ...]
    flats: tuple[DiscoveredAsset, ...]
    profiles_1d: tuple[DiscoveredAsset, ...]
    calibration_profiles: tuple[DiscoveredAsset, ...]
    sessions: tuple[AcquisitionGroup, ...]
    recommended_standard: Path | None = None
    recommended_background: Path | None = None
    recommended_dark: Path | None = None
    recommended_geometry: Path | None = None
    recommended_mask: Path | None = None
    recommended_flat: Path | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "counts": {
                "samples": len(self.samples),
                "standards": len(self.standards),
                "backgrounds": len(self.backgrounds),
                "darks": len(self.darks),
                "direct_beams": len(self.direct_beams),
                "geometries": len(self.geometries),
                "masks": len(self.masks),
                "flats": len(self.flats),
                "profiles_1d": len(self.profiles_1d),
                "calibration_profiles": len(self.calibration_profiles),
                "sessions": len(self.sessions),
            },
            "recommended": {
                "standard": str(self.recommended_standard) if self.recommended_standard else None,
                "background": (
                    str(self.recommended_background) if self.recommended_background else None
                ),
                "dark": str(self.recommended_dark) if self.recommended_dark else None,
                "geometry": str(self.recommended_geometry) if self.recommended_geometry else None,
                "mask": str(self.recommended_mask) if self.recommended_mask else None,
                "flat": str(self.recommended_flat) if self.recommended_flat else None,
            },
            "sessions": [
                {
                    "group_id": group.group_id,
                    "size": group.size,
                    "start_ts": group.start_ts,
                    "end_ts": group.end_ts,
                    "duration_minutes": group.duration_minutes,
                    "files": [str(item) for item in group.files],
                }
                for group in self.sessions
            ],
            "samples": [asset.to_dict() for asset in self.samples],
            "standards": [asset.to_dict() for asset in self.standards],
            "backgrounds": [asset.to_dict() for asset in self.backgrounds],
            "darks": [asset.to_dict() for asset in self.darks],
            "direct_beams": [asset.to_dict() for asset in self.direct_beams],
            "geometries": [asset.to_dict() for asset in self.geometries],
            "masks": [asset.to_dict() for asset in self.masks],
            "flats": [asset.to_dict() for asset in self.flats],
            "profiles_1d": [asset.to_dict() for asset in self.profiles_1d],
            "calibration_profiles": [asset.to_dict() for asset in self.calibration_profiles],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ReferencePairing:
    """Resolved background and dark pairing for one sample frame."""

    sample_path: Path
    background_path: Path | None
    dark_path: Path | None
    background_score: float | None
    dark_score: float | None
    same_session_background: bool
    same_session_dark: bool
    warnings: tuple[str, ...] = ()
    rejected_backgrounds: tuple[dict[str, Any], ...] = ()
    rejected_darks: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_path": str(self.sample_path),
            "background_path": str(self.background_path) if self.background_path else None,
            "dark_path": str(self.dark_path) if self.dark_path else None,
            "background_score": self.background_score,
            "dark_score": self.dark_score,
            "same_session_background": self.same_session_background,
            "same_session_dark": self.same_session_dark,
            "warnings": list(self.warnings),
            "rejected_backgrounds": list(self.rejected_backgrounds),
            "rejected_darks": list(self.rejected_darks),
        }


def _natural_sort_key(path: Path) -> list[Any]:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", str(path))]


def _parse_float_token(raw: Any) -> float | None:
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return None
    match = _FLOAT_RE.search(str(raw))
    if match is None:
        return None
    try:
        value = float(match.group(0))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _header_description_text(header: Mapping[str, Any] | None) -> str:
    """Collect comment/description header fields across tifffile, FabIO, EDF, and CBF."""
    if not header:
        return ""
    parts: list[str] = []
    for key, val in header.items():
        if val is None:
            continue
        low = str(key).strip().lower()
        if low in {
            "imagedescription",
            "image_description",
            "comment",
            "comments",
            "header_contents",
            "_array_data.header_contents",
            "pilatusheader",
        }:
            text = str(val).strip()
            if text:
                parts.append(text)
    return "\n".join(parts)


def _parse_bl19b2_comment_fields(description: str) -> dict[str, Any]:
    text = str(description or "").replace("\x00", "\n").replace("\r", "\n")
    fields: dict[str, str] = {}
    for match in _BL19B2_FIELD_RE.finditer(text):
        if match.group(1):
            key = re.sub(r"[^A-Z0-9]+", "", match.group(1).strip().upper())
            fields[key] = match.group(2).strip()
        else:
            key = re.sub(r"[^A-Z0-9]+", "", match.group(3).strip().upper())
            fields[key] = match.group(4).strip()
    if not fields:
        return {}
    out: dict[str, Any] = {}
    if "EXPOSURETIME" in fields:
        out["exposure_s"] = _parse_float_token(fields["EXPOSURETIME"])
    if "MON" in fields:
        out["monitor"] = _parse_float_token(fields["MON"])
    if "ABS" in fields:
        trans = _parse_float_token(fields["ABS"])
        if trans is not None and trans > 0:
            out["transmission"] = trans
    if "E0" in fields:
        out["energy_kev"] = _parse_float_token(fields["E0"])
    if "CAML" in fields:
        out["distance_mm"] = _parse_float_token(fields["CAML"])
    if "DRTX" in fields:
        out["beam_x_px"] = _parse_float_token(fields["DRTX"])
    if "DRTY" in fields:
        out["beam_y_px"] = _parse_float_token(fields["DRTY"])
    if "PIXELSIZE" in fields:
        out["pixel_size_m"] = _parse_float_token(fields["PIXELSIZE"])
    return out


def _extract_detector_header_meta(
    path: Path,
    *,
    open_image_fn: Callable[[str | Path], Any] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Read detector shape and header metadata without unnecessary pixel copies."""
    meta: dict[str, Any] = {
        "shape": None,
        "exposure_s": None,
        "monitor": None,
        "transmission": None,
        "energy_kev": None,
        "distance_mm": None,
        "beam_x_px": None,
        "beam_y_px": None,
        "pixel_size_m": None,
        "acq_timestamp": None,
    }
    warning: str | None = None

    if open_image_fn is not None:
        try:
            loaded = load_detector_image(path, dtype=None, open_image_fn=open_image_fn)
            meta["shape"] = tuple(int(dim) for dim in np.asarray(loaded.data).shape)
            header = loaded.header
        except Exception as exc:
            return meta, f"header read skipped for {path.name}: {exc}"
    elif path.suffix.lower() in {".tif", ".tiff"}:
        header = {}
        try:
            import tifffile

            with tifffile.TiffFile(str(path)) as tif:
                page = tif.pages[0]
                meta["shape"] = tuple(int(dim) for dim in page.shape)
                tag = page.tags.get("ImageDescription")
                if tag is not None:
                    header["ImageDescription"] = str(tag.value)
                dt_tag = page.tags.get("DateTime")
                if dt_tag is not None:
                    header["DateTime"] = str(dt_tag.value)
        except ImportError:
            try:
                header = load_detector_header(path)
            except ImportError:
                return meta, "optional detector reader (tifffile/fabio) not installed"
            except Exception as exc:
                return meta, f"header read skipped for {path.name}: {exc}"
        except Exception as exc:
            return meta, f"TIFF header read failed for {path.name}: {exc}"
    else:
        try:
            header = load_detector_header(path)
            if "Dim_1" in header and "Dim_2" in header:
                d1 = int(float(header["Dim_1"]))
                d2 = int(float(header["Dim_2"]))
                if d1 > 0 and d2 > 0:
                    meta["shape"] = (d2, d1)
        except ImportError:
            return meta, "optional detector reader (fabio) not installed"
        except Exception as exc:
            return meta, f"header read skipped for {path.name}: {exc}"

    bl_fields = _parse_bl19b2_comment_fields(_header_description_text(header))
    exp, mon, trans, acq_ts = parse_header_values_with_meta(header)
    meta["exposure_s"] = bl_fields.get("exposure_s") if bl_fields.get("exposure_s") is not None else exp
    meta["monitor"] = bl_fields.get("monitor") if bl_fields.get("monitor") is not None else mon
    meta["transmission"] = (
        bl_fields.get("transmission") if bl_fields.get("transmission") is not None else trans
    )
    for key in ("energy_kev", "distance_mm", "beam_x_px", "beam_y_px", "pixel_size_m"):
        if key in bl_fields:
            meta[key] = bl_fields[key]
    meta["acq_timestamp"] = acq_ts
    return meta, warning


def _is_pydidas_cali_yaml(path: Path) -> bool:
    try:
        if path.stat().st_size > 256_000:
            return False
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "detector_dist" in text and "detector_poni1" in text and "xray_wavelength" in text


def _is_calibration_profile_json(path: Path) -> bool:
    try:
        if path.stat().st_size > 2_000_000:
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    schema = str(payload.get("schema", ""))
    return schema.startswith(
        (
            "saxsabs.calibration_profile.",
            "saxsabs.workbench_calibration_record.",
        )
    )


def _is_ignored_dir_name(name: str) -> bool:
    low = name.casefold()
    return low in _IGNORED_DIR_PARTS or low.startswith(_IGNORED_DIR_PREFIXES)


def _is_ignored_directory(rel_parts: tuple[str, ...]) -> bool:
    return any(_is_ignored_dir_name(part) for part in rel_parts[:-1])


def _classify_path(
    path: Path,
    rel_path: Path,
    *,
    header_meta: dict[str, Any] | None = None,
) -> tuple[AssetRole, float, tuple[str, ...]]:
    ext = path.suffix.lower()
    stem = path.stem
    parent_low = [part.casefold() for part in rel_path.parts[:-1]]
    in_ref_dir = any("ref" in part or "calib" in part for part in parent_low)
    reasons: list[str] = []

    if ext == ".poni":
        return AssetRole.GEOMETRY, 1.0, ("poni_extension",)
    if ext in GEOMETRY_YAML_EXTENSIONS and _is_pydidas_cali_yaml(path):
        return AssetRole.GEOMETRY, 0.95, ("pydidas_cali_yaml_fields",)
    if ext == ".json" and _is_calibration_profile_json(path):
        return AssetRole.CALIBRATION_PROFILE, 1.0, ("saxsabs_profile_or_record_schema",)

    if ext in ARRAY_AUX_EXTENSIONS:
        if _MASK_NAME_RE.search(stem):
            return AssetRole.MASK, 0.95, ("mask_filename_token",)
        if _FLAT_NAME_RE.search(stem):
            return AssetRole.FLAT, 0.95, ("flat_filename_token",)

    if ext in DETECTOR_IMAGE_EXTENSIONS:
        if _Q_CAL_STD_RE.search(stem):
            return (
                AssetRole.UNKNOWN,
                0.7,
                ("q_calibration_standard_excluded_from_intensity_standards",),
            )
        if _DARK_NAME_RE.search(stem):
            reasons.append("dark_filename_token")
            if in_ref_dir:
                reasons.append("in_reference_directory")
            return AssetRole.DARK, 0.95 if in_ref_dir else 0.9, tuple(reasons)
        if _DIRECT_NAME_RE.search(stem):
            reasons.append("direct_beam_filename_token")
            if in_ref_dir:
                reasons.append("in_reference_directory")
            return AssetRole.DIRECT_BEAM, 0.92 if in_ref_dir else 0.85, tuple(reasons)
        if _BG_NAME_RE.search(stem):
            reasons.append("background_filename_token")
            conf = 0.9
            if in_ref_dir:
                reasons.append("in_reference_directory")
                conf = 0.93
            trans = (header_meta or {}).get("transmission")
            if trans is not None and abs(float(trans) - 1.0) <= 0.02:
                reasons.append("blank_transmission_near_unity")
                conf = 0.97
            return AssetRole.BACKGROUND, conf, tuple(reasons)
        if _STD_NAME_RE.search(stem):
            reasons.append("standard_filename_token")
            if in_ref_dir:
                reasons.append("in_reference_directory")
            return AssetRole.STANDARD, 0.95 if in_ref_dir else 0.88, tuple(reasons)
        if in_ref_dir:
            reasons.append("detector_image_in_reference_directory_unrecognized_role")
            return AssetRole.UNKNOWN, 0.4, tuple(reasons)
        reasons.append("detector_image_sample_candidate")
        return AssetRole.SAMPLE, 0.85, tuple(reasons)

    if ext in PROFILE_1D_EXTENSIONS:
        low_name = path.name.casefold()
        if any(marker in low_name for marker in _REPORT_CSV_MARKERS):
            return AssetRole.UNKNOWN, 0.5, ("excluded_report_or_manifest_table",)
        return AssetRole.PROFILE_1D, 0.85, ("1d_profile_extension",)

    return AssetRole.UNKNOWN, 0.0, ("unclassified_extension",)


def _pick_recommended(
    assets: Sequence[DiscoveredAsset],
    *,
    role_label: str,
    warnings: list[str],
    prefer_poni: bool = False,
) -> Path | None:
    if not assets:
        return None
    ranked = sorted(
        assets,
        key=lambda item: (
            not (prefer_poni and item.path.suffix.lower() == ".poni"),
            -item.confidence,
            _natural_sort_key(item.path),
        ),
    )
    if len(ranked) > 1 and math.isclose(ranked[0].confidence, ranked[1].confidence, abs_tol=1e-9):
        warnings.append(
            f"multiple equally ranked {role_label} candidates found ({len(ranked)}); "
            f"selected {ranked[0].path.name} deterministically"
        )
    return ranked[0].path


def discover_dataset(
    root: str | Path,
    *,
    recursive: bool = True,
    read_headers: bool = True,
    session_gap_minutes: float = 90.0,
    max_files: int | None = None,
    open_image_fn: Callable[[str | Path], Any] | None = None,
) -> DatasetDiscoverySummary:
    """Scan a dataset directory and classify samples, references, geometry, and sessions.

    Parameters
    ----------
    root : str | Path
        Dataset root directory to scan.
    recursive : bool
        Walk subdirectories when ``True``; inspect only immediate children when ``False``.
    read_headers : bool
        Attempt lightweight header-only metadata extraction for detector images.
    session_gap_minutes : float
        Maximum acquisition time gap (minutes) within one beamtime session cluster.
    max_files : int | None
        Optional cap on scanned files (for quick previews on huge directories).
    open_image_fn : callable | None
        Optional injectable image opener for testing without FabIO/tifffile.
    """
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"dataset root directory not found: {root_path}")
    if max_files is not None:
        max_files = coerce_strict_int("max_files", max_files, minimum=1)

    discovered_files: list[Path] = []
    if recursive:
        for dirpath, dirnames, filenames in os.walk(root_path):
            dirnames[:] = [name for name in dirnames if not _is_ignored_dir_name(name)]
            base = Path(dirpath)
            for filename in filenames:
                candidate = base / filename
                if candidate.is_file():
                    discovered_files.append(candidate)
    else:
        for candidate in root_path.iterdir():
            if candidate.is_file():
                discovered_files.append(candidate)

    candidate_files = sorted(discovered_files, key=_natural_sort_key)
    if max_files is not None:
        candidate_files = candidate_files[:max_files]

    warnings: list[str] = []
    seen_reader_warning = False
    raw_assets: list[DiscoveredAsset] = []
    detector_ts_by_path: dict[str, float] = {}
    detector_paths: list[Path] = []

    for path in candidate_files:
        rel = path.relative_to(root_path)
        if _is_ignored_directory(rel.parts):
            continue
        ext = path.suffix.lower()
        header_meta: dict[str, Any] = {}
        if read_headers and ext in DETECTOR_IMAGE_EXTENSIONS:
            header_meta, warn = _extract_detector_header_meta(
                path, open_image_fn=open_image_fn
            )
            if warn:
                if "optional detector reader" in warn:
                    if not seen_reader_warning:
                        warnings.append(warn)
                        seen_reader_warning = True
                else:
                    warnings.append(warn)

        role, confidence, reasons = _classify_path(path, rel, header_meta=header_meta)
        if role is AssetRole.UNKNOWN:
            continue

        try:
            st = path.stat()
            size_bytes = int(st.st_size)
            mtime = float(st.st_mtime)
        except OSError:
            size_bytes = None
            mtime = None

        acq_ts = header_meta.get("acq_timestamp")
        effective_ts = float(acq_ts) if acq_ts is not None else mtime

        asset = DiscoveredAsset(
            path=path,
            role=role,
            confidence=confidence,
            reasons=reasons,
            shape=header_meta.get("shape"),
            exposure_s=header_meta.get("exposure_s"),
            monitor=header_meta.get("monitor"),
            transmission=header_meta.get("transmission"),
            energy_kev=header_meta.get("energy_kev"),
            distance_mm=header_meta.get("distance_mm"),
            beam_x_px=header_meta.get("beam_x_px"),
            beam_y_px=header_meta.get("beam_y_px"),
            pixel_size_m=header_meta.get("pixel_size_m"),
            acq_timestamp=effective_ts,
            group_id=None,
            size_bytes=size_bytes,
        )
        raw_assets.append(asset)
        if role in {
            AssetRole.SAMPLE,
            AssetRole.STANDARD,
            AssetRole.BACKGROUND,
            AssetRole.DARK,
            AssetRole.DIRECT_BEAM,
        }:
            detector_paths.append(path)
            if effective_ts is not None:
                detector_ts_by_path[str(path)] = effective_ts

    sessions: list[AcquisitionGroup] = []
    group_by_resolved: dict[str, str] = {}
    if detector_paths:
        sessions = cluster_by_acquisition_time(
            detector_paths,
            gap_minutes=session_gap_minutes,
            use_header_timestamps=True,
            header_ts_extractor=lambda p: detector_ts_by_path.get(str(p)),
        )
        for group in sessions:
            for member in group.files:
                group_by_resolved[str(Path(member).resolve())] = group.group_id

    buckets: dict[AssetRole, list[DiscoveredAsset]] = {role: [] for role in AssetRole}
    for asset in raw_assets:
        gid = group_by_resolved.get(str(asset.path.resolve()))
        if gid is not None:
            asset = DiscoveredAsset(
                path=asset.path,
                role=asset.role,
                confidence=asset.confidence,
                reasons=asset.reasons,
                shape=asset.shape,
                exposure_s=asset.exposure_s,
                monitor=asset.monitor,
                transmission=asset.transmission,
                energy_kev=asset.energy_kev,
                distance_mm=asset.distance_mm,
                beam_x_px=asset.beam_x_px,
                beam_y_px=asset.beam_y_px,
                pixel_size_m=asset.pixel_size_m,
                acq_timestamp=asset.acq_timestamp,
                group_id=gid,
                size_bytes=asset.size_bytes,
            )
        buckets[asset.role].append(asset)

    rec_standard = _pick_recommended(
        buckets[AssetRole.STANDARD], role_label="standard", warnings=warnings
    )
    rec_bg = _pick_recommended(
        buckets[AssetRole.BACKGROUND], role_label="background", warnings=warnings
    )
    rec_dark = _pick_recommended(
        buckets[AssetRole.DARK], role_label="dark", warnings=warnings
    )
    rec_geom = _pick_recommended(
        buckets[AssetRole.GEOMETRY], role_label="geometry", warnings=warnings, prefer_poni=True
    )
    rec_mask = _pick_recommended(
        buckets[AssetRole.MASK], role_label="mask", warnings=warnings
    )
    rec_flat = _pick_recommended(
        buckets[AssetRole.FLAT], role_label="flat", warnings=warnings
    )

    return DatasetDiscoverySummary(
        root=root_path,
        samples=tuple(buckets[AssetRole.SAMPLE]),
        standards=tuple(buckets[AssetRole.STANDARD]),
        backgrounds=tuple(buckets[AssetRole.BACKGROUND]),
        darks=tuple(buckets[AssetRole.DARK]),
        direct_beams=tuple(buckets[AssetRole.DIRECT_BEAM]),
        geometries=tuple(buckets[AssetRole.GEOMETRY]),
        masks=tuple(buckets[AssetRole.MASK]),
        flats=tuple(buckets[AssetRole.FLAT]),
        profiles_1d=tuple(buckets[AssetRole.PROFILE_1D]),
        calibration_profiles=tuple(buckets[AssetRole.CALIBRATION_PROFILE]),
        sessions=tuple(sessions),
        recommended_standard=rec_standard,
        recommended_background=rec_bg,
        recommended_dark=rec_dark,
        recommended_geometry=rec_geom,
        recommended_mask=rec_mask,
        recommended_flat=rec_flat,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _as_meta_dict(item: DiscoveredAsset | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(item, DiscoveredAsset):
        return item.to_reference_meta()
    return dict(item)


def _instrument_mismatch_reasons(
    sample_meta: Mapping[str, Any],
    ref_meta: Mapping[str, Any],
    *,
    relative_tolerance: float = INSTRUMENT_RELATIVE_TOLERANCE,
    beam_center_tolerance_px: float = BEAM_CENTER_TOLERANCE_PX,
) -> list[str]:
    reasons: list[str] = []
    for field_name in ("energy_kev", "distance_mm", "pixel_size_m"):
        sv = _parse_float_token(sample_meta.get(field_name))
        rv = _parse_float_token(ref_meta.get(field_name))
        if sv is not None and rv is not None and sv > 0 and rv > 0:
            if abs(sv - rv) > relative_tolerance * max(abs(sv), abs(rv)):
                reasons.append(f"{field_name}_mismatch")
    for field_name in ("beam_x_px", "beam_y_px"):
        sv = _parse_float_token(sample_meta.get(field_name))
        rv = _parse_float_token(ref_meta.get(field_name))
        if sv is not None and rv is not None:
            if abs(sv - rv) > beam_center_tolerance_px:
                reasons.append(f"{field_name}_mismatch")
    return reasons


def _select_one_reference(
    sample_meta: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    kind: str,
    prefer_same_session: bool,
    enforce_instrument_consistency: bool,
    max_score_threshold: float | None,
    min_matched_fields: int,
    blank_transmission_tolerance: float | None,
) -> tuple[dict[str, Any] | None, float | None, bool, list[dict[str, Any]], list[str]]:
    if not candidates:
        return None, None, False, [], [f"no_{kind}_candidates"]

    sample_group = sample_meta.get("group_id")

    blank_tol: float | None = None
    if kind == "bg" and blank_transmission_tolerance is not None:
        blank_tol = coerce_nonnegative_float(
            "blank_transmission_tolerance", blank_transmission_tolerance
        )
    blank_mode = kind == "bg" and blank_tol is not None

    def _evaluate(pool: list[dict[str, Any]]) -> tuple[list[tuple[float, dict[str, Any]]], list[dict[str, Any]]]:
        accepted: list[tuple[float, dict[str, Any]]] = []
        rejected: list[dict[str, Any]] = []
        for ref in pool:
            cand = score_reference_candidate(
                sample_meta,
                ref,
                kind=kind,
                max_score_threshold=max_score_threshold,
                require_same_shape=True,
                min_matched_fields=min_matched_fields,
                blank_transmission_mode=blank_mode,
            )
            extra_reasons: list[str] = []
            if enforce_instrument_consistency:
                extra_reasons.extend(_instrument_mismatch_reasons(sample_meta, ref))
            if blank_tol is not None:
                rt = _parse_float_token(ref.get("trans"))
                if rt is None or abs(rt - 1.0) > blank_tol:
                    extra_reasons.append("blank_transmission_out_of_tolerance")
            all_reasons = [*cand["reasons"], *extra_reasons]
            if not all_reasons and np.isfinite(cand["score"]) and cand["score"] < NO_USABLE_REFERENCE_SCORE:
                accepted.append((float(cand["score"]), ref))
            else:
                rejected_entry = dict(cand)
                rejected_entry.pop("reference", None)
                rejected_entry["reasons"] = all_reasons
                rejected_entry["accepted"] = False
                rejected.append(rejected_entry)
        accepted.sort(key=lambda item: (item[0], str(item[1].get("path", ""))))
        return accepted, rejected

    warnings: list[str] = []
    if prefer_same_session and sample_group is not None:
        same_session = [ref for ref in candidates if ref.get("group_id") == sample_group]
        if same_session:
            acc, rej = _evaluate(same_session)
            if acc:
                best_score, best_ref = acc[0]
                return best_ref, best_score, True, rej, warnings
            warnings.append(f"same_session_{kind}_unavailable_falling_back_cross_session")
        else:
            warnings.append(f"no_same_session_{kind}_candidates")

    acc_all, rej_all = _evaluate(candidates)
    if acc_all:
        best_score, best_ref = acc_all[0]
        same_sess = bool(sample_group is not None and best_ref.get("group_id") == sample_group)
        if prefer_same_session and sample_group is not None and not same_sess:
            warnings.append(f"cross_session_{kind}_fallback")
        return best_ref, best_score, same_sess, rej_all, warnings
    warnings.append(f"no_acceptable_{kind}_match")
    return None, None, False, rej_all, warnings


def pair_sample_references(
    samples: Sequence[DiscoveredAsset | Mapping[str, Any]],
    backgrounds: Sequence[DiscoveredAsset | Mapping[str, Any]],
    darks: Sequence[DiscoveredAsset | Mapping[str, Any]],
    *,
    prefer_same_session: bool = True,
    enforce_instrument_consistency: bool = True,
    max_score_threshold: float | None = DEFAULT_MAX_SCORE_THRESHOLD,
    min_matched_fields: int = DEFAULT_MIN_MATCHED_FIELDS,
    blank_transmission_tolerance: float | None = None,
) -> list[ReferencePairing]:
    """Pair each sample with its best matching background and dark reference.

    Session-aware matching prefers references from the same acquisition group
    (机时) and enforces detector shape and instrument consistency whenever those
    metadata fields are available on both sample and candidate reference.
    """
    bg_metas = [_as_meta_dict(item) for item in backgrounds]
    dark_metas = [_as_meta_dict(item) for item in darks]
    pairings: list[ReferencePairing] = []

    for sample in samples:
        sample_meta = _as_meta_dict(sample)
        raw_sample_path = str(sample_meta.get("path") or "").strip()
        if not raw_sample_path:
            raise ValueError("sample metadata must include a non-empty 'path'")
        sample_path = Path(raw_sample_path)
        bg_ref, bg_score, bg_same, bg_rej, bg_warn = _select_one_reference(
            sample_meta,
            bg_metas,
            kind="bg",
            prefer_same_session=prefer_same_session,
            enforce_instrument_consistency=enforce_instrument_consistency,
            max_score_threshold=max_score_threshold,
            min_matched_fields=min_matched_fields,
            blank_transmission_tolerance=blank_transmission_tolerance,
        )
        dark_ref, dark_score, dark_same, dark_rej, dark_warn = _select_one_reference(
            sample_meta,
            dark_metas,
            kind="dark",
            prefer_same_session=prefer_same_session,
            enforce_instrument_consistency=enforce_instrument_consistency,
            max_score_threshold=max_score_threshold,
            min_matched_fields=min_matched_fields,
            blank_transmission_tolerance=None,
        )
        pairings.append(
            ReferencePairing(
                sample_path=sample_path,
                background_path=Path(str(bg_ref["path"])) if bg_ref is not None else None,
                dark_path=Path(str(dark_ref["path"])) if dark_ref is not None else None,
                background_score=bg_score,
                dark_score=dark_score,
                same_session_background=bg_same,
                same_session_dark=dark_same,
                warnings=tuple(dict.fromkeys([*bg_warn, *dark_warn])),
                rejected_backgrounds=tuple(bg_rej),
                rejected_darks=tuple(dark_rej),
            )
        )
    return pairings


__all__ = [
    "AssetRole",
    "DatasetDiscoverySummary",
    "DiscoveredAsset",
    "ReferencePairing",
    "discover_dataset",
    "pair_sample_references",
]
