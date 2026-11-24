"""Unified, reusable, intelligent SAXS absolute-intensity calibration engine.

:class:`CalibrationSession` orchestrates 1D and 2D SAXS calibration, preflight
checks, smart reference pairing, shared asset caching, optional parallel batch
execution, and provenance-complete exports while keeping all optional
dependencies (``pyFAI``, ``fabio``, ``h5py``, ``tifffile``) lazy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, field, replace
import io
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

import numpy as np

from saxsabs.constants import get_reference_data
from saxsabs.core._validation import coerce_positive_float, coerce_strict_int, is_bool_like
from saxsabs.core.buffer_subtraction import subtract_buffer
from saxsabs.core.calibration import (
    KFactorEstimationResult,
    SRM3600_CERTIFIED_THICKNESS_CM,
    estimate_k_factor_robust,
)
from saxsabs.core.calibration_context import (
    CalibrationContext,
    builtin_reference_identity,
    normalize_standard_key,
)
from saxsabs.core.calibration_profile import CalibrationAssetCache, CalibrationProfile
from saxsabs.core.detector_reduction import (
    build_nist_net_image,
    normalize_detector_frame,
    validate_blank_transmission,
)
from saxsabs.core.discovery import (
    DatasetDiscoverySummary,
    DiscoveredAsset,
    ReferencePairing,
    _extract_detector_header_meta,
    _header_description_text,
    _parse_bl19b2_comment_fields,
    discover_dataset,
    pair_sample_references,
)
from saxsabs.core.execution_policy import RunPolicy, resolve_output_path_for_write
from saxsabs.core.fluorescence_subtraction import (
    combine_sequential_standard_uncertainties,
    subtract_fluorescence,
)
from saxsabs.core.intensity_state import (
    IntensityState,
    _state_from_metadata,
    require_relative_input_for_absolute_scaling,
    serialize_correction_ledger,
)
from saxsabs.core.preflight import PreflightGateSummary, evaluate_preflight_gate
from saxsabs.core.session_grouper import cluster_by_acquisition_time
from saxsabs.io.calibrated2d import (
    Calibrated2DExportConfig,
    build_absolute_detector_image,
    make_sample_id,
    write_calibrated2d_package,
)
from saxsabs.io.detector_images import load_detector_image
from saxsabs.io.parsers import (
    canonicalize_q_unit,
    infer_q_unit_from_column,
    parse_header_values,
    profile_intensity,
    profile_uncertainty,
    q_axis_kind,
    read_external_1d_profile,
)
from saxsabs.io.writers import write_cansas1d_xml, write_nxcansas_h5


SUPPORTED_1D_OUTPUT_FORMATS = ("csv", "tsv", "cansas_xml", "nxcansas_h5")
DEFAULT_BLANK_TRANSMISSION_TOLERANCE = 0.02
DEFAULT_BEER_LAMBERT_MIN_T = 0.001
DEFAULT_BEER_LAMBERT_MAX_T = 0.999


@dataclass(frozen=True)
class BatchItemReport:
    """Outcome and QC diagnostics for one item in a 1D or 2D batch run."""

    source_path: Path
    status: str
    output_paths: dict[str, str] = field(default_factory=dict)
    thickness_cm: float | None = None
    norm_factor: float | None = None
    background_path: str | None = None
    dark_path: str | None = None
    group_id: str | None = None
    q_points: int | None = None
    negative_fraction: float | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "status": self.status,
            "output_paths": dict(self.output_paths),
            "thickness_cm": self.thickness_cm,
            "norm_factor": self.norm_factor,
            "background_path": self.background_path,
            "dark_path": self.dark_path,
            "group_id": self.group_id,
            "q_points": self.q_points,
            "negative_fraction": self.negative_fraction,
            "warnings": list(self.warnings),
            "error": self.error,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True)
class BatchRunSummary:
    """Complete deterministic summary, QC metrics, and provenance for a batch run."""

    mode: str
    profile_name: str
    profile_fingerprint: str
    k_factor: float
    output_dir: Path | None
    total: int
    succeeded: int
    skipped: int
    failed: int
    rejected: int
    elapsed_seconds: float
    workers_used: int
    cache_stats: dict[str, int]
    qc_summary: dict[str, Any]
    items: tuple[BatchItemReport, ...]
    manifest_path: Path | None = None
    summary_json_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "profile_name": self.profile_name,
            "profile_fingerprint": self.profile_fingerprint,
            "k_factor": self.k_factor,
            "output_dir": str(self.output_dir) if self.output_dir else None,
            "counts": {
                "total": self.total,
                "succeeded": self.succeeded,
                "skipped": self.skipped,
                "failed": self.failed,
                "rejected": self.rejected,
            },
            "elapsed_seconds": self.elapsed_seconds,
            "workers_used": self.workers_used,
            "cache_stats": dict(self.cache_stats),
            "qc_summary": dict(self.qc_summary),
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "summary_json_path": str(self.summary_json_path) if self.summary_json_path else None,
            "items": [item.to_dict() for item in self.items],
        }


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _validate_workers(workers: int) -> int:
    return min(coerce_strict_int("workers", workers, minimum=1), 32)


def _optional_path(override: str | Path | None, fallback: str | None = None) -> Path | None:
    """Resolve an optional path without letting empty strings become ``Path('.')``."""
    raw = override if override is not None else fallback
    if raw is None:
        return None
    text = str(raw).strip()
    return Path(text) if text else None


def _apply_declared_intensity_state(
    parsed: Mapping[str, Any],
    declared_intensity_state: str | None,
    *,
    profile_label: str,
) -> dict[str, Any]:
    """Supply ``declared_intensity_state`` only when file metadata omits it; fail closed on conflict."""
    if declared_intensity_state is None or not str(declared_intensity_state).strip():
        return dict(parsed)
    declared_state = _state_from_metadata(declared_intensity_state)
    if declared_state is None:
        raise ValueError(
            f"{profile_label}: invalid declared intensity_state: {declared_intensity_state!r}"
        )

    prov = dict(parsed.get("operator_provenance") or {})
    if "intensity_state" in prov:
        raw_prov_state = prov["intensity_state"]
        if raw_prov_state is not None and str(raw_prov_state).strip():
            parsed_prov = _state_from_metadata(raw_prov_state)
            if parsed_prov is None:
                raise ValueError(
                    f"{profile_label}: file metadata contains invalid intensity_state "
                    f"{raw_prov_state!r}; refusing override with {declared_intensity_state!r}"
                )
            if parsed_prov is not declared_state:
                raise ValueError(
                    f"{profile_label}: declared intensity_state={declared_state.value!r} conflicts "
                    f"with explicit file metadata intensity_state={parsed_prov.value!r}"
                )
            return dict(parsed)

    # Top-level ``intensity_state`` from read_external_1d_profile is ``ambiguous``
    # for genuinely unlabeled files; only non-ambiguous or invalid top-level states
    # represent conflicting evidence.
    raw_top_state = parsed.get("intensity_state")
    if raw_top_state is not None and str(raw_top_state).strip():
        parsed_top = _state_from_metadata(raw_top_state)
        if parsed_top is None:
            raise ValueError(
                f"{profile_label}: file metadata contains invalid intensity_state "
                f"{raw_top_state!r}; refusing override with {declared_intensity_state!r}"
            )
        if parsed_top is not IntensityState.AMBIGUOUS:
            if parsed_top is not declared_state:
                raise ValueError(
                    f"{profile_label}: declared intensity_state={declared_state.value!r} conflicts "
                    f"with explicit file metadata intensity_state={parsed_top.value!r}"
                )
            return dict(parsed)

    prov["intensity_state"] = declared_state.value
    return {
        **parsed,
        "intensity_state": declared_state.value,
        "operator_provenance": prov,
    }


def _resolve_2d_thickness_policy(
    profile: CalibrationProfile,
    sample_thickness_cm: float | None,
    mu_cm_inv: float | None,
) -> tuple[float | None, float | None]:
    """Resolve mutually exclusive fixed-thickness vs Beer-Lambert policy for 2D batches."""
    if sample_thickness_cm is not None and mu_cm_inv is not None:
        raise ValueError("provide either sample_thickness_cm or mu_cm_inv, not both")
    if sample_thickness_cm is not None:
        return coerce_positive_float("sample_thickness_cm", sample_thickness_cm), None
    if mu_cm_inv is not None:
        return None, coerce_positive_float("mu_cm_inv", mu_cm_inv)

    if profile.thickness_mode == "beer_lambert":
        if profile.mu_cm_inv is not None:
            return None, coerce_positive_float("mu_cm_inv", profile.mu_cm_inv)
        raise ValueError("thickness_mode='beer_lambert' requires mu_cm_inv")

    if profile.sample_thickness_cm is not None:
        return coerce_positive_float("sample_thickness_cm", profile.sample_thickness_cm), None
    if profile.mu_cm_inv is not None:
        return None, coerce_positive_float("mu_cm_inv", profile.mu_cm_inv)
    raise ValueError("provide either sample_thickness_cm or mu_cm_inv")


def _sanitize_header_comment_text(value: Any) -> str:
    """Keep header provenance values single-line so CSV/TSV comment framing cannot be broken."""
    return str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def _describe_integration_engine(ai: Any, result: Any) -> tuple[str, str]:
    """Return resolved ``(integration_method, integration_engine_version)`` strings."""
    module_name = str(getattr(type(ai), "__module__", "") or "")
    raw_method = getattr(result, "method", None)
    if module_name.startswith("pyFAI"):
        try:
            import pyFAI

            engine_version = f"pyFAI-{getattr(pyFAI, '__version__', 'unknown')}"
        except ImportError:
            engine_version = "pyFAI-unknown"
        if raw_method is not None:
            algo = getattr(raw_method, "algo", None)
            impl = getattr(raw_method, "impl", None)
            split = getattr(raw_method, "split", None)
            parts = [str(part) for part in (split, algo, impl) if part]
            suffix = "_".join(parts) if parts else str(raw_method)
        else:
            suffix = "integrate1d"
        method_str = f"pyFAI.integrate1d:{suffix}"
        return method_str, engine_version

    class_name = type(ai).__name__
    version = str(getattr(ai, "__version__", "") or "custom")
    if raw_method is not None and str(raw_method).strip():
        method_str = f"{class_name}.integrate1d:{str(raw_method).strip()}"
    else:
        method_str = f"{class_name}.integrate1d"
    return method_str, version


def _normalize_output_formats(output_formats: Sequence[str]) -> tuple[str, ...]:
    if not output_formats:
        return ()
    aliases = {
        "csv": "csv",
        "tsv": "tsv",
        "xml": "cansas_xml",
        "cansas": "cansas_xml",
        "cansas_xml": "cansas_xml",
        "h5": "nxcansas_h5",
        "hdf5": "nxcansas_h5",
        "nxcansas": "nxcansas_h5",
        "nxcansas_h5": "nxcansas_h5",
    }
    normalized: list[str] = []
    for raw in output_formats:
        token = str(raw).strip().lower().replace("-", "_")
        if token not in aliases:
            raise ValueError(
                f"unsupported output format {raw!r}; expected one of {SUPPORTED_1D_OUTPUT_FORMATS}"
            )
        canonical = aliases[token]
        if canonical not in normalized:
            normalized.append(canonical)
    return tuple(normalized)


def _normalize_q_to_angstrom_inv(
    profile: Mapping[str, Any],
    *,
    profile_label: str,
) -> tuple[np.ndarray, str, str]:
    """Return ``(q_A_inv, original_unit, conversion_tag)`` failing closed on non-Q axes."""
    x_col = str(profile.get("x_col", "")).strip()
    axis_kind = q_axis_kind(x_col)
    if axis_kind == "chi":
        raise ValueError(f"{profile_label}: chi is an angle axis, not Q")
    if axis_kind == "two_theta":
        raise ValueError(f"{profile_label}: 2theta requires an explicit wavelength conversion")
    if axis_kind != "q":
        raise ValueError(f"{profile_label}: unsupported or non-Q axis {x_col!r}; expected Q")

    raw_unit = profile.get("x_unit")
    declared = canonicalize_q_unit(raw_unit) if raw_unit not in (None, "") else None
    if raw_unit not in (None, "") and declared is None:
        raise ValueError(f"{profile_label}: unsupported Q unit {raw_unit!r}")
    inferred = infer_q_unit_from_column(x_col)
    if declared is not None and inferred is not None and declared != inferred:
        raise ValueError(f"{profile_label}: Q unit metadata conflicts with column {x_col!r}")
    source_unit = declared or inferred or "A^-1"

    q = np.asarray(profile["x"], dtype=np.float64)
    if q.ndim != 1 or q.size < 2 or not np.all(np.isfinite(q)):
        raise ValueError(f"{profile_label}: Q values must be a finite 1-D array with >= 2 points")

    conversion = "none"
    if source_unit == "nm^-1":
        q = q / 10.0
        conversion = "nm^-1_to_A^-1"
    elif source_unit == "m^-1":
        q = q * 1.0e-10
        conversion = "m^-1_to_A^-1"
    return q.copy(), source_unit, conversion


def _extract_header_exp_mon_trans(
    header: Mapping[str, Any] | None,
) -> tuple[float | None, float | None, float | None]:
    if not header:
        return None, None, None
    bl = _parse_bl19b2_comment_fields(_header_description_text(header))
    exp, mon, trans = parse_header_values(dict(header))
    return (
        bl.get("exposure_s") if bl.get("exposure_s") is not None else exp,
        bl.get("monitor") if bl.get("monitor") is not None else mon,
        bl.get("transmission") if bl.get("transmission") is not None else trans,
    )


def _beer_lambert_thickness_cm(transmission: float, mu_cm_inv: float) -> float:
    t = float(transmission)
    mu = float(mu_cm_inv)
    if not math.isfinite(t) or t <= 0 or t >= 1:
        raise ValueError(f"Beer-Lambert transmission must satisfy 0 < T < 1, got {transmission!r}")
    if not (DEFAULT_BEER_LAMBERT_MIN_T < t < DEFAULT_BEER_LAMBERT_MAX_T):
        raise ValueError(
            f"Beer-Lambert thickness is ill-conditioned for T={t:.6g}; supply a fixed thickness"
        )
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError(f"mu_cm_inv must be finite and > 0, got {mu_cm_inv!r}")
    return -math.log(t) / mu


def _format_1d_table_bytes(
    q: np.ndarray,
    i_abs: np.ndarray,
    err_combined: np.ndarray,
    err_statistical: np.ndarray,
    *,
    delimiter: str,
    provenance: Mapping[str, Any],
) -> bytes:
    buf = io.StringIO(newline="")
    buf.write("# SAXSAbs calibrated absolute 1D SAXS profile\n")
    for key, value in sorted(provenance.items()):
        safe_key = _sanitize_header_comment_text(key)
        if value is None:
            buf.write(f"# {safe_key}: null\n")
        elif isinstance(value, bool):
            buf.write(f"# {safe_key}: {'true' if value else 'false'}\n")
        else:
            buf.write(f"# {safe_key}: {_sanitize_header_comment_text(value)}\n")
    writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    writer.writerow(
        [
            "Q_A^-1",
            "I_abs_cm^-1",
            "Error_CombinedStandard",
            "Error_Statistical",
        ]
    )
    for q_v, i_v, ec_v, es_v in zip(q, i_abs, err_combined, err_statistical, strict=True):
        writer.writerow(
            [
                f"{q_v:.10g}",
                f"{i_v:.10g}",
                "NaN" if not math.isfinite(ec_v) else f"{ec_v:.10g}",
                "NaN" if not math.isfinite(es_v) else f"{es_v:.10g}",
            ]
        )
    return buf.getvalue().encode("utf-8")


def _write_1d_outputs(
    *,
    output_dir: Path,
    stem: str,
    q: np.ndarray,
    i_abs: np.ndarray,
    err_combined: np.ndarray,
    err_statistical: np.ndarray,
    formats: tuple[str, ...],
    policy: RunPolicy,
    provenance: dict[str, Any],
    sample_name: str,
) -> tuple[dict[str, str], bool]:
    ext_map = {
        "csv": (".csv", ","),
        "tsv": (".tsv", "\t"),
        "cansas_xml": (".xml", ""),
        "nxcansas_h5": (".h5", ""),
    }
    base_targets = {fmt: output_dir / f"{stem}_abs1d{ext_map[fmt][0]}" for fmt in formats}
    if formats and all(policy.should_skip_existing(target.exists()) for target in base_targets.values()):
        return {fmt: str(path) for fmt, path in base_targets.items()}, True

    written: dict[str, str] = {}
    writer_meta = {
        "title": f"{sample_name} absolute SAXS profile",
        "sample_name": sample_name,
        "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
        "intensity_unit": "1/cm",
        "operator_provenance": dict(provenance),
    }
    for fmt in formats:
        base_target = base_targets[fmt]
        if policy.should_skip_existing(base_target.exists()):
            written[fmt] = str(base_target)
            continue
        target = resolve_output_path_for_write(base_target, policy)
        if fmt in {"csv", "tsv"}:
            data = _format_1d_table_bytes(
                q,
                i_abs,
                err_combined,
                err_statistical,
                delimiter=ext_map[fmt][1],
                provenance=provenance,
            )
            _atomic_write_bytes(target, data)
            written[fmt] = str(target)
        elif fmt == "cansas_xml":
            written[fmt] = str(
                write_cansas1d_xml(target, q, i_abs, err=err_combined, metadata=writer_meta)
            )
        elif fmt == "nxcansas_h5":
            written[fmt] = str(
                write_nxcansas_h5(target, q, i_abs, err=err_combined, metadata=writer_meta)
            )
    return written, False


def _build_qc_summary(items: Sequence[BatchItemReport]) -> dict[str, Any]:
    neg_fracs = [
        item.negative_fraction
        for item in items
        if item.status == "success" and item.negative_fraction is not None
    ]
    warn_items = sum(1 for item in items if item.warnings)
    total_warnings = sum(len(item.warnings) for item in items)
    sessions = sorted({item.group_id for item in items if item.group_id})
    return {
        "warning_items": warn_items,
        "total_warnings": total_warnings,
        "sessions_seen": sessions,
        "session_count": len(sessions),
        "max_negative_fraction": max(neg_fracs) if neg_fracs else None,
        "mean_negative_fraction": float(np.mean(neg_fracs)) if neg_fracs else None,
        "high_negative_fraction_count": sum(1 for val in neg_fracs if val > 0.2),
    }


def _write_batch_reports(
    output_dir: Path,
    summary: BatchRunSummary,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "batch_manifest.csv"
    summary_path = output_dir / "batch_summary.json"

    buf = io.StringIO(newline="")
    fieldnames = [
        "source_path",
        "status",
        "thickness_cm",
        "norm_factor",
        "background_path",
        "dark_path",
        "group_id",
        "q_points",
        "negative_fraction",
        "outputs",
        "warnings",
        "error",
        "elapsed_seconds",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for item in summary.items:
        writer.writerow(
            {
                "source_path": str(item.source_path),
                "status": item.status,
                "thickness_cm": "" if item.thickness_cm is None else f"{item.thickness_cm:.10g}",
                "norm_factor": "" if item.norm_factor is None else f"{item.norm_factor:.10g}",
                "background_path": item.background_path or "",
                "dark_path": item.dark_path or "",
                "group_id": item.group_id or "",
                "q_points": "" if item.q_points is None else str(item.q_points),
                "negative_fraction": (
                    "" if item.negative_fraction is None else f"{item.negative_fraction:.6g}"
                ),
                "outputs": json.dumps(item.output_paths, sort_keys=True),
                "warnings": " | ".join(item.warnings),
                "error": item.error or "",
                "elapsed_seconds": f"{item.elapsed_seconds:.6f}",
            }
        )
    _atomic_write_bytes(manifest_path, buf.getvalue().encode("utf-8"))

    final_payload = replace(
        summary,
        manifest_path=manifest_path,
        summary_json_path=summary_path,
    ).to_dict()
    _atomic_write_bytes(
        summary_path,
        (
            json.dumps(final_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode("utf-8"),
    )
    return manifest_path, summary_path


class CalibrationSession:
    """Reusable, cached SAXS absolute-intensity calibration session.

    Unifies asset discovery, 1D/2D K-factor calibration, preflight validation,
    and deterministic single- or multi-worker batch processing behind one
    typed, provenance-complete API shared by Python scripts, CLI, and GUI.
    """

    def __init__(
        self,
        profile: CalibrationProfile,
        *,
        cache: CalibrationAssetCache | None = None,
    ) -> None:
        if not isinstance(profile, CalibrationProfile):
            raise TypeError("profile must be a CalibrationProfile instance")
        self._profile = profile
        self._cache = cache if cache is not None else CalibrationAssetCache()
        self._integrator_lock = threading.Lock()

    @property
    def profile(self) -> CalibrationProfile:
        return self._profile

    @property
    def cache(self) -> CalibrationAssetCache:
        return self._cache

    @classmethod
    def from_profile_file(
        cls,
        path: str | Path,
        *,
        verify_files: bool = False,
        cache: CalibrationAssetCache | None = None,
    ) -> "CalibrationSession":
        """Create a session from a saved :class:`CalibrationProfile` JSON file."""
        profile = CalibrationProfile.load(path, verify_files=verify_files)
        return cls(profile, cache=cache)

    @classmethod
    def from_directory(
        cls,
        root: str | Path,
        *,
        name: str | None = None,
        monitor_mode: str = "rate",
        standard_key: str = "SRM3600",
        sample_thickness_cm: float | None = None,
        mu_cm_inv: float | None = None,
        recursive: bool = True,
        read_headers: bool = True,
        session_gap_minutes: float = 90.0,
        open_image_fn: Callable[[str | Path], Any] | None = None,
        cache: CalibrationAssetCache | None = None,
    ) -> tuple["CalibrationSession", DatasetDiscoverySummary]:
        """Discover dataset assets and initialize a pre-populated CalibrationSession."""
        asset_cache = cache if cache is not None else CalibrationAssetCache()
        summary = discover_dataset(
            root,
            recursive=recursive,
            read_headers=read_headers,
            session_gap_minutes=session_gap_minutes,
            open_image_fn=open_image_fn,
        )
        poni_sha = (
            asset_cache.get_file_sha256(summary.recommended_geometry)
            if summary.recommended_geometry is not None
            and summary.recommended_geometry.suffix.lower() == ".poni"
            else None
        )
        mask_sha = (
            asset_cache.get_file_sha256(summary.recommended_mask)
            if summary.recommended_mask is not None
            else None
        )
        flat_sha = (
            asset_cache.get_file_sha256(summary.recommended_flat)
            if summary.recommended_flat is not None
            else None
        )
        canonical_std = normalize_standard_key(standard_key)
        std_thk = SRM3600_CERTIFIED_THICKNESS_CM if canonical_std == "SRM3600" else None
        thickness_mode = "beer_lambert" if (sample_thickness_cm is None and mu_cm_inv is not None) else "fixed"
        profile = CalibrationProfile(
            name=name or f"{summary.root.name}_session",
            description=f"Auto-discovered calibration profile for {summary.root.name}",
            standard_key=canonical_std,
            standard_thickness_cm=std_thk,
            monitor_mode=monitor_mode,
            thickness_mode=thickness_mode,
            sample_thickness_cm=sample_thickness_cm,
            mu_cm_inv=mu_cm_inv,
            poni_path=str(summary.recommended_geometry) if summary.recommended_geometry else None,
            poni_sha256=poni_sha,
            mask_path=str(summary.recommended_mask) if summary.recommended_mask else None,
            mask_sha256=mask_sha,
            flat_path=str(summary.recommended_flat) if summary.recommended_flat else None,
            flat_sha256=flat_sha,
            standard_path=(
                str(summary.recommended_standard) if summary.recommended_standard else None
            ),
            background_path=(
                str(summary.recommended_background) if summary.recommended_background else None
            ),
            dark_path=str(summary.recommended_dark) if summary.recommended_dark else None,
        )
        return cls(profile, cache=asset_cache), summary

    def discover(
        self,
        root: str | Path,
        *,
        recursive: bool = True,
        read_headers: bool = True,
        session_gap_minutes: float = 90.0,
        max_files: int | None = None,
        open_image_fn: Callable[[str | Path], Any] | None = None,
    ) -> DatasetDiscoverySummary:
        """Run smart asset and session discovery under ``root``."""
        return discover_dataset(
            root,
            recursive=recursive,
            read_headers=read_headers,
            session_gap_minutes=session_gap_minutes,
            max_files=max_files,
            open_image_fn=open_image_fn,
        )

    def save_profile(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Persist the current session profile to JSON."""
        return self._profile.save(path, overwrite=overwrite)

    def _resolve_reference_curve(
        self,
        q_ref: np.ndarray | None,
        i_ref: np.ndarray | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if q_ref is not None or i_ref is not None:
            return q_ref, i_ref
        if self._profile.standard_key == "SRM3600":
            return None, None
        return get_reference_data(
            self._profile.standard_key,
            temperature_C=self._profile.water_temperature_C,
            q_range=self._profile.q_window,
        )

    def calibrate_1d(
        self,
        q_meas: np.ndarray,
        i_meas_per_cm: np.ndarray,
        *,
        q_ref: np.ndarray | None = None,
        i_ref: np.ndarray | None = None,
        i_ref_standard_uncertainty: np.ndarray | None = None,
        coverage_factor: float | None = None,
        parallelism_relative_tolerance: float | None = None,
    ) -> KFactorEstimationResult:
        """Calibrate K from a reduced 1D standard profile (per cm) and update session profile."""
        ref_q, ref_i = self._resolve_reference_curve(q_ref, i_ref)
        result = estimate_k_factor_robust(
            q_meas=q_meas,
            i_meas_per_cm=i_meas_per_cm,
            q_ref=ref_q,
            i_ref=ref_i,
            q_window=self._profile.q_window,
            i_ref_standard_uncertainty=i_ref_standard_uncertainty,
            coverage_factor=coverage_factor,
            standard_thickness_cm=self._profile.standard_thickness_cm,
            parallelism_relative_tolerance=parallelism_relative_tolerance,
        )
        self._profile = self._profile.with_calibration(
            k_factor=result.k_factor,
            k_std=result.k_std,
            k_statistical_standard_uncertainty=result.k_statistical_standard_uncertainty,
            k_standard_uncertainty=result.k_standard_uncertainty,
            k_expanded_uncertainty=result.k_expanded_uncertainty,
            coverage_factor=result.coverage_factor,
        )
        return result

    def calibrate_2d(
        self,
        standard_path: str | Path | None = None,
        background_path: str | Path | None = None,
        dark_path: str | Path | None = None,
        poni_path: str | Path | None = None,
        *,
        standard_exposure_s: float | None = None,
        standard_monitor: float | None = None,
        standard_transmission: float | None = None,
        background_exposure_s: float | None = None,
        background_monitor: float | None = None,
        background_transmission: float | None = None,
        dark_exposure_s: float | None = None,
        mask_path: str | Path | None = None,
        flat_path: str | Path | None = None,
        standard_thickness_cm: float | None = None,
        q_ref: np.ndarray | None = None,
        i_ref: np.ndarray | None = None,
        i_ref_standard_uncertainty: np.ndarray | None = None,
        coverage_factor: float | None = None,
        parallelism_relative_tolerance: float | None = None,
        blank_transmission_tolerance: float = DEFAULT_BLANK_TRANSMISSION_TOLERANCE,
        open_image_fn: Callable[[str | Path], Any] | None = None,
        integrator: Any | None = None,
    ) -> KFactorEstimationResult:
        """Calibrate K from 2D standard, NIST blank, dark, and geometry files."""
        std_file = _optional_path(standard_path, self._profile.standard_path)
        bg_file = _optional_path(background_path, self._profile.background_path)
        dark_file = _optional_path(dark_path, self._profile.dark_path)
        poni_file = _optional_path(poni_path, self._profile.poni_path)
        if std_file is None or bg_file is None or dark_file is None:
            raise ValueError("standard_path, background_path, and dark_path are required")
        if integrator is None and poni_file is None:
            raise ValueError("poni_path or an explicit integrator is required for 2D calibration")

        std_loaded = self._cache.get_detector_image(
            std_file, dtype=np.float64, open_image_fn=open_image_fn
        )
        bg_loaded = self._cache.get_detector_image(
            bg_file, dtype=np.float64, open_image_fn=open_image_fn
        )
        dark_loaded = self._cache.get_detector_image(
            dark_file, dtype=np.float64, open_image_fn=open_image_fn
        )

        h_std_exp, h_std_mon, h_std_trans = _extract_header_exp_mon_trans(std_loaded.header)
        h_bg_exp, h_bg_mon, h_bg_trans = _extract_header_exp_mon_trans(bg_loaded.header)
        h_dark_exp, _, _ = _extract_header_exp_mon_trans(dark_loaded.header)

        eff_std_exp = standard_exposure_s if standard_exposure_s is not None else h_std_exp
        eff_std_mon = standard_monitor if standard_monitor is not None else h_std_mon
        eff_std_trans = standard_transmission if standard_transmission is not None else h_std_trans
        eff_bg_exp = background_exposure_s if background_exposure_s is not None else h_bg_exp
        eff_bg_mon = background_monitor if background_monitor is not None else h_bg_mon
        eff_bg_trans = (
            background_transmission if background_transmission is not None else h_bg_trans
        )
        eff_dark_exp = dark_exposure_s if dark_exposure_s is not None else h_dark_exp

        missing = [
            name
            for name, val in (
                ("standard_exposure_s", eff_std_exp),
                ("standard_monitor", eff_std_mon),
                ("standard_transmission", eff_std_trans),
                ("background_exposure_s", eff_bg_exp),
                ("background_monitor", eff_bg_mon),
                ("dark_exposure_s", eff_dark_exp),
            )
            if val is None
        ]
        if missing:
            raise ValueError(
                "missing required 2D calibration header/parameter values: " + ", ".join(missing)
            )
        assert eff_std_exp is not None and eff_std_mon is not None and eff_std_trans is not None
        assert eff_bg_exp is not None and eff_bg_mon is not None and eff_dark_exp is not None

        if eff_bg_trans is not None:
            validate_blank_transmission(eff_bg_trans, tolerance=blank_transmission_tolerance)

        eff_std_thk_raw = (
            standard_thickness_cm
            if standard_thickness_cm is not None
            else self._profile.standard_thickness_cm
        )
        if eff_std_thk_raw is None:
            raise ValueError("standard_thickness_cm is required for 2D calibration")
        eff_std_thk = coerce_positive_float("standard_thickness_cm", eff_std_thk_raw)

        eff_mask_path = _optional_path(mask_path, self._profile.mask_path)
        eff_flat_path = _optional_path(flat_path, self._profile.flat_path)
        mask_arr = (
            self._load_mask_array(eff_mask_path, open_image_fn=open_image_fn)
            if eff_mask_path is not None
            else None
        )
        flat_arr = (
            self._cache.get_detector_image(
                eff_flat_path, dtype=np.float64, open_image_fn=open_image_fn
            ).data
            if eff_flat_path is not None
            else None
        )

        net = build_nist_net_image(
            std_loaded.data,
            bg_loaded.data,
            dark_loaded.data,
            sample_exposure_s=eff_std_exp,
            background_exposure_s=eff_bg_exp,
            dark_exposure_s=eff_dark_exp,
            sample_monitor=eff_std_mon,
            background_monitor=eff_bg_mon,
            sample_transmission=eff_std_trans,
            monitor_mode=self._profile.monitor_mode,
            alpha=self._profile.alpha,
        )

        if integrator is not None:
            ai = integrator
        else:
            assert poni_file is not None
            ai = self._cache.get_integrator(poni_file)
        q, i_rel, integration_method, integration_engine_version = self._integrate_2d_image_with_meta(
            ai,
            net.image,
            npt=self._profile.npt,
            mask=mask_arr,
            flat=flat_arr,
        )
        i_per_cm = i_rel / eff_std_thk

        ref_q, ref_i = self._resolve_reference_curve(q_ref, i_ref)
        result = estimate_k_factor_robust(
            q_meas=q,
            i_meas_per_cm=i_per_cm,
            q_ref=ref_q,
            i_ref=ref_i,
            q_window=self._profile.q_window,
            i_ref_standard_uncertainty=i_ref_standard_uncertainty,
            coverage_factor=coverage_factor,
            standard_thickness_cm=eff_std_thk,
            parallelism_relative_tolerance=parallelism_relative_tolerance,
        )

        poni_sha = (
            self._cache.get_file_sha256(poni_file)
            if poni_file is not None and poni_file.is_file()
            else (self._profile.poni_sha256 if poni_file is None else None)
        )
        mask_sha = (
            self._cache.get_file_sha256(eff_mask_path)
            if eff_mask_path is not None and eff_mask_path.is_file()
            else None
        )
        flat_sha = (
            self._cache.get_file_sha256(eff_flat_path)
            if eff_flat_path is not None and eff_flat_path.is_file()
            else None
        )
        ctx = self._build_calibration_context(
            poni_sha=poni_sha,
            mask_sha=mask_sha,
            flat_sha=flat_sha,
            std_file=std_file,
            bg_file=bg_file,
            dark_file=dark_file,
            std_exp=eff_std_exp,
            std_mon=eff_std_mon,
            std_trans=eff_std_trans,
            bg_exp=eff_bg_exp,
            bg_mon=eff_bg_mon,
            bg_trans=eff_bg_trans,
            dark_exp=eff_dark_exp,
            std_thk=eff_std_thk,
            integration_method=integration_method,
            integration_engine_version=integration_engine_version,
        )
        self._profile = self._profile.with_calibration(
            k_factor=result.k_factor,
            k_std=result.k_std,
            k_statistical_standard_uncertainty=result.k_statistical_standard_uncertainty,
            k_standard_uncertainty=result.k_standard_uncertainty,
            k_expanded_uncertainty=result.k_expanded_uncertainty,
            coverage_factor=result.coverage_factor,
            standard_thickness_cm=eff_std_thk,
            calibration_context=ctx,
            poni_path=poni_file,
            poni_sha256=poni_sha,
            mask_path=eff_mask_path,
            mask_sha256=mask_sha,
            flat_path=eff_flat_path,
            flat_sha256=flat_sha,
            standard_path=std_file,
            background_path=bg_file,
            dark_path=dark_file,
        )
        return result

    def _build_calibration_context(
        self,
        *,
        poni_sha: str | None,
        mask_sha: str | None,
        flat_sha: str | None,
        std_file: Path,
        bg_file: Path,
        dark_file: Path,
        std_exp: float,
        std_mon: float,
        std_trans: float,
        bg_exp: float,
        bg_mon: float,
        bg_trans: float | None,
        dark_exp: float,
        std_thk: float,
        integration_method: str | None = None,
        integration_engine_version: str | None = None,
    ) -> CalibrationContext | None:
        if poni_sha is None:
            return None
        ref_id = None
        if self._profile.standard_key in {"SRM3600", "Water_20C"}:
            ref_id = builtin_reference_identity(
                self._profile.standard_key,
                water_temperature_C=self._profile.water_temperature_C,
            )
        std_sha = self._cache.get_file_sha256(std_file) if std_file.is_file() else None
        bg_sha = (self._cache.get_file_sha256(bg_file),) if bg_file.is_file() else ()
        dark_sha = (self._cache.get_file_sha256(dark_file),) if dark_file.is_file() else ()
        return CalibrationContext(
            formula_version=self._profile.formula_version,
            monitor_mode=self._profile.monitor_mode,
            poni_sha256=poni_sha,
            mask_sha256=mask_sha,
            flat_sha256=flat_sha,
            correct_solid_angle=self._profile.correct_solid_angle,
            polarization_factor=self._profile.polarization_factor,
            standard_key=self._profile.standard_key,
            standard_thickness_cm=std_thk,
            standard_data_sha256=std_sha,
            background_data_sha256=bg_sha,
            dark_data_sha256=dark_sha,
            standard_monitor=std_mon,
            standard_transmission=std_trans,
            standard_exposure_s=std_exp,
            background_monitors=(bg_mon,) if bg_sha else (),
            background_transmissions=(
                (float(bg_trans),) if bg_sha and bg_trans is not None else ()
            ),
            background_exposure_s=(bg_exp,) if bg_sha else (),
            dark_exposure_s=(dark_exp,) if dark_sha else (),
            water_temperature_C=self._profile.water_temperature_C,
            q_window=self._profile.q_window,
            reference_model_id=ref_id.model_id if ref_id is not None else None,
            reference_model_version=ref_id.model_version if ref_id is not None else None,
            reference_canonical_sha256=ref_id.canonical_sha256 if ref_id is not None else None,
            background_scale_alpha=self._profile.alpha,
            background_composition_rule="single_nist_blank_t_eq_1",
            integration_unit="q_A^-1",
            integration_method=integration_method,
            integration_engine_version=integration_engine_version,
            integration_npt=self._profile.npt,
            robust_estimator="median_mad_ratio",
            robust_mad_multiplier=3.0,
            robust_positive_floor=1e-9,
            robust_min_points=3,
            robust_zero_mad_relative_tolerance=1e-12,
        )

    def _load_mask_array(
        self,
        mask_path: Path,
        *,
        open_image_fn: Callable[[str | Path], Any] | None = None,
    ) -> np.ndarray:
        if mask_path.suffix.lower() == ".npy":
            raw = np.load(mask_path, allow_pickle=False)
            return (np.asarray(raw) != 0).astype(np.uint8)
        loaded = self._cache.get_detector_image(
            mask_path, dtype=None, open_image_fn=open_image_fn
        )
        return (np.asarray(loaded.data) != 0).astype(np.uint8)

    def _integrate_2d_image_with_meta(
        self,
        ai: Any,
        image: np.ndarray,
        *,
        npt: int,
        mask: np.ndarray | None,
        flat: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, str, str]:
        kwargs: dict[str, Any] = {
            "unit": "q_A^-1",
            "correctSolidAngle": bool(self._profile.correct_solid_angle),
            "normalization_factor": 1.0,
            "dark": None,
            "flat": flat,
            "mask": mask,
        }
        if self._profile.polarization_factor is not None:
            kwargs["polarization_factor"] = float(self._profile.polarization_factor)
        lock = self._cache.get_integrator_lock(ai) or self._integrator_lock
        with lock:
            res = ai.integrate1d(image, int(npt), **kwargs)
        q_raw = res.radial if hasattr(res, "radial") else res[0]
        i_raw = res.intensity if hasattr(res, "intensity") else res[1]
        q = np.asarray(q_raw, dtype=np.float64)
        intensity = np.asarray(i_raw, dtype=np.float64)
        if q.ndim != 1 or intensity.ndim != 1 or q.shape != intensity.shape:
            raise ValueError("2D integration returned mismatched 1D arrays")
        method_str, engine_version = _describe_integration_engine(ai, res)
        return q, intensity, method_str, engine_version

    def _integrate_2d_image(
        self,
        ai: Any,
        image: np.ndarray,
        *,
        npt: int,
        mask: np.ndarray | None,
        flat: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q, intensity, _, _ = self._integrate_2d_image_with_meta(
            ai, image, npt=npt, mask=mask, flat=flat
        )
        return q, intensity

    def preflight_1d(
        self,
        inputs: Sequence[str | Path],
        *,
        sample_thickness_cm: float | None = None,
        apply_thickness: bool = True,
        declared_intensity_state: str | None = None,
    ) -> tuple[PreflightGateSummary, list[dict[str, Any]]]:
        """Validate 1D batch inputs before running absolute-intensity scaling."""
        paths = [Path(p) for p in inputs]
        reports: list[dict[str, Any]] = []
        failed = 0
        warnings_total = 0
        risky = 0

        eff_thk = (
            sample_thickness_cm
            if sample_thickness_cm is not None
            else self._profile.sample_thickness_cm
        )
        k_ok = self._profile.is_calibrated
        thk_ok = (not apply_thickness) or (
            eff_thk is not None
            and not is_bool_like(eff_thk)
            and math.isfinite(float(eff_thk))
            and float(eff_thk) > 0
        )

        for path in paths:
            item_warnings: list[str] = []
            try:
                if not k_ok:
                    raise ValueError("session profile is not calibrated (missing k_factor)")
                if not thk_ok:
                    raise ValueError(
                        "sample_thickness_cm is required when apply_thickness=True"
                    )
                parsed = read_external_1d_profile(path)
                parsed = _apply_declared_intensity_state(
                    parsed, declared_intensity_state, profile_label=path.name
                )
                q_arr, orig_unit, conv = _normalize_q_to_angstrom_inv(
                    parsed, profile_label=path.name
                )
                required_existing = () if apply_thickness else ("thickness",)
                corrections_to_apply = ("k", "thickness") if apply_thickness else ("k",)
                require_relative_input_for_absolute_scaling(
                    parsed,
                    profile_name=path.name,
                    corrections_to_apply=corrections_to_apply,
                    required_existing_corrections=required_existing,
                )
                err = profile_uncertainty(parsed)
                if not np.any(np.isfinite(err)):
                    item_warnings.append("input_uncertainty_missing_kept_nan")
                if conv != "none":
                    item_warnings.append(f"q_converted:{orig_unit}_to_A^-1")
                if item_warnings:
                    warnings_total += len(item_warnings)
                    risky += 1
                reports.append(
                    {
                        "path": str(path),
                        "status": "ok",
                        "q_points": int(q_arr.size),
                        "warnings": item_warnings,
                        "error": None,
                    }
                )
            except Exception as exc:
                failed += 1
                reports.append(
                    {
                        "path": str(path),
                        "status": "failed",
                        "q_points": None,
                        "warnings": item_warnings,
                        "error": str(exc),
                    }
                )
        gate = evaluate_preflight_gate(
            total_files=len(paths),
            failed_files=failed,
            warning_count=warnings_total,
            risky_files=risky,
        )
        return gate, reports

    def calibrate_1d_batch(
        self,
        inputs: Sequence[str | Path],
        output_dir: str | Path,
        *,
        sample_thickness_cm: float | None = None,
        apply_thickness: bool = True,
        declared_intensity_state: str | None = None,
        buffer_path: str | Path | None = None,
        buffer_alpha: float = 1.0,
        buffer_alpha_uncertainty: float | None = None,
        fluorescence_method: str | None = None,
        fluorescence_f0: float | None = None,
        fluorescence_f0_uncertainty: float | None = None,
        fluorescence_beta: float | None = None,
        fluorescence_beta_uncertainty: float | None = None,
        fluorescence_high_q_window: tuple[float, float] | None = None,
        fluorescence_path: str | Path | None = None,
        output_formats: Sequence[str] = ("csv",),
        policy: RunPolicy | None = None,
        workers: int = 1,
    ) -> BatchRunSummary:
        """Convert a batch of reduced relative 1D profiles to absolute cm^-1 scale."""
        if not self._profile.is_calibrated or self._profile.k_factor is None:
            raise ValueError("CalibrationSession requires a calibrated profile (k_factor > 0)")
        k_val = float(self._profile.k_factor)
        eff_policy = policy if policy is not None else RunPolicy()
        eff_workers = _validate_workers(workers)
        formats = _normalize_output_formats(output_formats)
        if not formats:
            raise ValueError("at least one 1D output format is required")
        out_root = Path(output_dir).expanduser().resolve()

        eff_thk_raw = (
            sample_thickness_cm
            if sample_thickness_cm is not None
            else self._profile.sample_thickness_cm
        )
        if apply_thickness:
            if eff_thk_raw is None:
                raise ValueError(
                    "sample_thickness_cm must be finite and > 0 when apply_thickness=True"
                )
            eff_thk: float | None = coerce_positive_float("sample_thickness_cm", eff_thk_raw)
        else:
            eff_thk = None

        # Preload optional shared buffer and measured fluorescence profiles ONCE.
        buffer_data: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], str] | None = None
        if buffer_path is not None:
            buf_path = Path(buffer_path).expanduser().resolve()
            buf_parsed = read_external_1d_profile(buf_path)
            buf_q, _, _ = _normalize_q_to_angstrom_inv(buf_parsed, profile_label=buf_path.name)
            buffer_data = (
                buf_q,
                profile_intensity(buf_parsed),
                profile_uncertainty(buf_parsed),
                buf_parsed,
                self._cache.get_file_sha256(buf_path),
            )

        fluo_method = (
            fluorescence_method
            if fluorescence_method is not None
            else self._profile.fluorescence_method
        )
        fluo_f0 = fluorescence_f0 if fluorescence_f0 is not None else self._profile.fluorescence_f0
        fluo_beta = (
            coerce_positive_float("fluorescence_beta", fluorescence_beta)
            if fluorescence_beta is not None
            else self._profile.fluorescence_beta
        )
        fluo_window = (
            fluorescence_high_q_window
            if fluorescence_high_q_window is not None
            else self._profile.fluorescence_high_q_window
        )
        fluo_profile_data: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], str] | None = None
        if fluorescence_path is not None:
            fp = Path(fluorescence_path).expanduser().resolve()
            fp_parsed = read_external_1d_profile(fp)
            fp_q, _, _ = _normalize_q_to_angstrom_inv(fp_parsed, profile_label=fp.name)
            fluo_profile_data = (
                fp_q,
                profile_intensity(fp_parsed),
                profile_uncertainty(fp_parsed),
                fp_parsed,
                self._cache.get_file_sha256(fp),
            )

        paths = [Path(p) for p in inputs]
        profile_fp = self._profile.fingerprint()
        started = time.perf_counter()

        def _process_one(path: Path) -> BatchItemReport:
            t0 = time.perf_counter()
            item_warnings: list[str] = []
            try:
                parsed = read_external_1d_profile(path)
                parsed = _apply_declared_intensity_state(
                    parsed, declared_intensity_state, profile_label=path.name
                )
                q_arr, orig_q_unit, q_conv = _normalize_q_to_angstrom_inv(
                    parsed, profile_label=path.name
                )
                required_existing = () if apply_thickness else ("thickness",)
                corrections_to_apply = ("k", "thickness") if apply_thickness else ("k",)
                assessment = require_relative_input_for_absolute_scaling(
                    parsed,
                    profile_name=path.name,
                    corrections_to_apply=corrections_to_apply,
                    required_existing_corrections=required_existing,
                )
                i_rel = profile_intensity(parsed)
                err_rel = profile_uncertainty(parsed)
                scale = k_val / eff_thk if apply_thickness and eff_thk is not None else k_val
                i_abs = i_rel * scale
                err_stat = err_rel * scale
                # Combined uncertainty remains unknown (NaN) because full system
                # transmission/monitor/thickness budgets are not supplied for external 1D.
                err_comb = np.full_like(i_abs, np.nan, dtype=np.float64)

                applied_ledger = set(assessment.corrections_applied) | set(corrections_to_apply)
                abs_profile_meta: dict[str, Any] = {
                    "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
                    "intensity_unit": "1/cm",
                    "operator_provenance": {
                        "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
                        "intensity_unit": "1/cm",
                        "corrections_applied": serialize_correction_ledger(applied_ledger),
                        "do_not_repeat": serialize_correction_ledger(applied_ledger),
                    },
                }
                provenance: dict[str, Any] = {
                    "calibration_profile_name": self._profile.name,
                    "calibration_profile_fingerprint": profile_fp,
                    "k_factor": f"{k_val:.10g}",
                    "formula_version": self._profile.formula_version,
                    "monitor_mode": self._profile.monitor_mode,
                    "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
                    "intensity_unit": "1/cm",
                    "q_unit_original": orig_q_unit,
                    "q_unit_conversion": q_conv,
                    "uncertainty_model": "statistical_propagated_combined_unknown_nan",
                }
                if eff_thk is not None:
                    provenance["thickness_cm"] = f"{eff_thk:.10g}"
                    provenance["thickness_source"] = "configured_fixed_thickness"
                else:
                    inherited_prov = parsed.get("operator_provenance") or {}
                    if "thickness_cm" in inherited_prov:
                        provenance["thickness_cm"] = inherited_prov["thickness_cm"]
                    if "thickness_source" in inherited_prov:
                        provenance["thickness_source"] = inherited_prov["thickness_source"]

                if buffer_data is not None:
                    prev_stat = err_stat
                    prev_comb = err_comb
                    buf_q, buf_i, buf_err, buf_prof, buf_sha = buffer_data
                    buf_res = subtract_buffer(
                        q_arr,
                        i_abs,
                        prev_stat,
                        buf_q,
                        buf_i,
                        buf_err,
                        alpha=buffer_alpha,
                        alpha_uncertainty=buffer_alpha_uncertainty,
                        sample_profile=abs_profile_meta,
                        buffer_profile=buf_prof,
                    )
                    i_abs = buf_res.i_subtracted
                    next_stat = (
                        buf_res.err_statistical
                        if buf_res.err_statistical is not None
                        else buf_res.err_subtracted
                    )
                    err_stat, err_comb = combine_sequential_standard_uncertainties(
                        prev_stat,
                        prev_comb,
                        next_stat,
                        buf_res.err_subtracted,
                    )
                    applied_ledger.add("buffer")
                    provenance["buffer_source_name"] = Path(buffer_path).name if buffer_path else ""
                    provenance["buffer_source_sha256"] = buf_sha
                    provenance["buffer_alpha"] = f"{buffer_alpha:.10g}"
                    if buf_res.high_q_check_passed is False:
                        item_warnings.append("buffer_high_q_residual_check_failed")
                    abs_profile_meta["operator_provenance"]["corrections_applied"] = (
                        serialize_correction_ledger(applied_ledger)
                    )
                    abs_profile_meta["operator_provenance"]["do_not_repeat"] = (
                        serialize_correction_ledger(applied_ledger)
                    )

                if fluo_method is not None:
                    prev_stat = err_stat
                    prev_comb = err_comb
                    fluo_res = subtract_fluorescence(
                        q_arr,
                        i_abs,
                        prev_stat,
                        sample_profile=abs_profile_meta,
                        method=fluo_method,
                        f0=fluo_f0,
                        f0_uncertainty=fluorescence_f0_uncertainty,
                        beta=fluo_beta,
                        beta_uncertainty=fluorescence_beta_uncertainty,
                        high_q_window=fluo_window,
                        q_fluorescence=fluo_profile_data[0] if fluo_profile_data else None,
                        i_fluorescence=fluo_profile_data[1] if fluo_profile_data else None,
                        err_fluorescence=fluo_profile_data[2] if fluo_profile_data else None,
                        fluorescence_profile=fluo_profile_data[3] if fluo_profile_data else None,
                    )
                    i_abs = fluo_res.i_subtracted
                    next_stat = (
                        fluo_res.err_statistical
                        if fluo_res.err_statistical is not None
                        else fluo_res.err_subtracted
                    )
                    err_stat, err_comb = combine_sequential_standard_uncertainties(
                        prev_stat,
                        prev_comb,
                        next_stat,
                        fluo_res.err_subtracted,
                    )
                    applied_ledger.add("fluorescence")
                    provenance["fluorescence_method"] = fluo_res.method
                    provenance["fluorescence_f0"] = f"{fluo_res.f0:.10g}"
                    provenance["fluorescence_beta"] = f"{fluo_res.beta:.10g}"
                    if fluo_profile_data is not None and fluorescence_path is not None:
                        provenance["fluorescence_source_name"] = Path(fluorescence_path).name
                        provenance["fluorescence_source_sha256"] = fluo_profile_data[4]
                    if fluo_res.high_q_check_passed is False:
                        item_warnings.append("fluorescence_high_q_residual_check_failed")

                provenance["corrections_applied"] = serialize_correction_ledger(applied_ledger)
                provenance["do_not_repeat"] = serialize_correction_ledger(applied_ledger)

                finite_i = i_abs[np.isfinite(i_abs)]
                neg_frac = (
                    float(np.count_nonzero(finite_i < 0) / finite_i.size)
                    if finite_i.size
                    else None
                )
                if neg_frac is not None and neg_frac > 0.2:
                    item_warnings.append(f"negative_fraction_above_0.2:{neg_frac:.4g}")

                stem = make_sample_id(path.stem, path)
                written_paths, was_skipped = _write_1d_outputs(
                    output_dir=out_root,
                    stem=stem,
                    q=q_arr,
                    i_abs=i_abs,
                    err_combined=err_comb,
                    err_statistical=err_stat,
                    formats=formats,
                    policy=eff_policy,
                    provenance=provenance,
                    sample_name=path.stem,
                )
                return BatchItemReport(
                    source_path=path,
                    status="skipped_existing" if was_skipped else "success",
                    output_paths=written_paths,
                    thickness_cm=eff_thk,
                    q_points=int(q_arr.size),
                    negative_fraction=neg_frac,
                    warnings=tuple(item_warnings),
                    elapsed_seconds=time.perf_counter() - t0,
                )
            except Exception as exc:
                return BatchItemReport(
                    source_path=path,
                    status="failed",
                    thickness_cm=eff_thk,
                    warnings=tuple(item_warnings),
                    error=str(exc),
                    elapsed_seconds=time.perf_counter() - t0,
                )

        if eff_workers == 1 or len(paths) <= 1:
            results = [_process_one(path) for path in paths]
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                results = list(pool.map(_process_one, paths))

        elapsed = time.perf_counter() - started
        succeeded = sum(1 for r in results if r.status == "success")
        skipped = sum(1 for r in results if r.status == "skipped_existing")
        failed = sum(1 for r in results if r.status == "failed")
        rejected = sum(1 for r in results if r.status == "rejected")
        summary = BatchRunSummary(
            mode="1d_batch",
            profile_name=self._profile.name,
            profile_fingerprint=profile_fp,
            k_factor=k_val,
            output_dir=out_root,
            total=len(results),
            succeeded=succeeded,
            skipped=skipped,
            failed=failed,
            rejected=rejected,
            elapsed_seconds=elapsed,
            workers_used=eff_workers,
            cache_stats=self._cache.stats(),
            qc_summary=_build_qc_summary(results),
            items=tuple(results),
        )
        manifest_path, summary_json_path = _write_batch_reports(out_root, summary)
        return replace(summary, manifest_path=manifest_path, summary_json_path=summary_json_path)

    def _resolve_2d_pairings(
        self,
        sample_paths: Sequence[Path],
        *,
        backgrounds: Sequence[str | Path] | None,
        darks: Sequence[str | Path] | None,
        prefer_same_session: bool,
        blank_transmission_tolerance: float = DEFAULT_BLANK_TRANSMISSION_TOLERANCE,
        open_image_fn: Callable[[str | Path], Any] | None,
    ) -> tuple[list[ReferencePairing], dict[str, dict[str, Any]]]:
        bg_list = [Path(p) for p in backgrounds] if backgrounds else (
            [Path(self._profile.background_path)] if self._profile.background_path else []
        )
        dark_list = [Path(p) for p in darks] if darks else (
            [Path(self._profile.dark_path)] if self._profile.dark_path else []
        )

        sample_meta_map: dict[str, dict[str, Any]] = {}
        if len(bg_list) <= 1 and len(dark_list) <= 1:
            fixed_bg = bg_list[0] if bg_list else None
            fixed_dark = dark_list[0] if dark_list else None
            pairings = [
                ReferencePairing(
                    sample_path=sp,
                    background_path=fixed_bg,
                    dark_path=fixed_dark,
                    background_score=0.0 if fixed_bg else None,
                    dark_score=0.0 if fixed_dark else None,
                    same_session_background=True,
                    same_session_dark=True,
                    warnings=(
                        *(("missing_background_reference",) if fixed_bg is None else ()),
                        *(("missing_dark_reference",) if fixed_dark is None else ()),
                    ),
                )
                for sp in sample_paths
            ]
            return pairings, sample_meta_map

        # Multi-reference smart session-aware pairing.
        all_paths = [*sample_paths, *bg_list, *dark_list]
        meta_by_path: dict[str, dict[str, Any]] = {}
        ts_by_path: dict[str, float] = {}
        for p in dict.fromkeys(all_paths):
            meta, _ = _extract_detector_header_meta(p, open_image_fn=open_image_fn)
            try:
                mtime = float(p.stat().st_mtime)
            except OSError:
                mtime = None
            ts = meta["acq_timestamp"] if meta["acq_timestamp"] is not None else mtime
            if ts is not None:
                ts_by_path[str(p)] = float(ts)
            meta_by_path[str(p)] = {
                "path": str(p),
                "shape": meta["shape"],
                "exp": meta["exposure_s"],
                "mon": meta["monitor"],
                "trans": meta["transmission"],
                "mtime": ts,
                "energy_kev": meta["energy_kev"],
                "distance_mm": meta["distance_mm"],
                "beam_x_px": meta["beam_x_px"],
                "beam_y_px": meta["beam_y_px"],
                "pixel_size_m": meta["pixel_size_m"],
            }

        groups = cluster_by_acquisition_time(
            all_paths,
            use_header_timestamps=True,
            header_ts_extractor=lambda p: ts_by_path.get(str(p)),
        )
        group_by_resolved: dict[str, str] = {}
        for grp in groups:
            for member in grp.files:
                group_by_resolved[str(Path(member).resolve())] = grp.group_id
        for p_str, rec in meta_by_path.items():
            rec["group_id"] = group_by_resolved.get(str(Path(p_str).resolve()))

        sample_metas = [meta_by_path[str(p)] for p in sample_paths]
        bg_metas = [meta_by_path[str(p)] for p in bg_list]
        dark_metas = [meta_by_path[str(p)] for p in dark_list]
        for p in sample_paths:
            sample_meta_map[str(p)] = meta_by_path[str(p)]

        pairings = pair_sample_references(
            sample_metas,
            bg_metas,
            dark_metas,
            prefer_same_session=prefer_same_session,
            enforce_instrument_consistency=True,
            blank_transmission_tolerance=blank_transmission_tolerance,
        )
        return pairings, sample_meta_map

    def preflight_2d(
        self,
        samples: Sequence[str | Path | DiscoveredAsset],
        *,
        backgrounds: Sequence[str | Path] | None = None,
        darks: Sequence[str | Path] | None = None,
        poni_path: str | Path | None = None,
        sample_thickness_cm: float | None = None,
        mu_cm_inv: float | None = None,
        prefer_same_session: bool = True,
        blank_transmission_tolerance: float = DEFAULT_BLANK_TRANSMISSION_TOLERANCE,
        open_image_fn: Callable[[str | Path], Any] | None = None,
    ) -> tuple[PreflightGateSummary, list[dict[str, Any]]]:
        """Run fast preflight readiness and pairing validation for a 2D batch."""
        sample_paths = [
            item.path if isinstance(item, DiscoveredAsset) else Path(item)
            for item in samples
        ]
        pairings, _ = self._resolve_2d_pairings(
            sample_paths,
            backgrounds=backgrounds,
            darks=darks,
            prefer_same_session=prefer_same_session,
            blank_transmission_tolerance=blank_transmission_tolerance,
            open_image_fn=open_image_fn,
        )
        eff_poni = _optional_path(poni_path, self._profile.poni_path)
        thickness_error: str | None = None
        eff_thk: float | None = None
        eff_mu: float | None = None
        try:
            eff_thk, eff_mu = _resolve_2d_thickness_policy(
                self._profile, sample_thickness_cm, mu_cm_inv
            )
        except ValueError as exc:
            thickness_error = str(exc)

        ref_header_cache: dict[Path, tuple[dict[str, Any], str | None]] = {}

        def _get_ref_header(ref_path: Path) -> tuple[dict[str, Any], str | None]:
            resolved = ref_path.expanduser().resolve()
            if resolved not in ref_header_cache:
                if open_image_fn is not None:
                    loaded = self._cache.get_detector_image(
                        resolved, dtype=np.float64, open_image_fn=open_image_fn
                    )
                    r_exp, r_mon, r_trans = _extract_header_exp_mon_trans(loaded.header)
                    ref_header_cache[resolved] = (
                        {
                            "exposure_s": r_exp,
                            "monitor": r_mon,
                            "transmission": r_trans,
                        },
                        None,
                    )
                else:
                    ref_header_cache[resolved] = _extract_detector_header_meta(resolved)
            return ref_header_cache[resolved]

        def _is_positive_finite(value: Any) -> bool:
            if value is None or isinstance(value, (bool, np.bool_)):
                return False
            try:
                num = float(value)
            except (TypeError, ValueError):
                return False
            return math.isfinite(num) and num > 0.0

        reports: list[dict[str, Any]] = []
        failed = 0
        risky = 0
        warnings_total = 0

        for pair in pairings:
            item_warnings = list(pair.warnings)
            try:
                if not self._profile.is_calibrated:
                    raise ValueError("session profile is not calibrated (missing k_factor)")
                if eff_poni is None or not eff_poni.is_file():
                    raise FileNotFoundError(
                        f"PONI file not found: {eff_poni if eff_poni is not None else '(none)'}"
                    )
                if pair.background_path is None or not pair.background_path.is_file():
                    raise ValueError("no valid background reference matched")
                if pair.dark_path is None or not pair.dark_path.is_file():
                    raise ValueError("no valid dark reference matched")
                if thickness_error is not None:
                    raise ValueError(thickness_error)
                if not pair.sample_path.is_file():
                    raise FileNotFoundError(f"sample file not found: {pair.sample_path}")

                meta, warn = _extract_detector_header_meta(
                    pair.sample_path, open_image_fn=open_image_fn
                )
                if warn:
                    item_warnings.append(warn)
                if (
                    not _is_positive_finite(meta["exposure_s"])
                    or not _is_positive_finite(meta["monitor"])
                    or not _is_positive_finite(meta["transmission"])
                ):
                    raise ValueError(
                        "sample header missing Exposure_time, monitor, or transmission"
                    )
                if float(meta["transmission"]) > 1.0:
                    raise ValueError(
                        f"sample transmission out of range (0, 1]: {meta['transmission']}"
                    )

                bg_meta, bg_warn = _get_ref_header(pair.background_path)
                if bg_warn:
                    item_warnings.append(bg_warn)
                if not _is_positive_finite(bg_meta["exposure_s"]) or not _is_positive_finite(
                    bg_meta["monitor"]
                ):
                    raise ValueError("background header missing Exposure_time or monitor")
                if bg_meta["transmission"] is not None:
                    validate_blank_transmission(
                        bg_meta["transmission"], tolerance=blank_transmission_tolerance
                    )

                dark_meta, dark_warn = _get_ref_header(pair.dark_path)
                if dark_warn:
                    item_warnings.append(dark_warn)
                if not _is_positive_finite(dark_meta["exposure_s"]):
                    raise ValueError("dark header missing Exposure_time")

                if eff_thk is None and eff_mu is not None:
                    _beer_lambert_thickness_cm(meta["transmission"], eff_mu)

                if item_warnings:
                    warnings_total += len(item_warnings)
                    risky += 1
                reports.append(
                    {
                        "path": str(pair.sample_path),
                        "status": "ok",
                        "background_path": str(pair.background_path),
                        "dark_path": str(pair.dark_path),
                        "warnings": item_warnings,
                        "error": None,
                    }
                )
            except Exception as exc:
                failed += 1
                reports.append(
                    {
                        "path": str(pair.sample_path),
                        "status": "failed",
                        "background_path": (
                            str(pair.background_path) if pair.background_path else None
                        ),
                        "dark_path": str(pair.dark_path) if pair.dark_path else None,
                        "warnings": item_warnings,
                        "error": str(exc),
                    }
                )

        gate = evaluate_preflight_gate(
            total_files=len(sample_paths),
            failed_files=failed,
            warning_count=warnings_total,
            risky_files=risky,
        )
        return gate, reports

    def calibrate_2d_batch(
        self,
        samples: Sequence[str | Path | DiscoveredAsset],
        output_dir: str | Path,
        *,
        backgrounds: Sequence[str | Path] | None = None,
        darks: Sequence[str | Path] | None = None,
        poni_path: str | Path | None = None,
        mask_path: str | Path | None = None,
        flat_path: str | Path | None = None,
        sample_thickness_cm: float | None = None,
        mu_cm_inv: float | None = None,
        prefer_same_session: bool = True,
        export_1d: bool = True,
        export_2d: bool = False,
        output_formats: Sequence[str] = ("csv",),
        cal2d_dtype: str = "float32",
        cal2d_apply_flat: bool = False,
        fluorescence_method: str | None = None,
        fluorescence_f0: float | None = None,
        fluorescence_beta: float | None = None,
        fluorescence_high_q_window: tuple[float, float] | None = None,
        blank_transmission_tolerance: float = DEFAULT_BLANK_TRANSMISSION_TOLERANCE,
        policy: RunPolicy | None = None,
        workers: int = 1,
        open_image_fn: Callable[[str | Path], Any] | None = None,
        integrator: Any | None = None,
    ) -> BatchRunSummary:
        """Process a batch of 2D detector frames to calibrated 1D profiles and/or 2D packages."""
        if not self._profile.is_calibrated or self._profile.k_factor is None:
            raise ValueError("CalibrationSession requires a calibrated profile (k_factor > 0)")
        if not export_1d and not export_2d:
            raise ValueError("at least one of export_1d or export_2d must be True")
        k_val = float(self._profile.k_factor)
        eff_policy = policy if policy is not None else RunPolicy()
        eff_workers = _validate_workers(workers)
        formats = _normalize_output_formats(output_formats) if export_1d else ()
        if export_1d and not formats:
            raise ValueError("at least one 1D output format is required when export_1d=True")

        eff_thk, eff_mu = _resolve_2d_thickness_policy(
            self._profile, sample_thickness_cm, mu_cm_inv
        )

        eff_poni = _optional_path(poni_path, self._profile.poni_path)
        if (export_1d or export_2d) and integrator is None and eff_poni is None:
            raise ValueError("poni_path is required for 2D batch processing")
        if export_2d and (eff_poni is None or not eff_poni.is_file()):
            raise FileNotFoundError(
                f"PONI file required for calibrated 2D export: "
                f"{eff_poni if eff_poni is not None else '(none)'}"
            )

        eff_mask_path = _optional_path(mask_path, self._profile.mask_path)
        eff_flat_path = _optional_path(flat_path, self._profile.flat_path)
        mask_arr = (
            self._load_mask_array(eff_mask_path, open_image_fn=open_image_fn)
            if eff_mask_path is not None
            else None
        )
        flat_arr = (
            self._cache.get_detector_image(
                eff_flat_path, dtype=np.float64, open_image_fn=open_image_fn
            ).data
            if eff_flat_path is not None
            else None
        )
        ai = None
        if export_1d:
            if integrator is not None:
                ai = integrator
            else:
                assert eff_poni is not None
                ai = self._cache.get_integrator(eff_poni)

        fluo_method = (
            fluorescence_method
            if fluorescence_method is not None
            else self._profile.fluorescence_method
        )
        fluo_f0 = fluorescence_f0 if fluorescence_f0 is not None else self._profile.fluorescence_f0
        fluo_beta = (
            coerce_positive_float("fluorescence_beta", fluorescence_beta)
            if fluorescence_beta is not None
            else self._profile.fluorescence_beta
        )
        fluo_window = (
            fluorescence_high_q_window
            if fluorescence_high_q_window is not None
            else self._profile.fluorescence_high_q_window
        )

        sample_paths = [
            item.path if isinstance(item, DiscoveredAsset) else Path(item)
            for item in samples
        ]
        pairings, sample_meta_map = self._resolve_2d_pairings(
            sample_paths,
            backgrounds=backgrounds,
            darks=darks,
            prefer_same_session=prefer_same_session,
            blank_transmission_tolerance=blank_transmission_tolerance,
            open_image_fn=open_image_fn,
        )

        out_root = Path(output_dir).expanduser().resolve()
        out_1d_dir = out_root / "profiles_1d" if export_2d else out_root
        out_2d_dir = out_root / "calibrated_2d"
        profile_fp = self._profile.fingerprint()
        started = time.perf_counter()

        def _process_one(pair: ReferencePairing) -> BatchItemReport:
            t0 = time.perf_counter()
            item_warnings = list(pair.warnings)
            group_id = (sample_meta_map.get(str(pair.sample_path)) or {}).get("group_id")
            try:
                if pair.background_path is None:
                    raise ValueError("no background reference matched for sample")
                if pair.dark_path is None:
                    raise ValueError("no dark reference matched for sample")

                sample_loaded = load_detector_image(
                    pair.sample_path, dtype=np.float64, open_image_fn=open_image_fn
                )
                bg_loaded = self._cache.get_detector_image(
                    pair.background_path, dtype=np.float64, open_image_fn=open_image_fn
                )
                dark_loaded = self._cache.get_detector_image(
                    pair.dark_path, dtype=np.float64, open_image_fn=open_image_fn
                )

                s_exp, s_mon, s_trans = _extract_header_exp_mon_trans(sample_loaded.header)
                bg_exp, bg_mon, bg_trans = _extract_header_exp_mon_trans(bg_loaded.header)
                dark_exp, _, _ = _extract_header_exp_mon_trans(dark_loaded.header)

                if s_exp is None or s_mon is None or s_trans is None:
                    raise ValueError("sample header missing Exposure_time, monitor, or transmission")
                if bg_exp is None or bg_mon is None:
                    raise ValueError("background header missing Exposure_time or monitor")
                if dark_exp is None:
                    raise ValueError("dark header missing Exposure_time")
                if bg_trans is not None:
                    validate_blank_transmission(bg_trans, tolerance=blank_transmission_tolerance)

                thickness = (
                    eff_thk
                    if eff_thk is not None
                    else _beer_lambert_thickness_cm(s_trans, float(eff_mu))
                )
                sample_frame = normalize_detector_frame(
                    sample_loaded.data,
                    dark_loaded.data,
                    image_exposure_s=s_exp,
                    dark_exposure_s=dark_exp,
                    monitor=s_mon,
                    transmission=s_trans,
                    monitor_mode=self._profile.monitor_mode,
                )
                bg_frame = self._cache.get_normalized_background(
                    pair.background_path,
                    pair.dark_path,
                    background_exposure_s=bg_exp,
                    dark_exposure_s=dark_exp,
                    background_monitor=bg_mon,
                    monitor_mode=self._profile.monitor_mode,
                    open_image_fn=open_image_fn,
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    net_image = sample_frame.image - self._profile.alpha * bg_frame.image
                if not np.all(np.isfinite(net_image)):
                    raise ValueError("net detector image contains non-finite values")

                output_paths: dict[str, str] = {}
                skipped_1d = False
                q_points: int | None = None
                neg_frac: float | None = None
                sample_id = make_sample_id(pair.sample_path.stem, pair.sample_path)

                if export_1d:
                    assert ai is not None
                    abs_for_1d = build_absolute_detector_image(
                        net_image,
                        k_val,
                        thickness,
                        flat=None,
                        apply_flat=False,
                    )
                    q_arr, i_abs = self._integrate_2d_image(
                        ai,
                        abs_for_1d,
                        npt=self._profile.npt,
                        mask=mask_arr,
                        flat=flat_arr,
                    )
                    q_points = int(q_arr.size)
                    err_stat = np.full_like(i_abs, np.nan, dtype=np.float64)
                    err_comb = np.full_like(i_abs, np.nan, dtype=np.float64)
                    applied = {
                        "dark",
                        "background",
                        "monitor",
                        "transmission",
                        "thickness",
                        "k",
                    }
                    if self._profile.correct_solid_angle:
                        applied.add("solid_angle")
                    if self._profile.polarization_factor is not None:
                        applied.add("polarization")
                    if flat_arr is not None:
                        applied.add("flat_field")
                    provenance: dict[str, Any] = {
                        "calibration_profile_name": self._profile.name,
                        "calibration_profile_fingerprint": profile_fp,
                        "k_factor": f"{k_val:.10g}",
                        "formula_version": self._profile.formula_version,
                        "monitor_mode": self._profile.monitor_mode,
                        "correct_solid_angle": self._profile.correct_solid_angle,
                        "polarization_factor": self._profile.polarization_factor,
                        "thickness_cm": f"{thickness:.10g}",
                        "thickness_source": (
                            "configured_fixed_thickness"
                            if eff_thk is not None
                            else "beer_lambert_mu"
                        ),
                        "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
                        "intensity_unit": "1/cm",
                    }

                    if fluo_method is not None:
                        abs_meta = {
                            "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
                            "intensity_unit": "1/cm",
                            "operator_provenance": {
                                "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
                                "intensity_unit": "1/cm",
                                "corrections_applied": serialize_correction_ledger(applied),
                                "do_not_repeat": serialize_correction_ledger(applied),
                            },
                        }
                        fluo_res = subtract_fluorescence(
                            q_arr,
                            i_abs,
                            None,
                            sample_profile=abs_meta,
                            method=fluo_method,
                            f0=fluo_f0,
                            beta=fluo_beta,
                            high_q_window=fluo_window,
                        )
                        i_abs = fluo_res.i_subtracted
                        applied.add("fluorescence")
                        provenance["fluorescence_method"] = fluo_res.method
                        provenance["fluorescence_f0"] = f"{fluo_res.f0:.10g}"
                        provenance["fluorescence_beta"] = f"{fluo_res.beta:.10g}"
                        if fluo_res.high_q_check_passed is False:
                            item_warnings.append("fluorescence_high_q_residual_check_failed")

                    provenance["corrections_applied"] = serialize_correction_ledger(applied)
                    provenance["do_not_repeat"] = serialize_correction_ledger(applied)

                    finite_i = i_abs[np.isfinite(i_abs)]
                    neg_frac = (
                        float(np.count_nonzero(finite_i < 0) / finite_i.size)
                        if finite_i.size
                        else None
                    )
                    if neg_frac is not None and neg_frac > 0.2:
                        item_warnings.append(f"negative_fraction_above_0.2:{neg_frac:.4g}")

                    written_1d, skipped_1d = _write_1d_outputs(
                        output_dir=out_1d_dir,
                        stem=sample_id,
                        q=q_arr,
                        i_abs=i_abs,
                        err_combined=err_comb,
                        err_statistical=err_stat,
                        formats=formats,
                        policy=eff_policy,
                        provenance=provenance,
                        sample_name=pair.sample_path.stem,
                    )
                    output_paths.update(written_1d)

                skipped_2d = False
                if export_2d:
                    abs_2d = build_absolute_detector_image(
                        net_image,
                        k_val,
                        thickness,
                        flat=flat_arr,
                        apply_flat=cal2d_apply_flat,
                    )
                    if neg_frac is None:
                        valid = abs_2d[mask_arr == 0] if mask_arr is not None else abs_2d.ravel()
                        finite_2d = valid[np.isfinite(valid)]
                        if finite_2d.size:
                            neg_frac = float(np.count_nonzero(finite_2d < 0) / finite_2d.size)

                    cal2d_img_target = out_2d_dir / "images" / f"{sample_id}_cal2d.edf"
                    if eff_policy.should_skip_existing(cal2d_img_target.exists()):
                        skipped_2d = True
                        output_paths["cal2d_edf"] = str(cal2d_img_target)
                    else:
                        export_sample_id = sample_id
                        if cal2d_img_target.exists() and eff_policy.mode == "always-run":
                            for rerun_idx in range(1, 10_000):
                                candidate_id = f"{sample_id}_rerun{rerun_idx}"
                                if not (out_2d_dir / "images" / f"{candidate_id}_cal2d.edf").exists():
                                    export_sample_id = candidate_id
                                    break
                        export_res = write_calibrated2d_package(
                            Calibrated2DExportConfig(
                                root_dir=out_2d_dir,
                                sample_id=export_sample_id,
                                raw_sample_path=pair.sample_path,
                                poni_path=eff_poni,
                                image=abs_2d,
                                mask=mask_arr,
                                dtype=cal2d_dtype,
                                overwrite=eff_policy.overwrite_existing,
                                metadata={
                                    "calibration_profile_name": self._profile.name,
                                    "calibration_profile_fingerprint": profile_fp,
                                    "k_factor": k_val,
                                    "thickness_cm": thickness,
                                    "normalization": {
                                        "monitor_mode": self._profile.monitor_mode,
                                        "exposure_s": s_exp,
                                        "monitor": s_mon,
                                        "transmission": s_trans,
                                        "norm_sample": sample_frame.normalization_factor,
                                    },
                                    "background": {
                                        "alpha": self._profile.alpha,
                                        "norm_background": bg_frame.normalization_factor,
                                    },
                                    "integration_policy": {
                                        "correctSolidAngle": self._profile.correct_solid_angle,
                                        "polarization_applied": (
                                            self._profile.polarization_factor is not None
                                        ),
                                        "polarization_factor": self._profile.polarization_factor,
                                        "flat_applied_in_image": bool(
                                            flat_arr is not None and cal2d_apply_flat
                                        ),
                                    },
                                },
                            )
                        )
                        output_paths["cal2d_edf"] = str(export_res.image_path)
                        output_paths["cal2d_metadata"] = str(export_res.metadata_path)

                all_skipped = (not export_1d or skipped_1d) and (not export_2d or skipped_2d)
                return BatchItemReport(
                    source_path=pair.sample_path,
                    status="skipped_existing" if all_skipped else "success",
                    output_paths=output_paths,
                    thickness_cm=thickness,
                    norm_factor=sample_frame.normalization_factor,
                    background_path=str(pair.background_path),
                    dark_path=str(pair.dark_path),
                    group_id=group_id,
                    q_points=q_points,
                    negative_fraction=neg_frac,
                    warnings=tuple(dict.fromkeys(item_warnings)),
                    elapsed_seconds=time.perf_counter() - t0,
                )
            except Exception as exc:
                return BatchItemReport(
                    source_path=pair.sample_path,
                    status="failed",
                    background_path=str(pair.background_path) if pair.background_path else None,
                    dark_path=str(pair.dark_path) if pair.dark_path else None,
                    group_id=group_id,
                    warnings=tuple(dict.fromkeys(item_warnings)),
                    error=str(exc),
                    elapsed_seconds=time.perf_counter() - t0,
                )

        if eff_workers == 1 or len(pairings) <= 1:
            results = [_process_one(pair) for pair in pairings]
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                results = list(pool.map(_process_one, pairings))

        elapsed = time.perf_counter() - started
        succeeded = sum(1 for r in results if r.status == "success")
        skipped = sum(1 for r in results if r.status == "skipped_existing")
        failed = sum(1 for r in results if r.status == "failed")
        rejected = sum(1 for r in results if r.status == "rejected")
        summary = BatchRunSummary(
            mode="2d_batch",
            profile_name=self._profile.name,
            profile_fingerprint=profile_fp,
            k_factor=k_val,
            output_dir=out_root,
            total=len(results),
            succeeded=succeeded,
            skipped=skipped,
            failed=failed,
            rejected=rejected,
            elapsed_seconds=elapsed,
            workers_used=eff_workers,
            cache_stats=self._cache.stats(),
            qc_summary=_build_qc_summary(results),
            items=tuple(results),
        )
        manifest_path, summary_json_path = _write_batch_reports(out_root, summary)
        return replace(summary, manifest_path=manifest_path, summary_json_path=summary_json_path)


__all__ = [
    "BatchItemReport",
    "BatchRunSummary",
    "CalibrationSession",
    "SUPPORTED_1D_OUTPUT_FORMATS",
]
