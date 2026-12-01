"""Internal I/O, formatting, validation, and report helpers for CalibrationSession.

All optional dependencies (``pyFAI``, ``fabio``, ``h5py``, ``tifffile``) stay
lazy so importing this module imposes no optional-dependency overhead.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import replace
import io
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from saxsabs.core._atomic import atomic_write_bytes, atomic_write_json
from saxsabs.core._validation import coerce_positive_float
from saxsabs.core.compute import resolve_workers
from saxsabs.core.discovery import _header_description_text, _parse_bl19b2_comment_fields
from saxsabs.core.execution_policy import RunPolicy, resolve_output_path_for_write
from saxsabs.core.intensity_state import (
    IntensityState,
    _state_from_metadata,
    serialize_correction_ledger,
)
from saxsabs.io.parsers import (
    canonicalize_q_unit,
    has_explicit_q_unit_hint,
    infer_q_unit_from_column,
    is_bare_q_length_header,
    parse_header_values,
    profile_intensity,
    profile_uncertainty,
    q_axis_kind,
    read_external_1d_profile,
)
from saxsabs.io.writers import write_cansas1d_xml, write_nxcansas_h5

if TYPE_CHECKING:
    from saxsabs.core.calibration_engine import BatchItemReport, BatchRunSummary
    from saxsabs.core.calibration_profile import CalibrationAssetCache, CalibrationProfile


SUPPORTED_1D_OUTPUT_FORMATS = ("csv", "tsv", "cansas_xml", "nxcansas_h5")
DEFAULT_BLANK_TRANSMISSION_TOLERANCE = 0.02
DEFAULT_BEER_LAMBERT_MIN_T = 0.001
DEFAULT_BEER_LAMBERT_MAX_T = 0.999

_OUTPUT_1D_FORMAT_SPECS: dict[str, tuple[str, str]] = {
    "csv": (".csv", ","),
    "tsv": (".tsv", "\t"),
    "cansas_xml": (".xml", ""),
    "nxcansas_h5": (".h5", ""),
}


def validate_workers(
    workers: int | str | None,
    *,
    n_items: int | None = None,
    gpu_active: bool = False,
) -> int:
    """Validate and resolve the worker count for batch execution (supports ``'auto'`` and int)."""
    return resolve_workers(workers, n_items, gpu_active=gpu_active, max_workers=32)


def optional_path(override: str | Path | None, fallback: str | None = None) -> Path | None:
    """Resolve an optional path without letting empty strings become ``Path('.')``."""
    raw = override if override is not None else fallback
    if raw is None:
        return None
    text = str(raw).strip()
    return Path(text) if text else None


def apply_declared_intensity_state(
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


def resolve_2d_thickness_policy(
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


def resolve_fluorescence_settings(
    profile: CalibrationProfile,
    *,
    method: str | None,
    f0: float | None,
    beta: float | None,
    high_q_window: tuple[float, float] | None,
) -> tuple[str | None, float | None, float, tuple[float, float] | None]:
    """Merge explicit call-level fluorescence overrides with profile defaults."""
    fluo_method = method if method is not None else profile.fluorescence_method
    fluo_f0 = f0 if f0 is not None else profile.fluorescence_f0
    fluo_beta = (
        coerce_positive_float("fluorescence_beta", beta)
        if beta is not None
        else profile.fluorescence_beta
    )
    fluo_window = (
        high_q_window if high_q_window is not None else profile.fluorescence_high_q_window
    )
    return fluo_method, fluo_f0, fluo_beta, fluo_window


def sanitize_header_comment_text(value: Any) -> str:
    """Keep header provenance values single-line so CSV/TSV comment framing cannot be broken."""
    return str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def describe_integration_engine(ai: Any, result: Any) -> tuple[str, str]:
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
        return f"pyFAI.integrate1d:{suffix}", engine_version

    class_name = type(ai).__name__
    version = str(getattr(ai, "__version__", "") or "custom")
    if raw_method is not None and str(raw_method).strip():
        method_str = f"{class_name}.integrate1d:{str(raw_method).strip()}"
    else:
        method_str = f"{class_name}.integrate1d"
    return method_str, version


def normalize_output_formats(output_formats: Sequence[str]) -> tuple[str, ...]:
    """Canonicalize and deduplicate requested 1D output format identifiers."""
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


def normalize_q_to_angstrom_inv(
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
    if is_bare_q_length_header(x_col):
        raise ValueError(
            f"{profile_label}: Q unit must explicitly state a reciprocal length "
            "(for example nm^-1 or 1/angstrom)"
        )

    raw_unit = profile.get("x_unit")
    declared = canonicalize_q_unit(raw_unit) if raw_unit not in (None, "") else None
    if raw_unit not in (None, "") and declared is None:
        raise ValueError(f"{profile_label}: unsupported Q unit {raw_unit!r}")
    raw_unit_hint = str(profile.get("x_unit_raw", "") or "").strip()
    if raw_unit_hint and declared is None and has_explicit_q_unit_hint(raw_unit_hint, x_col):
        raise ValueError(f"{profile_label}: unsupported Q unit {raw_unit_hint!r}")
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


def extract_header_exp_mon_trans(
    header: Mapping[str, Any] | None,
) -> tuple[float | None, float | None, float | None]:
    """Extract ``(exposure_s, monitor, transmission)`` from detector header metadata."""
    if not header:
        return None, None, None
    bl = _parse_bl19b2_comment_fields(_header_description_text(header))
    exp, mon, trans = parse_header_values(dict(header))
    return (
        bl.get("exposure_s") if bl.get("exposure_s") is not None else exp,
        bl.get("monitor") if bl.get("monitor") is not None else mon,
        bl.get("transmission") if bl.get("transmission") is not None else trans,
    )


def beer_lambert_thickness_cm(transmission: float, mu_cm_inv: float) -> float:
    """Compute sample thickness ``-ln(T) / mu`` failing closed when ill-conditioned."""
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


def load_optional_1d_reference(
    path: str | Path | None,
    cache: CalibrationAssetCache,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], str] | None:
    """Preload an optional shared 1D reference profile (buffer or fluorescence) once."""
    if path is None:
        return None
    resolved = Path(path).expanduser().resolve()
    parsed = read_external_1d_profile(resolved)
    q_arr, _, _ = normalize_q_to_angstrom_inv(parsed, profile_label=resolved.name)
    return (
        q_arr,
        profile_intensity(parsed),
        profile_uncertainty(parsed),
        parsed,
        cache.get_file_sha256(resolved),
    )


def build_absolute_profile_meta(applied_ledger: set[str]) -> dict[str, Any]:
    """Build provenance metadata marking an intermediate profile as absolute cm^-1."""
    ledger_text = serialize_correction_ledger(applied_ledger)
    return {
        "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
        "intensity_unit": "1/cm",
        "operator_provenance": {
            "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
            "intensity_unit": "1/cm",
            "corrections_applied": ledger_text,
            "do_not_repeat": ledger_text,
        },
    }


def compute_negative_fraction(
    values: np.ndarray,
    warnings_out: list[str] | None = None,
    *,
    mask: np.ndarray | None = None,
) -> float | None:
    """Return the fraction of finite unmasked intensities below zero and record warning."""
    selected = values[mask == 0] if mask is not None else values.ravel()
    finite = selected[np.isfinite(selected)]
    if not finite.size:
        return None
    neg_frac = float(np.count_nonzero(finite < 0) / finite.size)
    if warnings_out is not None and neg_frac > 0.2:
        warnings_out.append(f"negative_fraction_above_0.2:{neg_frac:.4g}")
    return neg_frac


def resolve_1d_output_targets(
    output_dir: Path,
    stem: str,
    formats: tuple[str, ...],
) -> dict[str, Path]:
    """Return canonical target paths for all requested 1D output formats."""
    return {
        fmt: output_dir / f"{stem}_abs1d{_OUTPUT_1D_FORMAT_SPECS[fmt][0]}"
        for fmt in formats
    }


def all_1d_outputs_skippable(targets: Mapping[str, Path], policy: RunPolicy) -> bool:
    """Return True when every requested 1D output already exists and should skip."""
    return bool(targets) and all(
        policy.should_skip_existing(target.exists()) for target in targets.values()
    )


def resolve_cal2d_package_targets(out_2d_dir: Path, sample_id: str) -> dict[str, Path]:
    """Return all five canonical member paths of a calibrated 2D export package."""
    return {
        "cal2d_edf": out_2d_dir / "images" / f"{sample_id}_cal2d.edf",
        "mask_npy": out_2d_dir / "masks" / f"{sample_id}_mask.npy",
        "mask_edf": out_2d_dir / "masks" / f"{sample_id}_mask.edf",
        "poni": out_2d_dir / "geometry" / f"{sample_id}.poni",
        "cal2d_metadata": out_2d_dir / "metadata" / f"{sample_id}_cal2d.json",
    }


def cal2d_outputs_skippable(targets: Mapping[str, Path], policy: RunPolicy) -> bool:
    """Return True when every member of a calibrated 2D package exists and should skip."""
    return bool(targets) and all(
        policy.should_skip_existing(target.exists()) for target in targets.values()
    )


def allocate_cal2d_sample_id(out_2d_dir: Path, sample_id: str, policy: RunPolicy) -> str:
    """Allocate a non-colliding rerun sample_id under ``always-run`` when targets exist."""
    base_targets = resolve_cal2d_package_targets(out_2d_dir, sample_id)
    if policy.mode != "always-run" or not any(p.exists() for p in base_targets.values()):
        return sample_id
    for rerun_idx in range(1, 10_000):
        candidate_id = f"{sample_id}_rerun{rerun_idx}"
        cand_targets = resolve_cal2d_package_targets(out_2d_dir, candidate_id)
        if not any(p.exists() for p in cand_targets.values()):
            return candidate_id
    raise FileExistsError(f"could not allocate rerun calibrated 2D package id for: {sample_id}")


def format_1d_table_bytes(
    q: np.ndarray,
    i_abs: np.ndarray,
    err_combined: np.ndarray,
    err_statistical: np.ndarray,
    *,
    delimiter: str,
    provenance: Mapping[str, Any],
) -> bytes:
    """Format a provenance-annotated 1D absolute SAXS CSV/TSV table as UTF-8 bytes."""
    buf = io.StringIO(newline="")
    buf.write("# SAXSAbs calibrated absolute 1D SAXS profile\n")
    for key, value in sorted(provenance.items()):
        safe_key = sanitize_header_comment_text(key)
        if value is None:
            buf.write(f"# {safe_key}: null\n")
        elif isinstance(value, bool):
            buf.write(f"# {safe_key}: {'true' if value else 'false'}\n")
        else:
            buf.write(f"# {safe_key}: {sanitize_header_comment_text(value)}\n")
    writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    writer.writerow(
        [
            "Q_A^-1",
            "I_abs_cm^-1",
            "Error_CombinedStandard",
            "Error_Statistical",
        ]
    )
    q_list = np.asarray(q, dtype=np.float64).tolist()
    i_list = np.asarray(i_abs, dtype=np.float64).tolist()
    ec_list = np.asarray(err_combined, dtype=np.float64).tolist()
    es_list = np.asarray(err_statistical, dtype=np.float64).tolist()
    isfinite = math.isfinite
    if delimiter in {",", "\t"}:
        buf.write(
            "".join(
                f"{q_v:.10g}{delimiter}{i_v:.10g}{delimiter}"
                f"{'NaN' if not isfinite(ec_v) else f'{ec_v:.10g}'}{delimiter}"
                f"{'NaN' if not isfinite(es_v) else f'{es_v:.10g}'}\n"
                for q_v, i_v, ec_v, es_v in zip(
                    q_list, i_list, ec_list, es_list, strict=True
                )
            )
        )
    else:
        writer.writerows(
            (
                f"{q_v:.10g}",
                f"{i_v:.10g}",
                "NaN" if not isfinite(ec_v) else f"{ec_v:.10g}",
                "NaN" if not isfinite(es_v) else f"{es_v:.10g}",
            )
            for q_v, i_v, ec_v, es_v in zip(
                q_list, i_list, ec_list, es_list, strict=True
            )
        )
    return buf.getvalue().encode("utf-8")


def write_1d_outputs(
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
    """Write requested 1D formats atomically, honoring per-format resume-skip."""
    base_targets = resolve_1d_output_targets(output_dir, stem, formats)
    if all_1d_outputs_skippable(base_targets, policy):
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
        table_bytes = (
            format_1d_table_bytes(
                q,
                i_abs,
                err_combined,
                err_statistical,
                delimiter=_OUTPUT_1D_FORMAT_SPECS[fmt][1],
                provenance=provenance,
            )
            if fmt in {"csv", "tsv"}
            else None
        )
        max_attempts = 128 if policy.mode == "always-run" else 1
        for attempt in range(max_attempts):
            target = resolve_output_path_for_write(base_target, policy)
            try:
                if fmt in {"csv", "tsv"}:
                    assert table_bytes is not None
                    atomic_write_bytes(
                        target,
                        table_bytes,
                        overwrite=policy.overwrite_existing,
                    )
                    written[fmt] = str(target)
                elif fmt == "cansas_xml":
                    written[fmt] = str(
                        write_cansas1d_xml(
                            target,
                            q,
                            i_abs,
                            err=err_combined,
                            metadata=writer_meta,
                            overwrite=policy.overwrite_existing,
                        )
                    )
                elif fmt == "nxcansas_h5":
                    written[fmt] = str(
                        write_nxcansas_h5(
                            target,
                            q,
                            i_abs,
                            err=err_combined,
                            metadata=writer_meta,
                            overwrite=policy.overwrite_existing,
                        )
                    )
                break
            except FileExistsError:
                if policy.mode != "always-run" or attempt + 1 >= max_attempts:
                    raise
    return written, False


def build_qc_summary(items: Sequence[BatchItemReport]) -> dict[str, Any]:
    """Aggregate batch QC metrics across completed item reports."""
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


def write_batch_reports(
    output_dir: Path,
    summary: BatchRunSummary,
) -> tuple[Path, Path]:
    """Write ``batch_manifest.csv`` and ``batch_summary.json`` atomically with fsync."""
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
    atomic_write_bytes(manifest_path, buf.getvalue().encode("utf-8"), overwrite=True)

    final_payload = replace(
        summary,
        manifest_path=manifest_path,
        summary_json_path=summary_path,
    ).to_dict()
    atomic_write_json(summary_path, final_payload, overwrite=True, allow_nan=False)
    return manifest_path, summary_path
