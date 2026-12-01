"""Internal 1D/2D preflight, pairing, and parallel batch runners for CalibrationSession.

All optional dependencies (``pyFAI``, ``fabio``, ``h5py``, ``tifffile``) stay
lazy; callers pass the active :class:`CalibrationSession` so asset caching,
integrator locking, and profile state stay centralized.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from saxsabs.core._engine_io import (
    DEFAULT_BLANK_TRANSMISSION_TOLERANCE,
    all_1d_outputs_skippable,
    allocate_cal2d_sample_id,
    apply_declared_intensity_state,
    beer_lambert_thickness_cm,
    build_absolute_profile_meta,
    cal2d_outputs_skippable,
    compute_negative_fraction,
    extract_header_exp_mon_trans,
    load_optional_1d_reference,
    normalize_output_formats,
    normalize_q_to_angstrom_inv,
    optional_path,
    resolve_1d_output_targets,
    resolve_2d_thickness_policy,
    resolve_cal2d_package_targets,
    resolve_fluorescence_settings,
    validate_workers,
    write_1d_outputs,
)
from saxsabs.core._validation import coerce_positive_float, is_bool_like
from saxsabs.core.buffer_subtraction import subtract_buffer
from saxsabs.core.compute import (
    DEFAULT_GPU_PIXEL_THRESHOLD,
    blas_thread_guard,
    normalize_compute_backend,
    normalize_gpu_device_selector,
    reduce_detector_frame_gpu,
    scale_detector_image_gpu,
    summarize_batch_compute,
)
from saxsabs.core.detector_reduction import normalize_detector_frame, validate_blank_transmission
from saxsabs.core.normalization import compute_norm_factor
from saxsabs.core.discovery import (
    DiscoveredAsset,
    ReferencePairing,
    _extract_detector_header_meta,
    pair_sample_references,
)
from saxsabs.core.execution_policy import RunPolicy
from saxsabs.core.fluorescence_subtraction import (
    combine_sequential_standard_uncertainties,
    subtract_fluorescence,
)
from saxsabs.core.intensity_state import (
    IntensityState,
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
from saxsabs.io.parsers import profile_intensity, profile_uncertainty, read_external_1d_profile

if TYPE_CHECKING:
    from saxsabs.core.calibration_engine import (
        BatchItemReport,
        BatchRunSummary,
        CalibrationSession,
    )

_T = TypeVar("_T")


def _is_positive_finite(value: Any) -> bool:
    if value is None or is_bool_like(value):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric) and numeric > 0


@dataclass(frozen=True)
class _Pending2DWork:
    """Pre-checked 2D batch sample requiring at least one missing or overwritten output."""

    index: int
    sample_path: Path
    sample_id: str
    base_1d_targets: dict[str, Path]
    cal2d_targets: dict[str, Path]
    skip_1d: bool
    skip_2d: bool


def _execute_batch_items(
    items: Sequence[_T],
    worker_fn: Callable[[_T], BatchItemReport],
    *,
    workers: int,
) -> list[BatchItemReport]:
    if not items:
        return []
    if workers == 1 or len(items) <= 1:
        return [worker_fn(item) for item in items]
    with blas_thread_guard(1), ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(worker_fn, items))


def resolve_2d_ref_lists(
    session: CalibrationSession,
    backgrounds: Sequence[str | Path] | None,
    darks: Sequence[str | Path] | None,
) -> tuple[list[Path], list[Path]]:
    """Resolve background and dark candidate path lists from overrides or profile defaults."""
    profile = session.profile
    bg_list = (
        [Path(p) for p in backgrounds]
        if backgrounds
        else ([Path(profile.background_path)] if profile.background_path else [])
    )
    dark_list = (
        [Path(p) for p in darks]
        if darks
        else ([Path(profile.dark_path)] if profile.dark_path else [])
    )
    return bg_list, dark_list


def resolve_2d_pairings(
    session: CalibrationSession,
    sample_paths: Sequence[Path],
    *,
    backgrounds: Sequence[str | Path] | None,
    darks: Sequence[str | Path] | None,
    prefer_same_session: bool,
    blank_transmission_tolerance: float = DEFAULT_BLANK_TRANSMISSION_TOLERANCE,
    open_image_fn: Callable[[str | Path], Any] | None,
) -> tuple[list[ReferencePairing], dict[str, dict[str, Any]]]:
    """Pair sample frames with single fixed or session-aware multi-reference BG/dark frames."""
    bg_list, dark_list = resolve_2d_ref_lists(session, backgrounds, darks)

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


def run_preflight_1d(
    session: CalibrationSession,
    inputs: Sequence[str | Path],
    *,
    sample_thickness_cm: float | None = None,
    apply_thickness: bool = True,
    declared_intensity_state: str | None = None,
    read_profile_fn: Callable[[str | Path], dict[str, Any]] = read_external_1d_profile,
) -> tuple[PreflightGateSummary, list[dict[str, Any]]]:
    """Validate 1D batch inputs before running absolute-intensity scaling."""
    profile = session.profile
    paths = [Path(p) for p in inputs]
    reports: list[dict[str, Any]] = []
    failed = 0
    warnings_total = 0
    risky = 0

    eff_thk = (
        sample_thickness_cm
        if sample_thickness_cm is not None
        else profile.sample_thickness_cm
    )
    k_ok = profile.is_calibrated
    thk_ok = (not apply_thickness) or _is_positive_finite(eff_thk)

    for path in paths:
        item_warnings: list[str] = []
        try:
            if not k_ok:
                raise ValueError("session profile is not calibrated (missing k_factor)")
            if not thk_ok:
                raise ValueError(
                    "sample_thickness_cm is required when apply_thickness=True"
                )
            parsed = read_profile_fn(path)
            parsed = apply_declared_intensity_state(
                parsed, declared_intensity_state, profile_label=path.name
            )
            q_arr, orig_unit, conv = normalize_q_to_angstrom_inv(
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


def run_calibrate_1d_batch(
    session: CalibrationSession,
    inputs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    item_report_cls: type[BatchItemReport],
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
    workers: int | str = 1,
    compute: str | None = None,
    gpu_device: str | None = None,
    read_profile_fn: Callable[[str | Path], dict[str, Any]] = read_external_1d_profile,
) -> BatchRunSummary:
    """Convert a batch of reduced relative 1D profiles to absolute cm^-1 scale."""
    profile = session.profile
    if not profile.is_calibrated or profile.k_factor is None:
        raise ValueError("CalibrationSession requires a calibrated profile (k_factor > 0)")
    k_val = float(profile.k_factor)
    eff_policy = policy if policy is not None else RunPolicy()
    # Validate compute arguments early without triggering GPU probing; 1D calibration is CPU-only.
    normalize_compute_backend(compute if compute is not None else session.compute)
    normalize_gpu_device_selector(gpu_device if gpu_device is not None else session.gpu_device)
    paths = [Path(p) for p in inputs]
    eff_workers = validate_workers(workers, n_items=len(paths) or 1, gpu_active=False)
    formats = normalize_output_formats(output_formats)
    if not formats:
        raise ValueError("at least one 1D output format is required")
    out_root = Path(output_dir).expanduser().resolve()

    eff_thk_raw = (
        sample_thickness_cm
        if sample_thickness_cm is not None
        else profile.sample_thickness_cm
    )
    if apply_thickness:
        if eff_thk_raw is None:
            raise ValueError(
                "sample_thickness_cm must be finite and > 0 when apply_thickness=True"
            )
        eff_thk: float | None = coerce_positive_float("sample_thickness_cm", eff_thk_raw)
    else:
        eff_thk = None

    buffer_data = load_optional_1d_reference(buffer_path, session.cache)
    fluo_method, fluo_f0, fluo_beta, fluo_window = resolve_fluorescence_settings(
        profile,
        method=fluorescence_method,
        f0=fluorescence_f0,
        beta=fluorescence_beta,
        high_q_window=fluorescence_high_q_window,
    )
    fluo_profile_data = load_optional_1d_reference(fluorescence_path, session.cache)

    profile_fp = profile.fingerprint()
    context_fp = (
        profile.calibration_context.fingerprint()
        if profile.calibration_context is not None
        else None
    )
    started = time.perf_counter()

    def _process_one(path: Path) -> BatchItemReport:
        t0 = time.perf_counter()
        item_warnings: list[str] = []
        try:
            stem = make_sample_id(path.stem, path)
            base_targets = resolve_1d_output_targets(out_root, stem, formats)
            if all_1d_outputs_skippable(base_targets, eff_policy):
                return item_report_cls(
                    source_path=path,
                    status="skipped_existing",
                    output_paths={fmt: str(target) for fmt, target in base_targets.items()},
                    thickness_cm=eff_thk,
                    elapsed_seconds=time.perf_counter() - t0,
                    compute_backend="skipped",
                    gpu_device=None,
                )

            parsed = read_profile_fn(path)
            parsed = apply_declared_intensity_state(
                parsed, declared_intensity_state, profile_label=path.name
            )
            q_arr, orig_q_unit, q_conv = normalize_q_to_angstrom_inv(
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
            abs_profile_meta = build_absolute_profile_meta(applied_ledger)
            provenance: dict[str, Any] = {
                "calibration_profile_name": profile.name,
                "calibration_profile_fingerprint": profile_fp,
                "k_factor": f"{k_val:.10g}",
                "formula_version": profile.formula_version,
                "monitor_mode": profile.monitor_mode,
                "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
                "intensity_unit": "1/cm",
                "q_unit_original": orig_q_unit,
                "q_unit_conversion": q_conv,
                "uncertainty_model": "statistical_propagated_combined_unknown_nan",
            }
            if context_fp is not None:
                provenance["calibration_context_fingerprint"] = context_fp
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
                prev_stat, prev_comb = err_stat, err_comb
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
                if buffer_alpha_uncertainty is not None:
                    provenance["buffer_alpha_uncertainty"] = (
                        f"{float(buffer_alpha_uncertainty):.10g}"
                    )
                if buf_res.high_q_check_passed is False:
                    item_warnings.append("buffer_high_q_residual_check_failed")
                abs_profile_meta = build_absolute_profile_meta(applied_ledger)

            if fluo_method is not None:
                prev_stat, prev_comb = err_stat, err_comb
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
                if fluo_res.f0_uncertainty is not None:
                    provenance["fluorescence_f0_uncertainty"] = (
                        f"{fluo_res.f0_uncertainty:.10g}"
                    )
                provenance["fluorescence_beta"] = f"{fluo_res.beta:.10g}"
                if fluo_res.beta_uncertainty is not None:
                    provenance["fluorescence_beta_uncertainty"] = (
                        f"{fluo_res.beta_uncertainty:.10g}"
                    )
                if fluo_res.high_q_window is not None:
                    provenance["fluorescence_high_q_window"] = json.dumps(
                        [fluo_res.high_q_window[0], fluo_res.high_q_window[1]],
                        separators=(",", ":"),
                    )
                if fluo_profile_data is not None and fluorescence_path is not None:
                    provenance["fluorescence_source_name"] = Path(fluorescence_path).name
                    provenance["fluorescence_source_sha256"] = fluo_profile_data[4]
                if fluo_res.high_q_check_passed is False:
                    item_warnings.append("fluorescence_high_q_residual_check_failed")

            provenance["corrections_applied"] = serialize_correction_ledger(applied_ledger)
            provenance["do_not_repeat"] = serialize_correction_ledger(applied_ledger)
            neg_frac = compute_negative_fraction(i_abs, item_warnings)

            written_paths, was_skipped = write_1d_outputs(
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
            return item_report_cls(
                source_path=path,
                status="skipped_existing" if was_skipped else "success",
                output_paths=written_paths,
                thickness_cm=eff_thk,
                q_points=int(q_arr.size),
                negative_fraction=neg_frac,
                warnings=tuple(item_warnings),
                elapsed_seconds=time.perf_counter() - t0,
                compute_backend="skipped" if was_skipped else "cpu",
                gpu_device=None,
            )
        except Exception as exc:
            return item_report_cls(
                source_path=path,
                status="failed",
                thickness_cm=eff_thk,
                warnings=tuple(item_warnings),
                error=str(exc),
                elapsed_seconds=time.perf_counter() - t0,
            )

    results = _execute_batch_items(paths, _process_one, workers=eff_workers)
    exec_summary = summarize_batch_compute(
        [r.compute_backend for r in results if r.status == "success"],
        skipped_count=sum(1 for r in results if r.status == "skipped_existing"),
        cpu_only_reason="1D calibration batch is CPU-only; GPU acceleration is not applicable",
    )
    return session._finalize_batch_run(
        mode="1d_batch",
        profile_fp=profile_fp,
        k_val=k_val,
        out_root=out_root,
        results=results,
        started=started,
        workers_used=eff_workers,
        compute_backend=exec_summary["compute_backend"],
        gpu_device=exec_summary["gpu_device"],
        policy_backend=exec_summary["policy_backend"],
        gpu_frames=exec_summary["gpu_frames"],
        cpu_frames=exec_summary["cpu_frames"],
        fallback_reasons=exec_summary["fallback_reasons"],
    )


def run_preflight_2d(
    session: CalibrationSession,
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
    profile = session.profile
    sample_paths = [
        item.path if isinstance(item, DiscoveredAsset) else Path(item)
        for item in samples
    ]
    pairings, _ = session._resolve_2d_pairings(
        sample_paths,
        backgrounds=backgrounds,
        darks=darks,
        prefer_same_session=prefer_same_session,
        blank_transmission_tolerance=blank_transmission_tolerance,
        open_image_fn=open_image_fn,
    )
    eff_poni = optional_path(poni_path, profile.poni_path)
    thickness_error: str | None = None
    eff_thk: float | None = None
    eff_mu: float | None = None
    try:
        eff_thk, eff_mu = resolve_2d_thickness_policy(profile, sample_thickness_cm, mu_cm_inv)
    except ValueError as exc:
        thickness_error = str(exc)

    ref_header_cache: dict[Path, tuple[dict[str, Any], str | None]] = {}

    def _get_ref_header(ref_path: Path) -> tuple[dict[str, Any], str | None]:
        resolved = ref_path.expanduser().resolve()
        if resolved not in ref_header_cache:
            if open_image_fn is not None:
                loaded = session.cache.get_detector_image(
                    resolved, dtype=np.float64, open_image_fn=open_image_fn
                )
                r_exp, r_mon, r_trans = extract_header_exp_mon_trans(loaded.header)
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

    reports: list[dict[str, Any]] = []
    failed = 0
    risky = 0
    warnings_total = 0

    for pair in pairings:
        item_warnings = list(pair.warnings)
        try:
            if not profile.is_calibrated:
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
                beer_lambert_thickness_cm(meta["transmission"], eff_mu)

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


def run_calibrate_2d_batch(
    session: CalibrationSession,
    samples: Sequence[str | Path | DiscoveredAsset],
    output_dir: str | Path,
    *,
    item_report_cls: type[BatchItemReport],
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
    workers: int | str = 1,
    compute: str | None = None,
    gpu_device: str | None = None,
    open_image_fn: Callable[[str | Path], Any] | None = None,
    integrator: Any | None = None,
) -> BatchRunSummary:
    """Process a batch of 2D detector frames to calibrated 1D profiles and/or 2D packages."""
    profile = session.profile
    if not profile.is_calibrated or profile.k_factor is None:
        raise ValueError("CalibrationSession requires a calibrated profile (k_factor > 0)")
    if not export_1d and not export_2d:
        raise ValueError("at least one of export_1d or export_2d must be True")
    k_val = float(profile.k_factor)
    eff_policy = policy if policy is not None else RunPolicy()
    compute_policy = session.resolve_compute_policy(compute=compute, gpu_device=gpu_device)
    sample_paths = [
        item.path if isinstance(item, DiscoveredAsset) else Path(item)
        for item in samples
    ]
    eff_workers = validate_workers(
        workers,
        n_items=len(sample_paths) or 1,
        gpu_active=compute_policy.gpu_active,
    )
    formats = normalize_output_formats(output_formats) if export_1d else ()
    if export_1d and not formats:
        raise ValueError("at least one 1D output format is required when export_1d=True")

    eff_thk, eff_mu = resolve_2d_thickness_policy(profile, sample_thickness_cm, mu_cm_inv)

    eff_poni = optional_path(poni_path, profile.poni_path)
    if (export_1d or export_2d) and integrator is None and eff_poni is None:
        raise ValueError("poni_path is required for 2D batch processing")
    if export_2d and (eff_poni is None or not eff_poni.is_file()):
        raise FileNotFoundError(
            f"PONI file required for calibrated 2D export: "
            f"{eff_poni if eff_poni is not None else '(none)'}"
        )

    fluo_method, fluo_f0, fluo_beta, fluo_window = resolve_fluorescence_settings(
        profile,
        method=fluorescence_method,
        f0=fluorescence_f0,
        beta=fluorescence_beta,
        high_q_window=fluorescence_high_q_window,
    )

    out_root = Path(output_dir).expanduser().resolve()
    out_1d_dir = out_root / "profiles_1d" if export_2d else out_root
    out_2d_dir = out_root / "calibrated_2d"
    profile_fp = profile.fingerprint()
    started = time.perf_counter()

    # Fast-path pre-check under resume-skip BEFORE heavy mask/flat/integrator loads
    # or detector image reads, preserving multi-format and 1D/2D partial resume.
    bg_list, dark_list = resolve_2d_ref_lists(session, backgrounds, darks)
    single_ref = len(bg_list) <= 1 and len(dark_list) <= 1
    fixed_bg_str = str(bg_list[0]) if (single_ref and bg_list) else None
    fixed_dark_str = str(dark_list[0]) if (single_ref and dark_list) else None

    fast_skipped: dict[int, BatchItemReport] = {}
    pending: list[_Pending2DWork] = []
    for idx, sp in enumerate(sample_paths):
        sample_id = make_sample_id(sp.stem, sp)
        base_1d_targets = (
            resolve_1d_output_targets(out_1d_dir, sample_id, formats) if export_1d else {}
        )
        cal2d_targets = (
            resolve_cal2d_package_targets(out_2d_dir, sample_id) if export_2d else {}
        )
        skip_1d = (not export_1d) or all_1d_outputs_skippable(base_1d_targets, eff_policy)
        skip_2d = (not export_2d) or cal2d_outputs_skippable(cal2d_targets, eff_policy)
        if skip_1d and skip_2d:
            existing_outputs: dict[str, str] = {}
            if export_1d:
                existing_outputs.update(
                    {fmt: str(target) for fmt, target in base_1d_targets.items()}
                )
            if export_2d:
                existing_outputs["cal2d_edf"] = str(cal2d_targets["cal2d_edf"])
                existing_outputs["cal2d_metadata"] = str(cal2d_targets["cal2d_metadata"])
            fast_skipped[idx] = item_report_cls(
                source_path=sp,
                status="skipped_existing",
                output_paths=existing_outputs,
                thickness_cm=eff_thk,
                background_path=fixed_bg_str,
                dark_path=fixed_dark_str,
                elapsed_seconds=0.0,
                compute_backend="skipped",
                gpu_device=None,
            )
        else:
            pending.append(
                _Pending2DWork(
                    index=idx,
                    sample_path=sp,
                    sample_id=sample_id,
                    base_1d_targets=base_1d_targets,
                    cal2d_targets=cal2d_targets,
                    skip_1d=skip_1d,
                    skip_2d=skip_2d,
                )
            )

    if not pending:
        results = [fast_skipped[idx] for idx in range(len(sample_paths))]
        exec_summary = summarize_batch_compute(
            [],
            skipped_count=len(fast_skipped),
            policy=compute_policy,
        )
        return session._finalize_batch_run(
            mode="2d_batch",
            profile_fp=profile_fp,
            k_val=k_val,
            out_root=out_root,
            results=results,
            started=started,
            workers_used=eff_workers,
            compute_backend=exec_summary["compute_backend"],
            gpu_device=exec_summary["gpu_device"],
            policy_backend=exec_summary["policy_backend"],
            gpu_frames=exec_summary["gpu_frames"],
            cpu_frames=exec_summary["cpu_frames"],
            fallback_reasons=exec_summary["fallback_reasons"],
        )

    eff_mask_path = optional_path(mask_path, profile.mask_path)
    eff_flat_path = optional_path(flat_path, profile.flat_path)
    context_fp = (
        profile.calibration_context.fingerprint()
        if profile.calibration_context is not None
        else None
    )
    poni_sha256 = (
        session.cache.get_file_sha256(eff_poni)
        if eff_poni is not None and eff_poni.is_file()
        else profile.poni_sha256
    )
    mask_sha256 = (
        session.cache.get_file_sha256(eff_mask_path)
        if eff_mask_path is not None and eff_mask_path.is_file()
        else profile.mask_sha256
    )
    flat_sha256 = (
        session.cache.get_file_sha256(eff_flat_path)
        if eff_flat_path is not None and eff_flat_path.is_file()
        else profile.flat_sha256
    )
    mask_arr = (
        session._load_mask_array(eff_mask_path, open_image_fn=open_image_fn)
        if eff_mask_path is not None
        else None
    )
    flat_arr = (
        session.cache.get_detector_image(
            eff_flat_path, dtype=np.float64, open_image_fn=open_image_fn
        ).data
        if eff_flat_path is not None
        else None
    )
    ai = None
    if export_1d and any(not work.skip_1d for work in pending):
        if integrator is not None:
            ai = integrator
        else:
            assert eff_poni is not None
            ai = session.cache.get_integrator(eff_poni)

    pairings, sample_meta_map = session._resolve_2d_pairings(
        [work.sample_path for work in pending],
        backgrounds=backgrounds,
        darks=darks,
        prefer_same_session=prefer_same_session,
        blank_transmission_tolerance=blank_transmission_tolerance,
        open_image_fn=open_image_fn,
    )

    def _process_one(work_and_pair: tuple[_Pending2DWork, ReferencePairing]) -> BatchItemReport:
        work, pair = work_and_pair
        t0 = time.perf_counter()
        item_warnings = list(pair.warnings)
        group_id = (sample_meta_map.get(str(pair.sample_path)) or {}).get("group_id")
        item_backends: list[str] = []
        item_gpu_devices: list[str] = []
        item_fallbacks: list[str] = []
        try:
            if pair.background_path is None:
                raise ValueError("no background reference matched for sample")
            if pair.dark_path is None:
                raise ValueError("no dark reference matched for sample")

            sample_loaded = load_detector_image(
                pair.sample_path, dtype=np.float64, open_image_fn=open_image_fn
            )
            bg_loaded = session.cache.get_detector_image(
                pair.background_path, dtype=np.float64, open_image_fn=open_image_fn
            )
            dark_loaded = session.cache.get_detector_image(
                pair.dark_path, dtype=np.float64, open_image_fn=open_image_fn
            )

            s_exp, s_mon, s_trans = extract_header_exp_mon_trans(sample_loaded.header)
            bg_exp, bg_mon, bg_trans = extract_header_exp_mon_trans(bg_loaded.header)
            dark_exp, _, _ = extract_header_exp_mon_trans(dark_loaded.header)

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
                else beer_lambert_thickness_cm(s_trans, float(eff_mu))
            )
            bg_frame = session.cache.get_normalized_background(
                pair.background_path,
                pair.dark_path,
                background_exposure_s=bg_exp,
                dark_exposure_s=dark_exp,
                background_monitor=bg_mon,
                monitor_mode=profile.monitor_mode,
                open_image_fn=open_image_fn,
            )
            use_fused_gpu = (
                compute_policy.array_backend != "cpu"
                and sample_loaded.data.size >= DEFAULT_GPU_PIXEL_THRESHOLD
            )
            if use_fused_gpu:
                norm_s = compute_norm_factor(s_exp, s_mon, s_trans, profile.monitor_mode)
                if not math.isfinite(norm_s) or norm_s <= 0:
                    raise ValueError("detector normalization factor must be finite and > 0")
                dark_scale_s = float(s_exp) / float(dark_exp)
                if not math.isfinite(dark_scale_s):
                    raise ValueError("detector dark scale must be finite")
                sample_norm_factor = float(norm_s)
                abs_unflattened, arr_details = reduce_detector_frame_gpu(
                    sample_loaded.data,
                    dark_loaded.data,
                    dark_scale_sample=dark_scale_s,
                    norm_sample=sample_norm_factor,
                    background_normed=bg_frame.image,
                    alpha=profile.alpha,
                    k_factor=k_val,
                    thickness_cm=thickness,
                    flat=None,
                    apply_flat=False,
                    policy=compute_policy,
                    min_pixels=0,
                    return_details=True,
                )
                item_backends.append(arr_details.backend)
                if arr_details.gpu_active and arr_details.device_name:
                    item_gpu_devices.append(arr_details.device_name)
                if arr_details.fallback_reason:
                    item_fallbacks.append(arr_details.fallback_reason)
                net_image = None
            else:
                sample_frame = normalize_detector_frame(
                    sample_loaded.data,
                    dark_loaded.data,
                    image_exposure_s=s_exp,
                    dark_exposure_s=dark_exp,
                    monitor=s_mon,
                    transmission=s_trans,
                    monitor_mode=profile.monitor_mode,
                    policy=compute_policy,
                )
                sample_norm_factor = sample_frame.normalization_factor
                with np.errstate(over="ignore", invalid="ignore"):
                    net_image = sample_frame.image - profile.alpha * bg_frame.image
                if not np.all(np.isfinite(net_image)):
                    raise ValueError("net detector image contains non-finite values")
                item_backends.append("cpu")
                abs_unflattened = None

            output_paths: dict[str, str] = {}
            skipped_1d = False
            q_points: int | None = None
            neg_frac: float | None = None
            sample_id = work.sample_id

            if export_1d:
                if work.skip_1d:
                    skipped_1d = True
                    output_paths.update(
                        {fmt: str(target) for fmt, target in work.base_1d_targets.items()}
                    )
                else:
                    assert ai is not None
                    if abs_unflattened is not None:
                        abs_for_1d = abs_unflattened
                    else:
                        assert net_image is not None
                        abs_for_1d = build_absolute_detector_image(
                            net_image,
                            k_val,
                            thickness,
                            flat=None,
                            apply_flat=False,
                            policy=compute_policy,
                        )
                    q_arr, i_abs, _, _, resolved_1d = session._integrate_2d_image_with_resolution(
                        ai,
                        abs_for_1d,
                        npt=profile.npt,
                        mask=mask_arr,
                        flat=flat_arr,
                        policy=compute_policy,
                    )
                    item_backends.append(resolved_1d.backend if resolved_1d.gpu_active else "cpu")
                    if resolved_1d.gpu_active and resolved_1d.device_name:
                        item_gpu_devices.append(resolved_1d.device_name)
                    if resolved_1d.fallback_reason:
                        item_fallbacks.append(resolved_1d.fallback_reason)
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
                    if profile.correct_solid_angle:
                        applied.add("solid_angle")
                    if profile.polarization_factor is not None:
                        applied.add("polarization")
                    if flat_arr is not None:
                        applied.add("flat_field")
                    provenance: dict[str, Any] = {
                        "calibration_profile_name": profile.name,
                        "calibration_profile_fingerprint": profile_fp,
                        "k_factor": f"{k_val:.10g}",
                        "formula_version": profile.formula_version,
                        "monitor_mode": profile.monitor_mode,
                        "correct_solid_angle": profile.correct_solid_angle,
                        "polarization_factor": profile.polarization_factor,
                        "poni_sha256": poni_sha256,
                        "mask_sha256": mask_sha256,
                        "flat_sha256": flat_sha256,
                        "thickness_cm": f"{thickness:.10g}",
                        "thickness_source": (
                            "configured_fixed_thickness"
                            if eff_thk is not None
                            else "beer_lambert_mu"
                        ),
                        "intensity_state": IntensityState.ABSOLUTE_CM_INV.value,
                        "intensity_unit": "1/cm",
                        "uncertainty_model": "detector_2d_1d_uncertainty_unavailable_nan",
                    }
                    if context_fp is not None:
                        provenance["calibration_context_fingerprint"] = context_fp

                    if fluo_method is not None:
                        abs_meta = build_absolute_profile_meta(applied)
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
                        if fluo_res.high_q_window is not None:
                            provenance["fluorescence_high_q_window"] = json.dumps(
                                [fluo_res.high_q_window[0], fluo_res.high_q_window[1]],
                                separators=(",", ":"),
                            )
                        if fluo_res.high_q_check_passed is False:
                            item_warnings.append("fluorescence_high_q_residual_check_failed")

                    provenance["corrections_applied"] = serialize_correction_ledger(applied)
                    provenance["do_not_repeat"] = serialize_correction_ledger(applied)
                    neg_frac = compute_negative_fraction(i_abs, item_warnings)

                    written_1d, skipped_1d = write_1d_outputs(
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
                if work.skip_2d:
                    skipped_2d = True
                    output_paths["cal2d_edf"] = str(work.cal2d_targets["cal2d_edf"])
                    output_paths["cal2d_metadata"] = str(work.cal2d_targets["cal2d_metadata"])
                else:
                    if abs_unflattened is not None:
                        if flat_arr is not None and cal2d_apply_flat:
                            abs_2d, scale_details = scale_detector_image_gpu(
                                abs_unflattened,
                                k_factor=1.0,
                                thickness_cm=1.0,
                                flat=flat_arr,
                                apply_flat=True,
                                policy=compute_policy,
                                min_pixels=0,
                                return_details=True,
                            )
                            item_backends.append(scale_details.backend)
                            if scale_details.gpu_active and scale_details.device_name:
                                item_gpu_devices.append(scale_details.device_name)
                            if scale_details.fallback_reason:
                                item_fallbacks.append(scale_details.fallback_reason)
                        else:
                            abs_2d = abs_unflattened
                    else:
                        assert net_image is not None
                        abs_2d = build_absolute_detector_image(
                            net_image,
                            k_val,
                            thickness,
                            flat=flat_arr,
                            apply_flat=cal2d_apply_flat,
                            policy=compute_policy,
                        )
                    if neg_frac is None:
                        neg_frac = compute_negative_fraction(abs_2d, mask=mask_arr)

                    assert eff_poni is not None
                    flat_applied_in_2d = bool(flat_arr is not None and cal2d_apply_flat)
                    cal2d_metadata: dict[str, Any] = {
                        "calibration_profile_name": profile.name,
                        "calibration_profile_fingerprint": profile_fp,
                        "k_factor": k_val,
                        "thickness_cm": thickness,
                        "flat_path": (
                            None
                            if flat_applied_in_2d or eff_flat_path is None
                            else str(eff_flat_path)
                        ),
                        "normalization": {
                            "monitor_mode": profile.monitor_mode,
                            "exposure_s": s_exp,
                            "monitor": s_mon,
                            "transmission": s_trans,
                            "norm_sample": sample_norm_factor,
                        },
                        "background": {
                            "alpha": profile.alpha,
                            "norm_background": bg_frame.normalization_factor,
                        },
                        "integration_policy": {
                            "correctSolidAngle": profile.correct_solid_angle,
                            "polarization_applied": (
                                profile.polarization_factor is not None
                            ),
                            "polarization_factor": profile.polarization_factor,
                            "flat_applied_in_image": flat_applied_in_2d,
                        },
                    }
                    if context_fp is not None:
                        cal2d_metadata["calibration_context_fingerprint"] = context_fp

                    max_cal2d_attempts = 128 if eff_policy.mode == "always-run" else 1
                    for attempt in range(max_cal2d_attempts):
                        export_sample_id = allocate_cal2d_sample_id(
                            out_2d_dir, sample_id, eff_policy
                        )
                        try:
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
                                    metadata=cal2d_metadata,
                                )
                            )
                            break
                        except FileExistsError:
                            if (
                                eff_policy.mode != "always-run"
                                or attempt + 1 >= max_cal2d_attempts
                            ):
                                raise
                    output_paths["cal2d_edf"] = str(export_res.image_path)
                    output_paths["cal2d_metadata"] = str(export_res.metadata_path)

            all_skipped = (not export_1d or skipped_1d) and (not export_2d or skipped_2d)
            if all_skipped:
                item_backend = "skipped"
                item_gpu_dev = None
                item_fallback_text = None
            else:
                gpu_used = [b for b in item_backends if b in {"opencl", "cupy", "torch"}]
                if gpu_used:
                    item_backend = gpu_used[0]
                    item_gpu_dev = (
                        item_gpu_devices[0]
                        if item_gpu_devices
                        else compute_policy.gpu_device_name
                    )
                else:
                    item_backend = "cpu"
                    item_gpu_dev = None
                item_fallback_text = "; ".join(dict.fromkeys(item_fallbacks)) or None
            return item_report_cls(
                source_path=pair.sample_path,
                status="skipped_existing" if all_skipped else "success",
                output_paths=output_paths,
                thickness_cm=thickness,
                norm_factor=sample_norm_factor,
                background_path=str(pair.background_path),
                dark_path=str(pair.dark_path),
                group_id=group_id,
                q_points=q_points,
                negative_fraction=neg_frac,
                warnings=tuple(dict.fromkeys(item_warnings)),
                elapsed_seconds=time.perf_counter() - t0,
                compute_backend=item_backend,
                gpu_device=item_gpu_dev,
                fallback_reason=item_fallback_text,
            )
        except Exception as exc:
            return item_report_cls(
                source_path=pair.sample_path,
                status="failed",
                background_path=str(pair.background_path) if pair.background_path else None,
                dark_path=str(pair.dark_path) if pair.dark_path else None,
                group_id=group_id,
                warnings=tuple(dict.fromkeys(item_warnings)),
                error=str(exc),
                elapsed_seconds=time.perf_counter() - t0,
                fallback_reason="; ".join(dict.fromkeys(item_fallbacks)) or None,
            )

    pending_reports = _execute_batch_items(
        list(zip(pending, pairings, strict=True)),
        _process_one,
        workers=eff_workers,
    )
    by_index: dict[int, BatchItemReport] = dict(fast_skipped)
    for work, report in zip(pending, pending_reports, strict=True):
        by_index[work.index] = report
    results = [by_index[idx] for idx in range(len(sample_paths))]

    exec_summary = summarize_batch_compute(
        [r.compute_backend for r in results if r.status == "success"],
        gpu_devices=[r.gpu_device for r in results if r.status == "success"],
        skipped_count=sum(1 for r in results if r.status == "skipped_existing"),
        policy=compute_policy,
        fallback_reasons=[r.fallback_reason for r in results if r.fallback_reason],
    )
    return session._finalize_batch_run(
        mode="2d_batch",
        profile_fp=profile_fp,
        k_val=k_val,
        out_root=out_root,
        results=results,
        started=started,
        workers_used=eff_workers,
        compute_backend=exec_summary["compute_backend"],
        gpu_device=exec_summary["gpu_device"],
        policy_backend=exec_summary["policy_backend"],
        gpu_frames=exec_summary["gpu_frames"],
        cpu_frames=exec_summary["cpu_frames"],
        fallback_reasons=exec_summary["fallback_reasons"],
    )
