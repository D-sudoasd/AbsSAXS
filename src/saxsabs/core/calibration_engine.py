"""Unified, reusable, intelligent SAXS absolute-intensity calibration engine.

:class:`CalibrationSession` orchestrates 1D and 2D SAXS calibration, preflight
checks, smart reference pairing, shared asset caching, optional parallel batch
execution, and provenance-complete exports while keeping all optional
dependencies (``pyFAI``, ``fabio``, ``h5py``, ``tifffile``) lazy.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from saxsabs.constants import get_reference_data
from saxsabs.core._atomic import atomic_write_bytes as _atomic_write_bytes
from saxsabs.core._engine_batch import (
    resolve_2d_pairings,
    run_calibrate_1d_batch,
    run_calibrate_2d_batch,
    run_preflight_1d,
    run_preflight_2d,
)
from saxsabs.core._engine_io import (
    DEFAULT_BEER_LAMBERT_MAX_T,
    DEFAULT_BEER_LAMBERT_MIN_T,
    DEFAULT_BLANK_TRANSMISSION_TOLERANCE,
    SUPPORTED_1D_OUTPUT_FORMATS,
    apply_declared_intensity_state as _apply_declared_intensity_state,
    beer_lambert_thickness_cm as _beer_lambert_thickness_cm,
    build_qc_summary as _build_qc_summary,
    describe_integration_engine as _describe_integration_engine,
    extract_header_exp_mon_trans as _extract_header_exp_mon_trans,
    format_1d_table_bytes as _format_1d_table_bytes,
    normalize_output_formats as _normalize_output_formats,
    normalize_q_to_angstrom_inv as _normalize_q_to_angstrom_inv,
    optional_path as _optional_path,
    resolve_2d_thickness_policy as _resolve_2d_thickness_policy,
    sanitize_header_comment_text as _sanitize_header_comment_text,
    validate_workers as _validate_workers,
    write_1d_outputs as _write_1d_outputs,
    write_batch_reports as _write_batch_reports,
)
from saxsabs.core._validation import coerce_positive_float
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
from saxsabs.core.compute import (
    ComputePolicy,
    PyFAIMethodResolution,
    integrate1d_with_policy,
    resolve_compute_policy,
)
from saxsabs.core.detector_reduction import build_nist_net_image, validate_blank_transmission
from saxsabs.core.discovery import (
    DatasetDiscoverySummary,
    DiscoveredAsset,
    ReferencePairing,
    discover_dataset,
)
from saxsabs.core.execution_policy import RunPolicy
from saxsabs.core.preflight import PreflightGateSummary
from saxsabs.io.parsers import read_external_1d_profile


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
    compute_backend: str | None = None
    gpu_device: str | None = None
    fallback_reason: str | None = None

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
            "compute_backend": self.compute_backend,
            "gpu_device": self.gpu_device,
            "fallback_reason": self.fallback_reason,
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
    compute_backend: str = "cpu"
    gpu_device: str | None = None
    policy_backend: str | None = None
    gpu_frames: int = 0
    cpu_frames: int = 0
    fallback_reasons: tuple[str, ...] = ()

    @property
    def fallback_reason(self) -> str | None:
        return self.fallback_reasons[0] if self.fallback_reasons else None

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
            "compute_backend": self.compute_backend,
            "gpu_device": self.gpu_device,
            "policy_backend": self.policy_backend,
            "gpu_frames": self.gpu_frames,
            "cpu_frames": self.cpu_frames,
            "fallback_reasons": list(self.fallback_reasons),
            "fallback_reason": self.fallback_reason,
            "cache_stats": dict(self.cache_stats),
            "qc_summary": dict(self.qc_summary),
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "summary_json_path": str(self.summary_json_path) if self.summary_json_path else None,
            "items": [item.to_dict() for item in self.items],
        }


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
        compute: str | None = None,
        gpu_device: str | None = None,
    ) -> None:
        if not isinstance(profile, CalibrationProfile):
            raise TypeError("profile must be a CalibrationProfile instance")
        self._profile = profile
        self._cache = cache if cache is not None else CalibrationAssetCache()
        self._integrator_lock = threading.Lock()
        self._compute = compute
        self._gpu_device = gpu_device
        self._last_compute_backend: str = "cpu"
        self._last_gpu_device: str | None = None

    @property
    def profile(self) -> CalibrationProfile:
        return self._profile

    @property
    def cache(self) -> CalibrationAssetCache:
        return self._cache

    @property
    def compute(self) -> str | None:
        return self._compute

    @property
    def gpu_device(self) -> str | None:
        return self._gpu_device

    def resolve_compute_policy(
        self,
        *,
        compute: str | None = None,
        gpu_device: str | None = None,
    ) -> ComputePolicy:
        """Resolve the effective GPU/CPU compute policy for this session."""
        return resolve_compute_policy(
            compute if compute is not None else self._compute,
            gpu_device=gpu_device if gpu_device is not None else self._gpu_device,
        )

    @classmethod
    def from_profile_file(
        cls,
        path: str | Path,
        *,
        verify_files: bool = False,
        cache: CalibrationAssetCache | None = None,
        compute: str | None = None,
        gpu_device: str | None = None,
    ) -> "CalibrationSession":
        """Create a session from a saved :class:`CalibrationProfile` JSON file."""
        profile = CalibrationProfile.load(path, verify_files=verify_files)
        return cls(profile, cache=cache, compute=compute, gpu_device=gpu_device)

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
        thickness_mode = (
            "beer_lambert" if (sample_thickness_cm is None and mu_cm_inv is not None) else "fixed"
        )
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

    def _finalize_batch_run(
        self,
        *,
        mode: str,
        profile_fp: str,
        k_val: float,
        out_root: Path,
        results: list[BatchItemReport],
        started: float,
        workers_used: int,
        compute_backend: str = "cpu",
        gpu_device: str | None = None,
        policy_backend: str | None = None,
        gpu_frames: int = 0,
        cpu_frames: int = 0,
        fallback_reasons: tuple[str, ...] = (),
    ) -> BatchRunSummary:
        elapsed = time.perf_counter() - started
        self._last_compute_backend = compute_backend
        self._last_gpu_device = gpu_device
        summary = BatchRunSummary(
            mode=mode,
            profile_name=self._profile.name,
            profile_fingerprint=profile_fp,
            k_factor=k_val,
            output_dir=out_root,
            total=len(results),
            succeeded=sum(1 for r in results if r.status == "success"),
            skipped=sum(1 for r in results if r.status == "skipped_existing"),
            failed=sum(1 for r in results if r.status == "failed"),
            rejected=sum(1 for r in results if r.status == "rejected"),
            elapsed_seconds=elapsed,
            workers_used=workers_used,
            cache_stats=self._cache.stats(),
            qc_summary=_build_qc_summary(results),
            items=tuple(results),
            compute_backend=compute_backend,
            gpu_device=gpu_device,
            policy_backend=policy_backend,
            gpu_frames=gpu_frames,
            cpu_frames=cpu_frames,
            fallback_reasons=tuple(fallback_reasons),
        )
        manifest_path, summary_json_path = _write_batch_reports(out_root, summary)
        return replace(summary, manifest_path=manifest_path, summary_json_path=summary_json_path)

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
        compute: str | None = None,
        gpu_device: str | None = None,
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

        eff_policy = self.resolve_compute_policy(compute=compute, gpu_device=gpu_device)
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
            policy=eff_policy,
        )

        if integrator is not None:
            ai = integrator
        else:
            assert poni_file is not None
            ai = self._cache.get_integrator(poni_file)
        q, i_rel, integration_method, integration_engine_version = (
            self._integrate_2d_image_with_meta(
                ai,
                net.image,
                npt=self._profile.npt,
                mask=mask_arr,
                flat=flat_arr,
                policy=eff_policy,
            )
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

    def _integrate_2d_image_with_resolution(
        self,
        ai: Any,
        image: np.ndarray,
        *,
        npt: int,
        mask: np.ndarray | None,
        flat: np.ndarray | None,
        compute: str | None = None,
        gpu_device: str | None = None,
        policy: ComputePolicy | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str, str, PyFAIMethodResolution]:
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
        eff_policy = (
            policy
            if policy is not None
            else (
                self.resolve_compute_policy(compute=compute, gpu_device=gpu_device)
                if str(getattr(type(ai), "__module__", "") or "").startswith("pyFAI")
                else None
            )
        )
        lock = self._cache.get_integrator_lock(ai) or self._integrator_lock
        with lock:
            res, resolved = integrate1d_with_policy(
                ai,
                image,
                int(npt),
                requested_method=None,
                policy=eff_policy,
                **kwargs,
            )
        self._last_compute_backend = (
            resolved.backend if resolved.gpu_active else "cpu"
        )
        self._last_gpu_device = resolved.device_name if resolved.gpu_active else None
        q_raw = res.radial if hasattr(res, "radial") else res[0]
        i_raw = res.intensity if hasattr(res, "intensity") else res[1]
        q = np.asarray(q_raw, dtype=np.float64)
        intensity = np.asarray(i_raw, dtype=np.float64)
        if q.ndim != 1 or intensity.ndim != 1 or q.shape != intensity.shape:
            raise ValueError("2D integration returned mismatched 1D arrays")
        method_str, engine_version = _describe_integration_engine(ai, res)
        return q, intensity, method_str, engine_version, resolved

    def _integrate_2d_image_with_meta(
        self,
        ai: Any,
        image: np.ndarray,
        *,
        npt: int,
        mask: np.ndarray | None,
        flat: np.ndarray | None,
        compute: str | None = None,
        gpu_device: str | None = None,
        policy: ComputePolicy | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str, str]:
        q, intensity, method_str, engine_version, _ = self._integrate_2d_image_with_resolution(
            ai,
            image,
            npt=npt,
            mask=mask,
            flat=flat,
            compute=compute,
            gpu_device=gpu_device,
            policy=policy,
        )
        return q, intensity, method_str, engine_version

    def _integrate_2d_image(
        self,
        ai: Any,
        image: np.ndarray,
        *,
        npt: int,
        mask: np.ndarray | None,
        flat: np.ndarray | None,
        compute: str | None = None,
        gpu_device: str | None = None,
        policy: ComputePolicy | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q, intensity, _, _ = self._integrate_2d_image_with_meta(
            ai,
            image,
            npt=npt,
            mask=mask,
            flat=flat,
            compute=compute,
            gpu_device=gpu_device,
            policy=policy,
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
        return run_preflight_1d(
            self,
            inputs,
            sample_thickness_cm=sample_thickness_cm,
            apply_thickness=apply_thickness,
            declared_intensity_state=declared_intensity_state,
            read_profile_fn=read_external_1d_profile,
        )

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
        workers: int | str = 1,
        compute: str | None = None,
        gpu_device: str | None = None,
    ) -> BatchRunSummary:
        """Convert a batch of reduced relative 1D profiles to absolute cm^-1 scale."""
        return run_calibrate_1d_batch(
            self,
            inputs,
            output_dir,
            item_report_cls=BatchItemReport,
            sample_thickness_cm=sample_thickness_cm,
            apply_thickness=apply_thickness,
            declared_intensity_state=declared_intensity_state,
            buffer_path=buffer_path,
            buffer_alpha=buffer_alpha,
            buffer_alpha_uncertainty=buffer_alpha_uncertainty,
            fluorescence_method=fluorescence_method,
            fluorescence_f0=fluorescence_f0,
            fluorescence_f0_uncertainty=fluorescence_f0_uncertainty,
            fluorescence_beta=fluorescence_beta,
            fluorescence_beta_uncertainty=fluorescence_beta_uncertainty,
            fluorescence_high_q_window=fluorescence_high_q_window,
            fluorescence_path=fluorescence_path,
            output_formats=output_formats,
            policy=policy,
            workers=workers,
            compute=compute,
            gpu_device=gpu_device,
            read_profile_fn=read_external_1d_profile,
        )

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
        return resolve_2d_pairings(
            self,
            sample_paths,
            backgrounds=backgrounds,
            darks=darks,
            prefer_same_session=prefer_same_session,
            blank_transmission_tolerance=blank_transmission_tolerance,
            open_image_fn=open_image_fn,
        )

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
        return run_preflight_2d(
            self,
            samples,
            backgrounds=backgrounds,
            darks=darks,
            poni_path=poni_path,
            sample_thickness_cm=sample_thickness_cm,
            mu_cm_inv=mu_cm_inv,
            prefer_same_session=prefer_same_session,
            blank_transmission_tolerance=blank_transmission_tolerance,
            open_image_fn=open_image_fn,
        )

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
        workers: int | str = 1,
        compute: str | None = None,
        gpu_device: str | None = None,
        open_image_fn: Callable[[str | Path], Any] | None = None,
        integrator: Any | None = None,
    ) -> BatchRunSummary:
        """Process a batch of 2D detector frames to calibrated 1D profiles and/or 2D packages."""
        return run_calibrate_2d_batch(
            self,
            samples,
            output_dir,
            item_report_cls=BatchItemReport,
            backgrounds=backgrounds,
            darks=darks,
            poni_path=poni_path,
            mask_path=mask_path,
            flat_path=flat_path,
            sample_thickness_cm=sample_thickness_cm,
            mu_cm_inv=mu_cm_inv,
            prefer_same_session=prefer_same_session,
            export_1d=export_1d,
            export_2d=export_2d,
            output_formats=output_formats,
            cal2d_dtype=cal2d_dtype,
            cal2d_apply_flat=cal2d_apply_flat,
            fluorescence_method=fluorescence_method,
            fluorescence_f0=fluorescence_f0,
            fluorescence_beta=fluorescence_beta,
            fluorescence_high_q_window=fluorescence_high_q_window,
            blank_transmission_tolerance=blank_transmission_tolerance,
            policy=policy,
            workers=workers,
            compute=compute,
            gpu_device=gpu_device,
            open_image_fn=open_image_fn,
            integrator=integrator,
        )


__all__ = [
    "BatchItemReport",
    "BatchRunSummary",
    "CalibrationSession",
    "DEFAULT_BEER_LAMBERT_MAX_T",
    "DEFAULT_BEER_LAMBERT_MIN_T",
    "DEFAULT_BLANK_TRANSMISSION_TOLERANCE",
    "SUPPORTED_1D_OUTPUT_FORMATS",
    "_apply_declared_intensity_state",
    "_atomic_write_bytes",
    "_beer_lambert_thickness_cm",
    "_build_qc_summary",
    "_describe_integration_engine",
    "_extract_header_exp_mon_trans",
    "_format_1d_table_bytes",
    "_normalize_output_formats",
    "_normalize_q_to_angstrom_inv",
    "_optional_path",
    "_resolve_2d_thickness_policy",
    "_sanitize_header_comment_text",
    "_validate_workers",
    "_write_1d_outputs",
    "_write_batch_reports",
]
