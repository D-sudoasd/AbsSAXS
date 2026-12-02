"""BL19B2 detector-space absolute 2D batch correction workflow.

This module is intentionally separate from the GUI.  It implements a
configuration-driven batch path for the Spring-8 BL19B2 TIFF layout used in
``dat001`` while preserving the original data tree as read-only input.

Cohesive internal implementation modules live under
:mod:`saxsabs.workflows._bl19b2`; this module provides the orchestration entry
points and re-exports the complete public and internal workflow surface for
backwards compatibility.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime as _dt
import json
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from saxsabs.core.calibration import estimate_k_factor_robust
from saxsabs.core.calibration_profile import CalibrationAssetCache
from saxsabs.core.compute import (
    DEFAULT_GPU_PIXEL_THRESHOLD,
    blas_thread_guard,
    compute_vram_batch_size,
    reduce_detector_batch_gpu,
    resolve_compute_policy,
    resolve_workers,
    summarize_batch_compute,
)
from saxsabs.core.uncertainty import AbsoluteUncertaintyBudget, propagate_absolute_uncertainty
from saxsabs.workflows._bl19b2.common import (
    BACKGROUND_TRANSMISSION_TOLERANCE,
    BEAM_CENTER_TOLERANCE_PX,
    BL19B2Abs2DConfig,
    BL19B2Header,
    DEFAULT_MAX_BEER_LAMBERT_TRANSMISSION,
    DEFAULT_MIN_BEER_LAMBERT_TRANSMISSION,
    DetectorSourceSnapshot,
    EXCLUDED_PREFIXES,
    EXCLUDED_SAMPLE_PARTS,
    FORMULA_VERSION,
    FrameClassification,
    INSTRUMENT_RELATIVE_TOLERANCE,
    INTENSITY_UNIT,
    IncludeManifestInfo,
    K_STD_SEMANTICS,
    MaskInfo,
    OutputPaths,
    ProvenancePaths,
    PydidasCalibration,
    ReferencePaths,
    RunControlInputs,
    SCHEMA_VERSION,
    SRM3600_THICKNESS_CM,
    SourceChangedDuringReadError,
    StandardCalibration,
    ThicknessDerivationInfo,
    UNCERTAINTY_MASK_POLICY,
    _K_CALIBRATION_KEYS,
    _K_ESTIMATION_DIAGNOSTIC_KEYS,
    _PreMutationValidationError,
    _UNCERTAINTY_DATASETS,
    _array_sha256,
    _canonical_hash,
    _file_sha256,
    _frame_signature,
    _header_identity,
    _is_finite_positive,
    _json_safe,
    _mask_checksum,
    _optional_path_text,
    _package_version,
    _processing_signature_digest,
    _read_stable_control_file,
    _resolve_standard_reference_data,
    _resolve_standard_thickness_cm,
    _sha256_bytes,
    _stable_file_fingerprint,
    _staged_frame_path,
    _write_csv,
    _write_edf_array,
    _write_json,
    natural_key,
)
from saxsabs.workflows._bl19b2.control_inputs import (
    _control_inputs_provenance_payload,
    _control_inputs_signature_payload,
    _copy_control_input,
    _copy_run_control_inputs,
    _load_include_manifest,
    _load_run_control_inputs,
    _load_thickness_derivation,
    _manifest_path_key,
    _required_derivation_number,
    _required_positive_derivation_mapping,
    _safe_manifest_relative_path,
    _validate_thickness_derivation_physics,
    validate_config,
)
from saxsabs.workflows._bl19b2.geometry import (
    _FIELD_RE,
    _STRICT_FLOAT_PATTERN,
    _background_transmission,
    _copy_poni_to_safe_path,
    _norm_key,
    _parse_float,
    _parse_optional_strict_float,
    _parse_required_float,
    _parse_required_positive_float,
    _parse_strict_float,
    _poni_detector_name,
    _read_flat_yaml,
    _render_pydidas_poni,
    _require_close,
    _resolve_mask_path,
    _resolve_reference_file,
    _resolve_yaml_path,
    _source_identity,
    _strip_yaml_inline_comment,
    build_combined_mask,
    build_output_paths,
    capture_detector_source,
    classify_sample_frame,
    compute_norm_factor,
    estimate_thickness_cm,
    find_reference_paths,
    is_sample_tiff,
    load_and_write_mask,
    normalize_dark_corrected_image,
    parse_bl19b2_description,
    parse_pydidas_cali_yaml,
    read_detector_image,
    read_tiff_header,
    subtract_dark_for_exposure,
    validate_instrument_consistency,
    validate_output_collisions,
    write_pydidas_poni,
)
from saxsabs.workflows._bl19b2.outputs import (
    _coerce_output_dtype,
    _edf_optional_float,
    _ensure_output_dirs,
    _frame_metadata,
    _pydidas_index_row,
    _qc_stats,
    _uncertainty_budget_arrays,
    _unmasked_pixel_selector,
    _write_processing_config,
    _write_readme,
    write_edf_image,
    write_hdf5_image,
    write_preview_png,
)
from saxsabs.workflows._bl19b2.provenance import (
    _default_repo_root,
    _format_cli_float,
    _git_output,
    _provenance_paths,
    _ps_single_quote,
    _rerun_hash_preflight_lines,
    build_processing_signature,
    build_provenance_metadata,
    build_rerun_command,
    collect_code_state,
    collect_software_versions,
    format_code_state_text,
    update_metadata_provenance,
    write_provenance_package,
)
from saxsabs.workflows._bl19b2.resume import (
    _cleanup_writing_stage,
    _frame_journal_path,
    _frame_members,
    _frame_qc_row_from_metadata,
    _has_existing_formal_package,
    _package_root_from_output_paths,
    _precheck_existing_formal_outputs,
    _recover_frame_publication,
    _resolve_generated_output_path,
    _validate_existing_outputs,
    _validate_metadata_processing_signature,
    _validate_resumed_array,
)
from saxsabs.workflows._bl19b2.uncertainty import (
    _build_standard_uncertainty_contract,
    _frame_uncertainty_metadata,
    _k_calibration_contract,
    _k_estimation_diagnostics,
    _standard_side_relative_sensitivities,
    _uncertainty_array_summary,
    _uncertainty_input_payload,
    calibrate_standard,
    compute_bl19b2_uncertainty_budget,
)
from saxsabs.workflows._output_lock import output_lock


def scan_inputs(
    config: BL19B2Abs2DConfig,
    *,
    include_manifest: IncludeManifestInfo | None = None,
    reference_paths: ReferencePaths | None = None,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Scan TIFF inputs and return inventory rows plus candidate sample paths."""
    root = Path(config.input_root)
    if not root.exists():
        raise FileNotFoundError(f"input_root does not exist: {root}")
    rows: list[dict[str, Any]] = []
    sample_paths: list[Path] = []
    manifest = include_manifest
    if manifest is None:
        manifest = _load_include_manifest(config)
    included_keys = (
        {_manifest_path_key(path) for path in manifest.relative_paths}
        if manifest is not None
        else None
    )
    refs = (
        reference_paths
        if reference_paths is not None
        else find_reference_paths(
            root,
            mask_path=config.mask_path,
            pydidas_cali_yaml=config.pydidas_cali_yaml,
            dark_path=config.dark_path,
            background_path=config.background_path,
            standard_path=config.standard_path,
            direct_path=config.direct_path,
        )
    )
    reference_set = {refs.dark.resolve(), refs.background.resolve(), refs.standard.resolve()}
    if refs.direct is not None and refs.direct.exists():
        reference_set.add(refs.direct.resolve())
    if refs.mask is not None and refs.mask.exists():
        reference_set.add(refs.mask.resolve())

    for path in sorted(root.rglob("*"), key=natural_key):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        ext = path.suffix.lower()
        if ext not in (".tif", ".tiff"):
            if ext in (".csv", ".dat", ".py", ".bat", ".7z", ".asc", ".json"):
                rows.append(
                    {
                        "relative_path": str(rel),
                        "kind": "ignored_non_tiff",
                        "status": "ignored",
                        "reason": f"extension {ext} is not raw detector TIFF input",
                    }
                )
            continue

        kind = "sample" if is_sample_tiff(path, root) else "ignored_tiff"
        if path.resolve() in reference_set:
            kind = "reference"
        if kind == "sample" and included_keys is not None:
            key = _manifest_path_key(rel)
            if key not in included_keys:
                rows.append(
                    {
                        "relative_path": str(rel),
                        "kind": "sample_not_in_include_manifest",
                        "status": "ignored",
                        "reason": "not selected by include manifest",
                    }
                )
                continue
        header = read_tiff_header(path)
        classification = (
            classify_sample_frame(
                header,
                beer_lambert_thickness=config.sample_thickness_cm is None,
                transmission_abs_uncertainty=config.transmission_abs_uncertainty,
            )
            if kind == "sample"
            else FrameClassification("ok")
        )
        if kind == "sample":
            sample_paths.append(path)
        rows.append(
            {
                "relative_path": str(rel),
                "kind": kind,
                "status": classification.status,
                "reason": classification.reason,
                "exposure_s": header.exposure_s,
                "monitor": header.monitor,
                "transmission_abs": header.transmission,
                "energy_kev": header.energy_kev,
                "distance_mm": header.distance_mm,
                "beam_x_px": header.beam_x_px,
                "beam_y_px": header.beam_y_px,
                "pixel_size_m": header.pixel_size_m,
                "size_bytes": path.stat().st_size,
                "mtime": _dt.datetime.fromtimestamp(path.stat().st_mtime).isoformat(
                    timespec="seconds"
                ),
            }
        )
    if manifest is not None:
        discovered = {
            _manifest_path_key(path.relative_to(root)): path for path in sample_paths
        }
        missing = [
            str(relative)
            for relative in manifest.relative_paths
            if _manifest_path_key(relative) not in discovered
        ]
        if missing:
            raise ValueError(
                "include manifest entries were not discovered as sample TIFFs: "
                + "; ".join(missing)
            )
        sample_paths = [
            discovered[_manifest_path_key(relative)]
            for relative in manifest.relative_paths
        ]
    return rows, sample_paths


def run_bl19b2_abs2d(config: BL19B2Abs2DConfig) -> dict[str, Any]:
    """Run BL19B2 scan and optional absolute corrected 2D export."""
    validated_controls = validate_config(config)
    normalized_monitor_mode = str(config.monitor_mode).strip().lower()
    if config.monitor_mode != normalized_monitor_mode:
        config = replace(config, monitor_mode=normalized_monitor_mode)
    input_root = Path(config.input_root)
    out_root = config.resolved_output_root()
    control_inputs = (
        validated_controls
        if isinstance(validated_controls, RunControlInputs)
        else _load_run_control_inputs(config)
    )
    reference_paths = find_reference_paths(
        input_root,
        mask_path=config.mask_path,
        pydidas_cali_yaml=config.pydidas_cali_yaml,
        dark_path=config.dark_path,
        background_path=config.background_path,
        standard_path=config.standard_path,
        direct_path=config.direct_path,
    )
    inventory_rows, sample_paths = scan_inputs(
        config,
        include_manifest=control_inputs.include_manifest,
        reference_paths=reference_paths,
    )
    # Validate the complete selected input set before creating any package
    # directory or copying generated configuration artifacts.
    validate_output_collisions(
        sample_paths,
        input_root=input_root,
        output_root=out_root,
    )

    reference_sources: dict[str, DetectorSourceSnapshot] | None = None
    if not config.dry_run:
        # Capture every computational reference before creating run outputs.  Later stages
        # consume only these arrays, headers, and identities, so provenance cannot drift.
        reference_sources = {
            "dark": capture_detector_source(reference_paths.dark),
            "background": capture_detector_source(reference_paths.background),
            "standard": capture_detector_source(reference_paths.standard),
        }

    with output_lock(out_root):
        if config.dry_run:
            # Never create or clear the formal publication incomplete marker
            # during dry-run preflight.
            return _run_bl19b2_abs2d_locked(
                config,
                control_inputs,
                reference_paths,
                inventory_rows,
                sample_paths,
                reference_sources,
            )
        incomplete = out_root / ".saxsabs-incomplete"
        had_incomplete_before = incomplete.exists()
        incomplete.write_text("2D publication in progress; resume required\n", encoding="utf-8")
        try:
            result = _run_bl19b2_abs2d_locked(
                config,
                control_inputs,
                reference_paths,
                inventory_rows,
                sample_paths,
                reference_sources,
            )
        except _PreMutationValidationError:
            if not had_incomplete_before:
                incomplete.unlink(missing_ok=True)
            raise
        if result["status"] == "complete":
            incomplete.unlink(missing_ok=True)
        return result


def _run_bl19b2_abs2d_locked(
    config: BL19B2Abs2DConfig,
    control_inputs: RunControlInputs,
    reference_paths: ReferencePaths,
    inventory_rows: list[dict[str, Any]],
    sample_paths: list[Path],
    reference_sources: dict[str, DetectorSourceSnapshot] | None,
) -> dict[str, Any]:
    input_root = Path(config.input_root)
    out_root = config.resolved_output_root()

    sample_total = len(sample_paths)
    rejected_scan = [
        row for row in inventory_rows if row.get("kind") == "sample" and row["status"] != "ok"
    ]
    if config.dry_run:
        if not config.overwrite and _has_existing_formal_package(out_root):
            raise FileExistsError(
                f"existing formal 2D package at {out_root}; "
                "refusing dry-run overwrite without overwrite=True"
            )
        _ensure_output_dirs(out_root)
        config, control_inputs = _copy_run_control_inputs(config, control_inputs)
        safe_poni = _copy_poni_to_safe_path(config)
        _write_readme(out_root, config)
        software_versions = collect_software_versions()
        code_state = collect_code_state()
        provenance_paths = _provenance_paths(out_root)
        _write_csv(out_root / "manifests" / "input_inventory.csv", inventory_rows)
        _write_csv(
            out_root / "config" / "reference_selection.csv",
            [
                {"kind": "dark", "path": str(reference_paths.dark)},
                {"kind": "background", "path": str(reference_paths.background)},
                {"kind": "standard", "path": str(reference_paths.standard)},
                {"kind": "direct", "path": str(reference_paths.direct or "")},
                {"kind": "mask", "path": str(reference_paths.mask or "")},
                {"kind": "poni", "path": str(safe_poni)},
            ],
        )
        _write_processing_config(
            config, safe_poni, control_inputs=control_inputs
        )
        provenance_paths.run_command.parent.mkdir(parents=True, exist_ok=True)
        provenance_paths.run_command.write_text(
            build_rerun_command(
                config,
                poni_path=safe_poni,
                control_inputs=control_inputs,
            ),
            encoding="utf-8",
        )
        _write_json(provenance_paths.processing_environment, software_versions)
        provenance_paths.code_state.write_text(
            format_code_state_text(code_state), encoding="utf-8"
        )
        _write_csv(out_root / "qc" / "rejected_frames.csv", rejected_scan)
        return {
            "status": "dry-run",
            "output_root": str(out_root),
            "sample_total": sample_total,
            "rejected": len(rejected_scan),
            "inventory_csv": str(out_root / "manifests" / "input_inventory.csv"),
            "run_command": str(provenance_paths.run_command),
        }

    assert reference_sources is not None
    # Validate/stage PONI, mask, K calibration, processing signature, and
    # existing frame compatibility BEFORE mutating package config/manifests so
    # an incompatible overwrite=False rerun never corrupts a valid package.
    safe_poni = _copy_poni_to_safe_path(config)
    dark_source = reference_sources["dark"]
    background_source = reference_sources["background"]
    standard_source = reference_sources["standard"]
    dark = dark_source.image
    dark_header = dark_source.header
    background = background_source.image
    run_asset_cache = CalibrationAssetCache(max_entries=16)
    mask_info = load_and_write_mask(
        safe_poni_path=safe_poni,
        dark=dark,
        reference_paths=reference_paths,
        config=config,
        asset_cache=run_asset_cache,
    )
    calibration, bg_net = calibrate_standard(
        config,
        reference_paths=reference_paths,
        safe_poni_path=safe_poni,
        dark=dark,
        background=background,
        dark_header=dark_header,
        mask=mask_info.mask,
        background_header=background_source.header,
        standard_image=standard_source.image,
        standard_header=standard_source.header,
        asset_cache=run_asset_cache,
    )
    processing_signature, signature_payload = build_processing_signature(
        config,
        mask_info=mask_info,
        calibration=calibration,
        safe_poni_path=safe_poni,
        reference_paths=reference_paths,
        reference_identities={
            name: snapshot.identity for name, snapshot in reference_sources.items()
        },
        control_inputs=control_inputs,
    )

    scan_status_by_rel = {
        str(row.get("relative_path", "")): str(row.get("status", ""))
        for row in inventory_rows
        if row.get("kind") == "sample"
    }
    valid_samples: list[Path] = []
    for p in sample_paths:
        rel_str = str(p.relative_to(input_root))
        if rel_str in scan_status_by_rel:
            is_ok = scan_status_by_rel[rel_str] == "ok"
        else:
            is_ok = (
                classify_sample_frame(
                    read_tiff_header(p),
                    beer_lambert_thickness=config.sample_thickness_cm is None,
                    transmission_abs_uncertainty=config.transmission_abs_uncertainty,
                ).status
                == "ok"
            )
        if is_ok:
            valid_samples.append(p)
    if config.max_frames is not None:
        valid_samples = valid_samples[: max(0, int(config.max_frames))]

    if not config.overwrite:
        _precheck_existing_formal_outputs(
            out_root=out_root,
            input_root=input_root,
            valid_samples=valid_samples,
            processing_signature=processing_signature,
        )

    _ensure_output_dirs(out_root)
    config, control_inputs = _copy_run_control_inputs(config, control_inputs)
    _write_readme(out_root, config)
    software_versions = collect_software_versions()
    code_state = collect_code_state()
    provenance_paths = _provenance_paths(out_root)
    _write_csv(out_root / "manifests" / "input_inventory.csv", inventory_rows)
    _write_csv(
        out_root / "config" / "reference_selection.csv",
        [
            {"kind": "dark", "path": str(reference_paths.dark)},
            {"kind": "background", "path": str(reference_paths.background)},
            {"kind": "standard", "path": str(reference_paths.standard)},
            {"kind": "direct", "path": str(reference_paths.direct or "")},
            {"kind": "mask", "path": str(reference_paths.mask or "")},
            {"kind": "poni", "path": str(safe_poni)},
        ],
    )
    _write_processing_config(
        config,
        safe_poni,
        mask_info=mask_info,
        processing_signature=processing_signature,
        signature_payload=signature_payload,
        control_inputs=control_inputs,
    )
    standard_rows = [
        {
            "schema": SCHEMA_VERSION,
            "processing_signature": processing_signature,
            "k_factor": calibration.k_factor,
            "k_std": calibration.k_std,
            "k_std_semantics": K_STD_SEMANTICS,
            "k_statistical_standard_uncertainty": (
                calibration.k_statistical_standard_uncertainty
            ),
            "k_standard_uncertainty": calibration.k_standard_uncertainty,
            "k_expanded_uncertainty": calibration.k_expanded_uncertainty,
            "coverage_factor": calibration.coverage_factor,
            "reference_coverage_factor": calibration.reference_coverage_factor,
            "uncertainty_status": calibration.uncertainty_status,
            "expanded_uncertainty_status": calibration.expanded_uncertainty_status,
            "parallelism_max_relative_deviation": (
                calibration.parallelism_max_relative_deviation
            ),
            "parallelism_relative_tolerance": calibration.parallelism_relative_tolerance,
            "parallelism_check_passed": calibration.parallelism_check_passed,
            "k_estimation_diagnostics_json": json.dumps(
                _json_safe(_k_estimation_diagnostics(calibration)),
                sort_keys=True,
            ),
            "q_min_overlap": calibration.q_min_overlap,
            "q_max_overlap": calibration.q_max_overlap,
            "points_used": calibration.points_used,
            "points_total": calibration.points_total,
            "standard_thickness_cm": calibration.standard_thickness_cm,
            "standard_thickness_source": calibration.standard_thickness_source,
            "norm_standard": calibration.norm_standard,
            "norm_background": calibration.norm_background,
            "bg_transmission_used": calibration.bg_transmission_used,
            "dark_exposure_s": dark_header.exposure_s,
            "mask_checksum_sha256": mask_info.checksum_sha256,
            "warnings": " | ".join(calibration.warnings),
        }
    ]
    _write_csv(out_root / "qc" / "standard_k_report.csv", standard_rows)

    frame_qc_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    pydidas_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = list(rejected_scan)
    warning_rows: list[dict[str, Any]] = []
    processed = 0
    skipped = 0
    failed = 0
    instrument_ai: Any | None = None
    standard_instrument_header = standard_source.header
    background_uncertainty_header = background_source.header
    if not _is_finite_positive(background_uncertainty_header.exposure_s):
        raise ValueError("background frame requires Exposure_time for uncertainty propagation")

    compute_policy = resolve_compute_policy(config.compute, gpu_device=config.gpu_device)
    eff_workers = resolve_workers(
        config.workers,
        n_items=len(valid_samples) or 1,
        gpu_active=compute_policy.gpu_active,
    )
    use_gpu_reduction = (
        compute_policy.array_backend != "cpu"
        and dark.size >= DEFAULT_GPU_PIXEL_THRESHOLD
    )
    if use_gpu_reduction:
        dark_gpu = np.array(dark, dtype=np.float64, copy=True, order="C")
        dark_gpu.setflags(write=False)
        bg_net_gpu = np.array(bg_net, dtype=np.float64, copy=True, order="C")
        bg_net_gpu.setflags(write=False)
    else:
        dark_gpu = dark
        bg_net_gpu = bg_net

    # Phase 1: Deterministic pre-check and journal recovery so incomplete
    # output sets with overwrite=False always fail closed before worker dispatch.
    frame_plan: list[tuple[int, Path, Path, OutputPaths, str]] = []
    pending_indices: list[int] = []
    for idx, source in enumerate(valid_samples):
        rel = source.relative_to(input_root)
        paths = build_output_paths(source, input_root=input_root, output_root=out_root)
        _recover_frame_publication(
            paths,
            source=source,
            processing_signature=processing_signature,
            overwrite=config.overwrite,
        )
        if (
            paths.h5.exists()
            and paths.edf.exists()
            and paths.metadata.exists()
            and not config.overwrite
        ):
            frame_plan.append((idx, source, rel, paths, "resume"))
        elif not config.overwrite:
            existing_targets = [
                path for path in (paths.h5, paths.edf, paths.metadata) if path.exists()
            ]
            if existing_targets:
                existing_text = "; ".join(str(path) for path in existing_targets)
                raise ValueError(
                    "incomplete existing BL19B2 output set with overwrite=False for "
                    f"{rel}: {existing_text}"
                )
            frame_plan.append((idx, source, rel, paths, "process"))
            pending_indices.append(idx)
        else:
            frame_plan.append((idx, source, rel, paths, "process"))
            pending_indices.append(idx)

    preview_lock = threading.Lock()
    instrument_lock = threading.Lock()

    def _run_frame_entry(
        entry: tuple[int, Path, Path, OutputPaths, str],
        preloaded: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        nonlocal instrument_ai
        _idx, source, rel, paths, action = entry
        if action == "resume":
            row = _frame_qc_row_from_metadata(
                source=source,
                rel=rel,
                paths=paths,
                expected_signature=processing_signature,
                require_preview=config.write_preview,
            )
            update_metadata_provenance(
                paths.metadata,
                provenance_paths=provenance_paths,
                software_versions=software_versions,
                code_state=code_state,
            )
            for output_key in ("hdf5", "edf", "metadata", "preview"):
                value = row.get(output_key)
                if value:
                    output_path = Path(str(value))
                    if output_path.is_absolute():
                        row[output_key] = (
                            output_path.resolve().relative_to(out_root.resolve()).as_posix()
                        )
            manifest_row = {"raw_sample": str(source), **row}
            manifest_row["status"] = "skipped_existing"
            return {
                "kind": "skipped",
                "qc_row": row,
                "manifest_row": manifest_row,
                "pydidas_row": _pydidas_index_row(
                    source=source,
                    paths=paths,
                    safe_poni_path=safe_poni,
                    mask_info=mask_info,
                    output_root=out_root,
                ),
                "has_warnings": bool(row.get("warnings")),
                "compute_backend": "skipped",
                "gpu_device": None,
                "fallback_reason": None,
            }

        try:
            if preloaded is not None:
                source_snapshot = preloaded["source_snapshot"]
                header = source_snapshot.header
                sample = source_snapshot.image
                thickness = float(preloaded["thickness"])
                instrument_warnings = preloaded["instrument_warnings"]
            else:
                source_snapshot = capture_detector_source(source)
                header = source_snapshot.header
                sample = source_snapshot.image
                frame_class = classify_sample_frame(
                    header,
                    beer_lambert_thickness=config.sample_thickness_cm is None,
                    transmission_abs_uncertainty=config.transmission_abs_uncertainty,
                )
                if frame_class.status != "ok":
                    return {
                        "kind": "rejected",
                        "rejected_row": {
                            "relative_path": str(rel),
                            "kind": "sample",
                            "status": frame_class.status,
                            "reason": frame_class.reason,
                        },
                    }
                assert header.exposure_s is not None
                assert header.monitor is not None
                assert header.transmission is not None
                if config.sample_thickness_cm is not None:
                    thickness = float(config.sample_thickness_cm)
                else:
                    assert config.mu_cm_inv is not None
                    thickness = float(
                        estimate_thickness_cm(
                            header.transmission,
                            config.mu_cm_inv,
                            transmission_abs_uncertainty=config.transmission_abs_uncertainty,
                        )
                    )
                if sample.shape != dark.shape:
                    raise ValueError(f"sample shape mismatch: {sample.shape} vs dark{dark.shape}")
                with instrument_lock:
                    if instrument_ai is None:
                        instrument_ai = run_asset_cache.get_integrator(safe_poni)
                    instrument_warnings = validate_instrument_consistency(
                        header,
                        image_shape=sample.shape,
                        integrator=instrument_ai,
                        label=str(rel),
                        reference_header=standard_instrument_header,
                    )

            assert header.exposure_s is not None
            assert header.monitor is not None
            assert header.transmission is not None
            if preloaded is not None and "image_abs" in preloaded:
                norm_s = float(preloaded["norm_s"])
                sample_normed = preloaded["sample_normed"]
                image_abs = preloaded["image_abs"]
                frame_backend = str(preloaded["frame_backend"])
                frame_gpu_device = preloaded["frame_gpu_device"]
                frame_fallback_reason = preloaded["frame_fallback_reason"]
            elif use_gpu_reduction:
                assert dark_header.exposure_s is not None
                norm_s = compute_norm_factor(
                    header.exposure_s,
                    header.monitor,
                    header.transmission,
                    config.monitor_mode,
                )
                dark_scale_s = float(header.exposure_s) / float(dark_header.exposure_s)
                abs_batch, norm_batch, arr_details = reduce_detector_batch_gpu(
                    sample[None, :, :],
                    dark_gpu,
                    dark_scales=[dark_scale_s],
                    norm_samples=[norm_s],
                    background_normed=bg_net_gpu,
                    alpha=config.alpha,
                    k_factor=calibration.k_factor,
                    thicknesses_cm=[thickness],
                    return_sample_normed=True,
                    policy=compute_policy,
                    min_pixels=0,
                )
                image_abs = abs_batch[0]
                sample_normed = norm_batch[0]
                frame_backend = arr_details.backend
                frame_gpu_device = arr_details.device_name if arr_details.gpu_active else None
                frame_fallback_reason = arr_details.fallback_reason
            else:
                sample_normed, norm_s = normalize_dark_corrected_image(
                    sample,
                    dark_gpu,
                    image_exposure_s=header.exposure_s,
                    dark_exposure_s=dark_header.exposure_s,
                    monitor=header.monitor,
                    transmission=header.transmission,
                    monitor_mode=config.monitor_mode,
                    policy=compute_policy,
                )
                image_abs = (sample_normed - config.alpha * bg_net) * (
                    calibration.k_factor / thickness
                )
                frame_backend = "cpu"
                frame_gpu_device = None
                frame_fallback_reason = compute_policy.fallback_reason
            assert dark_header.exposure_s is not None
            assert background_uncertainty_header.exposure_s is not None
            uncertainty_budget = compute_bl19b2_uncertainty_budget(
                image_abs,
                sample_raw=sample,
                background_raw=background,
                dark_raw=dark,
                sample_exposure_s=header.exposure_s,
                background_exposure_s=background_uncertainty_header.exposure_s,
                dark_exposure_s=dark_header.exposure_s,
                norm_sample=norm_s,
                norm_background=calibration.norm_background,
                alpha=config.alpha,
                k_factor=calibration.k_factor,
                thickness_cm=thickness,
                transmission=header.transmission,
                mu_cm_inv=config.mu_cm_inv,
                k_statistical_standard_uncertainty=(
                    calibration.k_statistical_standard_uncertainty
                ),
                k_standard_uncertainty=calibration.k_standard_uncertainty,
                standard_thickness_relative_standard_uncertainty=(
                    config.standard_thickness_relative_standard_uncertainty
                ),
                transmission_abs_uncertainty=config.transmission_abs_uncertainty,
                monitor_relative_standard_uncertainty=(
                    config.monitor_relative_standard_uncertainty
                ),
                thickness_relative_standard_uncertainty=(
                    config.sample_thickness_relative_standard_uncertainty
                ),
                mu_relative_standard_uncertainty=config.mu_relative_standard_uncertainty,
                alpha_standard_uncertainty=config.alpha_standard_uncertainty,
                coverage_factor=calibration.coverage_factor,
                k_independent_standard_uncertainty=(
                    calibration.k_independent_standard_uncertainty
                ),
                k_alpha_relative_sensitivity=(
                    calibration.k_alpha_relative_sensitivity
                ),
                k_calibration_background_monitor_relative_sensitivity=(
                    calibration.k_calibration_background_monitor_relative_sensitivity
                ),
                calibration_background_monitor_relative_standard_uncertainty=(
                    config.calibration_background_monitor_relative_standard_uncertainty
                ),
                detector_mask=mask_info.mask,
                precomputed_sample_normed=sample_normed,
                precomputed_background_normed=bg_net,
            )
            image_out = _coerce_output_dtype(image_abs, config.dtype, mask=mask_info.mask)
            qc = _qc_stats(image_out, detector_mask=mask_info.mask)
            warnings = [*calibration.warnings, *instrument_warnings]
            if qc["finite_fraction"] < 0.99:
                warnings.append(f"finite_fraction below 0.99: {qc['finite_fraction']:.6g}")
            if qc["negative_fraction"] > 0.2:
                warnings.append(f"negative_fraction above 0.2: {qc['negative_fraction']:.6g}")

            metadata = _frame_metadata(
                source=source,
                header=header,
                source_identity=source_snapshot.identity,
                norm_s=norm_s,
                thickness_cm=thickness,
                calibration=calibration,
                paths=paths,
                qc=qc,
                safe_poni_path=safe_poni,
                reference_paths=reference_paths,
                config=config,
                dark_header=dark_header,
                mask_info=mask_info,
                processing_signature=processing_signature,
                signature_payload=signature_payload,
                provenance_paths=provenance_paths,
                software_versions=software_versions,
                code_state=code_state,
                warnings=warnings,
                image=image_out,
                uncertainty_budget=uncertainty_budget,
                control_inputs=control_inputs,
            )
            members = _frame_members(paths, config.write_preview)
            for target in members.values():
                target.parent.mkdir(parents=True, exist_ok=True)
            journal_path = _frame_journal_path(paths)
            journal = {
                "processing_signature": processing_signature,
                "write_preview": config.write_preview,
                "overwrite": config.overwrite,
                "state": "writing",
            }
            journal_stage = _staged_frame_path(journal_path)
            _write_json(journal_stage, journal)
            journal_stage.replace(journal_path)
            write_hdf5_image(
                _staged_frame_path(paths.h5), image_out, metadata, uncertainty_budget
            )
            write_edf_image(_staged_frame_path(paths.edf), image_out, metadata)
            metadata["outputs"]["hdf5_sha256"] = _file_sha256(_staged_frame_path(paths.h5))
            metadata["outputs"]["edf_sha256"] = _file_sha256(_staged_frame_path(paths.edf))
            preview_written = False
            if config.write_preview:
                with preview_lock:
                    preview_written = write_preview_png(
                        _staged_frame_path(paths.preview),
                        image_out,
                        detector_mask=mask_info.mask,
                        intensity_limits=(qc["p01"], qc["p995"]),
                    )
                if not preview_written:
                    raise ValueError(f"required preview could not be written for {rel}")
                metadata["outputs"]["preview_sha256"] = _file_sha256(
                    _staged_frame_path(paths.preview)
                )
            _write_json(_staged_frame_path(paths.metadata), metadata)
            journal["state"] = "prepared"
            journal["sha256"] = {
                name: metadata["outputs"][f"{name}_sha256"]
                if name in {"hdf5", "edf", "preview"}
                else _file_sha256(_staged_frame_path(target))
                for name, target in members.items()
            }
            # Atomic journal replacement makes an interrupted commit recoverable.
            _write_json(journal_stage, journal)
            journal_stage.replace(journal_path)
            for target in members.values():
                if target.exists() and not config.overwrite:
                    raise FileExistsError(
                        f"unexpected existing output during publication: {target}"
                    )
                _staged_frame_path(target).replace(target)
            journal_path.unlink()

            row = {
                "relative_path": str(rel),
                "status": "success",
                "hdf5": paths.h5.relative_to(out_root).as_posix(),
                "edf": paths.edf.relative_to(out_root).as_posix(),
                "metadata": paths.metadata.relative_to(out_root).as_posix(),
                "preview": paths.preview.relative_to(out_root).as_posix()
                if preview_written
                else "",
                "processing_signature": processing_signature,
                "mask": mask_info.npy_path.resolve().relative_to(out_root.resolve()).as_posix(),
                "k_factor": calibration.k_factor,
                "k_std": calibration.k_std,
                "k_statistical_standard_uncertainty": (
                    calibration.k_statistical_standard_uncertainty
                ),
                "k_standard_uncertainty": calibration.k_standard_uncertainty,
                "k_expanded_uncertainty": calibration.k_expanded_uncertainty,
                "coverage_factor": calibration.coverage_factor,
                "thickness_cm": thickness,
                "norm_sample": norm_s,
                "transmission_abs": header.transmission,
                "uncertainty_status": metadata["uncertainty"]["status"],
                **qc,
                "warnings": " | ".join(warnings),
            }
            return {
                "kind": "processed",
                "qc_row": row,
                "manifest_row": {"raw_sample": str(source), **row},
                "pydidas_row": _pydidas_index_row(
                    source=source,
                    paths=paths,
                    safe_poni_path=safe_poni,
                    mask_info=mask_info,
                    output_root=out_root,
                ),
                "has_warnings": bool(warnings),
                "compute_backend": frame_backend,
                "gpu_device": frame_gpu_device,
                "fallback_reason": frame_fallback_reason,
            }
        except Exception as exc:
            journal_path = _frame_journal_path(paths)
            if journal_path.exists():
                try:
                    failed_journal = json.loads(journal_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    failed_journal = None
                if isinstance(failed_journal, dict) and failed_journal.get("state") == "writing":
                    _cleanup_writing_stage(paths)
            fail_row = {
                "relative_path": str(rel),
                "kind": "sample",
                "status": "failed",
                "reason": str(exc),
            }
            return {
                "kind": "failed",
                "rejected_row": fail_row,
                "manifest_row": {"raw_sample": str(source), **fail_row},
            }

    def _prefetch_gpu_entry(
        entry: tuple[int, Path, Path, OutputPaths, str],
    ) -> dict[str, Any]:
        nonlocal instrument_ai
        _idx, source, rel, _paths, action = entry
        if action == "resume":
            return {"state": "passthrough", "entry": entry}
        try:
            source_snapshot = capture_detector_source(source)
            header = source_snapshot.header
            sample = source_snapshot.image
            frame_class = classify_sample_frame(
                header,
                beer_lambert_thickness=config.sample_thickness_cm is None,
                transmission_abs_uncertainty=config.transmission_abs_uncertainty,
            )
            if frame_class.status != "ok":
                return {
                    "state": "done",
                    "outcome": {
                        "kind": "rejected",
                        "rejected_row": {
                            "relative_path": str(rel),
                            "kind": "sample",
                            "status": frame_class.status,
                            "reason": frame_class.reason,
                        },
                    },
                }
            assert header.exposure_s is not None
            assert header.monitor is not None
            assert header.transmission is not None
            assert dark_header.exposure_s is not None
            if config.sample_thickness_cm is not None:
                thickness = float(config.sample_thickness_cm)
            else:
                assert config.mu_cm_inv is not None
                thickness = float(
                    estimate_thickness_cm(
                        header.transmission,
                        config.mu_cm_inv,
                        transmission_abs_uncertainty=config.transmission_abs_uncertainty,
                    )
                )
            if sample.shape != dark.shape:
                raise ValueError(f"sample shape mismatch: {sample.shape} vs dark{dark.shape}")
            with instrument_lock:
                if instrument_ai is None:
                    instrument_ai = run_asset_cache.get_integrator(safe_poni)
                instrument_warnings = validate_instrument_consistency(
                    header,
                    image_shape=sample.shape,
                    integrator=instrument_ai,
                    label=str(rel),
                    reference_header=standard_instrument_header,
                )
            norm_s = compute_norm_factor(
                header.exposure_s,
                header.monitor,
                header.transmission,
                config.monitor_mode,
            )
            dark_scale_s = float(header.exposure_s) / float(dark_header.exposure_s)
            return {
                "state": "ready",
                "entry": entry,
                "source_snapshot": source_snapshot,
                "thickness": thickness,
                "instrument_warnings": instrument_warnings,
                "norm_s": norm_s,
                "dark_scale_s": dark_scale_s,
            }
        except Exception as exc:
            fail_row = {
                "relative_path": str(rel),
                "kind": "sample",
                "status": "failed",
                "reason": str(exc),
            }
            return {
                "state": "done",
                "outcome": {
                    "kind": "failed",
                    "rejected_row": fail_row,
                    "manifest_row": {"raw_sample": str(source), **fail_row},
                },
            }

    if use_gpu_reduction and len(pending_indices) > 1:
        vram_chunk = compute_vram_batch_size(
            dark.size,
            bytes_per_element=40,
            max_batch=max(4, eff_workers * 2),
            policy=compute_policy,
        )
        frame_outcomes = []
        with blas_thread_guard(1), ThreadPoolExecutor(max_workers=eff_workers) as pool:
            for start_i in range(0, len(frame_plan), vram_chunk):
                sub_plan = frame_plan[start_i : start_i + vram_chunk]
                prefetched = (
                    [_prefetch_gpu_entry(e) for e in sub_plan]
                    if eff_workers == 1
                    else list(pool.map(_prefetch_gpu_entry, sub_plan))
                )
                ready_slots = [i for i, p in enumerate(prefetched) if p["state"] == "ready"]
                if ready_slots:
                    ready_items = [prefetched[i] for i in ready_slots]
                    try:
                        abs_b, norm_b, b_details = reduce_detector_batch_gpu(
                            [it["source_snapshot"].image for it in ready_items],
                            dark_gpu,
                            dark_scales=[it["dark_scale_s"] for it in ready_items],
                            norm_samples=[it["norm_s"] for it in ready_items],
                            background_normed=bg_net_gpu,
                            alpha=config.alpha,
                            k_factor=calibration.k_factor,
                            thicknesses_cm=[it["thickness"] for it in ready_items],
                            return_sample_normed=True,
                            policy=compute_policy,
                            min_pixels=0,
                        )
                        for b_idx, slot in enumerate(ready_slots):
                            prefetched[slot]["image_abs"] = abs_b[b_idx]
                            prefetched[slot]["sample_normed"] = norm_b[b_idx]
                            prefetched[slot]["frame_backend"] = b_details.backend
                            prefetched[slot]["frame_gpu_device"] = (
                                b_details.device_name if b_details.gpu_active else None
                            )
                            prefetched[slot]["frame_fallback_reason"] = b_details.fallback_reason
                    except ValueError:
                        # Isolate non-finite sample failures per frame via individual execution
                        pass

                def _finish_slot(item: dict[str, Any]) -> dict[str, Any]:
                    if item["state"] == "done":
                        return item["outcome"]
                    if item["state"] == "passthrough":
                        return _run_frame_entry(item["entry"])
                    return _run_frame_entry(item["entry"], preloaded=item)

                chunk_outcomes = (
                    [_finish_slot(it) for it in prefetched]
                    if eff_workers == 1
                    else list(pool.map(_finish_slot, prefetched))
                )
                frame_outcomes.extend(chunk_outcomes)
    elif eff_workers == 1 or len(frame_plan) <= 1:
        frame_outcomes = [_run_frame_entry(entry) for entry in frame_plan]
    else:
        with blas_thread_guard(1), ThreadPoolExecutor(max_workers=eff_workers) as pool:
            frame_outcomes = list(pool.map(_run_frame_entry, frame_plan))

    for outcome in frame_outcomes:
        kind = outcome["kind"]
        if kind == "skipped":
            skipped += 1
            frame_qc_rows.append(outcome["qc_row"])
            manifest_rows.append(outcome["manifest_row"])
            pydidas_rows.append(outcome["pydidas_row"])
            if outcome["has_warnings"]:
                warning_rows.append(outcome["qc_row"])
        elif kind == "processed":
            processed += 1
            frame_qc_rows.append(outcome["qc_row"])
            manifest_rows.append(outcome["manifest_row"])
            pydidas_rows.append(outcome["pydidas_row"])
            if outcome["has_warnings"]:
                warning_rows.append(outcome["qc_row"])
        elif kind == "rejected":
            rejected_rows.append(outcome["rejected_row"])
        else:
            failed += 1
            rejected_rows.append(outcome["rejected_row"])
            manifest_rows.append(outcome["manifest_row"])

    _write_csv(out_root / "qc" / "frame_qc.csv", frame_qc_rows)
    _write_csv(out_root / "qc" / "warning_frames.csv", warning_rows)
    _write_csv(out_root / "qc" / "rejected_frames.csv", rejected_rows)
    _write_csv(out_root / "manifests" / "processing_manifest.csv", manifest_rows)
    _write_csv(out_root / "manifests" / "pydidas_pyfai_index.csv", pydidas_rows)
    log_path = out_root / "logs" / "processing.log"
    log_path.write_text(
        "\n".join(
            [
                f"timestamp={_dt.datetime.now().isoformat(timespec='seconds')}",
                f"input_root={input_root}",
                f"output_root={out_root}",
                f"processed={processed}",
                f"skipped={skipped}",
                f"failed={failed}",
                f"rejected={len(rejected_rows)}",
                f"k_factor={calibration.k_factor:.10g}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    counts = {
        "sample_total": sample_total,
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "rejected": len(rejected_rows),
        "successful_outputs": len(frame_qc_rows),
    }
    if len(frame_qc_rows) == 0:
        run_status = "failed"
    elif failed or rejected_rows:
        run_status = "partial"
    else:
        run_status = "complete"
    exec_summary = summarize_batch_compute(
        [o.get("compute_backend") for o in frame_outcomes if o.get("kind") == "processed"],
        gpu_devices=[o.get("gpu_device") for o in frame_outcomes if o.get("kind") == "processed"],
        skipped_count=skipped,
        policy=compute_policy,
        fallback_reasons=[
            o.get("fallback_reason")
            for o in frame_outcomes
            if o.get("kind") == "processed" and o.get("fallback_reason")
        ],
    )
    compute_info = {
        "compute_backend": exec_summary["compute_backend"],
        "gpu_device": exec_summary["gpu_device"],
        "policy_backend": exec_summary["policy_backend"],
        "gpu_frames": exec_summary["gpu_frames"],
        "cpu_frames": exec_summary["cpu_frames"],
        "fallback_reasons": list(exec_summary["fallback_reasons"]),
        "fallback_reason": exec_summary["fallback_reason"],
        "workers_used": eff_workers,
    }
    write_provenance_package(
        config=config,
        safe_poni_path=safe_poni,
        reference_paths=reference_paths,
        mask_info=mask_info,
        calibration=calibration,
        processing_signature=processing_signature,
        signature_payload=signature_payload,
        counts=counts,
        software_versions=software_versions,
        code_state=code_state,
        run_status=run_status,
        control_inputs=control_inputs,
        compute_info=compute_info,
    )
    return {
        "status": run_status,
        "output_root": str(out_root),
        "sample_total": sample_total,
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "rejected": len(rejected_rows),
        "workers_used": eff_workers,
        "compute_backend": exec_summary["compute_backend"],
        "gpu_device": exec_summary["gpu_device"],
        "policy_backend": exec_summary["policy_backend"],
        "gpu_frames": exec_summary["gpu_frames"],
        "cpu_frames": exec_summary["cpu_frames"],
        "fallback_reasons": list(exec_summary["fallback_reasons"]),
        "fallback_reason": exec_summary["fallback_reason"],
        "k_factor": calibration.k_factor,
        "k_std": calibration.k_std,
        "k_statistical_standard_uncertainty": (
            calibration.k_statistical_standard_uncertainty
        ),
        "k_standard_uncertainty": calibration.k_standard_uncertainty,
        "k_expanded_uncertainty": calibration.k_expanded_uncertainty,
        "coverage_factor": calibration.coverage_factor,
        "reference_coverage_factor": calibration.reference_coverage_factor,
        "uncertainty_status": calibration.uncertainty_status,
        "expanded_uncertainty_status": calibration.expanded_uncertainty_status,
        "parallelism_max_relative_deviation": calibration.parallelism_max_relative_deviation,
        "parallelism_relative_tolerance": calibration.parallelism_relative_tolerance,
        "parallelism_check_passed": calibration.parallelism_check_passed,
        "k_estimation_diagnostics": _json_safe(
            _k_estimation_diagnostics(calibration)
        ),
        "standard_k_report": str(out_root / "qc" / "standard_k_report.csv"),
        "processing_manifest": str(out_root / "manifests" / "processing_manifest.csv"),
        "provenance_summary": str(provenance_paths.provenance_summary),
    }


__all__ = [
    "AbsoluteUncertaintyBudget",
    "BACKGROUND_TRANSMISSION_TOLERANCE",
    "BEAM_CENTER_TOLERANCE_PX",
    "BL19B2Abs2DConfig",
    "BL19B2Header",
    "DEFAULT_MAX_BEER_LAMBERT_TRANSMISSION",
    "DEFAULT_MIN_BEER_LAMBERT_TRANSMISSION",
    "DetectorSourceSnapshot",
    "EXCLUDED_PREFIXES",
    "EXCLUDED_SAMPLE_PARTS",
    "FORMULA_VERSION",
    "FrameClassification",
    "INSTRUMENT_RELATIVE_TOLERANCE",
    "INTENSITY_UNIT",
    "IncludeManifestInfo",
    "K_STD_SEMANTICS",
    "MaskInfo",
    "OutputPaths",
    "ProvenancePaths",
    "PydidasCalibration",
    "ReferencePaths",
    "RunControlInputs",
    "SCHEMA_VERSION",
    "SRM3600_THICKNESS_CM",
    "SourceChangedDuringReadError",
    "StandardCalibration",
    "ThicknessDerivationInfo",
    "UNCERTAINTY_MASK_POLICY",
    "_FIELD_RE",
    "_K_CALIBRATION_KEYS",
    "_K_ESTIMATION_DIAGNOSTIC_KEYS",
    "_PreMutationValidationError",
    "_STRICT_FLOAT_PATTERN",
    "_UNCERTAINTY_DATASETS",
    "_array_sha256",
    "_background_transmission",
    "_build_standard_uncertainty_contract",
    "_canonical_hash",
    "_cleanup_writing_stage",
    "_coerce_output_dtype",
    "_control_inputs_provenance_payload",
    "_control_inputs_signature_payload",
    "_copy_control_input",
    "_copy_poni_to_safe_path",
    "_copy_run_control_inputs",
    "_default_repo_root",
    "_edf_optional_float",
    "_ensure_output_dirs",
    "_file_sha256",
    "_format_cli_float",
    "_frame_journal_path",
    "_frame_members",
    "_frame_metadata",
    "_frame_qc_row_from_metadata",
    "_frame_signature",
    "_frame_uncertainty_metadata",
    "_git_output",
    "_has_existing_formal_package",
    "_header_identity",
    "_is_finite_positive",
    "_json_safe",
    "_k_calibration_contract",
    "_k_estimation_diagnostics",
    "_load_include_manifest",
    "_load_run_control_inputs",
    "_load_thickness_derivation",
    "_manifest_path_key",
    "_mask_checksum",
    "_norm_key",
    "_optional_path_text",
    "_package_root_from_output_paths",
    "_package_version",
    "_parse_float",
    "_parse_optional_strict_float",
    "_parse_required_float",
    "_parse_required_positive_float",
    "_parse_strict_float",
    "_poni_detector_name",
    "_precheck_existing_formal_outputs",
    "_processing_signature_digest",
    "_provenance_paths",
    "_ps_single_quote",
    "_pydidas_index_row",
    "_qc_stats",
    "_read_flat_yaml",
    "_read_stable_control_file",
    "_recover_frame_publication",
    "_render_pydidas_poni",
    "_require_close",
    "_required_derivation_number",
    "_required_positive_derivation_mapping",
    "_rerun_hash_preflight_lines",
    "_resolve_generated_output_path",
    "_resolve_mask_path",
    "_resolve_reference_file",
    "_resolve_standard_reference_data",
    "_resolve_standard_thickness_cm",
    "_resolve_yaml_path",
    "_run_bl19b2_abs2d_locked",
    "_safe_manifest_relative_path",
    "_sha256_bytes",
    "_source_identity",
    "_stable_file_fingerprint",
    "_staged_frame_path",
    "_standard_side_relative_sensitivities",
    "_strip_yaml_inline_comment",
    "_uncertainty_array_summary",
    "_uncertainty_budget_arrays",
    "_uncertainty_input_payload",
    "_unmasked_pixel_selector",
    "_validate_existing_outputs",
    "_validate_metadata_processing_signature",
    "_validate_resumed_array",
    "_validate_thickness_derivation_physics",
    "_write_csv",
    "_write_edf_array",
    "_write_json",
    "_write_processing_config",
    "_write_readme",
    "build_combined_mask",
    "build_output_paths",
    "build_processing_signature",
    "build_provenance_metadata",
    "build_rerun_command",
    "calibrate_standard",
    "capture_detector_source",
    "classify_sample_frame",
    "collect_code_state",
    "collect_software_versions",
    "compute_bl19b2_uncertainty_budget",
    "compute_norm_factor",
    "estimate_k_factor_robust",
    "estimate_thickness_cm",
    "find_reference_paths",
    "format_code_state_text",
    "is_sample_tiff",
    "load_and_write_mask",
    "natural_key",
    "normalize_dark_corrected_image",
    "np",
    "parse_bl19b2_description",
    "parse_pydidas_cali_yaml",
    "propagate_absolute_uncertainty",
    "read_detector_image",
    "read_tiff_header",
    "run_bl19b2_abs2d",
    "scan_inputs",
    "subtract_dark_for_exposure",
    "update_metadata_provenance",
    "validate_config",
    "validate_instrument_consistency",
    "validate_output_collisions",
    "write_edf_image",
    "write_hdf5_image",
    "write_preview_png",
    "write_provenance_package",
    "write_pydidas_poni",
]
