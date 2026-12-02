"""BL19B2 HDF5, EDF, preview PNG, QC, metadata, and package layout writers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from saxsabs.core.uncertainty import AbsoluteUncertaintyBudget, propagate_absolute_uncertainty
from .common import (
    BL19B2Abs2DConfig,
    BL19B2Header,
    FORMULA_VERSION,
    INTENSITY_UNIT,
    MaskInfo,
    OutputPaths,
    ProvenancePaths,
    ReferencePaths,
    RunControlInputs,
    SCHEMA_VERSION,
    StandardCalibration,
    UNCERTAINTY_MASK_POLICY,
    _UNCERTAINTY_DATASETS,
    _array_sha256,
    _facade_attr,
    _frame_signature,
    _json_safe,
    _optional_path_text,
    _write_edf_array,
)
from .control_inputs import _control_inputs_provenance_payload, _load_run_control_inputs
from .provenance import build_provenance_metadata
from .uncertainty import (
    _frame_uncertainty_metadata,
    _k_calibration_contract,
    _k_estimation_diagnostics,
)


def _coerce_output_dtype(
    image: np.ndarray,
    dtype: str,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    dtype_n = str(dtype).strip().lower()
    with np.errstate(over="ignore", invalid="ignore"):
        if dtype_n == "float32":
            output = np.asarray(image).astype(np.float32, copy=False)
        elif dtype_n == "float64":
            output = np.asarray(image).astype(np.float64, copy=False)
        else:
            raise ValueError("dtype must be float32 or float64")
    valid_pixels = np.ones(output.shape, dtype=bool)
    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.shape != output.shape:
            raise ValueError(f"mask shape mismatch: {mask_arr.shape} vs {output.shape}")
        valid_pixels = mask_arr == 0
    if np.any(~np.isfinite(output[valid_pixels])):
        raise ValueError(
            f"{dtype_n} conversion produced non-finite unmasked detector values; "
            "absolute output was not written"
        )
    return output


def _edf_optional_float(value: Any) -> str:
    if value is None:
        return "unknown"
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("EDF calibration values must be finite or null")
    return f"{numeric:.10g}"


def _uncertainty_budget_arrays(
    budget: AbsoluteUncertaintyBudget,
) -> dict[str, np.ndarray]:
    return {
        dataset_name: np.asarray(getattr(budget, attribute), dtype=np.float64)
        for dataset_name, attribute in _UNCERTAINTY_DATASETS.items()
    }


def write_hdf5_image(
    path: Path,
    image: np.ndarray,
    metadata: dict[str, Any],
    uncertainty_budget: AbsoluteUncertaintyBudget | None = None,
) -> None:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover
        raise ImportError("h5py is required for BL19B2 HDF5 output") from exc

    k_contract = _k_calibration_contract(
        metadata.get("absolute_calibration", {}),
        require_complete=True,
    )
    if uncertainty_budget is None:
        uncertainty_budget = propagate_absolute_uncertainty(
            image,
            coverage_factor=None,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    # Sequential full-frame delivery benefits from fewer, larger chunks. Keep
    # portable, lossless gzip and all float32/float64 values and NaN payloads.
    chunks = tuple(
        min(size, limit) for size, limit in zip(image.shape, (128, 256), strict=True)
    )
    with h5py.File(str(path), "w") as f:
        entry = f.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        entry.attrs["schema"] = SCHEMA_VERSION
        entry.attrs["formula_version"] = FORMULA_VERSION
        entry.attrs["processing_signature"] = str(metadata.get("processing_signature", ""))
        entry.attrs["frame_signature"] = str(metadata.get("frame_signature", ""))
        entry.attrs["k_calibration_json"] = json.dumps(k_contract, sort_keys=True)
        entry.attrs["k_estimation_diagnostics_json"] = json.dumps(
            _json_safe(
                _k_estimation_diagnostics(
                    metadata.get("absolute_calibration", {})
                )
            ),
            sort_keys=True,
        )
        data = entry.create_group("data")
        data.attrs["NX_class"] = "NXdata"
        data.attrs["signal"] = "I_abs_2d"
        selection = metadata.get("sample_selection") or {}
        derivation = metadata.get("thickness", {}).get("derivation") or {}
        entry.attrs["include_manifest_sha256"] = str(selection.get("sha256", ""))
        entry.attrs["thickness_derivation_sha256"] = str(
            derivation.get("sha256", "")
        )
        ds = data.create_dataset(
            "I_abs_2d",
            data=image,
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            chunks=chunks,
        )
        ds.attrs["units"] = INTENSITY_UNIT
        ds.attrs["sha256"] = str(metadata.get("output_image", {}).get("sha256", ""))
        ds.attrs["long_name"] = "detector-space absolute corrected SAXS image"
        uncertainty_group = data.create_group("uncertainty")
        uncertainty_group.attrs["schema"] = SCHEMA_VERSION
        uncertainty_group.attrs["formula_version"] = FORMULA_VERSION
        uncertainty_group.attrs["mask_policy"] = str(
            metadata.get("uncertainty", {}).get(
                "mask_policy", UNCERTAINTY_MASK_POLICY
            )
        )
        uncertainty_group.attrs["status"] = str(
            metadata.get("uncertainty", {}).get("status", "unknown")
        )
        uncertainty_group.attrs["expanded_status"] = str(
            metadata.get("uncertainty", {}).get("expanded_status", "unavailable")
        )
        uncertainty_group.attrs["coverage_factor"] = (
            math.nan
            if uncertainty_budget.coverage_factor is None
            else float(uncertainty_budget.coverage_factor)
        )
        uncertainty_group.attrs["unknown_components_json"] = json.dumps(
            list(uncertainty_budget.unknown_components)
        )
        for dataset_name, values in _uncertainty_budget_arrays(uncertainty_budget).items():
            uncertainty_ds = uncertainty_group.create_dataset(
                dataset_name,
                data=values,
                compression="gzip",
                compression_opts=1,
                shuffle=True,
                chunks=chunks,
            )
            uncertainty_ds.attrs["units"] = INTENSITY_UNIT
        entry.create_dataset(
            "metadata_json", data=json.dumps(_json_safe(metadata), ensure_ascii=False)
        )


def write_edf_image(path: Path, image: np.ndarray, metadata: dict[str, Any]) -> None:
    calibration = metadata.get("absolute_calibration", {})
    k_contract = _k_calibration_contract(calibration, require_complete=True)
    mask = metadata.get("mask", {})
    thickness = metadata.get("thickness", {})
    normalization = metadata.get("normalization", {})
    dark = metadata.get("dark", {})
    corrections = metadata.get("corrections_applied_in_image", {})
    selection = metadata.get("sample_selection") or {}
    derivation = metadata.get("thickness", {}).get("derivation") or {}
    header = {
        "SAXSAbsSchema": SCHEMA_VERSION,
        "ImageType": "detector_space_absolute_corrected_2d",
        "IntensityUnit": INTENSITY_UNIT,
        "RawSample": str(metadata.get("raw_sample", "")),
        "ProcessingSignature": str(metadata.get("processing_signature", "")),
        "FrameSignature": str(metadata.get("frame_signature", "")),
        "IncludeManifestSHA256": str(selection.get("sha256", "")),
        "ThicknessDerivationSHA256": str(derivation.get("sha256", "")),
        "FormulaVersion": FORMULA_VERSION,
        "ImageSHA256": str(metadata.get("output_image", {}).get("sha256", "")),
        "OutputDType": str(metadata.get("output_image", {}).get("dtype", "")),
        "OutputShape": "x".join(
            str(v) for v in metadata.get("output_image", {}).get("shape", [])
        ),
        "KFactor": f"{float(calibration.get('k_factor', math.nan)):.10g}",
        "KStd": _edf_optional_float(k_contract["k_std"]),
        "KStdMeaning": str(k_contract["k_std_semantics"]).replace(";", ""),
        "KStatStdU": _edf_optional_float(k_contract["k_statistical_standard_uncertainty"]),
        "KStandardU": _edf_optional_float(k_contract["k_standard_uncertainty"]),
        "KExpandedU": _edf_optional_float(k_contract["k_expanded_uncertainty"]),
        "KCoverage": _edf_optional_float(k_contract["coverage_factor"]),
        "ThicknessCm": f"{float(thickness.get('thickness_cm', math.nan)):.10g}",
        "NormSample": f"{float(normalization.get('norm_sample', math.nan)):.10g}",
        "TransmissionAbs": f"{float(normalization.get('transmission_abs', math.nan)):.10g}",
        "ExposureSample": f"{float(normalization.get('exposure_s', math.nan)):.10g}",
        "DarkExposure": f"{float(dark.get('exposure_s', math.nan)):.10g}",
        "MaskPath": str(mask.get("edf", "")),
        "SolidAngleAppliedInImage": str(bool(corrections.get("solid_angle", False))).lower(),
        "PolarizationAppliedInImage": str(
            bool(corrections.get("polarization", False))
        ).lower(),
        "MonitorMode": str(normalization.get("monitor_mode", "unknown")),
        "Normalization": str(normalization.get("formula", "unknown")),
        "UncertaintyStatus": str(metadata.get("uncertainty", {}).get("status", "unknown")),
        "ExpandedUStatus": str(
            metadata.get("uncertainty", {}).get("expanded_status", "unavailable")
        ),
        "UncertaintyHDF5": str(metadata.get("outputs", {}).get("hdf5", "")),
    }
    _write_edf_array(path, image, header=header)


def _unmasked_pixel_selector(
    image: np.ndarray,
    detector_mask: np.ndarray | None,
) -> np.ndarray:
    selector = np.ones(np.asarray(image).shape, dtype=bool)
    if detector_mask is None:
        return selector
    mask = np.asarray(detector_mask, dtype=bool)
    if mask.shape != selector.shape:
        raise ValueError(
            f"detector_mask shape mismatch: {mask.shape} vs {selector.shape}"
        )
    return ~mask


def write_preview_png(
    path: Path,
    image: np.ndarray,
    *,
    detector_mask: np.ndarray | None = None,
    intensity_limits: tuple[float, float] | None = None,
) -> bool:
    """Render an inspection-only PNG preview via OO Matplotlib without pyplot state."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except Exception:
        return False

    valid_pixels = _unmasked_pixel_selector(image, detector_mask)
    finite_pixels = valid_pixels & np.isfinite(image)
    finite = image[finite_pixels]
    if finite.size == 0:
        return False
    lo, hi = (
        np.nanpercentile(finite, [1.0, 99.5])
        if intensity_limits is None
        else intensity_limits
    )
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        lo = float(np.nanmin(finite))
        hi = float(np.nanmax(finite))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(6.0, 6.8), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    display_image = np.ma.array(image, mask=~finite_pixels)
    im = ax.imshow(display_image, origin="upper", cmap="viridis", vmin=lo, vmax=hi)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=INTENSITY_UNIT)
    fig.tight_layout(pad=0.05)
    fig.savefig(path, dpi=120)
    return True


def _qc_stats(
    image: np.ndarray,
    *,
    detector_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    valid_pixels = _unmasked_pixel_selector(image, detector_mask)
    valid_pixel_count = int(np.count_nonzero(valid_pixels))
    finite_mask = valid_pixels & np.isfinite(image)
    finite = image[finite_mask]
    if valid_pixel_count == 0 or finite.size == 0:
        return {
            "finite_fraction": 0.0,
            "negative_fraction": 0.0,
            "min": None,
            "max": None,
            "mean": None,
            "p01": None,
            "p50": None,
            "p995": None,
        }
    p01, p50, p995 = np.percentile(finite, [1.0, 50.0, 99.5])
    return {
        "finite_fraction": float(finite.size / valid_pixel_count),
        "negative_fraction": float(np.count_nonzero(finite < 0) / finite.size),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "p01": float(p01),
        "p50": float(p50),
        "p995": float(p995),
    }


def _pydidas_index_row(
    *,
    source: Path,
    paths: OutputPaths,
    safe_poni_path: Path,
    mask_info: MaskInfo,
    output_root: Path | None = None,
) -> dict[str, Any]:
    package_root = Path(output_root).resolve() if output_root is not None else None

    def generated(path: Path) -> str:
        if package_root is None:
            return str(path)
        return path.resolve().relative_to(package_root).as_posix()

    return {
        "raw_sample": str(source),
        "edf": generated(paths.edf),
        "hdf5": generated(paths.h5),
        "poni": generated(safe_poni_path),
        "mask": generated(mask_info.npy_path),
        "mask_edf": generated(mask_info.edf_path),
        "metadata": generated(paths.metadata),
        "normalization_factor": 1.0,
        "dark": "",
        "flat": "",
    }


def _frame_metadata(
    *,
    source: Path,
    header: BL19B2Header,
    source_identity: dict[str, Any],
    norm_s: float,
    thickness_cm: float,
    calibration: StandardCalibration,
    paths: OutputPaths,
    qc: dict[str, Any],
    safe_poni_path: Path,
    reference_paths: ReferencePaths,
    config: BL19B2Abs2DConfig,
    dark_header: BL19B2Header,
    mask_info: MaskInfo,
    processing_signature: str,
    signature_payload: dict[str, Any],
    provenance_paths: ProvenancePaths,
    software_versions: dict[str, Any],
    code_state: dict[str, Any],
    warnings: list[str],
    image: np.ndarray,
    uncertainty_budget: AbsoluteUncertaintyBudget,
    control_inputs: RunControlInputs | None = None,
) -> dict[str, Any]:
    if control_inputs is None:
        load_controls = _facade_attr("_load_run_control_inputs", _load_run_control_inputs)
        control_inputs = load_controls(config)
    control_provenance = _control_inputs_provenance_payload(control_inputs)
    package_root = config.resolved_output_root().resolve()

    def generated(path: Path) -> str:
        return path.resolve().relative_to(package_root).as_posix()

    metadata = {
        "sample_selection": control_provenance["include_manifest"],
        "schema": SCHEMA_VERSION,
        "formula_version": FORMULA_VERSION,
        "processing_signature": processing_signature,
        "processing_signature_payload": signature_payload,
        "source_identity": source_identity,
        "frame_signature": _frame_signature(processing_signature, source_identity),
        "raw_sample": str(source),
        "outputs": {
            "hdf5": generated(paths.h5),
            "edf": generated(paths.edf),
            "metadata": generated(paths.metadata),
            "preview": generated(paths.preview),
        },
        "intensity_unit": INTENSITY_UNIT,
        "output_image": {
            "shape": list(image.shape),
            "dtype": image.dtype.name,
            "sha256": _array_sha256(image),
        },
        "normalization": {
            "monitor_mode": config.monitor_mode,
            "formula": (
                "exposure_s * MON * ABS" if config.monitor_mode == "rate" else "MON * ABS"
            ),
            "exposure_s": header.exposure_s,
            "monitor": header.monitor,
            "transmission_abs": header.transmission,
            "norm_sample": norm_s,
        },
        "dark": {
            "file": str(reference_paths.dark),
            "exposure_s": dark_header.exposure_s,
            "scaling": "exposure_matched",
            "formula": "dark_scaled = dark * exposure_s / dark_exposure_s",
        },
        "thickness": {
            "method": (
                "fixed configured thickness"
                if config.sample_thickness_cm is not None
                else "Beer-Lambert from ABS and mu"
            ),
            "mu_cm_inv": config.mu_cm_inv,
            "thickness_cm": thickness_cm,
        },
        "absolute_calibration": {
            "standard_file": str(reference_paths.standard),
            "standard_key": config.standard_key,
            **_k_calibration_contract(calibration, require_complete=True),
            "k_estimation_diagnostics": _json_safe(
                _k_estimation_diagnostics(calibration)
            ),
            "q_min_overlap": calibration.q_min_overlap,
            "q_max_overlap": calibration.q_max_overlap,
            "points_used": calibration.points_used,
            "points_total": calibration.points_total,
            "standard_thickness_cm": calibration.standard_thickness_cm,
            "standard_thickness_source": calibration.standard_thickness_source,
        },
        "uncertainty": _frame_uncertainty_metadata(
            config,
            calibration,
            uncertainty_budget,
            detector_mask=mask_info.mask,
        ),
        "background": {
            "background_file": str(reference_paths.background),
            "alpha": config.alpha,
            "norm_background": calibration.norm_background,
            "transmission_used": calibration.bg_transmission_used,
            "transmission_policy": "QC only; normalized with T_bg=1 under NIST convention",
        },
        "mask": {
            "npy": generated(mask_info.npy_path),
            "edf": generated(mask_info.edf_path),
            "checksum_sha256": mask_info.checksum_sha256,
            "convention": "pyFAI: 0=valid, 1=masked",
            "sources": {
                "user_mask": str(mask_info.user_mask_path or ""),
                "pyfai_detector_mask": True,
                "dark_hot_pixel_threshold": mask_info.dark_hot_pixel_threshold,
            },
            "counts": {
                "user_mask_pixels": mask_info.user_mask_pixels,
                "detector_mask_pixels": mask_info.detector_mask_pixels,
                "dark_hot_pixels": mask_info.dark_hot_pixels,
                "combined_mask_pixels": mask_info.combined_mask_pixels,
            },
        },
        "geometry": {
            "poni": generated(safe_poni_path),
            "source_poni_path": _optional_path_text(config.poni_path),
            "pydidas_cali_yaml": _optional_path_text(config.pydidas_cali_yaml),
            "energy_kev": header.energy_kev,
            "distance_mm_header": header.distance_mm,
            "beam_x_px_header": header.beam_x_px,
            "beam_y_px_header": header.beam_y_px,
            "pixel_size_m_header": header.pixel_size_m,
        },
        "direct_beam": {
            "file": str(reference_paths.direct or ""),
            "role": "provenance_only",
            "transmission_qc_applied": False,
        },
        "corrections_applied_in_image": {
            "dark": True,
            "dark_scaling": "exposure_matched",
            "background": True,
            "monitor": True,
            "transmission": True,
            "absolute_k": True,
            "thickness": True,
            "flat": False,
            "mask": False,
            "solid_angle": False,
            "polarization": False,
        },
        "corrections_deferred_to_integration": {
            "mask": generated(mask_info.npy_path),
            "solid_angle": bool(config.correct_solid_angle_for_k),
            "polarization_factor": config.polarization_factor,
        },
        "recommended_reintegration": {
            "dark": None,
            "flat": None,
            "mask": generated(mask_info.npy_path),
            "normalization_factor": 1.0,
            "do_not_repeat": [
                "dark",
                "background",
                "transmission",
                "monitor",
                "thickness",
                "K",
            ],
            "correctSolidAngle": bool(config.correct_solid_angle_for_k),
            "polarization_factor": config.polarization_factor,
            "solid_angle_and_polarization": (
                "apply once during integration, not in the 2D image"
            ),
        },
        "qc": qc,
        "warnings": warnings,
    }
    metadata["thickness"]["derivation"] = control_provenance["thickness_derivation"]
    metadata.update(
        build_provenance_metadata(
            provenance_paths=provenance_paths,
            software_versions=software_versions,
            code_state=code_state,
        )
    )
    return metadata


def _ensure_output_dirs(out_root: Path) -> None:
    for rel in [
        "config",
        "config/geometry",
        "images_h5",
        "images_edf",
        "metadata",
        "previews",
        "qc",
        "logs",
        "manifests",
        "masks",
    ]:
        (out_root / rel).mkdir(parents=True, exist_ok=True)


def _write_readme(out_root: Path, config: BL19B2Abs2DConfig) -> None:
    normalization = (
        "exposure/MON/transmission normalization"
        if config.monitor_mode == "rate"
        else "integrated-MON/transmission normalization"
    )
    thickness = (
        "configured fixed-thickness scaling"
        if config.sample_thickness_cm is not None
        else "Beer-Lambert thickness scaling"
    )
    text = f"""# BL19B2 dat001 absolute corrected 2D outputs

These detector-space images have already had exposure-matched dark subtraction,
NIST-convention background subtraction, {normalization}, {thickness}, and
GC-derived K-factor scaling applied.

The 2D matrix does not have mask, solid-angle, or polarization corrections
burned into pixel values.

For pyFAI/pydidas reintegration use the copied PONI file and set:

- dark = None
- flat = None
- mask = masks/bl19b2_mask.npy
- normalization_factor = 1.0
- correctSolidAngle = {bool(config.correct_solid_angle_for_k)}
- do not reapply transmission, monitor, thickness, or K scaling

PNG previews are for inspection only and are not scientific data.
"""
    (out_root / "README.md").write_text(text, encoding="utf-8")


def _write_processing_config(
    config: BL19B2Abs2DConfig,
    safe_poni: Path,
    *,
    mask_info: MaskInfo | None = None,
    processing_signature: str = "",
    signature_payload: dict[str, Any] | None = None,
    control_inputs: RunControlInputs | None = None,
) -> None:
    out_root = config.resolved_output_root()
    lines = [
        f"schema: {SCHEMA_VERSION}",
        f"input_root: {Path(config.input_root)}",
        f"output_root: {out_root}",
        f"source_poni_path: {_optional_path_text(config.poni_path)}",
        f"pydidas_cali_yaml: {_optional_path_text(config.pydidas_cali_yaml)}",
        f"configured_mask_path: {_optional_path_text(config.mask_path)}",
        f"configured_dark_path: {_optional_path_text(config.dark_path)}",
        f"configured_background_path: {_optional_path_text(config.background_path)}",
        f"configured_standard_path: {_optional_path_text(config.standard_path)}",
        f"configured_direct_path: {_optional_path_text(config.direct_path)}",
        f"safe_poni_path: {safe_poni}",
        f"mu_cm_inv: {config.mu_cm_inv}",
        f"sample_thickness_cm: {config.sample_thickness_cm}",
        f"monitor_mode: {config.monitor_mode}",
        f"transmission_abs_uncertainty: {config.transmission_abs_uncertainty}",
        "monitor_relative_standard_uncertainty: "
        f"{config.monitor_relative_standard_uncertainty}",
        "sample_thickness_relative_standard_uncertainty: "
        f"{config.sample_thickness_relative_standard_uncertainty}",
        "standard_thickness_relative_standard_uncertainty: "
        f"{config.standard_thickness_relative_standard_uncertainty}",
        "standard_transmission_abs_uncertainty: "
        f"{config.standard_transmission_abs_uncertainty}",
        "standard_monitor_relative_standard_uncertainty: "
        f"{config.standard_monitor_relative_standard_uncertainty}",
        "calibration_background_monitor_relative_standard_uncertainty: "
        f"{config.calibration_background_monitor_relative_standard_uncertainty}",
        f"system_coverage_factor: {config.system_coverage_factor}",
        f"mu_relative_standard_uncertainty: {config.mu_relative_standard_uncertainty}",
        f"alpha_standard_uncertainty: {config.alpha_standard_uncertainty}",
        f"alpha: {config.alpha}",
        f"standard_key: {config.standard_key}",
        f"q_window: [{config.q_window[0]}, {config.q_window[1]}]",
        f"npt: {config.npt}",
        f"dtype: {config.dtype}",
        f"dry_run: {str(config.dry_run).lower()}",
        f"max_frames: {config.max_frames if config.max_frames is not None else ''}",
        f"overwrite: {str(config.overwrite).lower()}",
        f"dark_hot_pixel_threshold: {config.dark_hot_pixel_threshold}",
        "normalization_formula: "
        + ("exposure_s * MON * ABS" if config.monitor_mode == "rate" else "MON * ABS"),
        "thickness_formula: configured fixed thickness or -ln(ABS) / mu_cm_inv",
        "dark_scaling: exposure_matched",
        "corrected_2d_formula: ((S-dark*exp_s/exp_dark)/N_s - alpha*(BG-dark*exp_bg/exp_dark)/(I0_bg[ * exp_bg])) * K / d_cm",
        "solid_angle_applied_in_image: false",
        "polarization_applied_in_image: false",
    ]
    if control_inputs is not None:
        lines.append(
            "run_control_inputs_json: "
            + json.dumps(_control_inputs_provenance_payload(control_inputs), sort_keys=True)
        )
    if mask_info is not None:
        lines.extend(
            [
                f"mask_npy: {mask_info.npy_path}",
                f"mask_edf: {mask_info.edf_path}",
                f"mask_checksum_sha256: {mask_info.checksum_sha256}",
                f"user_mask_path: {mask_info.user_mask_path or ''}",
                f"user_mask_pixels: {mask_info.user_mask_pixels}",
                f"detector_mask_pixels: {mask_info.detector_mask_pixels}",
                f"dark_hot_pixels: {mask_info.dark_hot_pixels}",
                f"combined_mask_pixels: {mask_info.combined_mask_pixels}",
            ]
        )
    if processing_signature:
        lines.append(f"processing_signature: {processing_signature}")
    if signature_payload:
        lines.append(
            "processing_signature_payload_json: "
            + json.dumps(signature_payload, sort_keys=True)
        )
    path = out_root / "config" / "processing_config.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
