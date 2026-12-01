"""BL19B2 standard K calibration, sensitivity propagation, and pixel uncertainty budget."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from saxsabs.core.calibration import estimate_k_factor_robust
from saxsabs.core.calibration_profile import CalibrationAssetCache
from saxsabs.core.compute import integrate1d_with_policy, resolve_compute_policy
from saxsabs.core.uncertainty import AbsoluteUncertaintyBudget, propagate_absolute_uncertainty
from .common import (
    BL19B2Abs2DConfig,
    BL19B2Header,
    K_STD_SEMANTICS,
    ReferencePaths,
    StandardCalibration,
    UNCERTAINTY_MASK_POLICY,
    _K_CALIBRATION_KEYS,
    _K_ESTIMATION_DIAGNOSTIC_KEYS,
    _UNCERTAINTY_DATASETS,
    _facade_attr,
    _is_finite_positive,
    _json_safe,
    _resolve_standard_reference_data,
    _resolve_standard_thickness_cm,
)
from .geometry import (
    _background_transmission,
    classify_sample_frame,
    compute_norm_factor,
    normalize_dark_corrected_image,
    read_detector_image,
    read_tiff_header,
    validate_instrument_consistency,
)


def _k_calibration_contract(
    calibration: StandardCalibration | dict[str, Any],
    *,
    require_complete: bool = False,
) -> dict[str, Any]:
    if isinstance(calibration, StandardCalibration):
        payload = {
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
            "k_independent_standard_uncertainty": calibration.k_independent_standard_uncertainty,
            "k_alpha_relative_sensitivity": calibration.k_alpha_relative_sensitivity,
            "k_calibration_background_monitor_relative_sensitivity": (
                calibration.k_calibration_background_monitor_relative_sensitivity
            ),
            "uncertainty_components": calibration.uncertainty_components,
            "uncertainty_unknown_components": list(calibration.uncertainty_unknown_components),
            "parallelism_max_relative_deviation": (
                calibration.parallelism_max_relative_deviation
            ),
            "parallelism_relative_tolerance": calibration.parallelism_relative_tolerance,
            "parallelism_check_passed": calibration.parallelism_check_passed,
        }
    else:
        payload = {key: calibration.get(key) for key in _K_CALIBRATION_KEYS}
    if require_complete:
        missing = (
            []
            if isinstance(calibration, StandardCalibration)
            else [key for key in _K_CALIBRATION_KEYS if key not in calibration]
        )
        required_values = (
            "k_factor",
            "k_std",
            "k_std_semantics",
            "k_statistical_standard_uncertainty",
        )
        missing.extend(key for key in required_values if payload.get(key) is None)
        if missing:
            raise ValueError("incomplete K calibration uncertainty contract: " + ", ".join(missing))
        if payload["k_std_semantics"] != K_STD_SEMANTICS:
            raise ValueError("unexpected k_std semantics in K calibration contract")
        numeric_rules = {
            "k_factor": True,
            "k_std": False,
            "k_statistical_standard_uncertainty": False,
            "k_standard_uncertainty": False,
            "k_expanded_uncertainty": False,
            "coverage_factor": True,
            "reference_coverage_factor": True,
            "k_independent_standard_uncertainty": False,
        }
        for key, strictly_positive in numeric_rules.items():
            value = payload[key]
            if value is None:
                continue
            numeric = float(value)
            if not math.isfinite(numeric) or (numeric <= 0 if strictly_positive else numeric < 0):
                comparison = "> 0" if strictly_positive else ">= 0"
                raise ValueError(f"{key} must be finite and {comparison}")
        for key in (
            "k_alpha_relative_sensitivity",
            "k_calibration_background_monitor_relative_sensitivity",
        ):
            value = payload[key]
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{key} must be finite")

        uncertainty_status = payload["uncertainty_status"]
        if uncertainty_status not in {"complete", "partial"}:
            raise ValueError("uncertainty_status must be 'complete' or 'partial'")
        expanded_status = payload["expanded_uncertainty_status"]
        if expanded_status not in {"available", "unavailable"}:
            raise ValueError(
                "expanded_uncertainty_status must be 'available' or 'unavailable'"
            )

        components = payload["uncertainty_components"]
        if not isinstance(components, dict):
            raise ValueError("uncertainty_components must be a mapping")
        for name, value in components.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("uncertainty_components keys must be non-empty strings")
            if value is None:
                continue
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(
                    f"uncertainty_components.{name} must be finite and >= 0 or null"
                )
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"uncertainty_components.{name} must be finite and >= 0 or null"
                ) from exc
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError(
                    f"uncertainty_components.{name} must be finite and >= 0 or null"
                )

        unknown_components = payload["uncertainty_unknown_components"]
        if not isinstance(unknown_components, (list, tuple)):
            raise ValueError("uncertainty_unknown_components must be a list of strings")
        if any(
            not isinstance(name, str) or not name.strip()
            for name in unknown_components
        ):
            raise ValueError(
                "uncertainty_unknown_components must contain non-empty strings"
            )
        if len(set(unknown_components)) != len(unknown_components):
            raise ValueError("uncertainty_unknown_components must not contain duplicates")

        parallelism_max = payload["parallelism_max_relative_deviation"]
        parallelism_tolerance = payload["parallelism_relative_tolerance"]
        for key, value, strictly_positive in (
            ("parallelism_max_relative_deviation", parallelism_max, False),
            ("parallelism_relative_tolerance", parallelism_tolerance, True),
        ):
            if value is None:
                continue
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{key} must be a finite numeric value")
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be a finite numeric value") from exc
            if not math.isfinite(numeric) or (
                numeric <= 0 if strictly_positive else numeric < 0
            ):
                comparison = "> 0" if strictly_positive else ">= 0"
                raise ValueError(f"{key} must be finite and {comparison}")
        if (parallelism_max is None) != (parallelism_tolerance is None):
            raise ValueError(
                "parallelism_max_relative_deviation and "
                "parallelism_relative_tolerance must be provided together"
            )
        parallelism_passed = payload["parallelism_check_passed"]
        if parallelism_passed is not None and not isinstance(
            parallelism_passed, (bool, np.bool_)
        ):
            raise ValueError("parallelism_check_passed must be boolean or null")
        if parallelism_passed is not None:
            if parallelism_max is None or parallelism_tolerance is None:
                raise ValueError(
                    "parallelism_check_passed requires both parallelism metrics"
                )
            expected_passed = bool(
                float(parallelism_max)
                <= float(parallelism_tolerance) + float(np.finfo(np.float64).eps)
            )
            if bool(parallelism_passed) is not expected_passed:
                raise ValueError(
                    "parallelism_check_passed is inconsistent with the recorded metrics"
                )
    return _json_safe(payload)


def _uncertainty_input_payload(config: BL19B2Abs2DConfig) -> dict[str, float | None]:
    return {
        "transmission_abs_standard_uncertainty": config.transmission_abs_uncertainty,
        "monitor_relative_standard_uncertainty": (
            config.monitor_relative_standard_uncertainty
        ),
        "sample_thickness_relative_standard_uncertainty": (
            config.sample_thickness_relative_standard_uncertainty
        ),
        "standard_thickness_relative_standard_uncertainty": (
            config.standard_thickness_relative_standard_uncertainty
        ),
        "standard_transmission_abs_standard_uncertainty": (
            config.standard_transmission_abs_uncertainty
        ),
        "standard_monitor_relative_standard_uncertainty": (
            config.standard_monitor_relative_standard_uncertainty
        ),
        "calibration_background_monitor_relative_standard_uncertainty": (
            config.calibration_background_monitor_relative_standard_uncertainty
        ),
        "system_coverage_factor": config.system_coverage_factor,
        "mu_relative_standard_uncertainty": config.mu_relative_standard_uncertainty,
        "alpha_standard_uncertainty": config.alpha_standard_uncertainty,
    }


def _k_estimation_diagnostics(
    calibration: StandardCalibration | dict[str, Any],
) -> dict[str, Any]:
    """Return optional K-estimation interpretation metadata outside schema v4."""
    if isinstance(calibration, StandardCalibration):
        return {
            key: getattr(calibration, key)
            for key in _K_ESTIMATION_DIAGNOSTIC_KEYS
        }
    diagnostics = calibration.get("k_estimation_diagnostics")
    if not isinstance(diagnostics, dict):
        return {key: None for key in _K_ESTIMATION_DIAGNOSTIC_KEYS}
    return {key: diagnostics.get(key) for key in _K_ESTIMATION_DIAGNOSTIC_KEYS}


def _standard_side_relative_sensitivities(
    *,
    standard_profile: np.ndarray,
    background_profile: np.ndarray,
    alpha: float,
    standard_transmission: float,
    standard_thickness_cm: float,
    k_factor: float,
    estimate_k_for_profile: Callable[[np.ndarray], float],
) -> dict[str, float]:
    """Differentiate the actual robust K estimator with central differences."""
    standard = np.asarray(standard_profile, dtype=np.float64)
    background = np.asarray(background_profile, dtype=np.float64)
    if standard.shape != background.shape or standard.ndim != 1:
        raise ValueError("standard and background profiles must be matching 1-D arrays")
    if not np.any(np.isfinite(standard) & np.isfinite(background)):
        raise ValueError("standard and background profiles have no jointly finite points")
    alpha_value = float(alpha)
    transmission = float(standard_transmission)
    thickness = float(standard_thickness_cm)
    nominal_k = float(k_factor)
    positive_inputs = {
        "alpha": alpha_value,
        "standard_transmission": transmission,
        "standard_thickness_cm": thickness,
        "k_factor": nominal_k,
    }
    for name, value in positive_inputs.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and > 0")

    def _estimate(profile_per_cm: np.ndarray) -> float:
        value = float(estimate_k_for_profile(np.asarray(profile_per_cm, dtype=np.float64)))
        if not math.isfinite(value) or value <= 0:
            raise ValueError("perturbed robust K estimate must be finite and > 0")
        return value

    net = standard - alpha_value * background
    base_profile = net / thickness
    estimated_nominal_k = _estimate(base_profile)
    if not math.isclose(estimated_nominal_k, nominal_k, rel_tol=1e-10, abs_tol=0.0):
        raise ValueError(
            "uncertainty sensitivity estimator does not reproduce the nominal K factor"
        )

    relative_step = 1e-6

    def _relative_k_derivative(
        plus_profile: np.ndarray,
        minus_profile: np.ndarray,
        input_step: float,
    ) -> float:
        k_plus = _estimate(plus_profile)
        k_minus = _estimate(minus_profile)
        return (k_plus - k_minus) / (2.0 * input_step * nominal_k)

    transmission_step = relative_step * transmission
    alpha_step = relative_step * alpha_value
    return {
        "standard_transmission_per_abs": _relative_k_derivative(
            (
                standard * transmission / (transmission + transmission_step)
                - alpha_value * background
            )
            / thickness,
            (
                standard * transmission / (transmission - transmission_step)
                - alpha_value * background
            )
            / thickness,
            transmission_step,
        ),
        "standard_monitor_per_relative": _relative_k_derivative(
            (standard / (1.0 + relative_step) - alpha_value * background)
            / thickness,
            (standard / (1.0 - relative_step) - alpha_value * background)
            / thickness,
            relative_step,
        ),
        "calibration_background_monitor_per_relative": _relative_k_derivative(
            (standard - alpha_value * background / (1.0 + relative_step))
            / thickness,
            (standard - alpha_value * background / (1.0 - relative_step))
            / thickness,
            relative_step,
        ),
        "standard_thickness_per_relative": _relative_k_derivative(
            net / (thickness * (1.0 + relative_step)),
            net / (thickness * (1.0 - relative_step)),
            relative_step,
        ),
        "alpha_per_abs": _relative_k_derivative(
            (standard - (alpha_value + alpha_step) * background) / thickness,
            (standard - (alpha_value - alpha_step) * background) / thickness,
            alpha_step,
        ),
    }


def _build_standard_uncertainty_contract(
    config: BL19B2Abs2DConfig,
    *,
    k_result: Any,
    standard_profile: np.ndarray,
    background_profile: np.ndarray,
    standard_transmission: float,
    standard_thickness_cm: float,
    estimate_k_for_profile: Callable[[np.ndarray], float] | None = None,
) -> dict[str, Any]:
    """Build a fail-closed standard-side K uncertainty contract."""
    k_value = float(k_result.k_factor)
    k_stat = float(k_result.k_statistical_standard_uncertainty)
    sensitivity_keys = (
        "standard_transmission_per_abs",
        "standard_monitor_per_relative",
        "calibration_background_monitor_per_relative",
        "standard_thickness_per_relative",
        "alpha_per_abs",
    )
    sensitivities: dict[str, float | None]
    if estimate_k_for_profile is None:
        sensitivities = {key: None for key in sensitivity_keys}
    else:
        sensitivities = _standard_side_relative_sensitivities(
            standard_profile=standard_profile,
            background_profile=background_profile,
            alpha=config.alpha,
            standard_transmission=standard_transmission,
            standard_thickness_cm=standard_thickness_cm,
            k_factor=k_value,
            estimate_k_for_profile=estimate_k_for_profile,
        )

    partial_k_u = getattr(k_result, "k_standard_uncertainty", None)
    reference_u = None
    if partial_k_u is not None:
        reference_u = math.sqrt(max(float(partial_k_u) ** 2 - k_stat**2, 0.0))

    inputs = {
        "standard_transmission": config.standard_transmission_abs_uncertainty,
        "standard_monitor": config.standard_monitor_relative_standard_uncertainty,
        "calibration_background_monitor": (
            config.calibration_background_monitor_relative_standard_uncertainty
        ),
        "standard_thickness": config.standard_thickness_relative_standard_uncertainty,
        "alpha": config.alpha_standard_uncertainty,
    }
    unknown = [name for name, value in inputs.items() if value is None]
    if reference_u is None:
        unknown.insert(0, "reference_standard")
    if estimate_k_for_profile is None:
        unknown.append("estimator_consistency")
    unknown.extend(
        (
            "calibration_background_raw_counts_covariance",
            "calibration_dark_raw_counts_covariance",
        )
    )

    def _component(input_name: str, sensitivity_name: str) -> float | None:
        uncertainty = inputs[input_name]
        sensitivity = sensitivities[sensitivity_name]
        if uncertainty is None:
            return None
        uncertainty_value = float(uncertainty)
        if uncertainty_value == 0:
            return 0.0
        if sensitivity is None:
            return None
        return abs(k_value * float(sensitivity)) * uncertainty_value

    components: dict[str, float | None] = {
        "ratio_scatter": k_stat,
        "reference_standard": reference_u,
        "standard_transmission": _component(
            "standard_transmission", "standard_transmission_per_abs"
        ),
        "standard_monitor": _component(
            "standard_monitor", "standard_monitor_per_relative"
        ),
        "calibration_background_monitor": _component(
            "calibration_background_monitor",
            "calibration_background_monitor_per_relative",
        ),
        "standard_thickness": _component(
            "standard_thickness", "standard_thickness_per_relative"
        ),
        "alpha": _component("alpha", "alpha_per_abs"),
    }
    independent_names = (
        "ratio_scatter",
        "reference_standard",
        "standard_transmission",
        "standard_monitor",
        "standard_thickness",
    )
    independent = None
    if all(components[name] is not None for name in independent_names):
        independent = math.sqrt(
            sum(float(components[name]) ** 2 for name in independent_names)
        )
    combined = None
    shared_k_names = ("calibration_background_monitor", "alpha")
    if independent is not None and all(
        components[name] is not None for name in shared_k_names
    ):
        combined = math.sqrt(
            independent**2
            + sum(float(components[name]) ** 2 for name in shared_k_names)
        )

    reference_coverage = getattr(k_result, "reference_coverage_factor", None)
    if reference_coverage is None:
        # Compatibility with pre-v4 estimator results: their coverage factor
        # described the reference certificate and is never reused system-wide.
        reference_coverage = getattr(k_result, "coverage_factor", None)
    return {
        "status": "partial",
        "expanded_status": "unavailable",
        "unknown_components": list(dict.fromkeys(unknown)),
        "components": components,
        "sensitivities": sensitivities,
        "k_independent_standard_uncertainty": independent,
        "k_standard_uncertainty": combined,
        "k_expanded_uncertainty": None,
        "k_alpha_relative_sensitivity": sensitivities["alpha_per_abs"],
        "k_calibration_background_monitor_relative_sensitivity": sensitivities[
            "calibration_background_monitor_per_relative"
        ],
        "reference_coverage_factor": reference_coverage,
        "system_coverage_factor": config.system_coverage_factor,
        "assumptions": {
            "combination": "first_order_with_shared_joint_sensitivities",
            "reference_q_covariance": "unknown_no_averaging_reduction",
            "calibration_background_monitor": "shared_joint_sensitivity",
            "alpha": "shared_joint_sensitivity",
            "shared_background_dark_covariance": "unquantified",
        },
    }


def _uncertainty_array_summary(
    values: np.ndarray,
    *,
    detector_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if detector_mask is not None:
        mask = np.asarray(detector_mask, dtype=bool)
        if mask.shape != arr.shape:
            raise ValueError(
                f"detector_mask shape mismatch: {mask.shape} vs {arr.shape}"
            )
        arr = arr[~mask]
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"status": "unknown", "min": None, "max": None, "mean": None}
    status = "known" if finite.size == arr.size else "partial"
    return {
        "status": status,
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
    }


def _frame_uncertainty_metadata(
    config: BL19B2Abs2DConfig,
    calibration: StandardCalibration,
    budget: AbsoluteUncertaintyBudget,
    *,
    detector_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    inputs = _uncertainty_input_payload(config)
    k_contract = _k_calibration_contract(calibration)
    calibration_unknown = list(calibration.uncertainty_unknown_components)
    unknown: list[str] = []
    for name in budget.unknown_components:
        if name == "standard" and calibration_unknown:
            unknown.extend(calibration_unknown)
        else:
            unknown.append(name)
    unknown.extend(calibration_unknown)
    unknown = list(dict.fromkeys(unknown))

    component_summaries = {
        name: _uncertainty_array_summary(
            getattr(budget, attribute),
            detector_mask=detector_mask,
        )
        for name, attribute in _UNCERTAINTY_DATASETS.items()
        if name not in {"combined_standard", "expanded"}
    }
    valid_pixels = np.ones(budget.combined_standard_uncertainty.shape, dtype=bool)
    if detector_mask is not None:
        mask = np.asarray(detector_mask, dtype=bool)
        if mask.shape != valid_pixels.shape:
            raise ValueError(
                f"detector_mask shape mismatch: {mask.shape} vs {valid_pixels.shape}"
            )
        valid_pixels = ~mask
    has_valid_pixels = bool(np.any(valid_pixels))
    combined_known = has_valid_pixels and bool(
        np.all(np.isfinite(budget.combined_standard_uncertainty[valid_pixels]))
    )
    expanded_known = has_valid_pixels and bool(
        np.all(np.isfinite(budget.expanded_uncertainty[valid_pixels]))
    )
    status = "complete" if not unknown and combined_known else "partial"
    expanded_status = (
        "available"
        if status == "complete" and expanded_known and budget.coverage_factor is not None
        else "unavailable"
    )
    return {
        "status": status,
        "expanded_status": expanded_status,
        "mask_policy": UNCERTAINTY_MASK_POLICY,
        "masked_pixel_count": int(np.size(valid_pixels) - np.count_nonzero(valid_pixels)),
        "reference_coverage_factor": calibration.reference_coverage_factor,
        "system_coverage_factor": calibration.coverage_factor,
        "missing_for_expanded": (
            []
            if expanded_status == "available"
            else [
                *unknown,
                *(["system_coverage_factor"] if budget.coverage_factor is None else []),
            ]
        ),
        "calibration_status": calibration.uncertainty_status,
        "calibration_components": calibration.uncertainty_components,
        **inputs,
        "k_statistical_standard_uncertainty": k_contract[
            "k_statistical_standard_uncertainty"
        ],
        "k_standard_uncertainty": k_contract["k_standard_uncertainty"],
        "k_expanded_uncertainty": k_contract["k_expanded_uncertainty"],
        "coverage_factor": k_contract["coverage_factor"],
        "components": component_summaries,
        "combined_standard_uncertainty": (
            _uncertainty_array_summary(
                budget.combined_standard_uncertainty,
                detector_mask=detector_mask,
            )
            if combined_known
            else None
        ),
        "expanded_uncertainty": (
            _uncertainty_array_summary(
                budget.expanded_uncertainty,
                detector_mask=detector_mask,
            )
            if expanded_known
            else None
        ),
        "datasets": {
            key: f"/entry/data/uncertainty/{key}"
            for key in _UNCERTAINTY_DATASETS
        },
        "unknown_components": unknown,
        "note": (
            "Unknown components remain null and are not treated as zero; "
            "masked detector pixels are zero-valued placeholders in uncertainty datasets "
            "and are excluded from summaries; use the distributed mask for all analysis."
        ),
    }


def compute_bl19b2_uncertainty_budget(
    intensity_abs: np.ndarray,
    *,
    sample_raw: np.ndarray,
    background_raw: np.ndarray,
    dark_raw: np.ndarray,
    sample_exposure_s: float,
    background_exposure_s: float,
    dark_exposure_s: float,
    norm_sample: float,
    norm_background: float,
    alpha: float,
    k_factor: float,
    thickness_cm: float,
    transmission: float,
    mu_cm_inv: float | None,
    k_statistical_standard_uncertainty: float | None,
    k_standard_uncertainty: float | None,
    standard_thickness_relative_standard_uncertainty: float | None,
    transmission_abs_uncertainty: float | None,
    monitor_relative_standard_uncertainty: float | None,
    thickness_relative_standard_uncertainty: float | None,
    mu_relative_standard_uncertainty: float | None,
    alpha_standard_uncertainty: float | None,
    coverage_factor: float | None,
    k_independent_standard_uncertainty: float | None = None,
    k_alpha_relative_sensitivity: float | None = None,
    k_calibration_background_monitor_relative_sensitivity: float | None = None,
    calibration_background_monitor_relative_standard_uncertainty: float | None = None,
    detector_mask: np.ndarray | None = None,
    precomputed_sample_normed: np.ndarray | None = None,
    precomputed_background_normed: np.ndarray | None = None,
) -> AbsoluteUncertaintyBudget:
    """Propagate BL19B2 raw-count and scale uncertainties to detector pixels."""
    intensity = np.asarray(intensity_abs, dtype=np.float64)
    sample = np.asarray(sample_raw, dtype=np.float64)
    background = np.asarray(background_raw, dtype=np.float64)
    dark = np.asarray(dark_raw, dtype=np.float64)
    if not (intensity.shape == sample.shape == background.shape == dark.shape):
        raise ValueError("intensity, sample, background, and dark shapes must match")
    if detector_mask is None:
        masked = np.zeros(intensity.shape, dtype=bool)
    else:
        mask_values = np.asarray(detector_mask)
        if mask_values.shape != intensity.shape:
            raise ValueError(
                f"detector_mask shape mismatch: {mask_values.shape} vs {intensity.shape}"
            )
        is_boolean = np.issubdtype(mask_values.dtype, np.bool_)
        is_real_numeric = np.issubdtype(
            mask_values.dtype, np.integer
        ) or np.issubdtype(mask_values.dtype, np.floating)
        if not (is_boolean or is_real_numeric):
            raise ValueError("detector_mask must be boolean or finite real numeric")
        if is_real_numeric and not np.all(np.isfinite(mask_values)):
            raise ValueError("detector_mask must contain finite values")
        masked = mask_values.astype(bool)

    has_masked = bool(np.any(masked))
    invalid_intensity = ~np.isfinite(intensity)
    if np.any(invalid_intensity & ~masked):
        raise ValueError("intensity_abs must contain finite values at unmasked pixels")
    if has_masked:
        intensity = intensity.copy()
        intensity[masked] = 0.0

    def _sanitize_raw_counts(label: str, image: np.ndarray) -> np.ndarray:
        invalid = ~np.isfinite(image) | (image < 0)
        if np.any(invalid & ~masked):
            raise ValueError(
                f"{label} must contain finite non-negative detector counts at unmasked pixels"
            )
        if not np.any(invalid) and not has_masked:
            return image
        sanitized = image.copy()
        sanitized[masked] = 0.0
        return sanitized

    sample = _sanitize_raw_counts("sample_raw", sample)
    background = _sanitize_raw_counts("background_raw", background)
    dark = _sanitize_raw_counts("dark_raw", dark)

    sample_exp = float(sample_exposure_s)
    background_exp = float(background_exposure_s)
    dark_exp = float(dark_exposure_s)
    norm_s = float(norm_sample)
    norm_bg = float(norm_background)
    alpha_value = float(alpha)
    k_value = float(k_factor)
    thickness = float(thickness_cm)
    trans = float(transmission)
    required_positive = {
        "sample_exposure_s": sample_exp,
        "background_exposure_s": background_exp,
        "dark_exposure_s": dark_exp,
        "norm_sample": norm_s,
        "norm_background": norm_bg,
        "alpha": alpha_value,
        "k_factor": k_value,
        "thickness_cm": thickness,
        "transmission": trans,
    }
    for name, value in required_positive.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and > 0")

    sample_dark_scale = sample_exp / dark_exp
    background_dark_scale = background_exp / dark_exp
    coefficient_sample = 1.0 / norm_s
    coefficient_background = -alpha_value / norm_bg
    coefficient_shared_dark = (
        -sample_dark_scale / norm_s
        + alpha_value * background_dark_scale / norm_bg
    )
    variance_net = (
        np.square(coefficient_sample) * sample
        + np.square(coefficient_background) * background
        + np.square(coefficient_shared_dark) * dark
    )
    statistical_abs = np.sqrt(variance_net) * abs(k_value / thickness)

    # Reuse caller-supplied normalized frames even when detector pixels are
    # masked by zeroing masked positions to match the sanitized dark-corrected
    # raw arrays.
    if precomputed_sample_normed is not None:
        sample_normed = np.asarray(precomputed_sample_normed, dtype=np.float64)
        if sample_normed.shape != intensity.shape:
            raise ValueError(
                f"precomputed_sample_normed shape mismatch: "
                f"{sample_normed.shape} vs {intensity.shape}"
            )
        if has_masked:
            sample_normed = np.where(masked, 0.0, sample_normed)
    else:
        sample_normed = (sample - dark * sample_dark_scale) / norm_s
    if precomputed_background_normed is not None:
        background_normed = np.asarray(precomputed_background_normed, dtype=np.float64)
        if background_normed.shape != intensity.shape:
            raise ValueError(
                f"precomputed_background_normed shape mismatch: "
                f"{background_normed.shape} vs {intensity.shape}"
            )
        if has_masked:
            background_normed = np.where(masked, 0.0, background_normed)
    else:
        background_normed = (background - dark * background_dark_scale) / norm_bg
    net = sample_normed - alpha_value * background_normed

    if transmission_abs_uncertainty is None:
        transmission_relative: np.ndarray | None = None
    else:
        u_t = float(transmission_abs_uncertainty)
        if not math.isfinite(u_t) or u_t < 0:
            raise ValueError("transmission_abs_uncertainty must be finite and >= 0")
        if u_t == 0:
            transmission_relative = np.zeros_like(intensity)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                sensitivity = -sample_normed / (trans * net)
                if mu_cm_inv is not None:
                    mu_value = float(mu_cm_inv)
                    if not math.isfinite(mu_value) or mu_value <= 0:
                        raise ValueError("mu_cm_inv must be finite and > 0")
                    sensitivity = sensitivity + 1.0 / (mu_value * trans * thickness)
                transmission_relative = np.abs(sensitivity) * u_t
            transmission_relative[masked] = 0.0
            transmission_relative[~np.isfinite(transmission_relative)] = np.nan

    if k_statistical_standard_uncertainty is None:
        k_relative = None
        standard_relative = None
    else:
        k_stat_u = float(k_statistical_standard_uncertainty)
        if not math.isfinite(k_stat_u) or k_stat_u < 0:
            raise ValueError("k_statistical_standard_uncertainty must be finite and >= 0")
        k_relative = k_stat_u / k_value
        if k_independent_standard_uncertainty is None:
            # Pre-v4 K budgets omit standard T/MON/BG inputs.  Do not infer
            # completeness from their certificate-plus-scatter subtotal.
            standard_relative = None
        else:
            independent_u = float(k_independent_standard_uncertainty)
            if not math.isfinite(independent_u) or independent_u < k_stat_u:
                raise ValueError(
                    "k_independent_standard_uncertainty must be finite and >= "
                    "k_statistical_standard_uncertainty"
                )
            standard_relative = math.sqrt(
                max(independent_u**2 - k_stat_u**2, 0.0)
            ) / k_value
    sample_monitor_absolute: np.ndarray | None
    if monitor_relative_standard_uncertainty is None:
        sample_monitor_absolute = None
    else:
        monitor_u = float(monitor_relative_standard_uncertainty)
        if not math.isfinite(monitor_u) or monitor_u < 0:
            raise ValueError(
                "monitor_relative_standard_uncertainty must be finite and >= 0"
            )
        sample_monitor_absolute = (
            abs(k_value / thickness) * np.abs(sample_normed) * monitor_u
        )

    background_monitor_absolute: np.ndarray | None
    background_monitor_u = calibration_background_monitor_relative_standard_uncertainty
    if background_monitor_u is None:
        background_monitor_absolute = None
    else:
        background_monitor_u_value = float(background_monitor_u)
        if not math.isfinite(background_monitor_u_value) or background_monitor_u_value < 0:
            raise ValueError(
                "calibration_background_monitor_relative_standard_uncertainty "
                "must be finite and >= 0"
            )
        if background_monitor_u_value == 0:
            background_monitor_absolute = np.zeros_like(intensity)
        elif k_calibration_background_monitor_relative_sensitivity is None:
            background_monitor_absolute = None
        else:
            background_k_sensitivity = float(
                k_calibration_background_monitor_relative_sensitivity
            )
            if not math.isfinite(background_k_sensitivity):
                raise ValueError(
                    "k_calibration_background_monitor_relative_sensitivity "
                    "must be finite"
                )
            absolute_background = background_normed * (k_value / thickness)
            background_monitor_absolute = np.abs(
                intensity * background_k_sensitivity
                + alpha_value * absolute_background
            ) * background_monitor_u_value

    if sample_monitor_absolute is None or background_monitor_absolute is None:
        monitor_relative: np.ndarray | None = None
    else:
        monitor_absolute = np.hypot(
            sample_monitor_absolute,
            background_monitor_absolute,
        )
        monitor_relative = np.zeros_like(intensity)
        nonzero_intensity = np.abs(intensity) > 0
        monitor_relative[nonzero_intensity] = (
            monitor_absolute[nonzero_intensity] / np.abs(intensity[nonzero_intensity])
        )
        undefined = ~nonzero_intensity & (monitor_absolute > 0)
        monitor_relative[undefined] = np.nan
    if mu_cm_inv is None:
        thickness_relative = thickness_relative_standard_uncertainty
        mu_relative = 0.0
    else:
        thickness_relative = 0.0
        mu_relative = mu_relative_standard_uncertainty
    absolute_background = background_normed * (k_value / thickness)
    alpha_u_for_core = alpha_standard_uncertainty
    alpha_sensitivity_image = absolute_background
    if alpha_standard_uncertainty is not None:
        alpha_u = float(alpha_standard_uncertainty)
        if not math.isfinite(alpha_u) or alpha_u < 0:
            raise ValueError("alpha_standard_uncertainty must be finite and >= 0")
        if alpha_u == 0:
            alpha_sensitivity_image = np.zeros_like(intensity)
        elif k_alpha_relative_sensitivity is None:
            alpha_u_for_core = None
        else:
            k_alpha_sensitivity = float(k_alpha_relative_sensitivity)
            if not math.isfinite(k_alpha_sensitivity):
                raise ValueError("k_alpha_relative_sensitivity must be finite")
            # The same alpha appears in K and sample/background subtraction.
            # Preserve signs so covariance/cancellation is represented.
            alpha_sensitivity_image = (
                intensity * k_alpha_sensitivity - absolute_background
            )
    budget = propagate_absolute_uncertainty(
        intensity,
        statistical_standard_uncertainty=statistical_abs,
        k_relative_standard_uncertainty=k_relative,
        standard_relative_standard_uncertainty=standard_relative,
        transmission_relative_standard_uncertainty=transmission_relative,
        monitor_relative_standard_uncertainty=monitor_relative,
        thickness_relative_standard_uncertainty=thickness_relative,
        mu_relative_standard_uncertainty=mu_relative,
        alpha_standard_uncertainty=alpha_u_for_core,
        buffer_intensity=alpha_sensitivity_image,
        coverage_factor=coverage_factor,
    )
    if not has_masked:
        return budget
    # The core returns newly owned component arrays. Zero their masked pixels
    # directly instead of retaining another complete detector-sized budget.
    for attribute in _UNCERTAINTY_DATASETS.values():
        values = getattr(budget, attribute)
        values[masked] = 0.0
    return budget


def calibrate_standard(
    config: BL19B2Abs2DConfig,
    *,
    reference_paths: ReferencePaths,
    safe_poni_path: Path,
    dark: np.ndarray,
    background: np.ndarray,
    dark_header: BL19B2Header,
    mask: np.ndarray,
    background_header: BL19B2Header | None = None,
    standard_image: np.ndarray | None = None,
    standard_header: BL19B2Header | None = None,
    asset_cache: CalibrationAssetCache | None = None,
) -> tuple[StandardCalibration, np.ndarray]:
    """Estimate K from GC001 and return calibration plus normalized BG image."""
    if asset_cache is None:
        try:
            import pyFAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pyFAI is required for BL19B2 K calibration") from exc

    read_header_fn = _facade_attr("read_tiff_header", read_tiff_header)
    read_image_fn = _facade_attr("read_detector_image", read_detector_image)
    validate_consistency_fn = _facade_attr(
        "validate_instrument_consistency", validate_instrument_consistency
    )
    estimate_k_fn = _facade_attr("estimate_k_factor_robust", estimate_k_factor_robust)

    bg_header = (
        read_header_fn(reference_paths.background)
        if background_header is None
        else background_header
    )
    std_header = (
        read_header_fn(reference_paths.standard)
        if standard_header is None
        else standard_header
    )
    std_class = classify_sample_frame(std_header, beer_lambert_thickness=False)
    if std_class.status != "ok":
        raise ValueError(f"standard frame is not usable: {std_class.reason}")
    if not _is_finite_positive(dark_header.exposure_s):
        raise ValueError("dark frame requires Exposure_time for exposure-matched subtraction")
    assert dark_header.exposure_s is not None

    bg_t, warnings = _background_transmission(bg_header)
    if not _is_finite_positive(bg_header.exposure_s) or not _is_finite_positive(
        bg_header.monitor
    ):
        raise ValueError("background frame requires Exposure_time and MON")
    assert bg_header.exposure_s is not None and bg_header.monitor is not None
    norm_bg = compute_norm_factor(
        bg_header.exposure_s,
        bg_header.monitor,
        1.0,
        config.monitor_mode,
    )

    assert std_header.exposure_s is not None
    assert std_header.monitor is not None
    assert std_header.transmission is not None
    norm_std = compute_norm_factor(
        std_header.exposure_s,
        std_header.monitor,
        std_header.transmission,
        config.monitor_mode,
    )
    std_thickness, std_thickness_source = _resolve_standard_thickness_cm(config)

    standard = (
        read_image_fn(reference_paths.standard)
        if standard_image is None
        else np.asarray(standard_image, dtype=np.float64)
    )
    if standard.shape != dark.shape or background.shape != dark.shape:
        raise ValueError(
            "reference image shape mismatch: "
            f"standard{standard.shape}, background{background.shape}, dark{dark.shape}"
        )
    mask_arr = np.asarray(mask, dtype=np.uint8)
    if mask_arr.shape != dark.shape:
        raise ValueError(f"mask shape mismatch: {mask_arr.shape} vs {dark.shape}")

    compute_policy = resolve_compute_policy(config.compute, gpu_device=config.gpu_device)
    bg_net, _ = normalize_dark_corrected_image(
        background,
        dark,
        image_exposure_s=bg_header.exposure_s,
        dark_exposure_s=dark_header.exposure_s,
        monitor=bg_header.monitor,
        transmission=1.0,
        monitor_mode=config.monitor_mode,
        policy=compute_policy,
    )
    std_normed, _ = normalize_dark_corrected_image(
        standard,
        dark,
        image_exposure_s=std_header.exposure_s,
        dark_exposure_s=dark_header.exposure_s,
        monitor=std_header.monitor,
        transmission=std_header.transmission,
        monitor_mode=config.monitor_mode,
        policy=compute_policy,
    )
    ai = (
        asset_cache.get_integrator(safe_poni_path)
        if asset_cache is not None
        else pyFAI.load(str(safe_poni_path))
    )
    warnings.extend(
        validate_consistency_fn(
            std_header,
            image_shape=standard.shape,
            integrator=ai,
            label="standard",
        )
    )
    # Background pixels participate in the K calibration and must therefore be
    # bound to the same detector geometry as the standard.  Checking only the
    # standard lets a same-shaped but different-energy/beam-centre blank silently
    # contaminate the calibration curve.
    warnings.extend(
        validate_consistency_fn(
            bg_header,
            image_shape=background.shape,
            integrator=ai,
            label="background",
            reference_header=std_header,
        )
    )
    kwargs: dict[str, Any] = {
        "unit": "q_A^-1",
        "correctSolidAngle": bool(config.correct_solid_angle_for_k),
        "mask": mask_arr,
    }
    if config.polarization_factor is not None:
        kwargs["polarization_factor"] = float(config.polarization_factor)
    standard_res, _ = integrate1d_with_policy(
        ai,
        std_normed,
        int(config.npt),
        requested_method=None,
        policy=compute_policy,
        **kwargs,
    )
    background_res, _ = integrate1d_with_policy(
        ai,
        bg_net,
        int(config.npt),
        requested_method=None,
        policy=compute_policy,
        **kwargs,
    )
    q = np.asarray(standard_res.radial, dtype=np.float64)
    standard_profile = np.asarray(standard_res.intensity, dtype=np.float64)
    background_profile = np.asarray(background_res.intensity, dtype=np.float64)
    i_net_vol = (standard_profile - config.alpha * background_profile) / std_thickness

    q_ref, i_ref = _resolve_standard_reference_data(config.standard_key)

    def _estimate_profile_result(profile_per_cm: np.ndarray) -> Any:
        return estimate_k_fn(
            q_meas=q,
            i_meas_per_cm=profile_per_cm,
            q_ref=q_ref,
            i_ref=i_ref,
            q_window=config.q_window,
            standard_thickness_cm=std_thickness,
        )

    k_result = _estimate_profile_result(i_net_vol)
    uncertainty_contract = _build_standard_uncertainty_contract(
        config,
        k_result=k_result,
        standard_profile=standard_profile,
        background_profile=background_profile,
        standard_transmission=std_header.transmission,
        standard_thickness_cm=std_thickness,
        estimate_k_for_profile=lambda profile: float(
            _estimate_profile_result(profile).k_factor
        ),
    )
    calibration = StandardCalibration(
        k_factor=float(k_result.k_factor),
        k_std=float(k_result.k_std),
        q_min_overlap=float(k_result.q_min_overlap),
        q_max_overlap=float(k_result.q_max_overlap),
        points_used=int(k_result.points_used),
        points_total=int(k_result.points_total),
        standard_thickness_cm=float(std_thickness),
        norm_standard=float(norm_std),
        norm_background=float(norm_bg),
        bg_transmission_used=float(bg_t),
        standard_thickness_source=std_thickness_source,
        warnings=tuple(warnings),
        k_statistical_standard_uncertainty=float(
            k_result.k_statistical_standard_uncertainty
        ),
        k_standard_uncertainty=uncertainty_contract["k_standard_uncertainty"],
        k_expanded_uncertainty=uncertainty_contract["k_expanded_uncertainty"],
        coverage_factor=uncertainty_contract["system_coverage_factor"],
        reference_coverage_factor=uncertainty_contract["reference_coverage_factor"],
        uncertainty_status=uncertainty_contract["status"],
        expanded_uncertainty_status=uncertainty_contract["expanded_status"],
        k_independent_standard_uncertainty=uncertainty_contract[
            "k_independent_standard_uncertainty"
        ],
        k_alpha_relative_sensitivity=uncertainty_contract[
            "k_alpha_relative_sensitivity"
        ],
        k_calibration_background_monitor_relative_sensitivity=uncertainty_contract[
            "k_calibration_background_monitor_relative_sensitivity"
        ],
        uncertainty_components=uncertainty_contract["components"],
        uncertainty_unknown_components=tuple(
            uncertainty_contract["unknown_components"]
        ),
        parallelism_max_relative_deviation=(
            k_result.parallelism_max_relative_deviation
        ),
        parallelism_relative_tolerance=k_result.parallelism_relative_tolerance,
        parallelism_check_passed=k_result.parallelism_check_passed,
        parallelism_qc_method=getattr(k_result, "parallelism_qc_method", None),
        parallelism_tolerance_source=getattr(
            k_result, "parallelism_tolerance_source", None
        ),
        k_statistical_standard_uncertainty_method=getattr(
            k_result, "k_statistical_standard_uncertainty_method", None
        ),
        k_statistical_standard_uncertainty_assumptions=getattr(
            k_result, "k_statistical_standard_uncertainty_assumptions", None
        ),
        k_standard_uncertainty_scope=getattr(
            k_result, "k_standard_uncertainty_scope", None
        ),
        k_standard_uncertainty_assumes_independent_components=getattr(
            k_result, "k_standard_uncertainty_assumes_independent_components", None
        ),
    )
    return calibration, bg_net
