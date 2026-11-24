"""Buffer / solvent subtraction for solution SAXS.

Implements the standard BioSAXS subtraction formula with error propagation:

    I_sub(q)  = I_sample(q) − α × I_buffer(q)
    σ_sub²(q) = σ_sample²(q) + α² × σ_buffer²(q)
                + I_buffer²(q) × σ_alpha²

Reference
---------
Jacques, D.A. & Trewhella, J. (2010).  *Protein Science* **19**, 642–657.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from saxsabs.core._profile_math import (
    as_1d_float_array as _as_1d_float_array,
    evaluate_high_q_residual,
    interpolate_on_grid as _interpolate_on_grid,
    interpolate_variance_on_grid as _interpolate_variance_on_grid,
    prepare_source_grid as _prepare_source_grid,
    prepare_variance_grid as _prepare_variance_grid,
    square_uncertainty as _square_uncertainty,
    validate_optional_uncertainty_array,
    validate_q_window,
)
from saxsabs.core._validation import is_bool_like
from saxsabs.core.intensity_state import require_absolute_input_for_buffer_subtraction

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BufferSubtractionResult:
    """Container for buffer-subtracted SAXS data.

    Attributes
    ----------
    q : np.ndarray
        Momentum-transfer values (Å⁻¹).
    i_subtracted : np.ndarray
        Subtracted intensity on the required absolute cm⁻¹ scale.
    err_subtracted : np.ndarray
        Propagated uncertainty.
    alpha : float
        Scaling factor applied to the buffer curve.
    high_q_residual_mean : float | None
        Mean intensity in the high-*q* diagnostic window (should be ≈0), or
        ``None`` when fewer than three points make the diagnostic undefined.
    high_q_check_passed : bool | None
        *True* if |mean| < 3 × σ in the diagnostic window, *False* when it
        fails, or ``None`` when the diagnostic was not performed.
    err_statistical : np.ndarray
        Statistical component, excluding the uncertainty contribution from alpha.
    alpha_uncertainty : float | None
        Standard uncertainty of α, when supplied.
    """

    q: np.ndarray
    i_subtracted: np.ndarray
    err_subtracted: np.ndarray
    alpha: float
    high_q_residual_mean: float | None = None
    high_q_check_passed: bool | None = None
    alpha_uncertainty: float | None = None
    err_statistical: np.ndarray | None = None


def validate_alpha(alpha: float) -> None:
    """Validate α and warn if it is far from 1.0."""
    if is_bool_like(alpha):
        raise ValueError("Buffer scaling factor alpha must be finite and > 0")
    try:
        alpha_val = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("Buffer scaling factor alpha must be finite and > 0") from exc
    if not np.isfinite(alpha_val) or alpha_val <= 0:
        raise ValueError("Buffer scaling factor alpha must be finite and > 0")
    if alpha_val < 0.8 or alpha_val > 1.2:
        logger.warning(
            "Buffer scaling factor α = %.4f is far from 1.0; "
            "this usually indicates an experimental problem "
            "(e.g. capillary mismatch, concentration error).",
            alpha_val,
        )


def subtract_buffer(
    q_sample: np.ndarray,
    i_sample: np.ndarray,
    err_sample: np.ndarray | None,
    q_buffer: np.ndarray,
    i_buffer: np.ndarray,
    err_buffer: np.ndarray | None,
    alpha: float = 1.0,
    high_q_diag: tuple[float, float] = (0.15, 0.25),
    *,
    alpha_uncertainty: float | None = None,
    sample_profile: Mapping[str, object] | None = None,
    buffer_profile: Mapping[str, object] | None = None,
) -> BufferSubtractionResult:
    """Subtract a buffer/solvent curve from a sample curve.

    If the buffer is on a different *q*-grid it is linearly interpolated onto
    the sample grid.

    Parameters
    ----------
    q_sample, i_sample, err_sample
        Sample scattering profile.  Missing errors remain unknown (NaN).
    q_buffer, i_buffer, err_buffer
        Buffer scattering profile.
    alpha : float
        Scaling factor for the buffer (default 1.0).
    alpha_uncertainty : float | None
        Standard uncertainty of α.  ``None`` means unknown and therefore
        keeps the combined uncertainty unknown.  Pass ``0.0`` only when α is
        explicitly treated as exact.
    high_q_diag : tuple[float, float]
        *q* window for the high-*q* residual check.
    sample_profile, buffer_profile
        Intensity-state provenance for each curve.  Both are required; unlabeled
        arrays are refused.

    Returns
    -------
    BufferSubtractionResult
    """
    if sample_profile is None or buffer_profile is None:
        raise ValueError(
            "subtract_buffer requires sample_profile and buffer_profile with "
            "explicit absolute_cm^-1 intensity_state and a cm^-1 intensity_unit"
        )
    require_absolute_input_for_buffer_subtraction(
        sample_profile, profile_name="sample"
    )
    require_absolute_input_for_buffer_subtraction(
        buffer_profile, profile_name="buffer"
    )
    validate_alpha(alpha)
    alpha = float(alpha)
    diag_window = validate_q_window(high_q_diag, name="high_q_diag", allow_none=False)
    assert diag_window is not None

    if alpha_uncertainty is not None:
        if is_bool_like(alpha_uncertainty):
            raise ValueError("alpha_uncertainty must be finite and >= 0")
        alpha_uncertainty = float(alpha_uncertainty)
        if not np.isfinite(alpha_uncertainty) or alpha_uncertainty < 0:
            raise ValueError("alpha_uncertainty must be finite and >= 0")

    q_s = _as_1d_float_array("q_sample", q_sample)
    i_s = _as_1d_float_array("i_sample", i_sample)
    if q_s.shape != i_s.shape:
        raise ValueError("q_sample and i_sample shape mismatch")
    e_s = validate_optional_uncertainty_array("err_sample", err_sample, reference=i_s)

    q_b = _as_1d_float_array("q_buffer", q_buffer)
    i_b = _as_1d_float_array("i_buffer", i_buffer)
    if q_b.shape != i_b.shape:
        raise ValueError("q_buffer and i_buffer shape mismatch")
    e_b = validate_optional_uncertainty_array("err_buffer", err_buffer, reference=i_b)

    # Interpolate buffer onto sample q-grid if grids differ
    if q_s.shape != q_b.shape or not np.allclose(q_s, q_b, rtol=0.0, atol=1e-8):
        i_b = _interpolate_on_grid(q_s, q_b, i_b, label="buffer")
        buffer_variance = _interpolate_variance_on_grid(
            q_s, q_b, e_b, label="buffer uncertainty"
        )
    else:
        buffer_variance = _square_uncertainty("err_buffer", e_b)

    # Subtraction
    with np.errstate(over="ignore", invalid="ignore"):
        i_sub = i_s - alpha * i_b
    if not np.all(np.isfinite(i_sub)):
        raise ValueError("buffer subtraction produced non-finite intensity")

    # Unknown input errors intentionally yield NaN, never an optimistic partial budget.
    with np.errstate(over="ignore", invalid="ignore"):
        alpha_squared = np.square(alpha)
    if np.isinf(alpha_squared):
        raise ValueError("buffer uncertainty propagation overflowed")
    variance_sample = _square_uncertainty("err_sample", e_s)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled_buffer_variance = alpha_squared * buffer_variance
    if np.any(np.isinf(scaled_buffer_variance)):
        raise ValueError("buffer uncertainty propagation overflowed")
    with np.errstate(over="ignore", invalid="ignore"):
        variance_statistical = variance_sample + scaled_buffer_variance
    if np.any(np.isinf(variance_statistical)):
        raise ValueError("buffer uncertainty propagation overflowed")
    err_statistical = np.sqrt(variance_statistical)
    variance_sub = variance_statistical.copy()
    if alpha_uncertainty is None:
        variance_sub = variance_sub + np.full_like(i_b, np.nan)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            alpha_term = i_b * alpha_uncertainty
        alpha_variance = _square_uncertainty("alpha", alpha_term)
        with np.errstate(over="ignore", invalid="ignore"):
            variance_sub = variance_sub + alpha_variance
        if np.any(np.isinf(variance_sub)):
            raise ValueError("buffer uncertainty propagation overflowed")
    err_sub = np.sqrt(variance_sub)

    residual_mean, check_ok, _ = evaluate_high_q_residual(q_s, i_sub, diag_window)

    return BufferSubtractionResult(
        q=q_s,
        i_subtracted=i_sub,
        err_subtracted=err_sub,
        alpha=alpha,
        high_q_residual_mean=residual_mean,
        high_q_check_passed=check_ok,
        alpha_uncertainty=alpha_uncertainty,
        err_statistical=err_statistical,
    )


__all__ = [
    "BufferSubtractionResult",
    "subtract_buffer",
    "validate_alpha",
    "_as_1d_float_array",
    "_interpolate_on_grid",
    "_interpolate_variance_on_grid",
    "_prepare_source_grid",
    "_prepare_variance_grid",
    "_square_uncertainty",
]
