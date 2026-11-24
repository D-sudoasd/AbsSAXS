"""Internal shared 1-D profile grid, variance, and high-q residual helpers.

Shared by :mod:`saxsabs.core.buffer_subtraction` and
:mod:`saxsabs.core.fluorescence_subtraction` to guarantee identical array
validation, duplicate-*q* aggregation, linear-interpolation variance
propagation, and high-*q* diagnostic semantics.
"""

from __future__ import annotations

import numpy as np

from saxsabs.core._validation import is_bool_like


def as_1d_float_array(
    name: str,
    values: np.ndarray | None,
    *,
    require_finite: bool = True,
) -> np.ndarray:
    """Validate and coerce a non-empty 1-D ``float64`` array."""
    if values is None:
        raise ValueError(f"{name} is required")
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if require_finite and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def validate_optional_uncertainty_array(
    name: str,
    values: np.ndarray | None,
    *,
    reference: np.ndarray,
) -> np.ndarray:
    """Validate an optional 1-D uncertainty array aligned to ``reference``.

    Missing uncertainties remain explicit ``NaN``; infinities and negative
    standard uncertainties are rejected.
    """
    arr = (
        as_1d_float_array(name, values, require_finite=False)
        if values is not None
        else np.full_like(reference, np.nan)
    )
    if arr.shape != reference.shape:
        raise ValueError(f"{name} shape mismatch")
    if np.any(np.isinf(arr)):
        raise ValueError(f"{name} contains infinite values")
    if np.any(np.isfinite(arr) & (arr < 0)):
        raise ValueError(f"{name} contains negative values")
    return arr


def square_uncertainty(name: str, values: np.ndarray | float) -> np.ndarray:
    """Square uncertainty values while rejecting floating-point overflow."""
    with np.errstate(over="ignore", invalid="ignore"):
        squared = np.square(values)
    if np.any(np.isinf(squared)):
        raise ValueError(f"{name} uncertainty propagation overflowed")
    return np.asarray(squared, dtype=np.float64)


def validate_q_window(
    window: tuple[float, float] | None,
    *,
    name: str,
    allow_none: bool = True,
) -> tuple[float, float] | None:
    """Validate a ``(q_lo, q_hi)`` window with two finite strictly increasing bounds."""
    if window is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must contain two finite increasing values")
    try:
        raw_lo, raw_hi = window
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two finite increasing values") from exc
    if is_bool_like(raw_lo) or is_bool_like(raw_hi):
        raise ValueError(f"{name} must contain two finite increasing values")
    try:
        q_lo, q_hi = float(raw_lo), float(raw_hi)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two finite increasing values") from exc
    if not np.isfinite(q_lo) or not np.isfinite(q_hi) or q_lo >= q_hi:
        raise ValueError(f"{name} must contain two finite increasing values")
    return (q_lo, q_hi)


def prepare_source_grid(
    q_source: np.ndarray,
    y_source: np.ndarray,
    *,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ascending unique *q* and averaged *y* values for interpolation."""
    order = np.argsort(q_source)
    q_sorted = q_source[order]
    y_sorted = y_source[order]
    uq, inv, counts = np.unique(q_sorted, return_inverse=True, return_counts=True)
    if uq.size < 2:
        raise ValueError(f"{label} q grid must contain at least 2 unique points")
    if uq.size != q_sorted.size:
        y_sum = np.bincount(inv, weights=y_sorted, minlength=uq.size)
        y_sorted = y_sum / counts.astype(np.float64)
        q_sorted = uq
    return q_sorted, y_sorted


def _check_interpolation_bounds(
    q_target: np.ndarray,
    q_src: np.ndarray,
    *,
    label: str,
) -> None:
    tol = max(
        1e-12,
        1e-9 * max(abs(q_src[0]), abs(q_src[-1]), abs(q_target).max(initial=0.0)),
    )
    if np.min(q_target) < q_src[0] - tol or np.max(q_target) > q_src[-1] + tol:
        raise ValueError(
            f"sample q grid extends outside {label} q range "
            f"({q_src[0]:.6g} to {q_src[-1]:.6g})"
        )


def interpolate_on_grid(
    q_target: np.ndarray,
    q_source: np.ndarray,
    y_source: np.ndarray,
    *,
    label: str,
) -> np.ndarray:
    """Linearly interpolate ``(q_source, y_source)`` onto ``q_target`` without extrapolation."""
    q_src, y_src = prepare_source_grid(q_source, y_source, label=label)
    _check_interpolation_bounds(q_target, q_src, label=label)
    return np.interp(q_target, q_src, y_src)


def prepare_variance_grid(
    q_source: np.ndarray,
    sigma_source: np.ndarray,
    *,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted *q* and variance of an averaged source profile.

    Duplicate source points are treated as independent observations of their
    mean.  Any unknown input uncertainty keeps the corresponding mean
    uncertainty unknown rather than silently contributing zero variance.
    """
    order = np.argsort(q_source)
    q_sorted = q_source[order]
    variance_sorted = square_uncertainty(label, sigma_source[order])
    uq, inv, counts = np.unique(q_sorted, return_inverse=True, return_counts=True)
    if uq.size < 2:
        raise ValueError(f"{label} q grid must contain at least 2 unique points")
    if uq.size == q_sorted.size:
        return q_sorted, variance_sorted

    nonfinite_mask = ~np.isfinite(variance_sorted)
    has_nonfinite = (
        np.bincount(inv, weights=nonfinite_mask.astype(np.float64), minlength=uq.size) > 0
    )
    finite_variances = np.where(nonfinite_mask, 0.0, variance_sorted)
    group_sums = np.zeros(uq.size, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        np.add.at(group_sums, inv, finite_variances)
        variance_of_mean = group_sums / np.square(counts.astype(np.float64))
    if np.any(np.isinf(variance_of_mean[~has_nonfinite])):
        raise ValueError(f"{label} uncertainty propagation overflowed")
    variance_of_mean[has_nonfinite] = np.nan
    return uq, variance_of_mean


def interpolate_variance_on_grid(
    q_target: np.ndarray,
    q_source: np.ndarray,
    sigma_source: np.ndarray,
    *,
    label: str,
) -> np.ndarray:
    """Propagate independent endpoint variances through linear interpolation."""
    q_src, variance_src = prepare_variance_grid(q_source, sigma_source, label=label)
    _check_interpolation_bounds(q_target, q_src, label=label)

    upper = np.searchsorted(q_src, q_target, side="right")
    upper = np.clip(upper, 1, q_src.size - 1)
    lower = upper - 1
    span = q_src[upper] - q_src[lower]
    weight_upper = (q_target - q_src[lower]) / span
    weight_upper = np.clip(weight_upper, 0.0, 1.0)
    weight_lower = 1.0 - weight_upper

    out = np.full(q_target.shape, np.nan, dtype=np.float64)
    exact_lower = np.isclose(weight_upper, 0.0, rtol=0.0, atol=1e-14)
    exact_upper = np.isclose(weight_upper, 1.0, rtol=0.0, atol=1e-14)
    between = ~(exact_lower | exact_upper)
    out[exact_lower] = variance_src[lower[exact_lower]]
    out[exact_upper] = variance_src[upper[exact_upper]]
    known = between & np.isfinite(variance_src[lower]) & np.isfinite(variance_src[upper])
    out[known] = (
        np.square(weight_lower[known]) * variance_src[lower[known]]
        + np.square(weight_upper[known]) * variance_src[upper[known]]
    )
    return out


def window_mask(q: np.ndarray, intensity: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Return a boolean mask selecting finite intensities inside ``window``."""
    q_lo, q_hi = window
    return (q >= q_lo) & (q <= q_hi) & np.isfinite(intensity)


def evaluate_high_q_residual(
    q: np.ndarray,
    intensity: np.ndarray,
    window: tuple[float, float],
) -> tuple[float | None, bool | None, int]:
    """Compute ``(residual_mean, check_passed, n_points)`` over a high-*q* window."""
    mask = window_mask(q, intensity, window)
    n_points = int(mask.sum())
    if n_points >= 3:
        residual_mean = float(np.mean(intensity[mask]))
        residual_std = float(np.std(intensity[mask]))
        check_ok = abs(residual_mean) < 3.0 * max(residual_std, 1e-30)
        return residual_mean, check_ok, n_points
    return None, None, n_points
