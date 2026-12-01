"""Shared detector-space reduction primitives for absolute SAXS calibration.

The functions in this module implement the NIST SRM 3600 blank-subtraction
convention for detector frames containing integrated counts.  The electronic
dark is exposure matched before any monitor or transmission normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ._validation import is_bool_like
from .compute import (
    DEFAULT_GPU_PIXEL_THRESHOLD,
    ComputePolicy,
    reduce_detector_frame_gpu,
)
from .normalization import compute_norm_factor


@dataclass(frozen=True)
class NormalizedDetectorFrame:
    """An exposure-matched, normalized detector frame."""

    image: np.ndarray
    normalization_factor: float
    dark_scale: float


@dataclass(frozen=True)
class NetDetectorImage:
    """A NIST-convention sample-minus-blank detector image."""

    image: np.ndarray
    norm_sample: float
    norm_background: float
    dark_scale_sample: float
    dark_scale_background: float
    alpha: float


def _positive_finite(name: str, value: float) -> float:
    if is_bool_like(value):
        raise ValueError(f"{name} must be a real number, not bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number") from exc
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be finite and > 0")
    return out


def validate_blank_transmission(
    transmission: float | None,
    *,
    tolerance: float = 0.02,
) -> float:
    """Require a NIST empty-beam/blank transmission consistent with unity."""
    tol = _positive_finite("blank transmission tolerance", tolerance)
    if transmission is None or is_bool_like(transmission):
        raise ValueError("blank transmission is required and must be close to 1")
    try:
        value = float(transmission)
    except (TypeError, ValueError) as exc:
        raise ValueError("blank transmission must be finite and close to 1") from exc
    if not math.isfinite(value) or value <= 0 or abs(value - 1.0) > tol:
        raise ValueError(
            "blank transmission must be close to 1 under the NIST blank convention "
            f"(got {transmission!r}, tolerance={tol:g})"
        )
    return value


def normalize_detector_frame(
    image: np.ndarray,
    dark: np.ndarray,
    *,
    image_exposure_s: float,
    dark_exposure_s: float,
    monitor: float,
    transmission: float,
    monitor_mode: str,
    compute: str | None = None,
    gpu_device: str | None = None,
    policy: ComputePolicy | None = None,
    gpu_pixel_threshold: int = DEFAULT_GPU_PIXEL_THRESHOLD,
) -> NormalizedDetectorFrame:
    """Exposure-match dark counts and normalize an integrated detector frame."""
    image_arr = np.asarray(image, dtype=np.float64)
    dark_arr = np.asarray(dark, dtype=np.float64)
    if image_arr.shape != dark_arr.shape:
        raise ValueError(f"dark shape mismatch: {dark_arr.shape} vs {image_arr.shape}")
    if image_arr.size == 0:
        raise ValueError("detector image and dark must not be empty")

    image_exp = _positive_finite("image_exposure_s", image_exposure_s)
    dark_exp = _positive_finite("dark_exposure_s", dark_exposure_s)
    norm = compute_norm_factor(image_exp, monitor, transmission, monitor_mode)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("detector normalization factor must be finite and > 0")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        dark_scale = image_exp / dark_exp
    if not math.isfinite(dark_scale):
        raise ValueError("detector dark scale must be finite")

    if image_arr.size >= max(0, int(gpu_pixel_threshold)):
        normalized_image = reduce_detector_frame_gpu(
            image_arr,
            dark_arr,
            dark_scale_sample=dark_scale,
            norm_sample=float(norm),
            compute=compute,
            gpu_device=gpu_device,
            policy=policy,
            min_pixels=gpu_pixel_threshold,
        )
    else:
        if not np.all(np.isfinite(image_arr)):
            raise ValueError("detector image contains non-finite values")
        if not np.all(np.isfinite(dark_arr)):
            raise ValueError("dark image contains non-finite values")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            normalized_image = (image_arr - dark_arr * dark_scale) / norm
        if not np.all(np.isfinite(normalized_image)):
            raise ValueError("normalized detector image contains non-finite values")

    return NormalizedDetectorFrame(
        image=normalized_image,
        normalization_factor=float(norm),
        dark_scale=float(dark_scale),
    )


def build_nist_net_image(
    sample: np.ndarray,
    background: np.ndarray,
    dark: np.ndarray,
    *,
    sample_exposure_s: float,
    background_exposure_s: float,
    dark_exposure_s: float,
    sample_monitor: float,
    background_monitor: float,
    sample_transmission: float,
    monitor_mode: str,
    alpha: float = 1.0,
    compute: str | None = None,
    gpu_device: str | None = None,
    policy: ComputePolicy | None = None,
    gpu_pixel_threshold: int = DEFAULT_GPU_PIXEL_THRESHOLD,
) -> NetDetectorImage:
    """Build ``sample/(I0*T) - alpha*blank/I0`` in detector space.

    The background is the no-sample NIST blank, so it is deliberately
    normalized with transmission equal to one rather than with a separate
    ``T_bg`` value.
    """
    alpha_value = _positive_finite("alpha", alpha)
    sample_arr = np.asarray(sample, dtype=np.float64)
    background_arr = np.asarray(background, dtype=np.float64)
    dark_arr = np.asarray(dark, dtype=np.float64)
    if sample_arr.shape != dark_arr.shape:
        raise ValueError(f"dark shape mismatch: {dark_arr.shape} vs {sample_arr.shape}")
    if background_arr.shape != dark_arr.shape:
        raise ValueError(f"dark shape mismatch: {dark_arr.shape} vs {background_arr.shape}")
    if sample_arr.size == 0:
        raise ValueError("detector image and dark must not be empty")

    if sample_arr.size >= max(0, int(gpu_pixel_threshold)):
        sample_exp = _positive_finite("image_exposure_s", sample_exposure_s)
        bg_exp = _positive_finite("image_exposure_s", background_exposure_s)
        dark_exp = _positive_finite("dark_exposure_s", dark_exposure_s)
        norm_sample = compute_norm_factor(sample_exp, sample_monitor, sample_transmission, monitor_mode)
        norm_bg = compute_norm_factor(bg_exp, background_monitor, 1.0, monitor_mode)
        if not math.isfinite(norm_sample) or norm_sample <= 0:
            raise ValueError("detector normalization factor must be finite and > 0")
        if not math.isfinite(norm_bg) or norm_bg <= 0:
            raise ValueError("detector normalization factor must be finite and > 0")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            dark_scale_s = sample_exp / dark_exp
            dark_scale_bg = bg_exp / dark_exp
        if not math.isfinite(dark_scale_s) or not math.isfinite(dark_scale_bg):
            raise ValueError("detector dark scale must be finite")
        net_image = reduce_detector_frame_gpu(
            sample_arr,
            dark_arr,
            dark_scale_sample=dark_scale_s,
            norm_sample=float(norm_sample),
            background_raw=background_arr,
            dark_scale_background=dark_scale_bg,
            norm_background=float(norm_bg),
            alpha=alpha_value,
            compute=compute,
            gpu_device=gpu_device,
            policy=policy,
            min_pixels=gpu_pixel_threshold,
        )
        return NetDetectorImage(
            image=net_image,
            norm_sample=float(norm_sample),
            norm_background=float(norm_bg),
            dark_scale_sample=float(dark_scale_s),
            dark_scale_background=float(dark_scale_bg),
            alpha=alpha_value,
        )

    sample_frame = normalize_detector_frame(
        sample_arr,
        dark_arr,
        image_exposure_s=sample_exposure_s,
        dark_exposure_s=dark_exposure_s,
        monitor=sample_monitor,
        transmission=sample_transmission,
        monitor_mode=monitor_mode,
        gpu_pixel_threshold=sample_arr.size + 1,
    )
    background_frame = normalize_detector_frame(
        background_arr,
        dark_arr,
        image_exposure_s=background_exposure_s,
        dark_exposure_s=dark_exposure_s,
        monitor=background_monitor,
        transmission=1.0,
        monitor_mode=monitor_mode,
        gpu_pixel_threshold=sample_arr.size + 1,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        net_image = sample_frame.image - alpha_value * background_frame.image
    if not np.all(np.isfinite(net_image)):
        raise ValueError("net detector image contains non-finite values")
    return NetDetectorImage(
        image=net_image,
        norm_sample=sample_frame.normalization_factor,
        norm_background=background_frame.normalization_factor,
        dark_scale_sample=sample_frame.dark_scale,
        dark_scale_background=background_frame.dark_scale,
        alpha=alpha_value,
    )
