"""SAXS Porod tail and Kratky scattering invariant Q^2*I(Q) numerical integration.

Provides traceable 1-D and multi-curve batch numerical integration of the
scattering invariant integrand ``q^2 * I(q)`` with explicit integration windows,
units, missing-uncertainty preservation, optional high-q Porod tail analysis,
and size-aware discrete GPU acceleration (CuPy FP64 -> PyOpenCL FP64 -> NumPy).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import threading
from typing import Any
import warnings as _warnings

import numpy as np

from ._profile_math import as_1d_float_array, validate_optional_uncertainty_array, validate_q_window
from .compute import (
    ComputePolicy,
    _NON_FALLBACK_ERRORS,
    _is_explicit_gpu_request,
    _is_oom_error,
    _register_cache_clear_hook,
    compute_vram_batch_size,
    normalize_compute_backend,
    normalize_gpu_device_selector,
    resolve_compute_policy,
)
from .intensity_state import assess_intensity_state, IntensityState


INVARIANT_INTEGRAL_UNIT_ABS = "A^-3 cm^-1"
INVARIANT_INTEGRAL_UNIT_REL = "A^-3 a.u."
POROD_CONSTANT_UNIT_ABS = "A^-4 cm^-1"
POROD_CONSTANT_UNIT_REL = "A^-4 a.u."

# A host-side dot product alone is bandwidth-bound. Only a substantial shared
# tail regression amortizes the device transfers on a full-width batch.
_AUTO_GPU_FIT_ELEMENTS = 1024 * 1024


@dataclass(frozen=True)
class PorodInvariantResult:
    """Traceable result of SAXS scattering invariant and optional Porod analysis."""

    q_window_used: tuple[float, float]
    n_points: int
    q_window_integral: float
    q_window_uncertainty: float | None
    invariant_q_star: float
    invariant_q_star_uncertainty: float | None
    integral_unit: str
    intensity_state: str
    extrapolation_mode: str
    porod_q_window: tuple[float, float] | None = None
    porod_points: int = 0
    porod_constant: float | None = None
    porod_constant_uncertainty: float | None = None
    porod_background: float | None = None
    porod_constant_unit: str | None = None
    high_q_tail_integral: float | None = None
    total_integral: float | None = None
    total_invariant_q_star: float | None = None
    specific_surface_cm_inv: float | None = None
    compute_backend: str = "cpu"
    gpu_active: bool = False
    gpu_device: str | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "q_window_used": list(self.q_window_used),
            "n_points": self.n_points,
            "q_window_integral": self.q_window_integral,
            "q_window_uncertainty": self.q_window_uncertainty,
            "invariant_q_star": self.invariant_q_star,
            "invariant_q_star_uncertainty": self.invariant_q_star_uncertainty,
            "integral_unit": self.integral_unit,
            "intensity_state": self.intensity_state,
            "extrapolation_mode": self.extrapolation_mode,
            "porod_q_window": (
                list(self.porod_q_window) if self.porod_q_window is not None else None
            ),
            "porod_points": self.porod_points,
            "porod_constant": self.porod_constant,
            "porod_constant_uncertainty": self.porod_constant_uncertainty,
            "porod_background": self.porod_background,
            "porod_constant_unit": self.porod_constant_unit,
            "high_q_tail_integral": self.high_q_tail_integral,
            "total_integral": self.total_integral,
            "total_invariant_q_star": self.total_invariant_q_star,
            "specific_surface_cm_inv": self.specific_surface_cm_inv,
            "compute_backend": self.compute_backend,
            "gpu_active": self.gpu_active,
            "gpu_device": self.gpu_device,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class BatchPorodInvariantResult:
    """Vectorized batch invariant & Porod integration across a (B, N_q) SAXS series."""

    q_window_used: tuple[float, float]
    n_curves: int
    n_points: int
    q_window_integrals: np.ndarray
    q_window_uncertainties: np.ndarray
    invariant_q_stars: np.ndarray
    invariant_q_star_uncertainties: np.ndarray
    integral_unit: str
    intensity_state: str
    porod_q_window: tuple[float, float] | None = None
    porod_constants: np.ndarray | None = None
    porod_backgrounds: np.ndarray | None = None
    high_q_tail_integrals: np.ndarray | None = None
    total_integrals: np.ndarray | None = None
    specific_surfaces_cm_inv: np.ndarray | None = None
    compute_backend: str = "cpu"
    gpu_active: bool = False
    gpu_device: str | None = None
    fallback_reason: str | None = None


_OPENCL_INVARIANT_KERNEL_FP64 = """
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void kratky_weighted_batch_fp64(
    __global const double* intensities,
    __global const double* sigmas,
    __global const double* wq2,
    __global double* out_integrals,
    __global double* out_variances,
    const long n_q,
    const int has_sigma
) {
    const long row = get_global_id(0);
    const long base = row * n_q;
    double acc_i = 0.0;
    double acc_v = 0.0;
    int any_nan_s = 0;
    for (long j = 0; j < n_q; ++j) {
        const double w = wq2[j];
        acc_i += w * intensities[base + j];
        if (has_sigma != 0) {
            const double s = sigmas[base + j];
            if (!isfinite(s)) {
                any_nan_s = 1;
            } else {
                const double ws = w * s;
                acc_v += ws * ws;
            }
        }
    }
    out_integrals[row] = acc_i;
    out_variances[row] = (has_sigma != 0 && any_nan_s == 0) ? acc_v : NAN;
}
"""


class _OpenCLPorodExecutor:
    """Thread-safe cached OpenCL FP64 context, queue, and kernel for batch Porod invariants."""

    def __init__(self, target: tuple[int, int]) -> None:
        import pyopencl as cl

        plat = cl.get_platforms()[target[0]]
        dev = plat.get_devices()[target[1]]
        if "cl_khr_fp64" not in str(getattr(dev, "extensions", "") or ""):
            raise RuntimeError("OpenCL device lacks cl_khr_fp64 required for Porod invariant")
        self._cl = cl
        self._ctx = cl.Context([dev])
        self._queue = cl.CommandQueue(self._ctx)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", getattr(cl, "CompilerWarning", Warning))
            self._program = cl.Program(self._ctx, _OPENCL_INVARIANT_KERNEL_FP64).build()
        self._kernel = self._program.kratky_weighted_batch_fp64
        self._lock = threading.RLock()

    def execute(
        self,
        i_win: np.ndarray,
        e_win: np.ndarray | None,
        wq2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        cl = self._cl
        mf = cl.mem_flags
        n_curves, n_q = i_win.shape
        if n_curves == 0 or n_q == 0:
            return (
                np.empty(n_curves, dtype=np.float64),
                np.empty(n_curves, dtype=np.float64),
            )
        i_contig = np.ascontiguousarray(i_win, dtype=np.float64)
        w_contig = np.ascontiguousarray(wq2, dtype=np.float64)
        has_sigma = 1 if e_win is not None else 0
        s_contig = (
            np.ascontiguousarray(e_win, dtype=np.float64)
            if e_win is not None
            else np.zeros((1,), dtype=np.float64)
        )
        out_int = np.empty(n_curves, dtype=np.float64)
        out_var = np.empty(n_curves, dtype=np.float64)
        with self._lock:
            buf_i = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=i_contig)
            buf_s = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=s_contig)
            buf_w = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=w_contig)
            buf_oi = cl.Buffer(self._ctx, mf.WRITE_ONLY, size=out_int.nbytes)
            buf_ov = cl.Buffer(self._ctx, mf.WRITE_ONLY, size=out_var.nbytes)
            self._kernel(
                self._queue,
                (n_curves,),
                None,
                buf_i,
                buf_s,
                buf_w,
                buf_oi,
                buf_ov,
                np.int64(n_q),
                np.int32(has_sigma),
            )
            cl.enqueue_copy(self._queue, out_int, buf_oi, is_blocking=False)
            cl.enqueue_copy(self._queue, out_var, buf_ov, is_blocking=True)
        stds = np.where(np.isfinite(out_var), np.sqrt(np.maximum(out_var, 0.0)), np.nan)
        return out_int, stds


_OPENCL_POROD_CACHE_LOCK = threading.RLock()
_OPENCL_POROD_CACHE_MAX = 16
_OPENCL_POROD_CACHE: dict[tuple[int, int], _OpenCLPorodExecutor] = {}


def _clear_opencl_porod_cache() -> None:
    with _OPENCL_POROD_CACHE_LOCK:
        _OPENCL_POROD_CACHE.clear()


_register_cache_clear_hook(_clear_opencl_porod_cache)


def _get_opencl_porod_executor(target: tuple[int, int]) -> _OpenCLPorodExecutor:
    with _OPENCL_POROD_CACHE_LOCK:
        executor = _OPENCL_POROD_CACHE.get(target)
        if executor is None:
            if len(_OPENCL_POROD_CACHE) >= _OPENCL_POROD_CACHE_MAX:
                _OPENCL_POROD_CACHE.pop(next(iter(_OPENCL_POROD_CACHE)))
            executor = _OpenCLPorodExecutor(target)
            _OPENCL_POROD_CACHE[target] = executor
        return executor


def _resolve_intensity_provenance(
    sample_profile: Mapping[str, object] | None,
    *,
    allow_relative: bool,
) -> tuple[str, str, str]:
    if sample_profile is not None:
        assessment = assess_intensity_state(sample_profile)
        if assessment.state is IntensityState.ABSOLUTE_CM_INV:
            return (
                IntensityState.ABSOLUTE_CM_INV.value,
                INVARIANT_INTEGRAL_UNIT_ABS,
                POROD_CONSTANT_UNIT_ABS,
            )
        if allow_relative:
            return (
                assessment.state.value,
                INVARIANT_INTEGRAL_UNIT_REL,
                POROD_CONSTANT_UNIT_REL,
            )
        raise ValueError(
            "compute_porod_invariant requires absolute_cm^-1 intensity_state "
            "unless allow_relative=True is explicitly specified"
        )
    if allow_relative:
        return ("relative_unverified", INVARIANT_INTEGRAL_UNIT_REL, POROD_CONSTANT_UNIT_REL)
    raise ValueError(
        "sample_profile with explicit absolute_cm^-1 provenance is required "
        "(or pass allow_relative=True for uncalibrated relative curves)"
    )


def _trapezoidal_weights(q: np.ndarray) -> np.ndarray:
    """Composite trapezoidal quadrature weights on a strictly ascending 1-D q grid."""
    if q.size < 2:
        raise ValueError("at least 2 strictly increasing q points are required for integration")
    dq = np.diff(q)
    if np.any(dq <= 0.0):
        raise ValueError("q grid must be strictly increasing after sorting/deduplication")
    weights = np.empty_like(q, dtype=np.float64)
    weights[0] = 0.5 * dq[0]
    weights[-1] = 0.5 * dq[-1]
    if q.size > 2:
        weights[1:-1] = 0.5 * (q[2:] - q[:-2])
    return weights


def _prepare_ascending_q_profile(
    q: np.ndarray,
    intensity: np.ndarray,
    uncertainty: np.ndarray | None,
    *,
    q_window: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_arr = as_1d_float_array("q", q, require_finite=False)
    i_arr = as_1d_float_array("intensity", intensity, require_finite=False)
    if q_arr.shape != i_arr.shape:
        raise ValueError("q and intensity shape mismatch")
    e_arr = validate_optional_uncertainty_array("uncertainty", uncertainty, reference=i_arr)

    on_axis = np.isfinite(q_arr) & (q_arr > 0.0)
    valid = on_axis & np.isfinite(i_arr)
    if np.count_nonzero(valid) < 3:
        raise ValueError("at least 3 finite positive-q points are required")
    # Already sorted finite profiles can go straight to the read-only batch path.
    if valid.all() and np.all(q_arr[1:] > q_arr[:-1]):
        return q_arr, i_arr, e_arr

    q_v = q_arr[valid]
    missing = q_arr[on_axis & ~valid]
    if missing.size:
        window = validate_q_window(q_window, name="q_window", allow_none=True)
        selected = q_v if window is None else q_v[(q_v >= window[0]) & (q_v <= window[1])]
        if selected.size:
            interior = missing[(missing > selected.min()) & (missing < selected.max())]
            # A repeated q with a finite measurement is still observed.
            if interior.size and not np.isin(interior, selected).all():
                raise ValueError(
                    "q_window crosses an internal intensity gap. "
                    "Choose a continuous measured q interval for each integration."
                )
    i_v = i_arr[valid]
    e_v = e_arr[valid]

    order = np.argsort(q_v, kind="mergesort")
    q_v = q_v[order]
    i_v = i_v[order]
    e_v = e_v[order]

    uq, inv, counts = np.unique(q_v, return_inverse=True, return_counts=True)
    if uq.size < 3:
        raise ValueError("at least 3 unique positive-q points are required")
    if uq.size != q_v.size:
        cnt_f = counts.astype(np.float64)
        i_v = np.bincount(inv, weights=i_v, minlength=uq.size) / cnt_f
        nonfinite_e = ~np.isfinite(e_v)
        has_nan = np.bincount(inv, weights=nonfinite_e.astype(np.float64), minlength=uq.size) > 0
        var_clean = np.where(nonfinite_e, 0.0, np.square(e_v))
        var_sum = np.bincount(inv, weights=var_clean, minlength=uq.size)
        e_merged = np.sqrt(var_sum) / cnt_f
        e_merged[has_nan] = np.nan
        q_v = uq
        e_v = e_merged
    return q_v, i_v, e_v


def _porod_abscissa(q4: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Center the shared q⁴ grid on the host to avoid a scalar device readback."""
    mean = float(np.mean(q4))
    dx = q4 - mean
    return mean, dx, float(np.sum(dx * dx))


def _eval_batch_gpu_cupy(
    i_chunk: np.ndarray,
    e_chunk: np.ndarray | None,
    win_slice: slice,
    wq2: np.ndarray,
    *,
    device_index: int,
    porod_slice: slice | None = None,
    q4_porod: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    import cupy as cp

    with cp.cuda.Device(device_index):
        wq2_g = cp.asarray(np.ascontiguousarray(wq2, dtype=np.float64))
        # Share one upload for intersecting windows. Never transfer an unused
        # gap between disjoint windows, or errors outside the integration range.
        lo, hi = win_slice.start, win_slice.stop
        if porod_slice is not None and porod_slice.start <= hi and lo <= porod_slice.stop:
            lo, hi = min(lo, porod_slice.start), max(hi, porod_slice.stop)
        values = cp.asarray(np.ascontiguousarray(i_chunk[:, lo:hi]))
        i_g = values[:, win_slice.start - lo : win_slice.stop - lo]
        results = [i_g @ wq2_g]
        if e_chunk is not None:
            e_g = cp.asarray(np.ascontiguousarray(e_chunk[:, win_slice]))
            missing = cp.any(cp.isnan(e_g), axis=1)
            cp.square(e_g, out=e_g)
            stds_g = cp.sqrt(e_g @ (wq2_g * wq2_g))
            results.append(cp.where(missing, cp.nan, stds_g))

        if porod_slice is not None and q4_porod is not None:
            if lo <= porod_slice.start and porod_slice.stop <= hi:
                ip_g = values[:, porod_slice.start - lo : porod_slice.stop - lo]
            else:
                ip_g = cp.asarray(np.ascontiguousarray(i_chunk[:, porod_slice]))
            x_mean, dx, denom = _porod_abscissa(q4_porod)
            y_g = ip_g * cp.asarray(q4_porod)
            y_mean = cp.mean(y_g, axis=1)
            if denom > 0.0:
                y_g -= y_mean[:, None]
                bg_g = (y_g @ cp.asarray(dx)) / denom
                kp_g = y_mean - bg_g * x_mean
            else:
                bg_g = cp.zeros_like(y_mean)
                kp_g = y_mean
            results.extend((kp_g, bg_g))

        # A single synchronization per chunk, including the optional tail fit.
        rows = iter(cp.asnumpy(cp.stack(results)))
        integrals = next(rows)
        stds = next(rows) if e_chunk is not None else np.full_like(integrals, np.nan)
        return integrals, stds, next(rows, None), next(rows, None)


def _eval_batch_gpu_opencl(
    i_win: np.ndarray,
    e_win: np.ndarray | None,
    wq2: np.ndarray,
    *,
    target: tuple[int, int],
    i_porod: np.ndarray | None = None,
    q4_porod: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    executor = _get_opencl_porod_executor(target)
    out_int, stds = executor.execute(i_win, e_win, wq2)
    kp_out, bg_out = _eval_porod_cpu(i_porod, q4_porod)
    return out_int, stds, kp_out, bg_out


def _eval_porod_cpu(
    i_porod: np.ndarray | None,
    q4_porod: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if i_porod is None or q4_porod is None:
        return None, None
    x_mean, dx, denom = _porod_abscissa(q4_porod)
    # Reuse a cache-sized scratch matrix for the centered regression. A row
    # always stays intact so blocking never changes its q window or weights.
    n_curves, width = i_porod.shape
    block_rows = min(n_curves, max(1, (1024 * 1024) // q4_porod.nbytes))
    scratch = np.empty((block_rows, width), dtype=np.float64)
    means = np.empty(n_curves, dtype=np.float64)
    bg = np.zeros(n_curves, dtype=np.float64)
    for start in range(0, n_curves, block_rows):
        rows = slice(start, min(start + block_rows, n_curves))
        y = scratch[: rows.stop - start]
        np.multiply(i_porod[rows], q4_porod, out=y)
        np.mean(y, axis=1, out=means[rows])
        if denom > 0.0:
            y -= means[rows, None]
            bg[rows] = (y @ dx) / denom
    return (means - bg * x_mean if denom > 0.0 else means), bg


def _eval_batch_cpu(
    i_win: np.ndarray,
    e_win: np.ndarray | None,
    wq2: np.ndarray,
    *,
    i_porod: np.ndarray | None = None,
    q4_porod: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    integrals = i_win @ wq2
    if e_win is not None:
        # Direct contraction propagates NaNs and avoids two full batch temporaries.
        variances = np.einsum("ij,ij,j->i", e_win, e_win, wq2 * wq2)
        stds = np.sqrt(variances)
    else:
        stds = np.full(i_win.shape[0], np.nan, dtype=np.float64)
    kp_out, bg_out = _eval_porod_cpu(i_porod, q4_porod)
    return integrals, stds, kp_out, bg_out


def _automatic_device(compute: str | None, gpu_device: str | None) -> bool:
    return (
        normalize_compute_backend(compute) == "auto"
        and normalize_gpu_device_selector(gpu_device).lower() == "auto"
    )


def compute_porod_invariant_batch(
    q: np.ndarray,
    intensities: np.ndarray,
    uncertainties: np.ndarray | None = None,
    *,
    sample_profile: Mapping[str, object] | None = None,
    allow_relative: bool = False,
    q_window: tuple[float, float] | None = None,
    porod_q_window: tuple[float, float] | None = None,
    include_porod_tail: bool = False,
    compute: str | None = None,
    gpu_device: str | None = None,
    policy: ComputePolicy | None = None,
    min_elements_for_gpu: int | None = None,
) -> BatchPorodInvariantResult:
    """Compute Kratky invariant Q^2*I(Q) integrals and optional Porod fits for a curve batch.

    Auto keeps reductions and sliced host windows on CPU. Large full-width
    batches with a broad Porod fit use FP64 GPU selection and OOM backoff.
    Explicit policies, devices and minimum sizes retain their dispatch semantics.
    """
    if not isinstance(allow_relative, bool):
        raise ValueError("allow_relative must be a bool")
    if not isinstance(include_porod_tail, bool):
        raise ValueError("include_porod_tail must be a bool")
    state_str, unit_str, _ = _resolve_intensity_provenance(
        sample_profile, allow_relative=allow_relative
    )
    q_arr = as_1d_float_array("q", q, require_finite=True)
    if np.any(q_arr <= 0.0) or np.any(np.diff(q_arr) <= 0.0):
        raise ValueError("batch q grid must be finite, strictly positive, and strictly increasing")

    i_mat = np.asarray(intensities, dtype=np.float64)
    if i_mat.ndim == 1:
        i_mat = i_mat[None, :]
    if i_mat.ndim != 2 or i_mat.shape[1] != q_arr.size:
        raise ValueError(f"intensities must have shape (n_curves, {q_arr.size})")
    if i_mat.shape[0] == 0:
        raise ValueError("intensities batch must contain at least one curve")
    if not np.all(np.isfinite(i_mat)):
        raise ValueError("intensities batch contains non-finite values")

    e_mat: np.ndarray | None = None
    if uncertainties is not None:
        e_mat = np.asarray(uncertainties, dtype=np.float64)
        if e_mat.ndim == 1:
            e_mat = e_mat[None, :]
        if e_mat.shape != i_mat.shape:
            raise ValueError("uncertainties shape must match intensities")
        if np.any(np.isinf(e_mat)) or np.any(e_mat < 0.0):
            raise ValueError("uncertainties must be non-negative finite or NaN")

    win = validate_q_window(q_window, name="q_window", allow_none=True)
    porod_win = validate_q_window(porod_q_window, name="porod_q_window", allow_none=True)
    if include_porod_tail and porod_win is None:
        raise ValueError("include_porod_tail=True requires an explicit porod_q_window")

    if win is None:
        w_lo, w_hi = 0, q_arr.size
    else:
        w_lo = int(np.searchsorted(q_arr, win[0], side="left"))
        w_hi = int(np.searchsorted(q_arr, win[1], side="right"))
    if w_hi - w_lo < 3:
        raise ValueError("q_window must contain at least 3 q grid points")
    win_slice = slice(w_lo, w_hi)

    q_win = q_arr[win_slice]
    wq2 = _trapezoidal_weights(q_win) * np.square(q_win)

    porod_slice: slice | None = None
    q4_porod: np.ndarray | None = None
    if porod_win is not None:
        p_lo = int(np.searchsorted(q_arr, porod_win[0], side="left"))
        p_hi = int(np.searchsorted(q_arr, porod_win[1], side="right"))
        if p_hi - p_lo < 3:
            raise ValueError("porod_q_window must contain at least 3 q grid points")
        porod_slice = slice(p_lo, p_hi)
        q4_porod = np.power(q_arr[porod_slice], 4)

    n_curves = i_mat.shape[0]
    n_pts = w_hi - w_lo
    total_elements = n_curves * n_pts
    # Sliced windows require strided packing before transfer. Avoid probing a
    # driver at all when the direct CPU reduction is preferable.
    auto_gpu_work = (
        n_pts == q_arr.size
        and q4_porod is not None
        and 2 * q4_porod.size >= n_pts
        and n_curves * q4_porod.size >= _AUTO_GPU_FIT_ELEMENTS
    )
    prefer_cpu = (
        min_elements_for_gpu is None
        and policy is None
        and not auto_gpu_work
        and _automatic_device(compute, gpu_device)
    )
    eff_policy = policy
    if eff_policy is None and not prefer_cpu:
        eff_policy = resolve_compute_policy(compute, gpu_device=gpu_device)
    cutoff = 1024 if min_elements_for_gpu is None else max(0, int(min_elements_for_gpu))

    backend_used = "cpu"
    gpu_active = False
    device_used: str | None = None
    fallback_reason = "below_porod_gpu_threshold" if prefer_cpu else None
    if (
        eff_policy is not None
        and eff_policy.array_backend in {"cupy", "opencl"}
        and total_elements >= cutoff
    ):
        integrals = np.empty(n_curves, dtype=np.float64)
        stds = np.empty(n_curves, dtype=np.float64)
        kp_arr = np.empty(n_curves, dtype=np.float64) if porod_win is not None else None
        bg_arr = np.empty(n_curves, dtype=np.float64) if porod_win is not None else None
        chunk_size = compute_vram_batch_size(
            q_arr.size,
            bytes_per_element=32,
            max_batch=max(64, min(n_curves, 4096)),
            policy=eff_policy,
        )
        chunk_size = max(1, min(chunk_size, n_curves))
        idx = 0
        gpu_failed = False
        while idx < n_curves:
            end = min(n_curves, idx + chunk_size)
            try:
                if eff_policy.array_backend == "cupy":
                    c_int, c_std, c_kp, c_bg = _eval_batch_gpu_cupy(
                        i_mat[idx:end],
                        e_mat[idx:end] if e_mat is not None else None,
                        win_slice,
                        wq2,
                        device_index=int(eff_policy.array_device_index or 0),
                        porod_slice=porod_slice,
                        q4_porod=q4_porod,
                    )
                    backend_used = "cupy"
                else:
                    assert eff_policy.opencl_target is not None
                    c_int, c_std, c_kp, c_bg = _eval_batch_gpu_opencl(
                        i_mat[idx:end, win_slice],
                        e_mat[idx:end, win_slice] if e_mat is not None else None,
                        wq2,
                        target=eff_policy.opencl_target,
                        i_porod=i_mat[idx:end, porod_slice] if porod_slice is not None else None,
                        q4_porod=q4_porod,
                    )
                    backend_used = "opencl"
                integrals[idx:end] = c_int
                stds[idx:end] = c_std
                if kp_arr is not None and c_kp is not None and bg_arr is not None and c_bg is not None:
                    kp_arr[idx:end] = c_kp
                    bg_arr[idx:end] = c_bg
                gpu_active = True
                device_used = eff_policy.gpu_device_name
                idx = end
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _is_oom_error(exc) and chunk_size > 1:
                    chunk_size = max(1, chunk_size // 2)
                    continue
                if _is_explicit_gpu_request(eff_policy) and not _is_oom_error(exc):
                    raise
                gpu_failed = True
                fallback_reason = (
                    f"Porod invariant {eff_policy.array_backend} error ({exc}); fell back to CPU"
                )
                break

        if gpu_failed:
            backend_used = "cpu"
            gpu_active = False
            device_used = None

    if not gpu_active:
        if fallback_reason is None and eff_policy is not None:
            fallback_reason = eff_policy.fallback_reason
        integrals, stds, kp_arr, bg_arr = _eval_batch_cpu(
            i_mat[:, win_slice],
            e_mat[:, win_slice] if e_mat is not None else None,
            wq2,
            i_porod=i_mat[:, porod_slice] if porod_slice is not None else None,
            q4_porod=q4_porod,
        )

    two_pi_sq = 2.0 * (math.pi**2)
    q_stars = integrals / two_pi_sq
    q_star_stds = stds / two_pi_sq

    tail_integrals: np.ndarray | None = None
    total_integrals: np.ndarray | None = None
    specific_surfaces: np.ndarray | None = None
    q_max_used = float(q_win[-1])
    if kp_arr is not None:
        tail_integrals = np.where(kp_arr > 0.0, kp_arr / q_max_used, np.nan)
        if include_porod_tail:
            total_integrals = np.where(
                np.isfinite(tail_integrals), integrals + tail_integrals, np.nan
            )
            denom_q = total_integrals
        else:
            total_integrals = integrals.copy()
            denom_q = integrals
        with np.errstate(divide="ignore", invalid="ignore"):
            # S/V = pi * K_P / Q_int in A^-1; 1 A^-1 = 1e8 cm^-1
            sv_a_inv = np.where(
                (kp_arr > 0.0) & (denom_q > 0.0),
                math.pi * kp_arr / denom_q,
                np.nan,
            )
            specific_surfaces = sv_a_inv * 1.0e8

    return BatchPorodInvariantResult(
        q_window_used=(float(q_win[0]), q_max_used),
        n_curves=n_curves,
        n_points=n_pts,
        q_window_integrals=integrals,
        q_window_uncertainties=stds,
        invariant_q_stars=q_stars,
        invariant_q_star_uncertainties=q_star_stds,
        integral_unit=unit_str,
        intensity_state=state_str,
        porod_q_window=porod_win,
        porod_constants=kp_arr,
        porod_backgrounds=bg_arr,
        high_q_tail_integrals=tail_integrals,
        total_integrals=total_integrals,
        specific_surfaces_cm_inv=specific_surfaces,
        compute_backend=backend_used,
        gpu_active=gpu_active,
        gpu_device=device_used,
        fallback_reason=fallback_reason,
    )


def compute_porod_invariant(
    q: np.ndarray,
    intensity: np.ndarray,
    uncertainty: np.ndarray | None = None,
    *,
    sample_profile: Mapping[str, object] | None = None,
    allow_relative: bool = False,
    q_window: tuple[float, float] | None = None,
    porod_q_window: tuple[float, float] | None = None,
    include_porod_tail: bool = False,
    compute: str | None = None,
    gpu_device: str | None = None,
    policy: ComputePolicy | None = None,
    min_points_for_gpu: int | None = None,
) -> PorodInvariantResult:
    """Compute traceable SAXS Kratky invariant integral(q^2 I(q) dq) and optional Porod fit.

    An explicitly missing intensity between measured q values blocks the
    integral across that gap. Each contiguous interval can be selected separately.
    Preserves explicit missingness: if any uncertainty inside ``q_window`` is ``NaN``
    or ``uncertainty=None``, ``q_window_uncertainty`` and ``invariant_q_star_uncertainty``
    are ``None`` rather than an invented zero.
    """
    if not isinstance(allow_relative, bool):
        raise ValueError("allow_relative must be a bool")
    state_str, unit_str, kp_unit_str = _resolve_intensity_provenance(
        sample_profile, allow_relative=allow_relative
    )
    q_clean, i_clean, e_clean = _prepare_ascending_q_profile(q, intensity, uncertainty, q_window=q_window)
    if min_points_for_gpu is None and (
        policy is not None or not _automatic_device(compute, gpu_device)
    ):
        min_points_for_gpu = 256
    batch_res = compute_porod_invariant_batch(
        q_clean,
        i_clean[None, :],
        e_clean[None, :],
        sample_profile=sample_profile,
        allow_relative=allow_relative,
        q_window=q_window,
        porod_q_window=porod_q_window,
        include_porod_tail=include_porod_tail,
        compute=compute,
        gpu_device=gpu_device,
        policy=policy,
        min_elements_for_gpu=min_points_for_gpu,
    )
    q_int = float(batch_res.q_window_integrals[0])
    q_err_raw = float(batch_res.q_window_uncertainties[0])
    q_err = q_err_raw if math.isfinite(q_err_raw) else None
    q_star = float(batch_res.invariant_q_stars[0])
    q_star_err_raw = float(batch_res.invariant_q_star_uncertainties[0])
    q_star_err = q_star_err_raw if math.isfinite(q_star_err_raw) else None

    porod_pts = 0
    kp_val: float | None = None
    kp_err: float | None = None
    bg_val: float | None = None
    kp_unit: str | None = None
    tail_val: float | None = None
    tot_int: float | None = None
    tot_qstar: float | None = None
    sv_val: float | None = None
    extrap_mode = "window_only"

    if porod_q_window is not None and batch_res.porod_constants is not None:
        p_win = validate_q_window(porod_q_window, name="porod_q_window", allow_none=False)
        assert p_win is not None
        p_mask = (q_clean >= p_win[0]) & (q_clean <= p_win[1])
        porod_pts = int(p_mask.sum())
        kp_val = float(batch_res.porod_constants[0])
        assert batch_res.porod_backgrounds is not None
        bg_val = float(batch_res.porod_backgrounds[0])
        kp_unit = kp_unit_str
        e_p = e_clean[p_mask]
        if np.all(np.isfinite(e_p)):
            x = np.power(q_clean[p_mask], 4)
            sy = x * e_p
            x_mean, dx, denom = _porod_abscissa(x)
            n_p = float(x.size)
            if denom > 0.0:
                # OLS linear coefficients c_j for intercept K_P = y_mean - slope * x_mean
                coeffs = (1.0 / n_p) - (x_mean * dx / denom)
                kp_err = float(np.sqrt(np.sum(np.square(coeffs * sy))))
        if batch_res.high_q_tail_integrals is not None:
            raw_tail = float(batch_res.high_q_tail_integrals[0])
            tail_val = raw_tail if math.isfinite(raw_tail) else None
        if include_porod_tail:
            extrap_mode = "porod_high_q"
            if batch_res.total_integrals is not None:
                raw_tot = float(batch_res.total_integrals[0])
                if math.isfinite(raw_tot):
                    tot_int = raw_tot
                    tot_qstar = raw_tot / (2.0 * (math.pi**2))
        if batch_res.specific_surfaces_cm_inv is not None:
            raw_sv = float(batch_res.specific_surfaces_cm_inv[0])
            sv_val = raw_sv if math.isfinite(raw_sv) else None

    return PorodInvariantResult(
        q_window_used=batch_res.q_window_used,
        n_points=batch_res.n_points,
        q_window_integral=q_int,
        q_window_uncertainty=q_err,
        invariant_q_star=q_star,
        invariant_q_star_uncertainty=q_star_err,
        integral_unit=unit_str,
        intensity_state=state_str,
        extrapolation_mode=extrap_mode,
        porod_q_window=batch_res.porod_q_window,
        porod_points=porod_pts,
        porod_constant=kp_val,
        porod_constant_uncertainty=kp_err,
        porod_background=bg_val,
        porod_constant_unit=kp_unit,
        high_q_tail_integral=tail_val,
        total_integral=tot_int,
        total_invariant_q_star=tot_qstar,
        specific_surface_cm_inv=sv_val,
        compute_backend=batch_res.compute_backend,
        gpu_active=batch_res.gpu_active,
        gpu_device=batch_res.gpu_device,
        fallback_reason=batch_res.fallback_reason,
    )


__all__ = [
    "BatchPorodInvariantResult",
    "INVARIANT_INTEGRAL_UNIT_ABS",
    "INVARIANT_INTEGRAL_UNIT_REL",
    "POROD_CONSTANT_UNIT_ABS",
    "POROD_CONSTANT_UNIT_REL",
    "PorodInvariantResult",
    "compute_porod_invariant",
    "compute_porod_invariant_batch",
]
