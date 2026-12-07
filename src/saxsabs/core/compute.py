"""Hardware detection, discrete-GPU selection, OpenCL/CUDA acceleration, and worker policy.

This module implements the unified compute backend contract for AbsSAXS:

- Environment variables:
  - ``SAXS_COMPUTE_BACKEND``: ``auto`` (default), ``gpu``, ``cuda``, ``opencl``, ``cpu``
  - ``SAXS_GPU_DEVICE``: ``auto`` (default), ``<platform>:<device>``, ``<cuda_idx>``, or name substring
  - ``SAXS_WORKERS``: ``auto`` (default) or positive integer
- Strict discrete-GPU priority: discrete NVIDIA GPUs (RTX/GTX/GeForce/Quadro/Tesla/NVIDIA)
  always rank above integrated GPUs (e.g., AMD ``gfx1036`` / Radeon(TM) Graphics / Intel UHD/Iris),
  preventing shared-host-RAM iGPUs from hijacking compute workloads.
- Dynamic hardware sizing & forward compatibility: worker concurrency and memory safeguards are
  derived strictly from queried physical CPU cores, host RAM, and discrete GPU memory without
  hardcoded GPU SKU assumptions. Probes ``cupy`` -> ``torch.cuda`` (with fast CPU-wheel detection
  and live kernel smoke testing for ``sm_120``/Blackwell and newer architectures) -> ``pyopencl``
  (NVIDIA driver JIT) -> ``numpy`` CPU.
- Zero eager optional dependencies: importing this module only imports the Python standard library
  and ``numpy``. All optional libraries (``pyopencl``, ``cupy``, ``torch``, ``pyFAI``, ``psutil``)
  are loaded lazily inside probe and execution routines.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import importlib.util
import math
import os
from pathlib import Path
import platform
import re
import sys
import threading
import time
from typing import Any, Iterator
import warnings as _warnings
import weakref

import numpy as np

ENV_COMPUTE_BACKEND = "SAXS_COMPUTE_BACKEND"
ENV_GPU_DEVICE = "SAXS_GPU_DEVICE"
ENV_WORKERS = "SAXS_WORKERS"

VALID_COMPUTE_BACKENDS = ("auto", "gpu", "cuda", "opencl", "cpu")
DEFAULT_GPU_PIXEL_THRESHOLD = 65_536  # 256 x 256 pixels; tiny synthetic arrays stay on CPU
MAX_WORKERS_LIMIT = 32

_DISCRETE_NVIDIA_TOKENS = (
    "nvidia",
    "geforce",
    "rtx",
    "gtx",
    "quadro",
    "tesla",
    "titan",
    "blackwell",
    "l40",
    "a100",
    "h100",
    "h200",
    "b100",
    "b200",
)
_DISCRETE_OTHER_TOKENS = (
    "radeon rx",
    "radeon pro",
    "instinct",
    "firepro",
    "intel arc",
    "arc a",
    "arc b",
)
_INTEGRATED_GPU_PATTERNS = (
    r"\bgfx1036\b",
    r"\bgfx1035\b",
    r"\bgfx1103\b",
    r"\bgfx90c\b",
    r"\bgfx902\b",
    r"\bradeon\(tm\)\s+graphics\b",
    r"\bamd\s+radeon\s+graphics\b",
    r"\bintel\(r\)\s+(?:uhd|hd|iris)\b",
    r"\bintel\s+(?:uhd|hd|iris)\b",
    r"\buhd\s+graphics\b",
    r"\biris\s+(?:xe|plus|pro)\b",
    r"\bmicrosoft\s+basic\s+render\b",
    r"\bllvmpipe\b",
    r"\bsoftpipe\b",
    r"\bapple\s+m\d",
)
_INTEGRATED_GPU_RE = re.compile("|".join(_INTEGRATED_GPU_PATTERNS), re.IGNORECASE)

_RTX_GEN_RE = re.compile(r"\brtx\s*(\d{2})\d{2}\b", re.IGNORECASE)
_GTX_GEN_RE = re.compile(r"\bgtx\s*(\d{2})\d{2}\b", re.IGNORECASE)


@dataclass(frozen=True)
class GPUDeviceInfo:
    """Normalized metadata and priority score for one detected GPU device."""

    backend: str
    device_id: str
    name: str
    vendor: str
    platform_name: str
    platform_index: int | None = None
    device_index: int = 0
    is_discrete: bool = False
    is_integrated: bool = False
    compute_units: int = 0
    memory_mb: int = 0
    fp64_supported: bool = False
    cuda_compute_capability: tuple[int, int] | None = None
    driver_version: str | None = None
    rank_score: int = 0
    blackwell_sm120_ready: bool | None = None
    smoke_test_passed: bool = True
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "device_id": self.device_id,
            "name": self.name,
            "vendor": self.vendor,
            "platform_name": self.platform_name,
            "platform_index": self.platform_index,
            "device_index": self.device_index,
            "is_discrete": self.is_discrete,
            "is_integrated": self.is_integrated,
            "compute_units": self.compute_units,
            "memory_mb": self.memory_mb,
            "fp64_supported": self.fp64_supported,
            "cuda_compute_capability": (
                list(self.cuda_compute_capability)
                if self.cuda_compute_capability is not None
                else None
            ),
            "driver_version": self.driver_version,
            "rank_score": self.rank_score,
            "blackwell_sm120_ready": self.blackwell_sm120_ready,
            "smoke_test_passed": self.smoke_test_passed,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ComputeCapabilities:
    """Cached host CPU and GPU backend inventory."""

    cpu_physical_cores: int
    cpu_logical_cores: int
    cpu_model: str
    os_name: str
    opencl_available: bool
    opencl_version: str | None
    opencl_devices: tuple[GPUDeviceInfo, ...]
    cupy_available: bool
    cupy_version: str | None
    cupy_devices: tuple[GPUDeviceInfo, ...]
    torch_cuda_available: bool
    torch_version: str | None
    torch_cuda_version: str | None
    torch_devices: tuple[GPUDeviceInfo, ...]
    pyfai_available: bool
    pyfai_version: str | None
    pyfai_opencl_available: bool
    recommended_gpu: GPUDeviceInfo | None
    recommended_opencl_device: GPUDeviceInfo | None
    recommended_array_device: GPUDeviceInfo | None
    blackwell_sm120_status: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    host_memory_mb: int | None = None

    def all_gpu_devices(self) -> tuple[GPUDeviceInfo, ...]:
        return (*self.cupy_devices, *self.torch_devices, *self.opencl_devices)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu": {
                "physical_cores": self.cpu_physical_cores,
                "logical_cores": self.cpu_logical_cores,
                "model": self.cpu_model,
                "os": self.os_name,
                "memory_mb": self.host_memory_mb,
            },
            "host_memory_mb": self.host_memory_mb,
            "backends": {
                "opencl": {
                    "available": self.opencl_available,
                    "version": self.opencl_version,
                    "devices": [dev.to_dict() for dev in self.opencl_devices],
                },
                "cupy": {
                    "available": self.cupy_available,
                    "version": self.cupy_version,
                    "devices": [dev.to_dict() for dev in self.cupy_devices],
                },
                "torch_cuda": {
                    "available": self.torch_cuda_available,
                    "version": self.torch_version,
                    "cuda_version": self.torch_cuda_version,
                    "devices": [dev.to_dict() for dev in self.torch_devices],
                },
                "pyfai": {
                    "available": self.pyfai_available,
                    "version": self.pyfai_version,
                    "opencl_available": self.pyfai_opencl_available,
                },
            },
            "recommended_gpu": self.recommended_gpu.to_dict() if self.recommended_gpu else None,
            "recommended_opencl_device": (
                self.recommended_opencl_device.to_dict()
                if self.recommended_opencl_device
                else None
            ),
            "recommended_array_device": (
                self.recommended_array_device.to_dict()
                if self.recommended_array_device
                else None
            ),
            "blackwell_sm120_status": dict(self.blackwell_sm120_status),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ComputePolicy:
    """Resolved execution policy for pyFAI azimuthal integration and 2D array reduction."""

    requested_backend: str
    requested_device: str
    effective_backend: str
    pyfai_backend: str
    array_backend: str
    gpu_active: bool
    opencl_target: tuple[int, int] | None
    gpu_device_name: str | None
    gpu_device_id: str | None
    array_device_index: int | None
    fallback_reason: str | None
    capabilities: ComputeCapabilities

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_backend": self.requested_backend,
            "requested_device": self.requested_device,
            "effective_backend": self.effective_backend,
            "pyfai_backend": self.pyfai_backend,
            "array_backend": self.array_backend,
            "gpu_active": self.gpu_active,
            "opencl_target": list(self.opencl_target) if self.opencl_target is not None else None,
            "gpu_device_name": self.gpu_device_name,
            "gpu_device_id": self.gpu_device_id,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class PyFAIMethodResolution:
    """Resolved pyFAI integration method along with CPU fallback and provenance details."""

    method: Any
    fallback_method: Any
    backend: str
    gpu_active: bool
    opencl_device: tuple[int, int] | None = None
    device_name: str | None = None
    split: str = "bbox"
    method_kwargs: dict[str, Any] = field(default_factory=dict)
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": str(self.method),
            "fallback_method": str(self.fallback_method),
            "backend": self.backend,
            "gpu_active": self.gpu_active,
            "opencl_device": (
                list(self.opencl_device) if self.opencl_device is not None else None
            ),
            "device_name": self.device_name,
            "split": self.split,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class ArrayExecutionDetails:
    """Actual runtime execution provenance for one 2D detector array call."""

    backend: str
    gpu_active: bool
    device_name: str | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "gpu_active": self.gpu_active,
            "device_name": self.device_name,
            "fallback_reason": self.fallback_reason,
        }


_GPU_EXECUTION_BACKENDS = frozenset({"opencl", "cupy", "torch"})


def summarize_batch_compute(
    executed_backends: Sequence[str | None],
    *,
    gpu_devices: Sequence[str | None] = (),
    skipped_count: int = 0,
    policy: ComputePolicy | None = None,
    policy_backend: str | None = None,
    fallback_reasons: Sequence[str | None] = (),
    cpu_only_reason: str | None = None,
) -> dict[str, Any]:
    """Aggregate honest per-item actual compute execution into a batch summary.

    Guarantees:
    - Never claims a GPU backend when every processed frame executed on CPU.
    - Never claims a GPU backend when all frames were skipped (``"skipped"``)
      or when zero frames executed compute (``"none"``).
    - Records ``gpu_device=None`` whenever ``gpu_frames == 0``.
    """
    reasons: list[str] = []
    for reason in fallback_reasons:
        if reason:
            text = str(reason).strip()
            if text and text not in reasons:
                reasons.append(text)

    eff_policy_backend = (
        policy_backend
        if policy_backend is not None
        else (policy.effective_backend if policy is not None else None)
    )

    if cpu_only_reason:
        if cpu_only_reason not in reasons:
            reasons.append(cpu_only_reason)
        cpu_count = sum(
            1 for b in executed_backends if b is not None and str(b).strip().lower() != "skipped"
        )
        return {
            "compute_backend": "cpu",
            "gpu_device": None,
            "policy_backend": "cpu",
            "gpu_frames": 0,
            "cpu_frames": cpu_count,
            "skipped_frames": int(skipped_count),
            "fallback_reasons": tuple(reasons),
            "fallback_reason": reasons[0] if reasons else None,
        }

    gpu_backends_seen: list[str] = []
    cpu_frames = 0
    for raw_backend in executed_backends:
        if raw_backend is None:
            continue
        tok = str(raw_backend).strip().lower()
        if not tok or tok == "skipped":
            continue
        if tok == "custom":
            tok = "cpu"
        if tok in _GPU_EXECUTION_BACKENDS:
            gpu_backends_seen.append(tok)
        else:
            cpu_frames += 1

    gpu_frames = len(gpu_backends_seen)
    first_gpu_device = next((str(dev) for dev in gpu_devices if dev), None)
    if first_gpu_device is None and gpu_frames > 0 and policy is not None and policy.gpu_active:
        first_gpu_device = policy.gpu_device_name

    if gpu_frames == 0 and cpu_frames == 0:
        actual_backend = "skipped" if int(skipped_count) > 0 else "none"
        actual_device: str | None = None
    elif gpu_frames > 0 and cpu_frames == 0:
        unique_gpu = list(dict.fromkeys(gpu_backends_seen))
        actual_backend = unique_gpu[0] if len(unique_gpu) == 1 else "mixed_gpu"
        actual_device = first_gpu_device
    elif gpu_frames > 0 and cpu_frames > 0:
        actual_backend = "mixed"
        actual_device = first_gpu_device
    else:
        actual_backend = "cpu"
        actual_device = None
        if policy is not None and policy.fallback_reason:
            p_reason = str(policy.fallback_reason).strip()
            if p_reason and p_reason not in reasons:
                reasons.append(p_reason)

    return {
        "compute_backend": actual_backend,
        "gpu_device": actual_device,
        "policy_backend": eff_policy_backend,
        "gpu_frames": gpu_frames,
        "cpu_frames": cpu_frames,
        "skipped_frames": int(skipped_count),
        "fallback_reasons": tuple(reasons),
        "fallback_reason": reasons[0] if reasons else None,
    }


# ---------------------------------------------------------------------------
# Classification and discrete-over-integrated GPU ranking
# ---------------------------------------------------------------------------


def classify_gpu_device(
    name: str,
    vendor: str = "",
    platform_name: str = "",
    *,
    compute_units: int = 0,
    host_unified_memory: bool | None = None,
    vendor_id: int | None = None,
) -> tuple[bool, bool]:
    """Return ``(is_discrete, is_integrated)`` for a GPU device description.

    Discrete NVIDIA GPUs (RTX/GTX/GeForce/Quadro/Tesla/NVIDIA or PCI vendor 0x10DE)
    are always classified as discrete; AMD/Intel APUs and integrated graphics (such as
    Ryzen ``gfx1036``, ``Radeon(TM) Graphics``, and ``Intel UHD/Iris``) are classified
    as integrated.
    """
    combined = f"{name} {vendor} {platform_name}".lower()
    name_low = str(name or "").lower()

    if _INTEGRATED_GPU_RE.search(name_low) or _INTEGRATED_GPU_RE.search(combined):
        return False, True

    if vendor_id == 0x10DE or any(tok in combined for tok in _DISCRETE_NVIDIA_TOKENS):
        if "tegra" in combined or "orin" in combined:
            return False, True
        return True, False

    if any(tok in combined for tok in _DISCRETE_OTHER_TOKENS):
        if compute_units > 0 and compute_units <= 2:
            return False, True
        return True, False

    # AMD APUs often appear under "AMD Accelerated Parallel Processing" as "gfxXXXX"
    # with 1-2 compute units and shared host memory.
    if ("amd" in combined or "advanced micro devices" in combined or "radeon" in combined) and (
        re.search(r"\bgfx\d+", name_low) or (compute_units > 0 and compute_units <= 2)
    ):
        if compute_units <= 4 or host_unified_memory is True:
            return False, True

    if host_unified_memory is True:
        return False, True

    if "intel" in combined and "arc" not in combined:
        return False, True

    if compute_units >= 4:
        return True, False
    return False, True


def score_gpu_device(
    *,
    name: str,
    vendor: str = "",
    platform_name: str = "",
    is_discrete: bool,
    is_integrated: bool,
    compute_units: int = 0,
    memory_mb: int = 0,
    fp64_supported: bool = False,
    cuda_compute_capability: tuple[int, int] | None = None,
    smoke_test_passed: bool = True,
) -> int:
    """Compute a deterministic priority score strictly preferring discrete NVIDIA GPUs.

    Integrated GPUs never receive a memory bonus from shared host RAM, preventing
    36 GB shared-RAM APUs (such as Ryzen ``gfx1036``) from outranking 8-16 GB
    discrete GPUs (such as GTX 1070 or RTX 5060 Ti).
    """
    if not smoke_test_passed:
        return -10_000_000

    combined = f"{name} {vendor} {platform_name}".lower()
    is_nvidia = any(tok in combined for tok in _DISCRETE_NVIDIA_TOKENS)

    if is_discrete and not is_integrated:
        score = 1_000_000 if is_nvidia else 500_000
        if cuda_compute_capability is not None:
            major, minor = cuda_compute_capability
            score += (major * 10 + minor) * 1_000
        else:
            rtx_match = _RTX_GEN_RE.search(name)
            gtx_match = _GTX_GEN_RE.search(name)
            if rtx_match:
                score += int(rtx_match.group(1)) * 1_000
            elif gtx_match:
                score += int(gtx_match.group(1)) * 500
            elif "blackwell" in combined or "b200" in combined or "b100" in combined:
                score += 120_000
        score += min(max(int(compute_units), 0), 512) * 200
        score += min(max(int(memory_mb), 0), 131_072) // 4
        if fp64_supported:
            score += 5_000
        return score

    if is_integrated:
        score = 10_000
        score += min(max(int(compute_units), 0), 64) * 100
        if fp64_supported:
            score += 500
        return score

    return min(max(int(compute_units), 0), 64) * 50


def rank_gpu_devices(devices: tuple[GPUDeviceInfo, ...] | list[GPUDeviceInfo]) -> list[GPUDeviceInfo]:
    """Return devices sorted from highest priority to lowest priority."""
    return sorted(
        devices,
        key=lambda d: (
            d.smoke_test_passed,
            d.rank_score,
            d.is_discrete and not d.is_integrated,
            d.compute_units,
            d.fp64_supported,
            d.memory_mb if d.is_discrete else 0,
            -(d.platform_index if d.platform_index is not None else 999),
            -d.device_index,
        ),
        reverse=True,
    )


def _make_gpu_device_info(
    *,
    backend: str,
    device_id: str,
    name: str,
    vendor: str,
    platform_name: str,
    platform_index: int | None = None,
    device_index: int = 0,
    compute_units: int = 0,
    memory_mb: int = 0,
    fp64_supported: bool = False,
    cuda_compute_capability: tuple[int, int] | None = None,
    driver_version: str | None = None,
    host_unified_memory: bool | None = None,
    vendor_id: int | None = None,
    blackwell_sm120_ready: bool | None = None,
    smoke_test_passed: bool = True,
    notes: tuple[str, ...] = (),
) -> GPUDeviceInfo:
    is_discrete, is_integrated = classify_gpu_device(
        name,
        vendor,
        platform_name,
        compute_units=compute_units,
        host_unified_memory=host_unified_memory,
        vendor_id=vendor_id,
    )
    score = score_gpu_device(
        name=name,
        vendor=vendor,
        platform_name=platform_name,
        is_discrete=is_discrete,
        is_integrated=is_integrated,
        compute_units=compute_units,
        memory_mb=memory_mb,
        fp64_supported=fp64_supported,
        cuda_compute_capability=cuda_compute_capability,
        smoke_test_passed=smoke_test_passed,
    )
    return GPUDeviceInfo(
        backend=backend,
        device_id=device_id,
        name=name,
        vendor=vendor,
        platform_name=platform_name,
        platform_index=platform_index,
        device_index=device_index,
        is_discrete=is_discrete,
        is_integrated=is_integrated,
        compute_units=compute_units,
        memory_mb=memory_mb,
        fp64_supported=fp64_supported,
        cuda_compute_capability=cuda_compute_capability,
        driver_version=driver_version,
        rank_score=score,
        blackwell_sm120_ready=blackwell_sm120_ready,
        smoke_test_passed=smoke_test_passed,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Hardware & backend probing (cached, thread-safe, zero eager imports)
# ---------------------------------------------------------------------------

_CACHE_LOCK = threading.RLock()
_CAPABILITIES_CACHE: ComputeCapabilities | None = None
_CPU_CAPS_CACHE: ComputeCapabilities | None = None
_PYFAI_METHOD_CACHE_MAX = 64
_PYFAI_METHOD_CACHE: dict[tuple[int, str, tuple[int, int]], Any] = {}
_PYFAI_AI_LOCK_GUARD = threading.Lock()
_PYFAI_AI_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_PYFAI_AI_FALLBACK_LOCK = threading.RLock()
_CACHE_CLEAR_HOOKS: list[Callable[[], None]] = []

_NON_FALLBACK_ERRORS = (ValueError, TypeError, KeyError, IndexError, FileNotFoundError)


def _is_explicit_gpu_request(policy: ComputePolicy) -> bool:
    """Return True when the caller explicitly requested GPU/backend or a non-auto device."""
    return (
        policy.requested_backend in {"gpu", "cuda", "opencl"}
        or policy.requested_device.strip().lower() != "auto"
    )


def _is_oom_error(exc: BaseException) -> bool:
    """Return True if ``exc`` indicates a GPU or host out-of-memory condition."""
    if isinstance(exc, MemoryError):
        return True
    err_name = type(exc).__name__.lower()
    if "memory" in err_name or "outofmemory" in err_name:
        return True
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "outofmemory" in msg
        or "mem_object_allocation_failure" in msg
        or "out_of_host_memory" in msg
        or "cudaerrormemoryallocation" in msg
        or bool(re.search(r"\boom\b", msg))
    )


def _register_cache_clear_hook(hook: Callable[[], None]) -> None:
    """Register an internal callback invoked by :func:`clear_compute_cache`."""
    with _CACHE_LOCK:
        if hook not in _CACHE_CLEAR_HOOKS:
            _CACHE_CLEAR_HOOKS.append(hook)


def _get_pyfai_integrator_lock(ai: Any) -> threading.RLock:
    """Return a per-integrator re-entrant lock serializing pyFAI OpenCL/CSR state."""
    with _PYFAI_AI_LOCK_GUARD:
        try:
            lock = _PYFAI_AI_LOCKS.get(ai)
            if lock is None:
                lock = threading.RLock()
                _PYFAI_AI_LOCKS[ai] = lock
            return lock
        except TypeError:
            return _PYFAI_AI_FALLBACK_LOCK


def _coerce_finite_scalar(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite, not bool")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _coerce_positive_scalar(name: str, value: Any) -> float:
    out = _coerce_finite_scalar(name, value)
    if out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0")
    return out


def clear_compute_cache() -> None:
    """Clear cached hardware probe results and OpenCL kernel/context caches."""
    global _CAPABILITIES_CACHE, _CPU_CAPS_CACHE
    with _CACHE_LOCK:
        _CAPABILITIES_CACHE = None
        _CPU_CAPS_CACHE = None
        _PYFAI_METHOD_CACHE.clear()
        hooks = tuple(_CACHE_CLEAR_HOOKS)
    with _OPENCL_CACHE_LOCK:
        _OPENCL_EXECUTOR_CACHE.clear()
    with _CUPY_CACHE_LOCK:
        _CUPY_EXECUTOR_CACHE.clear()
    for hook in hooks:
        hook()


def _detect_host_memory_mb() -> int | None:
    """Return total host physical RAM in MiB via psutil or OS APIs, or ``None`` if unavailable."""
    try:
        import psutil

        total_bytes = int(psutil.virtual_memory().total)
        if total_bytes > 0:
            return total_bytes // (1024 * 1024)
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                if stat.ullTotalPhys > 0:
                    return int(stat.ullTotalPhys) // (1024 * 1024)
        except Exception:
            pass
    else:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                return int(page_size * phys_pages) // (1024 * 1024)
        except Exception:
            pass
    return None


def _detect_cpu_only_capabilities() -> ComputeCapabilities:
    """Return lightweight cached CPU + host RAM capabilities without probing GPU stacks."""
    global _CPU_CAPS_CACHE
    with _CACHE_LOCK:
        if _CAPABILITIES_CACHE is not None:
            return _CAPABILITIES_CACHE
        if _CPU_CAPS_CACHE is not None:
            return _CPU_CAPS_CACHE

    physical, logical, cpu_model = _detect_cpu_info()
    host_mem_mb = _detect_host_memory_mb()
    os_name = f"{platform.system()} {platform.release()}".strip()
    caps = ComputeCapabilities(
        cpu_physical_cores=physical,
        cpu_logical_cores=logical,
        cpu_model=cpu_model,
        os_name=os_name,
        opencl_available=False,
        opencl_version=None,
        opencl_devices=(),
        cupy_available=False,
        cupy_version=None,
        cupy_devices=(),
        torch_cuda_available=False,
        torch_version=None,
        torch_cuda_version=None,
        torch_devices=(),
        pyfai_available=False,
        pyfai_version=None,
        pyfai_opencl_available=False,
        recommended_gpu=None,
        recommended_opencl_device=None,
        recommended_array_device=None,
        blackwell_sm120_status={},
        warnings=(),
        host_memory_mb=host_mem_mb,
    )
    with _CACHE_LOCK:
        _CPU_CAPS_CACHE = caps
    return caps


def _detect_cpu_info() -> tuple[int, int, str]:
    logical = max(1, int(os.cpu_count() or 1))
    physical: int | None = None
    try:
        import psutil

        count = psutil.cpu_count(logical=False)
        if count is not None and int(count) >= 1:
            physical = int(count)
    except Exception:
        physical = None

    if physical is None:
        physical = max(1, logical // 2) if logical >= 2 else logical

    cpu_model = platform.processor() or platform.machine() or "unknown"
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    cpu_model = val.strip()
        except Exception:
            pass
    return physical, logical, cpu_model


def _probe_opencl() -> tuple[bool, str | None, tuple[GPUDeviceInfo, ...], list[str]]:
    warnings: list[str] = []
    try:
        import pyopencl as cl
    except Exception:
        return False, None, (), []

    version = str(getattr(cl, "VERSION_TEXT", getattr(cl, "__version__", "unknown")))
    devices: list[GPUDeviceInfo] = []
    try:
        platforms = cl.get_platforms()
    except Exception as exc:
        warnings.append(f"OpenCL platform query failed: {exc}")
        return False, version, (), warnings

    gpu_bit = int(getattr(cl.device_type, "GPU", 4))
    for p_idx, plat in enumerate(platforms):
        p_name = str(getattr(plat, "name", "") or "").strip()
        try:
            plat_devs = plat.get_devices()
        except Exception as exc:
            warnings.append(f"OpenCL platform {p_idx} ({p_name}) device query failed: {exc}")
            continue
        for d_idx, dev in enumerate(plat_devs):
            dev_type = int(getattr(dev, "type", 0) or 0)
            if not (dev_type & gpu_bit):
                continue
            d_name = str(getattr(dev, "name", "") or "").strip()
            vendor = str(getattr(dev, "vendor", "") or "").strip()
            cus = int(getattr(dev, "max_compute_units", 0) or 0)
            mem_bytes = int(getattr(dev, "global_mem_size", 0) or 0)
            mem_mb = mem_bytes // (1024 * 1024)
            exts = str(getattr(dev, "extensions", "") or "")
            fp64 = "cl_khr_fp64" in exts
            driver = str(getattr(dev, "driver_version", "") or "").strip() or None
            unified: bool | None = None
            try:
                unified = bool(dev.host_unified_memory)
            except Exception:
                unified = None
            vendor_id = int(getattr(dev, "vendor_id", 0) or 0) or None

            # NVIDIA OpenCL compiles PTX/SPIR via driver JIT -> day-1 Blackwell sm_120 ready
            is_nv = vendor_id == 0x10DE or "nvidia" in f"{d_name} {vendor} {p_name}".lower()
            notes = ("driver_jit_ptx_ready",) if is_nv else ()
            devices.append(
                _make_gpu_device_info(
                    backend="opencl",
                    device_id=f"{p_idx}:{d_idx}",
                    name=d_name,
                    vendor=vendor,
                    platform_name=p_name,
                    platform_index=p_idx,
                    device_index=d_idx,
                    compute_units=cus,
                    memory_mb=mem_mb,
                    fp64_supported=fp64,
                    driver_version=driver,
                    host_unified_memory=unified,
                    vendor_id=vendor_id,
                    blackwell_sm120_ready=True if is_nv else None,
                    smoke_test_passed=True,
                    notes=notes,
                )
            )
    ranked = tuple(rank_gpu_devices(devices))
    return bool(ranked), version, ranked, warnings


def _probe_cupy() -> tuple[bool, str | None, tuple[GPUDeviceInfo, ...], list[str], dict[str, Any]]:
    warnings: list[str] = []
    meta: dict[str, Any] = {"installed": False, "cuda_runtime_version": None, "sm120_ready": False}
    if "cupy" not in sys.modules:
        try:
            if importlib.util.find_spec("cupy") is None:
                return False, None, (), warnings, meta
        except Exception:
            pass
    try:
        import cupy as cp
    except Exception:
        return False, None, (), warnings, meta

    version = str(getattr(cp, "__version__", "unknown"))
    meta["installed"] = True
    try:
        rt_ver = int(cp.cuda.runtime.runtimeGetVersion())
        cuda_major = rt_ver // 1000
        cuda_minor = (rt_ver % 1000) // 10
        meta["cuda_runtime_version"] = f"{cuda_major}.{cuda_minor}"
        meta["sm120_ready"] = cuda_major >= 13 or (cuda_major == 12 and cuda_minor >= 8)
    except Exception:
        pass

    devices: list[GPUDeviceInfo] = []
    try:
        count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        warnings.append(f"CuPy CUDA device enumeration failed: {exc}")
        return False, version, (), warnings, meta

    for idx in range(count):
        try:
            props = cp.cuda.runtime.getDeviceProperties(idx)
            raw_name = props.get("name", f"CUDA:{idx}")
            name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            major = int(props.get("major", 0))
            minor = int(props.get("minor", 0))
            cus = int(props.get("multiProcessorCount", 0))
            mem_mb = int(props.get("totalGlobalMem", 0)) // (1024 * 1024)
            smoke_ok = True
            notes: list[str] = []
            try:
                with cp.cuda.Device(idx):
                    probe = cp.asarray([1.0, 2.0], dtype=cp.float64) * 2.0
                    if not np.allclose(cp.asnumpy(probe), [2.0, 4.0]):
                        smoke_ok = False
                        notes.append("smoke_test_value_mismatch")
            except Exception as exc:
                smoke_ok = False
                msg = f"CuPy kernel smoke test failed on cuda:{idx} ({name}): {exc}"
                notes.append(msg)
                warnings.append(msg)
            devices.append(
                _make_gpu_device_info(
                    backend="cupy",
                    device_id=f"cuda:{idx}",
                    name=name,
                    vendor="NVIDIA Corporation",
                    platform_name="NVIDIA CUDA (CuPy)",
                    platform_index=None,
                    device_index=idx,
                    compute_units=cus,
                    memory_mb=mem_mb,
                    fp64_supported=True,
                    cuda_compute_capability=(major, minor),
                    blackwell_sm120_ready=bool(meta["sm120_ready"]),
                    smoke_test_passed=smoke_ok,
                    notes=tuple(notes),
                )
            )
        except Exception as exc:
            warnings.append(f"CuPy probe failed for device {idx}: {exc}")

    ranked = tuple(rank_gpu_devices(devices))
    usable = any(d.smoke_test_passed for d in ranked)
    return usable, version, ranked, warnings, meta


def _peek_torch_static_version() -> tuple[bool, str | None, str | None]:
    """Inspect installed ``torch/version.py`` without loading heavy native DLLs.

    Returns ``(is_installed, torch_version, cuda_version_or_none)``.
    When ``torch`` is a CPU-only wheel (``cuda = None``), avoids a multi-second
    native library load during hardware probing.
    """
    try:
        spec = importlib.util.find_spec("torch")
    except Exception:
        return False, None, None
    if spec is None:
        return False, None, None
    origin = getattr(spec, "origin", None)
    if not origin:
        return True, None, "unknown"
    version_py = Path(origin).parent / "version.py"
    if not version_py.is_file():
        return True, None, "unknown"
    try:
        text = version_py.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True, None, "unknown"
    ver_match = re.search(r"""^__version__\s*=\s*['"]([^'"]+)['"]""", text, re.MULTILINE)
    parsed_ver = ver_match.group(1) if ver_match else None
    cuda_none = re.search(r"""^cuda(?:\s*:\s*[^=]+)?\s*=\s*None\b""", text, re.MULTILINE)
    if cuda_none:
        return True, parsed_ver, None
    cuda_val = re.search(
        r"""^cuda(?:\s*:\s*[^=]+)?\s*=\s*['"]([^'"]+)['"]""",
        text,
        re.MULTILINE,
    )
    if cuda_val:
        return True, parsed_ver, cuda_val.group(1)
    return True, parsed_ver, "unknown"


def _probe_torch_cuda() -> (
    tuple[bool, str | None, str | None, tuple[GPUDeviceInfo, ...], list[str], dict[str, Any]]
):
    warnings: list[str] = []
    meta: dict[str, Any] = {
        "installed": False,
        "cuda_version": None,
        "arch_list": [],
        "sm120_ready": False,
    }
    if "torch" not in sys.modules:
        installed, static_ver, static_cuda = _peek_torch_static_version()
        if not installed:
            return False, None, None, (), warnings, meta
        if static_cuda is None:
            meta["installed"] = True
            return False, static_ver, None, (), warnings, meta
    try:
        import torch
    except Exception:
        return False, None, None, (), warnings, meta

    version = str(getattr(torch, "__version__", "unknown"))
    cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    meta["installed"] = True
    meta["cuda_version"] = str(cuda_ver) if cuda_ver else None

    try:
        arch_list = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, "get_arch_list") else []
    except Exception:
        arch_list = []
    meta["arch_list"] = arch_list
    sm120_in_arch = any("120" in str(a) or "sm_12" in str(a) or "compute_12" in str(a) for a in arch_list)
    meta["sm120_ready"] = bool(sm120_in_arch)

    try:
        if not torch.cuda.is_available():
            return False, version, meta["cuda_version"], (), warnings, meta
        count = int(torch.cuda.device_count())
    except Exception as exc:
        warnings.append(f"PyTorch CUDA availability check failed: {exc}")
        return False, version, meta["cuda_version"], (), warnings, meta

    devices: list[GPUDeviceInfo] = []
    for idx in range(count):
        try:
            props = torch.cuda.get_device_properties(idx)
            name = str(getattr(props, "name", f"cuda:{idx}"))
            major = int(getattr(props, "major", 0))
            minor = int(getattr(props, "minor", 0))
            cus = int(getattr(props, "multi_processor_count", 0))
            mem_mb = int(getattr(props, "total_memory", 0)) // (1024 * 1024)
            smoke_ok = True
            notes: list[str] = []
            try:
                t = torch.tensor([1.0, 2.0], dtype=torch.float64, device=f"cuda:{idx}")
                out = (t * 2.0 + 1.0).cpu().numpy()
                if not np.allclose(out, [3.0, 5.0]):
                    smoke_ok = False
                    notes.append("smoke_test_value_mismatch")
            except Exception as exc:
                smoke_ok = False
                msg = (
                    f"PyTorch CUDA kernel smoke test failed on cuda:{idx} "
                    f"({name}, sm_{major}{minor}): {exc}"
                )
                notes.append(msg)
                warnings.append(msg)
            devices.append(
                _make_gpu_device_info(
                    backend="torch",
                    device_id=f"cuda:{idx}",
                    name=name,
                    vendor="NVIDIA Corporation",
                    platform_name="NVIDIA CUDA (PyTorch)",
                    platform_index=None,
                    device_index=idx,
                    compute_units=cus,
                    memory_mb=mem_mb,
                    fp64_supported=True,
                    cuda_compute_capability=(major, minor),
                    blackwell_sm120_ready=bool(sm120_in_arch and smoke_ok),
                    smoke_test_passed=smoke_ok,
                    notes=tuple(notes),
                )
            )
        except Exception as exc:
            warnings.append(f"PyTorch CUDA probe failed for device {idx}: {exc}")

    ranked = tuple(rank_gpu_devices(devices))
    usable = any(d.smoke_test_passed for d in ranked)
    return usable, version, meta["cuda_version"], ranked, warnings, meta


def _probe_pyfai() -> tuple[bool, str | None, bool]:
    try:
        import pyFAI
    except Exception:
        return False, None, False

    version = str(getattr(pyFAI, "version", getattr(pyFAI, "__version__", "unknown")))
    pyfai_ocl = False
    try:
        import pyFAI.integrator.azimuthal  # noqa: F401 - populates IntegrationMethod registry
        from pyFAI.method_registry import IntegrationMethod

        methods = IntegrationMethod.select_method(dim=1, algo="csr", impl="opencl")
        pyfai_ocl = bool(methods)
    except Exception:
        pyfai_ocl = False
    return True, version, pyfai_ocl


def _is_blackwell_device(dev: GPUDeviceInfo) -> bool:
    if dev.cuda_compute_capability is not None and dev.cuda_compute_capability[0] >= 12:
        return True
    return bool(re.search(r"\b(?:rtx\s*50\d{2}|blackwell|b[12]00)\b", dev.name, re.IGNORECASE))


def assess_blackwell_sm120_readiness(
    *,
    opencl_devices: tuple[GPUDeviceInfo, ...],
    cupy_meta: dict[str, Any],
    torch_meta: dict[str, Any],
) -> dict[str, Any]:
    """Summarize verified host discrete GPUs and Blackwell (``sm_120``) forward-compatibility readiness."""
    nvidia_opencl = [
        d
        for d in opencl_devices
        if d.is_discrete and "nvidia" in f"{d.name} {d.vendor} {d.platform_name}".lower()
    ]
    verified_host_gpus = list(
        dict.fromkeys(
            d.name for d in opencl_devices if d.is_discrete and not d.is_integrated and d.smoke_test_passed
        )
    )
    host_blackwell_gpu_present = any(_is_blackwell_device(d) for d in opencl_devices)
    opencl_jit_ready = bool(nvidia_opencl)
    cupy_ready = bool(cupy_meta.get("sm120_ready"))
    torch_ready = bool(torch_meta.get("sm120_ready"))
    overall_ready = opencl_jit_ready or cupy_ready or torch_ready

    recommendations: list[str] = []
    if opencl_jit_ready:
        if host_blackwell_gpu_present:
            recommendations.append(
                "NVIDIA OpenCL driver JIT is active on the detected Blackwell GPU."
            )
        elif verified_host_gpus:
            recommendations.append(
                f"Verified host discrete GPU ({', '.join(verified_host_gpus)}) uses NVIDIA OpenCL "
                "driver JIT; the same driver-JIT path provides forward compatibility for future "
                "Blackwell (sm_120) GPUs."
            )
        else:
            recommendations.append(
                "NVIDIA OpenCL driver JIT is active and provides forward compatibility across "
                "discrete NVIDIA GPU architectures including Blackwell (sm_120)."
            )
    else:
        recommendations.append(
            "Install the optional GPU extra (`pip install -e .[gpu]`) with an NVIDIA OpenCL "
            "driver for discrete GPU and Blackwell (sm_120) driver-JIT support."
        )
    if not cupy_ready:
        recommendations.append(
            "Optional CuPy CUDA array path is not active; install a CuPy build matching the host "
            "CUDA runtime if native CUDA array kernels are desired."
        )
    if not torch_ready:
        recommendations.append(
            "Optional PyTorch CUDA sm_120 path is not active; CPU-only or non-sm_120 wheels "
            "automatically fall back to OpenCL/CPU via live kernel verification."
        )

    return {
        "ready": overall_ready,
        "verified_host_gpus": verified_host_gpus,
        "host_blackwell_gpu_present": host_blackwell_gpu_present,
        "opencl_jit_ready": opencl_jit_ready,
        "cupy_sm120_ready": cupy_ready,
        "cupy_cuda_runtime": cupy_meta.get("cuda_runtime_version"),
        "torch_sm120_ready": torch_ready,
        "torch_cuda_version": torch_meta.get("cuda_version"),
        "recommendations": recommendations,
    }


def detect_compute_capabilities(*, force_refresh: bool = False) -> ComputeCapabilities:
    """Detect and cache CPU cores, host RAM, OpenCL/CuPy/PyTorch GPUs, and pyFAI OpenCL support."""
    global _CAPABILITIES_CACHE
    with _CACHE_LOCK:
        if _CAPABILITIES_CACHE is not None and not force_refresh:
            return _CAPABILITIES_CACHE

    physical, logical, cpu_model = _detect_cpu_info()
    host_mem_mb = _detect_host_memory_mb()
    os_name = f"{platform.system()} {platform.release()}".strip()
    warnings: list[str] = []

    ocl_ok, ocl_ver, ocl_devs, ocl_warn = _probe_opencl()
    warnings.extend(ocl_warn)
    cp_ok, cp_ver, cp_devs, cp_warn, cp_meta = _probe_cupy()
    warnings.extend(cp_warn)
    th_ok, th_ver, th_cuda, th_devs, th_warn, th_meta = _probe_torch_cuda()
    warnings.extend(th_warn)
    pyfai_ok, pyfai_ver, pyfai_ocl = _probe_pyfai()

    rec_ocl = next(
        (d for d in ocl_devs if d.smoke_test_passed and not d.is_integrated),
        None,
    )

    # Array compute order: cupy -> torch.cuda -> pyopencl (strictly avoiding integrated GPUs)
    usable_cupy = [d for d in cp_devs if d.smoke_test_passed and not d.is_integrated]
    usable_torch = [d for d in th_devs if d.smoke_test_passed and not d.is_integrated]
    usable_ocl = [d for d in ocl_devs if d.smoke_test_passed and not d.is_integrated]

    rec_array: GPUDeviceInfo | None = None
    for discrete_only in (True, False):
        for group in (usable_cupy, usable_torch, usable_ocl):
            candidate = next(
                (d for d in group if (d.is_discrete and not d.is_integrated) or not discrete_only),
                None,
            )
            if candidate is not None:
                rec_array = candidate
                break
        if rec_array is not None:
            break

    all_usable = rank_gpu_devices([*usable_cupy, *usable_torch, *usable_ocl])
    rec_gpu = rec_ocl or (all_usable[0] if all_usable else None)
    if all_usable and rec_ocl is not None and all_usable[0].rank_score > rec_ocl.rank_score:
        rec_gpu = all_usable[0]

    blackwell = assess_blackwell_sm120_readiness(
        opencl_devices=ocl_devs,
        cupy_meta=cp_meta,
        torch_meta=th_meta,
    )

    caps = ComputeCapabilities(
        cpu_physical_cores=physical,
        cpu_logical_cores=logical,
        cpu_model=cpu_model,
        os_name=os_name,
        opencl_available=ocl_ok,
        opencl_version=ocl_ver,
        opencl_devices=ocl_devs,
        cupy_available=cp_ok,
        cupy_version=cp_ver,
        cupy_devices=cp_devs,
        torch_cuda_available=th_ok,
        torch_version=th_ver,
        torch_cuda_version=th_cuda,
        torch_devices=th_devs,
        pyfai_available=pyfai_ok,
        pyfai_version=pyfai_ver,
        pyfai_opencl_available=pyfai_ocl,
        recommended_gpu=rec_gpu,
        recommended_opencl_device=rec_ocl,
        recommended_array_device=rec_array,
        blackwell_sm120_status=blackwell,
        warnings=tuple(warnings),
        host_memory_mb=host_mem_mb,
    )
    with _CACHE_LOCK:
        _CAPABILITIES_CACHE = caps
    return caps


# ---------------------------------------------------------------------------
# Policy resolution & device matching
# ---------------------------------------------------------------------------


def normalize_compute_backend(compute: str | None = None) -> str:
    """Normalize a compute backend token from argument or ``SAXS_COMPUTE_BACKEND``."""
    raw = compute if compute is not None else os.environ.get(ENV_COMPUTE_BACKEND, "auto")
    token = str(raw or "auto").strip().lower()
    if token not in VALID_COMPUTE_BACKENDS:
        raise ValueError(
            f"invalid compute backend {raw!r}; expected one of {VALID_COMPUTE_BACKENDS}"
        )
    return token


def normalize_gpu_device_selector(gpu_device: str | None = None) -> str:
    """Normalize a GPU device selector from argument or ``SAXS_GPU_DEVICE``."""
    raw = gpu_device if gpu_device is not None else os.environ.get(ENV_GPU_DEVICE, "auto")
    text = str(raw or "auto").strip()
    return text if text else "auto"


def _match_device(
    devices: tuple[GPUDeviceInfo, ...] | list[GPUDeviceInfo],
    selector: str,
    *,
    allow_integrated_auto: bool = False,
) -> GPUDeviceInfo | None:
    usable = [d for d in rank_gpu_devices(list(devices)) if d.smoke_test_passed]
    if not usable:
        return None
    sel = selector.strip()
    sel_low = sel.lower()
    if not sel or sel_low == "auto":
        if allow_integrated_auto:
            return usable[0]
        return next((d for d in usable if not d.is_integrated), None)

    # Exact "<platform>:<device>" OpenCL match
    plat_dev_match = re.fullmatch(r"(\d+)\s*:\s*(\d+)", sel)
    if plat_dev_match:
        p_idx, d_idx = int(plat_dev_match.group(1)), int(plat_dev_match.group(2))
        for d in usable:
            if d.platform_index == p_idx and d.device_index == d_idx:
                return d
        return None

    # Exact "cuda:<idx>" or bare integer "<idx>"
    cuda_match = re.fullmatch(r"(?:cuda\s*:\s*)?(\d+)", sel_low)
    if cuda_match:
        idx = int(cuda_match.group(1))
        for d in usable:
            if d.device_index == idx:
                return d
        return None

    # Substring match on device name, vendor, or platform_name
    for d in usable:
        haystack = f"{d.name} {d.vendor} {d.platform_name} {d.device_id}".lower()
        if sel_low in haystack:
            return d
    return None


def resolve_compute_policy(
    compute: str | None = None,
    *,
    gpu_device: str | None = None,
    capabilities: ComputeCapabilities | None = None,
) -> ComputePolicy:
    """Resolve the active pyFAI and 2D array execution backends with graceful fallback."""
    req_backend = normalize_compute_backend(compute)
    req_device = normalize_gpu_device_selector(gpu_device)

    if req_backend == "cpu":
        caps = (
            capabilities
            if capabilities is not None
            else _detect_cpu_only_capabilities()
        )
        return ComputePolicy(
            requested_backend=req_backend,
            requested_device=req_device,
            effective_backend="cpu",
            pyfai_backend="cpu",
            array_backend="cpu",
            gpu_active=False,
            opencl_target=None,
            gpu_device_name=None,
            gpu_device_id=None,
            array_device_index=None,
            fallback_reason=None,
            capabilities=caps,
        )

    caps = capabilities if capabilities is not None else detect_compute_capabilities()

    ocl_dev = _match_device(caps.opencl_devices, req_device)
    cupy_dev = _match_device(caps.cupy_devices, req_device)
    torch_dev = _match_device(caps.torch_devices, req_device)

    # Resolve pyFAI backend (pyFAI accelerates via OpenCL)
    pyfai_backend = "cpu"
    opencl_target: tuple[int, int] | None = None
    if (
        req_backend in {"auto", "gpu", "opencl"}
        and ocl_dev is not None
        and ocl_dev.platform_index is not None
        and caps.pyfai_opencl_available
    ):
        pyfai_backend = "opencl"
        opencl_target = (ocl_dev.platform_index, ocl_dev.device_index)

    # Resolve 2D array reduction backend: cupy -> torch -> opencl -> cpu
    array_backend = "cpu"
    selected_array_dev: GPUDeviceInfo | None = None
    if req_backend == "cuda":
        if cupy_dev is not None:
            array_backend = "cupy"
            selected_array_dev = cupy_dev
        elif torch_dev is not None:
            array_backend = "torch"
            selected_array_dev = torch_dev
        elif ocl_dev is not None and ocl_dev.platform_index is not None:
            # Graceful fallback to OpenCL if CUDA Python package unavailable
            array_backend = "opencl"
            selected_array_dev = ocl_dev
            if caps.pyfai_opencl_available:
                pyfai_backend = "opencl"
                opencl_target = (ocl_dev.platform_index, ocl_dev.device_index)
    elif req_backend == "opencl":
        if ocl_dev is not None and ocl_dev.platform_index is not None:
            array_backend = "opencl"
            selected_array_dev = ocl_dev
    else:  # "auto" or "gpu"
        # Prefer discrete GPU in cupy -> torch -> opencl order
        candidates: list[tuple[str, GPUDeviceInfo]] = []
        if cupy_dev is not None:
            candidates.append(("cupy", cupy_dev))
        if torch_dev is not None:
            candidates.append(("torch", torch_dev))
        if ocl_dev is not None and ocl_dev.platform_index is not None:
            candidates.append(("opencl", ocl_dev))
        discrete_candidates = [c for c in candidates if c[1].is_discrete and not c[1].is_integrated]
        chosen = discrete_candidates[0] if discrete_candidates else (candidates[0] if candidates else None)
        if chosen is not None:
            array_backend, selected_array_dev = chosen

    if (
        array_backend == "opencl"
        and selected_array_dev is not None
        and selected_array_dev.platform_index is not None
    ):
        opencl_target = (selected_array_dev.platform_index, selected_array_dev.device_index)

    primary_dev = selected_array_dev or (ocl_dev if pyfai_backend == "opencl" else None)
    gpu_active = (pyfai_backend != "cpu") or (array_backend != "cpu")
    effective_backend = (
        array_backend
        if array_backend != "cpu"
        else ("opencl" if pyfai_backend == "opencl" else "cpu")
    )

    fallback_reason: str | None = None
    if not gpu_active:
        if req_device.lower() != "auto" and caps.all_gpu_devices():
            fallback_reason = f"requested GPU device {req_device!r} not available; using CPU"
        elif req_backend in {"gpu", "cuda", "opencl"}:
            fallback_reason = f"requested compute backend {req_backend!r} unavailable; falling back to CPU"
        else:
            fallback_reason = "no usable GPU backend detected; using CPU"
    elif req_backend == "cuda" and array_backend == "opencl":
        fallback_reason = "CUDA array backend (cupy/torch.cuda) unavailable; using OpenCL GPU"

    return ComputePolicy(
        requested_backend=req_backend,
        requested_device=req_device,
        effective_backend=effective_backend,
        pyfai_backend=pyfai_backend,
        array_backend=array_backend,
        gpu_active=gpu_active,
        opencl_target=opencl_target,
        gpu_device_name=primary_dev.name if primary_dev is not None else None,
        gpu_device_id=primary_dev.device_id if primary_dev is not None else None,
        array_device_index=selected_array_dev.device_index if selected_array_dev is not None else None,
        fallback_reason=fallback_reason,
        capabilities=caps,
    )


# ---------------------------------------------------------------------------
# Worker count resolution & BLAS thread guard
# ---------------------------------------------------------------------------


def parse_workers_arg(value: str | int) -> int | str:
    """Parse CLI ``--workers`` accepting ``'auto'``, ``0`` (alias for ``'auto'``), or >= 1."""
    if isinstance(value, bool):
        raise ValueError("workers must be 'auto', 0, or an integer >= 1")
    if isinstance(value, int):
        if value == 0:
            return "auto"
        if value < 1:
            raise ValueError("workers must be >= 1 or 0 ('auto')")
        return value
    text = str(value).strip().lower()
    if not text or text == "auto":
        return "auto"
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(f"workers must be 'auto', 0, or an integer >= 1, got {value!r}") from exc
    if parsed == 0:
        return "auto"
    if parsed < 1:
        raise ValueError(f"workers must be >= 1 or 0 ('auto'), got {parsed}")
    return parsed


def resolve_workers(
    workers: int | str | None,
    n_items: int | None = None,
    *,
    gpu_active: bool = False,
    max_workers: int = MAX_WORKERS_LIMIT,
    capabilities: ComputeCapabilities | None = None,
) -> int:
    """Resolve effective batch worker count from explicit int, ``'auto'``, ``0``, or env.

    Backward-compatibility guarantee: explicit integer ``workers=1`` ALWAYS returns ``1``.
    When ``workers`` is ``'auto'``, ``0``, or ``None`` (falling back to ``SAXS_WORKERS``),
    selects a smart worker count from host physical CPU cores capped by ``n_items`` and
    safe GPU/memory concurrency limits.
    """
    raw: int | str | None = workers
    if raw is None:
        raw = os.environ.get(ENV_WORKERS, "auto")

    if isinstance(raw, (bool, np.bool_)):
        raise ValueError("workers must be 'auto' or a positive integer, not bool")

    limit = max(1, min(int(max_workers), MAX_WORKERS_LIMIT))
    is_auto = False
    explicit_int: int | None = None

    if isinstance(raw, str):
        token = raw.strip().lower()
        if not token or token == "auto":
            is_auto = True
        else:
            try:
                val = int(token)
            except ValueError as exc:
                raise ValueError(
                    f"workers must be 'auto' or an integer >= 1, got {raw!r}"
                ) from exc
            if val == 0:
                is_auto = True
            elif val < 0:
                raise ValueError(f"workers must be >= 1 or 'auto', got {raw!r}")
            else:
                explicit_int = val
    elif isinstance(raw, (int, np.integer)):
        val = int(raw)
        if val == 0:
            is_auto = True
        elif val < 0:
            raise ValueError(f"workers must be >= 1 or 0 ('auto'), got {val}")
        else:
            explicit_int = val
    else:
        raise ValueError(f"workers must be 'auto' or an integer >= 1, got {raw!r}")

    if not is_auto:
        assert explicit_int is not None
        return min(explicit_int, limit)

    if capabilities is not None:
        caps = capabilities
    elif gpu_active:
        caps = detect_compute_capabilities()
    else:
        caps = _detect_cpu_only_capabilities()

    physical = max(1, caps.cpu_physical_cores)
    # Dynamically size concurrency from queried physical cores, GPU VRAM, and host RAM:
    # - CPU workloads scale with physical CPU cores (bounded by host RAM and max_workers).
    # - GPU workloads use half of physical cores to overlap host I/O (TIFF/EDF/HDF5 decode,
    #   SHA-256, CSV/HDF5 write) with serialized GPU kernels, further bounded by queried
    #   discrete GPU memory (~1 GiB staging headroom per worker) and host RAM.
    target = max(1, physical // 2) if gpu_active else physical
    if gpu_active:
        gpu_dev = caps.recommended_opencl_device or caps.recommended_gpu
        if (
            gpu_dev is not None
            and gpu_dev.is_discrete
            and not gpu_dev.is_integrated
            and int(gpu_dev.memory_mb) > 0
        ):
            vram_budget = max(1, (int(gpu_dev.memory_mb) + 256) // 1024)
            target = min(target, vram_budget)
    if caps.host_memory_mb is not None and int(caps.host_memory_mb) > 0:
        ram_budget = max(1, int(caps.host_memory_mb) // 1024)
        target = min(target, ram_budget)
    if n_items is not None:
        item_count = max(1, int(n_items))
        target = min(target, item_count)
    return max(1, min(target, limit))


def query_gpu_vram_bytes(
    policy: ComputePolicy | None = None,
    *,
    compute: str | None = None,
    gpu_device: str | None = None,
) -> tuple[int, int]:
    """Return ``(free_bytes, total_bytes)`` for the active discrete GPU (0, 0 if CPU)."""
    eff_policy = (
        policy
        if policy is not None
        else resolve_compute_policy(compute, gpu_device=gpu_device)
    )
    if not eff_policy.gpu_active:
        return 0, 0

    dev_idx = int(eff_policy.array_device_index or 0)
    if eff_policy.array_backend == "cupy":
        try:
            import cupy as cp

            with cp.cuda.Device(dev_idx):
                free_b, total_b = cp.cuda.runtime.memGetInfo()
                return int(free_b), int(total_b)
        except Exception:
            pass
    elif eff_policy.array_backend == "torch":
        try:
            import torch

            free_b, total_b = torch.cuda.mem_get_info(dev_idx)
            return int(free_b), int(total_b)
        except Exception:
            pass

    for dev in eff_policy.capabilities.all_gpu_devices():
        if dev.is_discrete and not dev.is_integrated and dev.memory_mb > 0:
            if eff_policy.gpu_device_id is None or dev.device_id == eff_policy.gpu_device_id:
                total_b = int(dev.memory_mb) * 1024 * 1024
                return int(total_b * 0.8), total_b
    return 0, 0


def compute_vram_batch_size(
    elements_per_item: int,
    *,
    bytes_per_element: int = 32,
    utilization: float = 0.65,
    max_batch: int = 64,
    policy: ComputePolicy | None = None,
) -> int:
    """Size a GPU frame/spectrum batch dynamically from queried 16 GB+ discrete VRAM."""
    elems = max(1, int(elements_per_item))
    bpe = max(8, int(bytes_per_element))
    cap = max(1, int(max_batch))
    util = min(0.85, max(0.10, float(utilization)))
    free_b, total_b = query_gpu_vram_bytes(policy)
    avail_b = free_b if free_b > 0 else total_b
    if avail_b <= 0:
        return min(8, cap)
    budget_b = int(avail_b * util)
    per_item_b = elems * bpe
    return max(1, min(cap, budget_b // max(1, per_item_b)))


@contextmanager
def blas_thread_guard(threads: int = 1) -> Iterator[None]:
    """Limit OpenMP/BLAS inner threads while running multi-worker CPU batches if available."""
    try:
        from threadpoolctl import threadpool_limits
    except Exception:
        yield
        return
    with threadpool_limits(limits=max(1, int(threads))):
        yield


# ---------------------------------------------------------------------------
# pyFAI OpenCL method resolution & resilient integration
# ---------------------------------------------------------------------------


def _is_real_pyfai_integrator(integrator: Any | None) -> bool:
    if integrator is None:
        return True
    module_name = str(getattr(type(integrator), "__module__", "") or "")
    return module_name.startswith("pyFAI")


def _extract_requested_split(requested_method: Any) -> tuple[str, bool]:
    """Return ``(split_scheme, is_auto_upgradable)`` for a requested pyFAI method."""
    if requested_method is None:
        return "bbox", True
    if isinstance(requested_method, str):
        tok = requested_method.strip().lower()
        if tok in {"", "auto", "csr", "default"}:
            return "bbox", True
        if tok in {"full_csr", "full-csr"}:
            return "full", True
        if "opencl" in tok or "ocl" in tok:
            split = "full" if "full" in tok else "bbox"
            return split, True
        return "bbox", False
    if isinstance(requested_method, tuple) and len(requested_method) >= 3:
        split = str(requested_method[0]).strip().lower()
        algo = str(requested_method[1]).strip().lower()
        impl = str(requested_method[2]).strip().lower()
        if algo == "csr" and impl in {"cython", "opencl", "auto", "*"}:
            return (split if split in {"bbox", "full", "no", "pseudo"} else "bbox"), True
        return split, False
    # Existing pyFAI Method / IntegrationMethod object
    if hasattr(requested_method, "split") and hasattr(requested_method, "algo"):
        split = str(getattr(requested_method, "split", "bbox")).lower()
        algo = str(getattr(requested_method, "algo", "")).lower()
        impl = str(getattr(requested_method, "impl", "")).lower()
        return split, (algo == "csr" and impl in {"opencl", "cython", "*"})
    return "bbox", False


def resolve_pyfai_method(
    requested_method: Any = "auto",
    *,
    compute: str | None = None,
    gpu_device: str | None = None,
    dim: int = 1,
    integrator: Any | None = None,
    policy: ComputePolicy | None = None,
) -> PyFAIMethodResolution:
    """Resolve the optimal ``pyFAI`` integration method for the active compute policy.

    When ``integrator`` is a non-pyFAI test double, passes ``requested_method`` through
    unchanged so synthetic unit tests preserve their exact call contracts.
    When ``integrator`` is a real ``pyFAI`` integrator (or ``None``) and GPU OpenCL is active,
    returns a ``pyFAI.method_registry.Method`` targeting the highest-ranked discrete GPU
    (with ``("bbox", "csr", "cython")`` / ``("full", "csr", "cython")`` as automatic fallback).
    """
    if integrator is not None and not _is_real_pyfai_integrator(integrator):
        passthrough = (
            requested_method.casefold()
            if isinstance(requested_method, str) and requested_method.strip()
            else requested_method
        )
        return PyFAIMethodResolution(
            method=passthrough,
            fallback_method=passthrough,
            backend="custom",
            gpu_active=False,
            opencl_device=None,
            device_name=None,
            split="bbox",
            method_kwargs=({"method": passthrough} if passthrough is not None else {}),
            fallback_reason=None,
        )

    eff_policy = (
        policy
        if policy is not None
        else resolve_compute_policy(compute, gpu_device=gpu_device)
    )
    split, upgradable = _extract_requested_split(requested_method)
    cpu_fallback: Any = (split, "csr", "cython") if upgradable else (
        requested_method if requested_method is not None else ("bbox", "csr", "cython")
    )

    if not upgradable:
        return PyFAIMethodResolution(
            method=requested_method,
            fallback_method=requested_method,
            backend="cpu",
            gpu_active=False,
            opencl_device=None,
            device_name=None,
            split=split,
            method_kwargs={"method": requested_method},
            fallback_reason=None,
        )

    if eff_policy.pyfai_backend == "opencl" and eff_policy.opencl_target is not None:
        target = eff_policy.opencl_target
        cache_key = (int(dim), split, target)
        with _CACHE_LOCK:
            cached_method = _PYFAI_METHOD_CACHE.get(cache_key)
        if cached_method is not None:
            return PyFAIMethodResolution(
                method=cached_method,
                fallback_method=cpu_fallback,
                backend="opencl",
                gpu_active=True,
                opencl_device=target,
                device_name=eff_policy.gpu_device_name,
                split=split,
                method_kwargs={"method": cached_method},
                fallback_reason=None,
            )
        try:
            import pyFAI.integrator.azimuthal  # noqa: F401 - register OpenCL methods
            from pyFAI.method_registry import IntegrationMethod, Method

            selected = IntegrationMethod.select_method(
                dim=int(dim),
                split=split,
                algo="csr",
                impl="opencl",
                target=target,
            )
            if selected:
                method_obj = Method(int(dim), split, "csr", "opencl", target)
                with _CACHE_LOCK:
                    if (
                        len(_PYFAI_METHOD_CACHE) >= _PYFAI_METHOD_CACHE_MAX
                        and cache_key not in _PYFAI_METHOD_CACHE
                    ):
                        _PYFAI_METHOD_CACHE.pop(next(iter(_PYFAI_METHOD_CACHE)))
                    _PYFAI_METHOD_CACHE[cache_key] = method_obj
                return PyFAIMethodResolution(
                    method=method_obj,
                    fallback_method=cpu_fallback,
                    backend="opencl",
                    gpu_active=True,
                    opencl_device=target,
                    device_name=eff_policy.gpu_device_name,
                    split=split,
                    method_kwargs={"method": method_obj},
                    fallback_reason=None,
                )
            reason = f"pyFAI OpenCL CSR method unavailable for target {target}; using CPU"
        except Exception as exc:
            reason = f"pyFAI OpenCL method resolution failed ({exc}); using CPU"
    else:
        reason = eff_policy.fallback_reason

    return PyFAIMethodResolution(
        method=cpu_fallback,
        fallback_method=cpu_fallback,
        backend="cpu",
        gpu_active=False,
        opencl_device=None,
        device_name=None,
        split=split,
        method_kwargs={"method": cpu_fallback},
        fallback_reason=reason,
    )


def integrate1d_with_policy(
    ai: Any,
    image: np.ndarray,
    npt: int,
    *,
    requested_method: Any = "auto",
    compute: str | None = None,
    gpu_device: str | None = None,
    policy: ComputePolicy | None = None,
    **kwargs: Any,
) -> tuple[Any, PyFAIMethodResolution]:
    """Execute ``ai.integrate1d`` using resolved GPU/CPU method with automatic CPU fallback.

    Serializes calls per integrator instance with a re-entrant lock because ``pyFAI``
    OpenCL CSR plans and command queues are not thread-safe under concurrent calls.
    """
    if isinstance(npt, (bool, np.bool_)):
        raise ValueError("npt must be an integer >= 1, not bool")
    npt_int = int(npt)
    if npt_int < 1:
        raise ValueError(f"npt must be >= 1, got {npt!r}")
    if isinstance(image, np.ndarray) and image.size == 0:
        raise ValueError("detector image must not be empty")

    resolved = resolve_pyfai_method(
        requested_method,
        compute=compute,
        gpu_device=gpu_device,
        dim=1,
        integrator=ai,
        policy=policy,
    )
    call_kwargs = dict(kwargs)
    if resolved.method is not None:
        call_kwargs["method"] = resolved.method

    ai_lock = _get_pyfai_integrator_lock(ai)
    with ai_lock:
        try:
            if resolved.gpu_active:
                with _warnings.catch_warnings():
                    _warnings.filterwarnings(
                        "ignore", message="Non-empty compiler output encountered.*"
                    )
                    return ai.integrate1d(image, npt_int, **call_kwargs), resolved
            return ai.integrate1d(image, npt_int, **call_kwargs), resolved
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if not resolved.gpu_active:
                raise
            is_explicit = (
                _is_explicit_gpu_request(policy)
                if policy is not None
                else (
                    normalize_compute_backend(compute) in {"gpu", "cuda", "opencl"}
                    or normalize_gpu_device_selector(gpu_device).lower() != "auto"
                )
            )
            if is_explicit and not _is_oom_error(exc):
                raise
            fallback_kwargs = dict(kwargs)
            if resolved.fallback_method is not None:
                fallback_kwargs["method"] = resolved.fallback_method
            result = ai.integrate1d(image, npt_int, **fallback_kwargs)
            fallback_resolution = PyFAIMethodResolution(
                method=resolved.fallback_method,
                fallback_method=resolved.fallback_method,
                backend="cpu",
                gpu_active=False,
                opencl_device=None,
                device_name=None,
                split=resolved.split,
                method_kwargs=(
                    {"method": resolved.fallback_method}
                    if resolved.fallback_method is not None
                    else {}
                ),
                fallback_reason=f"pyFAI OpenCL runtime error ({exc}); fell back to CPU",
            )
            return result, fallback_resolution


# ---------------------------------------------------------------------------
# GPU-accelerated 2D detector reduction (CuPy -> PyTorch CUDA -> PyOpenCL -> NumPy)
# ---------------------------------------------------------------------------

_OPENCL_KERNEL_FP64 = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void reduce_detector_fp64(
    __global const double *sample,
    __global const double *dark,
    __global const double *bg_ref,
    __global const double *flat,
    __global const uchar *mask,
    __global double *out,
    __global volatile int *nonfinite_flag,
    const double dark_scale_sample,
    const double norm_sample,
    const double alpha,
    const double dark_scale_bg,
    const double norm_bg,
    const double abs_scale,
    const double masked_fill_val,
    const int bg_mode,
    const int apply_flat,
    const int has_mask,
    const int has_masked_fill,
    const long n
) {
    long i = get_global_id(0);
    if (i >= n) return;

    if (has_mask != 0 && mask[i] != 0) {
        if (has_masked_fill != 0) {
            out[i] = masked_fill_val;
        } else if (apply_flat != 0) {
            double fl = flat[i];
            out[i] = (isfinite(fl) && fl > 0.0) ? 0.0 : NAN;
        } else {
            out[i] = 0.0;
        }
        return;
    }

    double s = sample[i];
    double d = dark[i];
    if (!isfinite(s) || !isfinite(d)) {
        atomic_or(nonfinite_flag, 1);
        out[i] = NAN;
        return;
    }

    double val = (s - d * dark_scale_sample) / norm_sample;

    if (bg_mode == 1) {
        double bg_n = bg_ref[i];
        if (!isfinite(bg_n)) {
            atomic_or(nonfinite_flag, 2);
            out[i] = NAN;
            return;
        }
        val = val - alpha * bg_n;
    } else if (bg_mode == 2) {
        double bg_raw = bg_ref[i];
        if (!isfinite(bg_raw)) {
            atomic_or(nonfinite_flag, 2);
            out[i] = NAN;
            return;
        }
        double bg_n = (bg_raw - d * dark_scale_bg) / norm_bg;
        val = val - alpha * bg_n;
    }

    val = val * abs_scale;
    if (!isfinite(val)) {
        atomic_or(nonfinite_flag, 4);
        out[i] = val;
        return;
    }

    if (apply_flat != 0) {
        double fl = flat[i];
        if (isfinite(fl) && fl > 0.0) {
            val = val / fl;
        } else {
            val = NAN;
        }
    }
    out[i] = val;
}

__kernel void scale_detector_fp64(
    __global const double *img,
    __global const double *flat,
    __global double *out,
    const double abs_scale,
    const int apply_flat,
    const long n
) {
    long i = get_global_id(0);
    if (i >= n) return;

    double val = img[i] * abs_scale;
    if (apply_flat != 0) {
        double fl = flat[i];
        if (isfinite(fl) && fl > 0.0) {
            val = val / fl;
        } else {
            val = NAN;
        }
    }
    out[i] = val;
}
"""

_OPENCL_KERNEL_FP32 = r"""
__kernel void reduce_detector_fp32(
    __global const float *sample,
    __global const float *dark,
    __global const float *bg_ref,
    __global const float *flat,
    __global const uchar *mask,
    __global float *out,
    __global volatile int *nonfinite_flag,
    const float dark_scale_sample,
    const float norm_sample,
    const float alpha,
    const float dark_scale_bg,
    const float norm_bg,
    const float abs_scale,
    const float masked_fill_val,
    const int bg_mode,
    const int apply_flat,
    const int has_mask,
    const int has_masked_fill,
    const long n
) {
    long i = get_global_id(0);
    if (i >= n) return;

    if (has_mask != 0 && mask[i] != 0) {
        if (has_masked_fill != 0) {
            out[i] = masked_fill_val;
        } else if (apply_flat != 0) {
            float fl = flat[i];
            out[i] = (isfinite(fl) && fl > 0.0f) ? 0.0f : NAN;
        } else {
            out[i] = 0.0f;
        }
        return;
    }

    float s = sample[i];
    float d = dark[i];
    if (!isfinite(s) || !isfinite(d)) {
        atomic_or(nonfinite_flag, 1);
        out[i] = NAN;
        return;
    }

    float val = (s - d * dark_scale_sample) / norm_sample;

    if (bg_mode == 1) {
        float bg_n = bg_ref[i];
        if (!isfinite(bg_n)) {
            atomic_or(nonfinite_flag, 2);
            out[i] = NAN;
            return;
        }
        val = val - alpha * bg_n;
    } else if (bg_mode == 2) {
        float bg_raw = bg_ref[i];
        if (!isfinite(bg_raw)) {
            atomic_or(nonfinite_flag, 2);
            out[i] = NAN;
            return;
        }
        float bg_n = (bg_raw - d * dark_scale_bg) / norm_bg;
        val = val - alpha * bg_n;
    }

    val = val * abs_scale;
    if (!isfinite(val)) {
        atomic_or(nonfinite_flag, 4);
        out[i] = val;
        return;
    }

    if (apply_flat != 0) {
        float fl = flat[i];
        if (isfinite(fl) && fl > 0.0f) {
            val = val / fl;
        } else {
            val = NAN;
        }
    }
    out[i] = val;
}

__kernel void scale_detector_fp32(
    __global const float *img,
    __global const float *flat,
    __global float *out,
    const float abs_scale,
    const int apply_flat,
    const long n
) {
    long i = get_global_id(0);
    if (i >= n) return;

    float val = img[i] * abs_scale;
    if (apply_flat != 0) {
        float fl = flat[i];
        if (isfinite(fl) && fl > 0.0f) {
            val = val / fl;
        } else {
            val = NAN;
        }
    }
    out[i] = val;
}
"""


class _OpenCLReductionExecutor:
    """Thread-safe cached OpenCL context, queue, scratch buffers, and compiled kernels."""

    def __init__(self, target: tuple[int, int]) -> None:
        import pyopencl as cl

        plat = cl.get_platforms()[target[0]]
        dev = plat.get_devices()[target[1]]
        self._cl = cl
        self._target = target
        self._device = dev
        self._fp64 = "cl_khr_fp64" in str(getattr(dev, "extensions", "") or "")
        self._global_mem_bytes = int(getattr(dev, "global_mem_size", 0) or 0)
        self._max_mem_alloc_bytes = int(getattr(dev, "max_mem_alloc_size", 0) or 0)
        self._ctx = cl.Context([dev])
        self._queue = cl.CommandQueue(self._ctx)
        source = _OPENCL_KERNEL_FP64 if self._fp64 else _OPENCL_KERNEL_FP32
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", getattr(cl, "CompilerWarning", Warning))
            self._program = cl.Program(self._ctx, source).build()
        self._reduce_kernel = (
            self._program.reduce_detector_fp64
            if self._fp64
            else self._program.reduce_detector_fp32
        )
        self._scale_kernel = (
            self._program.scale_detector_fp64
            if self._fp64
            else self._program.scale_detector_fp32
        )
        self._dummy_buf = cl.Buffer(self._ctx, cl.mem_flags.READ_ONLY, size=8)
        self._dummy_mask_buf = cl.Buffer(self._ctx, cl.mem_flags.READ_ONLY, size=4)
        self._flag_buf = cl.Buffer(self._ctx, cl.mem_flags.READ_WRITE, size=4)
        self._scratch: dict[str, tuple[int, Any]] = {}
        # Cache of truly immutable (owned, write=False) reference arrays kept resident on GPU:
        # role -> (arr_ref, data_ptr, shape, dtype_str, cl.Buffer)
        self._resident_refs: dict[str, tuple[np.ndarray, int, tuple[int, ...], str, Any]] = {}
        self._lock = threading.RLock()

    @property
    def fp64(self) -> bool:
        return self._fp64

    def _ensure_vram_fits(self, single_array_nbytes: int, *, buffer_count: int) -> None:
        if self._max_mem_alloc_bytes > 0 and single_array_nbytes > self._max_mem_alloc_bytes:
            raise MemoryError(
                f"array size ({single_array_nbytes} B) exceeds OpenCL device max allocation "
                f"({self._max_mem_alloc_bytes} B)"
            )
        if self._global_mem_bytes > 0:
            required = int(single_array_nbytes) * max(1, int(buffer_count))
            budget = int(self._global_mem_bytes * 0.75)
            if required > budget:
                raise MemoryError(
                    f"estimated GPU working set ({required} B) exceeds 75% of queried OpenCL "
                    f"global memory ({self._global_mem_bytes} B)"
                )

    def _get_scratch_buf(self, key: str, nbytes: int, flags: int) -> Any:
        entry = self._scratch.get(key)
        if entry is not None and entry[0] >= nbytes:
            return entry[1]
        buf = self._cl.Buffer(self._ctx, flags, size=max(8, int(nbytes)))
        self._scratch[key] = (int(nbytes), buf)
        return buf

    def _upload_input(
        self,
        role: str,
        raw_arr: np.ndarray,
        dtype: Any,
        *,
        allow_resident: bool,
    ) -> tuple[Any, np.ndarray | None]:
        cl = self._cl
        mf = cl.mem_flags
        # Keep truly immutable (owned, write=False) reference arrays resident on the GPU
        if (
            allow_resident
            and isinstance(raw_arr, np.ndarray)
            and raw_arr.base is None
            and not raw_arr.flags.writeable
            and raw_arr.dtype == dtype
            and raw_arr.flags.c_contiguous
            and raw_arr.size > 0
        ):
            cached = self._resident_refs.get(role)
            if cached is not None:
                arr_ref, ptr, shape, dt_str, buf = cached
                if (
                    arr_ref is raw_arr
                    and ptr == int(raw_arr.ctypes.data)
                    and shape == raw_arr.shape
                    and dt_str == raw_arr.dtype.str
                ):
                    return buf, None
            buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=raw_arr)
            self._resident_refs[role] = (
                raw_arr,
                int(raw_arr.ctypes.data),
                raw_arr.shape,
                raw_arr.dtype.str,
                buf,
            )
            return buf, None

        contig = np.ascontiguousarray(raw_arr, dtype=dtype)
        buf = self._get_scratch_buf(role, contig.nbytes, mf.READ_ONLY)
        cl.enqueue_copy(self._queue, buf, contig, is_blocking=False)
        # Return contig so caller retains host memory until async DMA finishes.
        return buf, contig

    def execute(
        self,
        sample: np.ndarray,
        dark: np.ndarray,
        *,
        dark_scale_sample: float,
        norm_sample: float,
        bg_ref: np.ndarray | None,
        bg_mode: int,
        alpha: float,
        dark_scale_bg: float,
        norm_bg: float,
        abs_scale: float,
        flat: np.ndarray | None,
        mask: np.ndarray | None = None,
        masked_fill: float | None = None,
    ) -> tuple[np.ndarray, int]:
        cl = self._cl
        mf = cl.mem_flags
        dtype = np.float64 if self._fp64 else np.float32
        scalar = np.float64 if self._fp64 else np.float32

        n_elem = int(sample.size)
        if n_elem == 0:
            raise ValueError("detector image and dark must not be empty")
        out = np.empty(sample.shape, dtype=dtype)
        flag_host = np.zeros(1, dtype=np.int32)
        active_buffers = 3 + (1 if (bg_ref is not None and bg_mode != 0) else 0) + (
            1 if flat is not None else 0
        )
        self._ensure_vram_fits(out.nbytes, buffer_count=active_buffers)
        # Prepare contiguous host sample buffer outside the GPU lock so worker threads overlap prep.
        sample_contig = np.ascontiguousarray(sample, dtype=dtype)

        with self._lock:
            host_refs: list[np.ndarray] = []
            s_buf, s_ref = self._upload_input("sample", sample_contig, dtype, allow_resident=False)
            if s_ref is not None:
                host_refs.append(s_ref)
            d_buf, d_ref = self._upload_input("dark", dark, dtype, allow_resident=True)
            if d_ref is not None:
                host_refs.append(d_ref)
            if bg_ref is not None and bg_mode != 0:
                bg_buf, bg_ref_host = self._upload_input("bg", bg_ref, dtype, allow_resident=True)
                if bg_ref_host is not None:
                    host_refs.append(bg_ref_host)
            else:
                bg_buf = self._dummy_buf
            if flat is not None:
                fl_buf, fl_ref = self._upload_input("flat", flat, dtype, allow_resident=True)
                if fl_ref is not None:
                    host_refs.append(fl_ref)
            else:
                fl_buf = self._dummy_buf
            if mask is not None:
                mask_dtype = mask.dtype if mask.dtype in (np.uint8, np.bool_) else np.uint8
                m_buf, m_ref = self._upload_input("mask", mask, mask_dtype, allow_resident=True)
                if m_ref is not None:
                    host_refs.append(m_ref)
            else:
                m_buf = self._dummy_mask_buf
            out_buf = self._get_scratch_buf("out", out.nbytes, mf.WRITE_ONLY)
            cl.enqueue_copy(self._queue, self._flag_buf, flag_host, is_blocking=False)

            eff_norm_bg_arg = norm_bg if norm_bg > 0.0 else 1.0
            eff_masked_fill = float(masked_fill) if masked_fill is not None else 0.0
            self._reduce_kernel(
                self._queue,
                (n_elem,),
                None,
                s_buf,
                d_buf,
                bg_buf,
                fl_buf,
                m_buf,
                out_buf,
                self._flag_buf,
                scalar(dark_scale_sample),
                scalar(norm_sample),
                scalar(alpha),
                scalar(dark_scale_bg),
                scalar(eff_norm_bg_arg),
                scalar(abs_scale),
                scalar(eff_masked_fill),
                np.int32(bg_mode),
                np.int32(1 if flat is not None else 0),
                np.int32(1 if mask is not None else 0),
                np.int32(1 if (mask is not None and masked_fill is not None) else 0),
                np.int64(n_elem),
            )
            cl.enqueue_copy(self._queue, out, out_buf, is_blocking=False)
            cl.enqueue_copy(self._queue, flag_host, self._flag_buf, is_blocking=True)
            # host_refs intentionally live until after blocking readback completes.
            del host_refs

        if out.dtype != np.float64:
            out = out.astype(np.float64, copy=False)
        return out, int(flag_host[0])

    def execute_scale(
        self,
        img: np.ndarray,
        *,
        abs_scale: float,
        flat: np.ndarray | None,
    ) -> np.ndarray:
        cl = self._cl
        mf = cl.mem_flags
        dtype = np.float64 if self._fp64 else np.float32
        scalar = np.float64 if self._fp64 else np.float32

        n_elem = int(img.size)
        if n_elem == 0:
            return np.empty(img.shape, dtype=np.float64)
        out = np.empty(img.shape, dtype=dtype)
        self._ensure_vram_fits(out.nbytes, buffer_count=2 + (1 if flat is not None else 0))
        img_contig = np.ascontiguousarray(img, dtype=dtype)
        with self._lock:
            host_refs: list[np.ndarray] = []
            s_buf, s_ref = self._upload_input("sample", img_contig, dtype, allow_resident=False)
            if s_ref is not None:
                host_refs.append(s_ref)
            if flat is not None:
                fl_buf, fl_ref = self._upload_input("flat", flat, dtype, allow_resident=True)
                if fl_ref is not None:
                    host_refs.append(fl_ref)
            else:
                fl_buf = self._dummy_buf
            out_buf = self._get_scratch_buf("out", out.nbytes, mf.WRITE_ONLY)
            self._scale_kernel(
                self._queue,
                (n_elem,),
                None,
                s_buf,
                fl_buf,
                out_buf,
                scalar(abs_scale),
                np.int32(1 if flat is not None else 0),
                np.int64(n_elem),
            )
            cl.enqueue_copy(self._queue, out, out_buf, is_blocking=True)
            del host_refs

        if out.dtype != np.float64:
            out = out.astype(np.float64, copy=False)
        return out


_OPENCL_CACHE_LOCK = threading.RLock()
_OPENCL_EXECUTOR_CACHE_MAX = 16
_OPENCL_EXECUTOR_CACHE: dict[tuple[int, int], _OpenCLReductionExecutor] = {}
_CUPY_CACHE_LOCK = threading.RLock()
_CUPY_EXECUTOR_CACHE_MAX = 16
_CUPY_EXECUTOR_CACHE: dict[int, "_CuPyReductionExecutor"] = {}


def _get_opencl_executor(target: tuple[int, int]) -> _OpenCLReductionExecutor:
    with _OPENCL_CACHE_LOCK:
        executor = _OPENCL_EXECUTOR_CACHE.get(target)
        if executor is None:
            if len(_OPENCL_EXECUTOR_CACHE) >= _OPENCL_EXECUTOR_CACHE_MAX:
                _OPENCL_EXECUTOR_CACHE.pop(next(iter(_OPENCL_EXECUTOR_CACHE)))
            executor = _OpenCLReductionExecutor(target)
            _OPENCL_EXECUTOR_CACHE[target] = executor
        return executor


_CUDA_KERNEL_FP64 = r"""
extern "C" __global__ void reduce_detector_fp64(
    const double* __restrict__ sample,
    const double* __restrict__ dark,
    const double* __restrict__ bg_ref,
    const double* __restrict__ flat,
    const unsigned char* __restrict__ mask,
    double* __restrict__ out,
    int* __restrict__ nonfinite_flag,
    const double dark_scale_sample,
    const double norm_sample,
    const double alpha,
    const double dark_scale_bg,
    const double norm_bg,
    const double abs_scale,
    const double masked_fill_val,
    const int bg_mode,
    const int apply_flat,
    const int has_mask,
    const int has_masked_fill,
    const long long n
) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double nan_val = __longlong_as_double(0x7ff8000000000000LL);

    if (has_mask != 0 && mask[i] != 0) {
        if (has_masked_fill != 0) {
            out[i] = masked_fill_val;
        } else if (apply_flat != 0) {
            const double fl = flat[i];
            out[i] = (isfinite(fl) && fl > 0.0) ? 0.0 : nan_val;
        } else {
            out[i] = 0.0;
        }
        return;
    }

    const double s = sample[i];
    const double d = dark[i];
    if (!isfinite(s) || !isfinite(d)) {
        atomicOr(nonfinite_flag, 1);
        out[i] = nan_val;
        return;
    }

    double val = (s - d * dark_scale_sample) / norm_sample;

    if (bg_mode == 1) {
        const double bg_n = bg_ref[i];
        if (!isfinite(bg_n)) {
            atomicOr(nonfinite_flag, 2);
            out[i] = nan_val;
            return;
        }
        val = val - alpha * bg_n;
    } else if (bg_mode == 2) {
        const double bg_raw = bg_ref[i];
        if (!isfinite(bg_raw)) {
            atomicOr(nonfinite_flag, 2);
            out[i] = nan_val;
            return;
        }
        const double bg_n = (bg_raw - d * dark_scale_bg) / norm_bg;
        val = val - alpha * bg_n;
    }

    val = val * abs_scale;
    if (!isfinite(val)) {
        atomicOr(nonfinite_flag, 4);
        out[i] = val;
        return;
    }

    if (apply_flat != 0) {
        const double fl = flat[i];
        if (isfinite(fl) && fl > 0.0) {
            val = val / fl;
        } else {
            val = nan_val;
        }
    }
    out[i] = val;
}

extern "C" __global__ void reduce_detector_batch_fp64(
    const double* __restrict__ sample,
    const double* __restrict__ dark,
    const double* __restrict__ bg_ref,
    const double* __restrict__ flat,
    const unsigned char* __restrict__ mask,
    const double* __restrict__ dark_scales,
    const double* __restrict__ norm_samples,
    const double* __restrict__ abs_scales,
    double* __restrict__ out_abs,
    double* __restrict__ out_norm,
    int* __restrict__ nonfinite_flag,
    const double alpha,
    const double masked_fill_val,
    const int has_bg,
    const int apply_flat,
    const int has_mask,
    const int has_masked_fill,
    const int write_norm,
    const long long n_pix,
    const long long total_n
) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_n) return;
    const double nan_val = __longlong_as_double(0x7ff8000000000000LL);

    const long long b = idx / n_pix;
    const long long pix = idx - b * n_pix;

    if (has_mask != 0 && mask[pix] != 0) {
        if (write_norm != 0) {
            out_norm[idx] = (has_masked_fill != 0) ? masked_fill_val : 0.0;
        }
        if (has_masked_fill != 0) {
            out_abs[idx] = masked_fill_val;
        } else if (apply_flat != 0) {
            const double fl = flat[pix];
            out_abs[idx] = (isfinite(fl) && fl > 0.0) ? 0.0 : nan_val;
        } else {
            out_abs[idx] = 0.0;
        }
        return;
    }

    const double s = sample[idx];
    const double d = dark[pix];
    if (!isfinite(s) || !isfinite(d)) {
        atomicOr(nonfinite_flag, 1);
        out_abs[idx] = nan_val;
        if (write_norm != 0) {
            out_norm[idx] = nan_val;
        }
        return;
    }

    const double sn = (s - d * dark_scales[b]) / norm_samples[b];
    if (!isfinite(sn)) {
        atomicOr(nonfinite_flag, 4);
        out_abs[idx] = nan_val;
        if (write_norm != 0) {
            out_norm[idx] = nan_val;
        }
        return;
    }
    if (write_norm != 0) {
        out_norm[idx] = sn;
    }

    double val = sn;
    if (has_bg != 0) {
        const double bg_n = bg_ref[pix];
        if (!isfinite(bg_n)) {
            atomicOr(nonfinite_flag, 2);
            out_abs[idx] = nan_val;
            return;
        }
        val = val - alpha * bg_n;
    }

    val = val * abs_scales[b];
    if (!isfinite(val)) {
        atomicOr(nonfinite_flag, 4);
        out_abs[idx] = val;
        return;
    }

    if (apply_flat != 0) {
        const double fl = flat[pix];
        if (isfinite(fl) && fl > 0.0) {
            val = val / fl;
        } else {
            val = nan_val;
        }
    }
    out_abs[idx] = val;
}

extern "C" __global__ void scale_detector_fp64(
    const double* __restrict__ img,
    const double* __restrict__ flat,
    double* __restrict__ out,
    const double abs_scale,
    const int apply_flat,
    const long long n
) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double nan_val = __longlong_as_double(0x7ff8000000000000LL);

    double val = img[i] * abs_scale;
    if (apply_flat != 0) {
        const double fl = flat[i];
        if (isfinite(fl) && fl > 0.0) {
            val = val / fl;
        } else {
            val = nan_val;
        }
    }
    out[i] = val;
}
"""


class _CuPyReductionExecutor:
    """Thread-safe cached CuPy CUDA kernels, scratch buffers, and resident GPU references."""

    def __init__(self, device_index: int) -> None:
        import cupy as cp

        self._cp = cp
        self._device_index = int(device_index)
        self._lock = threading.RLock()
        self._scratch: dict[str, tuple[int, Any]] = {}
        # Cache of truly immutable (owned, write=False) reference arrays kept resident on GPU:
        # role -> (arr_ref, data_ptr, shape, dtype_str, cp.ndarray)
        self._resident_refs: dict[str, tuple[np.ndarray, int, tuple[int, ...], str, Any]] = {}
        with cp.cuda.Device(self._device_index):
            self._reduce_kernel = cp.RawKernel(_CUDA_KERNEL_FP64, "reduce_detector_fp64")
            self._reduce_batch_kernel = cp.RawKernel(
                _CUDA_KERNEL_FP64, "reduce_detector_batch_fp64"
            )
            self._scale_kernel = cp.RawKernel(_CUDA_KERNEL_FP64, "scale_detector_fp64")
            self._dummy_f64 = cp.zeros(1, dtype=cp.float64)
            self._dummy_u8 = cp.zeros(1, dtype=cp.uint8)
            self._flag_buf = cp.zeros(1, dtype=cp.int32)

    def _get_scratch_buf(self, key: str, n_elem: int, dtype: Any) -> Any:
        dt = np.dtype(dtype)
        need = max(1, int(n_elem))
        entry = self._scratch.get(key)
        if entry is not None and entry[0] >= need and entry[1].dtype == dt:
            return entry[1]
        buf = self._cp.empty(need, dtype=dt)
        self._scratch[key] = (int(buf.size), buf)
        return buf

    def _upload_input(
        self,
        role: str,
        raw_arr: np.ndarray,
        dtype: Any,
        *,
        allow_resident: bool,
    ) -> Any:
        dt = np.dtype(dtype)
        # Keep truly immutable (owned, write=False) reference arrays resident on the GPU
        if (
            allow_resident
            and isinstance(raw_arr, np.ndarray)
            and raw_arr.base is None
            and not raw_arr.flags.writeable
            and raw_arr.dtype == dt
            and raw_arr.flags.c_contiguous
            and raw_arr.size > 0
        ):
            cached = self._resident_refs.get(role)
            if cached is not None:
                arr_ref, ptr, shape, dt_str, dev_arr = cached
                if (
                    arr_ref is raw_arr
                    and ptr == int(raw_arr.ctypes.data)
                    and shape == raw_arr.shape
                    and dt_str == raw_arr.dtype.str
                ):
                    return dev_arr
            dev_arr = self._cp.asarray(raw_arr).ravel()
            self._resident_refs[role] = (
                raw_arr,
                int(raw_arr.ctypes.data),
                raw_arr.shape,
                raw_arr.dtype.str,
                dev_arr,
            )
            return dev_arr

        contig = np.ascontiguousarray(raw_arr, dtype=dt)
        buf = self._get_scratch_buf(role, contig.size, dt)[: contig.size]
        if contig.size > 0:
            buf.set(contig.ravel())
        return buf

    def execute(
        self,
        sample: np.ndarray,
        dark: np.ndarray,
        *,
        dark_scale_sample: float,
        norm_sample: float,
        bg_ref: np.ndarray | None,
        bg_mode: int,
        alpha: float,
        dark_scale_bg: float,
        norm_bg: float,
        abs_scale: float,
        flat: np.ndarray | None,
        mask: np.ndarray | None = None,
        masked_fill: float | None = None,
    ) -> tuple[np.ndarray, int]:
        n_elem = int(sample.size)
        if n_elem == 0:
            raise ValueError("detector image and dark must not be empty")
        threads = 256
        blocks = (n_elem + threads - 1) // threads
        eff_norm_bg_arg = norm_bg if norm_bg > 0.0 else 1.0
        eff_masked_fill = float(masked_fill) if masked_fill is not None else 0.0

        with self._cp.cuda.Device(self._device_index), self._lock:
            s_buf = self._upload_input("sample", sample, np.float64, allow_resident=False)
            d_buf = self._upload_input("dark", dark, np.float64, allow_resident=True)
            bg_buf = (
                self._upload_input("bg", bg_ref, np.float64, allow_resident=True)
                if (bg_ref is not None and bg_mode != 0)
                else self._dummy_f64
            )
            fl_buf = (
                self._upload_input("flat", flat, np.float64, allow_resident=True)
                if flat is not None
                else self._dummy_f64
            )
            if mask is not None:
                mask_dtype = mask.dtype if mask.dtype in (np.uint8, np.bool_) else np.uint8
                m_buf = self._upload_input("mask", mask, mask_dtype, allow_resident=True)
            else:
                m_buf = self._dummy_u8
            out_buf = self._get_scratch_buf("out", n_elem, np.float64)[:n_elem]
            self._flag_buf.fill(0)

            self._reduce_kernel(
                (blocks,),
                (threads,),
                (
                    s_buf,
                    d_buf,
                    bg_buf,
                    fl_buf,
                    m_buf,
                    out_buf,
                    self._flag_buf,
                    np.float64(dark_scale_sample),
                    np.float64(norm_sample),
                    np.float64(alpha),
                    np.float64(dark_scale_bg),
                    np.float64(eff_norm_bg_arg),
                    np.float64(abs_scale),
                    np.float64(eff_masked_fill),
                    np.int32(bg_mode),
                    np.int32(1 if flat is not None else 0),
                    np.int32(1 if mask is not None else 0),
                    np.int32(1 if (mask is not None and masked_fill is not None) else 0),
                    np.int64(n_elem),
                ),
            )
            flag_val = int(self._flag_buf.get()[0])
            if flag_val != 0:
                return np.empty(0, dtype=np.float64), flag_val
            out = np.empty(sample.shape, dtype=np.float64)
            out_buf.reshape(sample.shape).get(out=out)
            return out, 0

    def execute_scale(
        self,
        img: np.ndarray,
        *,
        abs_scale: float,
        flat: np.ndarray | None,
    ) -> np.ndarray:
        n_elem = int(img.size)
        if n_elem == 0:
            return np.empty(img.shape, dtype=np.float64)
        threads = 256
        blocks = (n_elem + threads - 1) // threads
        with self._cp.cuda.Device(self._device_index), self._lock:
            s_buf = self._upload_input("sample", img, np.float64, allow_resident=False)
            fl_buf = (
                self._upload_input("flat", flat, np.float64, allow_resident=True)
                if flat is not None
                else self._dummy_f64
            )
            out_buf = self._get_scratch_buf("out", n_elem, np.float64)[:n_elem]
            self._scale_kernel(
                (blocks,),
                (threads,),
                (
                    s_buf,
                    fl_buf,
                    out_buf,
                    np.float64(abs_scale),
                    np.int32(1 if flat is not None else 0),
                    np.int64(n_elem),
                ),
            )
            out = np.empty(img.shape, dtype=np.float64)
            out_buf.reshape(img.shape).get(out=out)
            return out

    def execute_batch(
        self,
        sub_s: np.ndarray,
        dark: np.ndarray,
        *,
        dark_scales: np.ndarray,
        norm_samples: np.ndarray,
        abs_scales: np.ndarray,
        bg_ref: np.ndarray | None,
        alpha: float,
        flat: np.ndarray | None,
        mask: np.ndarray | None,
        masked_fill: float | None,
        out_abs_slice: np.ndarray,
        out_norm_slice: np.ndarray | None,
    ) -> int:
        n_frames, h, w = sub_s.shape
        n_pix = int(h * w)
        total_n = int(n_frames * n_pix)
        if total_n == 0:
            return 0
        threads = 256
        blocks = (total_n + threads - 1) // threads
        eff_masked_fill = float(masked_fill) if masked_fill is not None else 0.0
        write_norm = out_norm_slice is not None

        with self._cp.cuda.Device(self._device_index), self._lock:
            s_buf = self._upload_input("batch_sample", sub_s, np.float64, allow_resident=False)
            d_buf = self._upload_input("dark", dark, np.float64, allow_resident=True)
            bg_buf = (
                self._upload_input("bg", bg_ref, np.float64, allow_resident=True)
                if bg_ref is not None
                else self._dummy_f64
            )
            fl_buf = (
                self._upload_input("flat", flat, np.float64, allow_resident=True)
                if flat is not None
                else self._dummy_f64
            )
            if mask is not None:
                mask_dtype = mask.dtype if mask.dtype in (np.uint8, np.bool_) else np.uint8
                m_buf = self._upload_input("mask", mask, mask_dtype, allow_resident=True)
            else:
                m_buf = self._dummy_u8

            ds_buf = self._cp.asarray(np.ascontiguousarray(dark_scales, dtype=np.float64))
            ns_buf = self._cp.asarray(np.ascontiguousarray(norm_samples, dtype=np.float64))
            as_buf = self._cp.asarray(np.ascontiguousarray(abs_scales, dtype=np.float64))

            out_abs_buf = self._get_scratch_buf("batch_out_abs", total_n, np.float64)[:total_n]
            out_norm_buf = (
                self._get_scratch_buf("batch_out_norm", total_n, np.float64)[:total_n]
                if write_norm
                else self._dummy_f64
            )
            self._flag_buf.fill(0)

            self._reduce_batch_kernel(
                (blocks,),
                (threads,),
                (
                    s_buf,
                    d_buf,
                    bg_buf,
                    fl_buf,
                    m_buf,
                    ds_buf,
                    ns_buf,
                    as_buf,
                    out_abs_buf,
                    out_norm_buf,
                    self._flag_buf,
                    np.float64(alpha),
                    np.float64(eff_masked_fill),
                    np.int32(1 if bg_ref is not None else 0),
                    np.int32(1 if flat is not None else 0),
                    np.int32(1 if mask is not None else 0),
                    np.int32(1 if (mask is not None and masked_fill is not None) else 0),
                    np.int32(1 if write_norm else 0),
                    np.int64(n_pix),
                    np.int64(total_n),
                ),
            )
            flag_val = int(self._flag_buf.get()[0])
            if flag_val != 0:
                return flag_val
            out_abs_buf.reshape(sub_s.shape).get(out=out_abs_slice)
            if write_norm and out_norm_slice is not None:
                out_norm_buf.reshape(sub_s.shape).get(out=out_norm_slice)
            return 0


def _get_cupy_executor(device_index: int) -> _CuPyReductionExecutor:
    idx = int(device_index)
    with _CUPY_CACHE_LOCK:
        executor = _CUPY_EXECUTOR_CACHE.get(idx)
        if executor is None:
            if len(_CUPY_EXECUTOR_CACHE) >= _CUPY_EXECUTOR_CACHE_MAX:
                _CUPY_EXECUTOR_CACHE.pop(next(iter(_CUPY_EXECUTOR_CACHE)))
            executor = _CuPyReductionExecutor(idx)
            _CUPY_EXECUTOR_CACHE[idx] = executor
        return executor


def _reduce_cupy(
    sample: np.ndarray,
    dark: np.ndarray,
    *,
    device_index: int,
    dark_scale_sample: float,
    norm_sample: float,
    bg_ref: np.ndarray | None,
    bg_mode: int,
    alpha: float,
    dark_scale_bg: float,
    norm_bg: float,
    abs_scale: float,
    flat: np.ndarray | None,
    mask: np.ndarray | None = None,
    masked_fill: float | None = None,
) -> tuple[np.ndarray, int]:
    executor = _get_cupy_executor(device_index)
    return executor.execute(
        sample,
        dark,
        dark_scale_sample=dark_scale_sample,
        norm_sample=norm_sample,
        bg_ref=bg_ref,
        bg_mode=bg_mode,
        alpha=alpha,
        dark_scale_bg=dark_scale_bg,
        norm_bg=norm_bg,
        abs_scale=abs_scale,
        flat=flat,
        mask=mask,
        masked_fill=masked_fill,
    )


def _reduce_torch(
    sample: np.ndarray,
    dark: np.ndarray,
    *,
    device_index: int,
    dark_scale_sample: float,
    norm_sample: float,
    bg_ref: np.ndarray | None,
    bg_mode: int,
    alpha: float,
    dark_scale_bg: float,
    norm_bg: float,
    abs_scale: float,
    flat: np.ndarray | None,
    mask: np.ndarray | None = None,
    masked_fill: float | None = None,
) -> tuple[np.ndarray, int]:
    import torch

    dev = torch.device(f"cuda:{device_index}")
    with torch.no_grad():
        s_t = torch.as_tensor(np.ascontiguousarray(sample, dtype=np.float64), device=dev)
        d_t = torch.as_tensor(np.ascontiguousarray(dark, dtype=np.float64), device=dev)
        mask_t: Any = None
        if mask is not None:
            mask_u8 = np.ascontiguousarray(
                mask if mask.dtype in (np.uint8, np.bool_) else (mask != 0), dtype=np.uint8
            )
            mask_t = torch.as_tensor(mask_u8, device=dev) != 0
            s_t = torch.where(mask_t, 0.0, s_t)
            d_t = torch.where(mask_t, 0.0, d_t)
        if not bool(torch.isfinite(s_t).all()) or not bool(torch.isfinite(d_t).all()):
            return np.empty(0, dtype=np.float64), 1
        val = (s_t - d_t * dark_scale_sample) / norm_sample
        if bg_mode == 1 and bg_ref is not None:
            bg_t = torch.as_tensor(np.ascontiguousarray(bg_ref, dtype=np.float64), device=dev)
            if mask_t is not None:
                bg_t = torch.where(mask_t, 0.0, bg_t)
            if not bool(torch.isfinite(bg_t).all()):
                return np.empty(0, dtype=np.float64), 2
            val = val - alpha * bg_t
        elif bg_mode == 2 and bg_ref is not None:
            bg_t = torch.as_tensor(np.ascontiguousarray(bg_ref, dtype=np.float64), device=dev)
            if mask_t is not None:
                bg_t = torch.where(mask_t, 0.0, bg_t)
            if not bool(torch.isfinite(bg_t).all()):
                return np.empty(0, dtype=np.float64), 2
            bg_n = (bg_t - d_t * dark_scale_bg) / norm_bg
            val = val - alpha * bg_n
        if abs_scale != 1.0:
            val = val * abs_scale
        if not bool(torch.isfinite(val).all()):
            return np.empty(0, dtype=np.float64), 4
        if flat is not None:
            fl_t = torch.as_tensor(np.ascontiguousarray(flat, dtype=np.float64), device=dev)
            valid = torch.isfinite(fl_t) & (fl_t > 0.0)
            safe_fl = torch.where(valid, fl_t, torch.ones_like(fl_t))
            val = torch.where(valid, val / safe_fl, torch.full_like(val, float("nan")))
        if mask_t is not None and masked_fill is not None:
            val = torch.where(mask_t, float(masked_fill), val)
        return val.cpu().numpy(), 0


def _reduce_numpy(
    sample: np.ndarray,
    dark: np.ndarray,
    *,
    dark_scale_sample: float,
    norm_sample: float,
    bg_ref: np.ndarray | None,
    bg_mode: int,
    alpha: float,
    dark_scale_bg: float,
    norm_bg: float,
    abs_scale: float,
    flat: np.ndarray | None,
) -> tuple[np.ndarray, int]:
    s_arr = np.asarray(sample, dtype=np.float64)
    d_arr = np.asarray(dark, dtype=np.float64)
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("detector image contains non-finite values")
    if not np.all(np.isfinite(d_arr)):
        raise ValueError("dark image contains non-finite values")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        val = (s_arr - d_arr * dark_scale_sample) / norm_sample
        if bg_mode == 1 and bg_ref is not None:
            bg_arr = np.asarray(bg_ref, dtype=np.float64)
            if not np.all(np.isfinite(bg_arr)):
                raise ValueError("background image contains non-finite values")
            val = val - alpha * bg_arr
        elif bg_mode == 2 and bg_ref is not None:
            bg_arr = np.asarray(bg_ref, dtype=np.float64)
            if not np.all(np.isfinite(bg_arr)):
                raise ValueError("background image contains non-finite values")
            bg_norm = (bg_arr - d_arr * dark_scale_bg) / norm_bg
            if not np.all(np.isfinite(bg_norm)):
                raise ValueError("normalized detector image contains non-finite values")
            val = val - alpha * bg_norm
        if abs_scale != 1.0:
            val = val * abs_scale
    if not np.all(np.isfinite(val)):
        raise ValueError("reduced detector image contains non-finite values")

    if flat is not None:
        fl_arr = np.asarray(flat, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = val / fl_arr
        val = np.where(np.isfinite(fl_arr) & (fl_arr > 0.0), val, np.nan)
    return val, 0


def _raise_for_nonfinite_flag(flag: int, sample: np.ndarray, dark: np.ndarray, bg_mode: int) -> None:
    if flag & 1:
        if not np.all(np.isfinite(sample)):
            raise ValueError("detector image contains non-finite values")
        if not np.all(np.isfinite(dark)):
            raise ValueError("dark image contains non-finite values")
        raise ValueError("detector or dark image contains non-finite values")
    if flag & 2:
        raise ValueError("background image contains non-finite values")
    if flag & 4:
        if bg_mode != 0:
            raise ValueError("net detector image contains non-finite values")
        raise ValueError("normalized detector image contains non-finite values")


def reduce_detector_frame_gpu(
    sample: np.ndarray,
    dark: np.ndarray,
    *,
    dark_scale_sample: float,
    norm_sample: float,
    background_normed: np.ndarray | None = None,
    background_raw: np.ndarray | None = None,
    dark_scale_background: float | None = None,
    norm_background: float | None = None,
    alpha: float = 1.0,
    k_factor: float | None = None,
    thickness_cm: float | None = None,
    mask: np.ndarray | None = None,
    masked_fill: float | None = None,
    flat: np.ndarray | None = None,
    apply_flat: bool = True,
    compute: str | None = None,
    gpu_device: str | None = None,
    policy: ComputePolicy | None = None,
    min_pixels: int = DEFAULT_GPU_PIXEL_THRESHOLD,
    return_backend: bool = False,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, str] | tuple[np.ndarray, ArrayExecutionDetails]:
    """Fused 2D detector reduction with automatic GPU acceleration and CPU fallback.

    Computes::

        sample_norm = (sample - dark * dark_scale_sample) / norm_sample
        net         = sample_norm - alpha * background_norm   (when background supplied)
        abs_img     = net * (k_factor / thickness_cm)         (when K & thickness supplied)
        out         = abs_img / flat                          (when flat & apply_flat)

    Runs via ``cupy`` -> ``torch.cuda`` -> ``pyopencl`` (FP64/FP32 fused kernel) -> ``numpy``
    when ``sample.size >= min_pixels`` and a GPU backend is active; smaller synthetic frames
    execute directly on NumPy unless ``min_pixels=0``.
    """
    sample_arr = np.asarray(sample, dtype=np.float64)
    dark_arr = np.asarray(dark, dtype=np.float64)
    if sample_arr.shape != dark_arr.shape:
        raise ValueError(f"dark shape mismatch: {dark_arr.shape} vs {sample_arr.shape}")
    if sample_arr.size == 0:
        raise ValueError("detector image and dark must not be empty")

    if background_normed is not None and background_raw is not None:
        raise ValueError("provide either background_normed or background_raw, not both")

    bg_mode = 0
    bg_ref: np.ndarray | None = None
    eff_dark_scale_bg = 0.0
    eff_norm_bg = 1.0
    if background_normed is not None:
        bg_ref = np.asarray(background_normed, dtype=np.float64)
        if bg_ref.shape != sample_arr.shape:
            raise ValueError(f"background shape mismatch: {bg_ref.shape} vs {sample_arr.shape}")
        bg_mode = 1
    elif background_raw is not None:
        bg_ref = np.asarray(background_raw, dtype=np.float64)
        if bg_ref.shape != sample_arr.shape:
            raise ValueError(f"background shape mismatch: {bg_ref.shape} vs {sample_arr.shape}")
        if dark_scale_background is None or norm_background is None:
            raise ValueError("background_raw requires dark_scale_background and norm_background")
        eff_dark_scale_bg = _coerce_finite_scalar(
            "background dark scale", dark_scale_background
        )
        eff_norm_bg = _coerce_positive_scalar(
            "background normalization factor", norm_background
        )
        bg_mode = 2

    eff_dark_scale_sample = _coerce_finite_scalar("detector dark scale", dark_scale_sample)
    eff_norm_sample = _coerce_positive_scalar("detector normalization factor", norm_sample)
    eff_alpha = _coerce_positive_scalar("alpha", alpha)

    abs_scale = 1.0
    if k_factor is not None or thickness_cm is not None:
        if k_factor is None or thickness_cm is None:
            raise ValueError("k_factor and thickness_cm must be provided together")
        k_val = _coerce_positive_scalar("k_factor", k_factor)
        d_val = _coerce_positive_scalar("thickness_cm", thickness_cm)
        abs_scale = k_val / d_val

    eff_flat: np.ndarray | None = None
    if flat is not None and apply_flat:
        eff_flat = np.asarray(flat, dtype=np.float64)
        if eff_flat.shape != sample_arr.shape:
            raise ValueError(f"flat shape mismatch: {eff_flat.shape} vs {sample_arr.shape}")

    mask_arr: np.ndarray | None = None
    mask_bool: np.ndarray | None = None
    if mask is not None:
        mask_raw = np.asarray(mask)
        if mask_raw.shape != sample_arr.shape:
            raise ValueError(f"mask shape mismatch: {mask_raw.shape} vs {sample_arr.shape}")
        if mask_raw.dtype in (np.uint8, np.bool_):
            mask_arr = mask_raw
        else:
            mask_arr = np.ascontiguousarray(mask_raw != 0, dtype=np.uint8)

    use_gpu_threshold = max(0, int(min_pixels))
    backend_used = "cpu"
    device_used: str | None = None
    fallback_reason: str | None = None
    if sample_arr.size >= use_gpu_threshold:
        eff_policy = (
            policy
            if policy is not None
            else resolve_compute_policy(compute, gpu_device=gpu_device)
        )
        if eff_policy.array_backend in {"cupy", "torch", "opencl"}:
            try:
                if eff_policy.array_backend == "cupy":
                    out, flag = _reduce_cupy(
                        sample_arr,
                        dark_arr,
                        device_index=int(eff_policy.array_device_index or 0),
                        dark_scale_sample=eff_dark_scale_sample,
                        norm_sample=eff_norm_sample,
                        bg_ref=bg_ref,
                        bg_mode=bg_mode,
                        alpha=eff_alpha,
                        dark_scale_bg=eff_dark_scale_bg,
                        norm_bg=eff_norm_bg,
                        abs_scale=abs_scale,
                        flat=eff_flat,
                        mask=mask_arr,
                        masked_fill=masked_fill,
                    )
                    backend_used = "cupy"
                elif eff_policy.array_backend == "torch":
                    out, flag = _reduce_torch(
                        sample_arr,
                        dark_arr,
                        device_index=int(eff_policy.array_device_index or 0),
                        dark_scale_sample=eff_dark_scale_sample,
                        norm_sample=eff_norm_sample,
                        bg_ref=bg_ref,
                        bg_mode=bg_mode,
                        alpha=eff_alpha,
                        dark_scale_bg=eff_dark_scale_bg,
                        norm_bg=eff_norm_bg,
                        abs_scale=abs_scale,
                        flat=eff_flat,
                        mask=mask_arr,
                        masked_fill=masked_fill,
                    )
                    backend_used = "torch"
                else:
                    assert eff_policy.opencl_target is not None
                    executor = _get_opencl_executor(eff_policy.opencl_target)
                    out, flag = executor.execute(
                        sample_arr,
                        dark_arr,
                        dark_scale_sample=eff_dark_scale_sample,
                        norm_sample=eff_norm_sample,
                        bg_ref=bg_ref,
                        bg_mode=bg_mode,
                        alpha=eff_alpha,
                        dark_scale_bg=eff_dark_scale_bg,
                        norm_bg=eff_norm_bg,
                        abs_scale=abs_scale,
                        flat=eff_flat,
                        mask=mask_arr,
                        masked_fill=masked_fill,
                    )
                    backend_used = "opencl"
                if flag != 0:
                    s_err = sample_arr
                    d_err = dark_arr
                    if mask_arr is not None:
                        m_b = mask_arr != 0
                        if np.any(m_b):
                            s_err = np.where(m_b, 0.0, sample_arr)
                            d_err = np.where(m_b, 0.0, dark_arr)
                    _raise_for_nonfinite_flag(flag, s_err, d_err, bg_mode)
                device_used = eff_policy.gpu_device_name
                details = ArrayExecutionDetails(
                    backend=backend_used,
                    gpu_active=True,
                    device_name=device_used,
                    fallback_reason=eff_policy.fallback_reason,
                )
                if return_details:
                    return out, details
                return (out, backend_used) if return_backend else out
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _is_explicit_gpu_request(eff_policy) and not _is_oom_error(exc):
                    raise
                # Graceful fallback to NumPy CPU on auto policy or GPU OOM
                backend_used = "cpu"
                device_used = None
                fallback_reason = (
                    f"2D array {eff_policy.array_backend} runtime error ({exc}); fell back to CPU"
                )
        else:
            fallback_reason = eff_policy.fallback_reason

    if mask_arr is not None:
        mask_bool = mask_arr != 0
        if np.any(mask_bool):
            sample_arr = np.where(mask_bool, 0.0, sample_arr)
            dark_arr = np.where(mask_bool, 0.0, dark_arr)
            if bg_ref is not None:
                bg_ref = np.where(mask_bool, 0.0, bg_ref)

    out, _ = _reduce_numpy(
        sample_arr,
        dark_arr,
        dark_scale_sample=eff_dark_scale_sample,
        norm_sample=eff_norm_sample,
        bg_ref=bg_ref,
        bg_mode=bg_mode,
        alpha=eff_alpha,
        dark_scale_bg=eff_dark_scale_bg,
        norm_bg=eff_norm_bg,
        abs_scale=abs_scale,
        flat=eff_flat,
    )
    if mask_bool is not None and masked_fill is not None:
        out = np.where(mask_bool, float(masked_fill), out)
    if return_details:
        return out, ArrayExecutionDetails(
            backend=backend_used,
            gpu_active=False,
            device_name=None,
            fallback_reason=fallback_reason,
        )
    return (out, backend_used) if return_backend else out


def scale_detector_image_gpu(
    img_net: np.ndarray,
    *,
    k_factor: float,
    thickness_cm: float,
    flat: np.ndarray | None = None,
    apply_flat: bool = True,
    compute: str | None = None,
    gpu_device: str | None = None,
    policy: ComputePolicy | None = None,
    min_pixels: int = DEFAULT_GPU_PIXEL_THRESHOLD,
    return_backend: bool = False,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, str] | tuple[np.ndarray, ArrayExecutionDetails]:
    """Scale a net 2D image by ``k_factor / thickness_cm`` (and optional flat-field) on GPU/CPU.

    Preserves existing ``NaN`` entries in ``img_net`` and writes ``NaN`` where ``flat <= 0`` or
    non-finite, matching ``build_absolute_detector_image`` semantics.
    """
    img = np.asarray(img_net, dtype=np.float64)
    k_val = _coerce_positive_scalar("k_factor", k_factor)
    d_val = _coerce_positive_scalar("thickness_cm", thickness_cm)
    abs_scale = k_val / d_val
    eff_flat: np.ndarray | None = None
    if flat is not None and apply_flat:
        eff_flat = np.asarray(flat, dtype=np.float64)
        if eff_flat.shape != img.shape:
            raise ValueError(f"flat shape mismatch: {eff_flat.shape} vs {img.shape}")

    backend_used = "cpu"
    fallback_reason: str | None = None
    if img.size >= max(0, int(min_pixels)) and img.size > 0:
        eff_policy = (
            policy
            if policy is not None
            else resolve_compute_policy(compute, gpu_device=gpu_device)
        )
        if eff_policy.array_backend in {"cupy", "torch", "opencl"}:
            try:
                if eff_policy.array_backend == "cupy":
                    executor = _get_cupy_executor(int(eff_policy.array_device_index or 0))
                    gpu_out = executor.execute_scale(img, abs_scale=abs_scale, flat=eff_flat)
                    backend_used = "cupy"
                elif eff_policy.array_backend == "torch":
                    import torch

                    dev = torch.device(f"cuda:{int(eff_policy.array_device_index or 0)}")
                    with torch.no_grad():
                        val = torch.as_tensor(
                            np.ascontiguousarray(img, dtype=np.float64), device=dev
                        ) * abs_scale
                        if eff_flat is not None:
                            fl_t = torch.as_tensor(
                                np.ascontiguousarray(eff_flat, dtype=np.float64), device=dev
                            )
                            valid = torch.isfinite(fl_t) & (fl_t > 0.0)
                            safe_fl = torch.where(valid, fl_t, torch.ones_like(fl_t))
                            val = torch.where(
                                valid, val / safe_fl, torch.full_like(val, float("nan"))
                            )
                        gpu_out = val.cpu().numpy()
                    backend_used = "torch"
                else:
                    assert eff_policy.opencl_target is not None
                    executor = _get_opencl_executor(eff_policy.opencl_target)
                    gpu_out = executor.execute_scale(img, abs_scale=abs_scale, flat=eff_flat)
                    backend_used = "opencl"
                if return_details:
                    return gpu_out, ArrayExecutionDetails(
                        backend=backend_used,
                        gpu_active=True,
                        device_name=eff_policy.gpu_device_name,
                        fallback_reason=eff_policy.fallback_reason,
                    )
                return (gpu_out, backend_used) if return_backend else gpu_out
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _is_explicit_gpu_request(eff_policy) and not _is_oom_error(exc):
                    raise
                backend_used = "cpu"
                fallback_reason = (
                    f"2D scale {eff_policy.array_backend} runtime error ({exc}); fell back to CPU"
                )
        else:
            fallback_reason = eff_policy.fallback_reason

    out = img * abs_scale
    if eff_flat is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = out / eff_flat
        out = np.where(np.isfinite(eff_flat) & (eff_flat > 0.0), out, np.nan)
    if return_details:
        return out, ArrayExecutionDetails(
            backend="cpu",
            gpu_active=False,
            device_name=None,
            fallback_reason=fallback_reason,
        )
    return (out, "cpu") if return_backend else out


def reduce_detector_batch_gpu(
    samples: Sequence[np.ndarray] | np.ndarray,
    dark: np.ndarray,
    *,
    dark_scales: Sequence[float] | np.ndarray,
    norm_samples: Sequence[float] | np.ndarray,
    background_normed: np.ndarray | None = None,
    alpha: float = 1.0,
    k_factor: float | None = None,
    thicknesses_cm: Sequence[float] | np.ndarray | None = None,
    mask: np.ndarray | None = None,
    masked_fill: float | None = None,
    flat: np.ndarray | None = None,
    apply_flat: bool = True,
    return_sample_normed: bool = False,
    compute: str | None = None,
    gpu_device: str | None = None,
    policy: ComputePolicy | None = None,
    min_pixels: int = DEFAULT_GPU_PIXEL_THRESHOLD,
) -> tuple[np.ndarray, ArrayExecutionDetails] | tuple[np.ndarray, np.ndarray, ArrayExecutionDetails]:
    """VRAM-batched (B, H, W) 2D detector reduction with OOM chunk-halving & CPU fallback."""
    stack = np.asarray(samples, dtype=np.float64)
    if stack.ndim == 2:
        stack = stack[None, :, :]
    if stack.ndim != 3 or stack.size == 0:
        raise ValueError("samples must be a non-empty (B, H, W) detector stack")

    n_frames, h, w = stack.shape
    frame_shape = (h, w)
    dark_arr = np.asarray(dark, dtype=np.float64)
    if dark_arr.shape != frame_shape:
        raise ValueError(f"dark shape mismatch: {dark_arr.shape} vs {frame_shape}")

    ds_arr = np.asarray(dark_scales, dtype=np.float64)
    ns_arr = np.asarray(norm_samples, dtype=np.float64)
    if ds_arr.shape != (n_frames,) or ns_arr.shape != (n_frames,):
        raise ValueError("dark_scales and norm_samples must have length equal to n_frames")
    if not np.all(np.isfinite(ds_arr)) or not np.all(np.isfinite(ns_arr) & (ns_arr > 0.0)):
        raise ValueError("dark_scales must be finite and norm_samples must be finite > 0")

    alpha_val = _coerce_positive_scalar("alpha", alpha)

    abs_scales = np.ones(n_frames, dtype=np.float64)
    if k_factor is not None or thicknesses_cm is not None:
        if k_factor is None or thicknesses_cm is None:
            raise ValueError("k_factor and thicknesses_cm must be provided together")
        k_val = _coerce_positive_scalar("k_factor", k_factor)
        thk_arr = np.asarray(thicknesses_cm, dtype=np.float64)
        if thk_arr.shape != (n_frames,) or not np.all(np.isfinite(thk_arr) & (thk_arr > 0.0)):
            raise ValueError("thicknesses_cm must be finite and > 0 for every frame")
        abs_scales = k_val / thk_arr

    bg_arr: np.ndarray | None = None
    if background_normed is not None:
        bg_arr = np.asarray(background_normed, dtype=np.float64)
        if bg_arr.shape != frame_shape:
            raise ValueError(f"background_normed shape mismatch: {bg_arr.shape} vs {frame_shape}")

    eff_flat: np.ndarray | None = None
    if flat is not None and apply_flat:
        eff_flat = np.asarray(flat, dtype=np.float64)
        if eff_flat.shape != frame_shape:
            raise ValueError(f"flat shape mismatch: {eff_flat.shape} vs {frame_shape}")

    mask_arr: np.ndarray | None = None
    mask_bool: np.ndarray | None = None
    if mask is not None:
        mask_raw = np.asarray(mask)
        if mask_raw.shape != frame_shape:
            raise ValueError(f"mask shape mismatch: {mask_raw.shape} vs {frame_shape}")
        if mask_raw.dtype in (np.uint8, np.bool_):
            mask_arr = mask_raw
        else:
            mask_arr = np.ascontiguousarray(mask_raw != 0, dtype=np.uint8)

    eff_policy = (
        policy
        if policy is not None
        else resolve_compute_policy(compute, gpu_device=gpu_device)
    )
    out_abs = np.empty_like(stack, dtype=np.float64)
    out_norm = (
        np.empty_like(stack, dtype=np.float64) if return_sample_normed else np.empty((0, 0, 0))
    )

    backend_used = "cpu"
    gpu_active = False
    device_used: str | None = None
    fallback_reason: str | None = None

    if h * w >= max(0, int(min_pixels)) and eff_policy.array_backend in {"cupy", "torch", "opencl"}:
        chunk = compute_vram_batch_size(
            h * w,
            bytes_per_element=40,
            max_batch=min(n_frames, 64),
            policy=eff_policy,
        )
        chunk = max(1, min(chunk, n_frames))
        idx = 0
        gpu_failed = False
        while idx < n_frames:
            end = min(n_frames, idx + chunk)
            sub_s = stack[idx:end]
            sub_ds = ds_arr[idx:end]
            sub_ns = ns_arr[idx:end]
            sub_as = abs_scales[idx:end]
            try:
                if eff_policy.array_backend == "cupy":
                    executor = _get_cupy_executor(int(eff_policy.array_device_index or 0))
                    fl_batch = executor.execute_batch(
                        sub_s,
                        dark_arr,
                        dark_scales=sub_ds,
                        norm_samples=sub_ns,
                        abs_scales=sub_as,
                        bg_ref=bg_arr,
                        alpha=alpha_val,
                        flat=eff_flat,
                        mask=mask_arr,
                        masked_fill=masked_fill,
                        out_abs_slice=out_abs[idx:end],
                        out_norm_slice=out_norm[idx:end] if return_sample_normed else None,
                    )
                    if fl_batch != 0:
                        s_err = sub_s
                        d_err = dark_arr
                        if mask_arr is not None:
                            m_b = mask_arr != 0
                            if np.any(m_b):
                                s_err = np.where(m_b[None, :, :], 0.0, sub_s)
                                d_err = np.where(m_b, 0.0, dark_arr)
                        _raise_for_nonfinite_flag(
                            fl_batch, s_err, d_err, 1 if bg_arr is not None else 0
                        )
                    backend_used = "cupy"
                elif eff_policy.array_backend == "torch":
                    import torch

                    dev = torch.device(f"cuda:{int(eff_policy.array_device_index or 0)}")
                    with torch.no_grad():
                        s_t = torch.as_tensor(
                            np.ascontiguousarray(sub_s, dtype=np.float64), device=dev
                        )
                        d_t = torch.as_tensor(
                            np.ascontiguousarray(dark_arr, dtype=np.float64), device=dev
                        )
                        mask_t: Any = None
                        if mask_arr is not None:
                            m_u8 = np.ascontiguousarray(mask_arr, dtype=np.uint8)
                            mask_t = torch.as_tensor(m_u8, device=dev) != 0
                            s_t = torch.where(mask_t.unsqueeze(0), 0.0, s_t)
                            d_t = torch.where(mask_t, 0.0, d_t)
                        if not bool(torch.isfinite(s_t).all()) or not bool(
                            torch.isfinite(d_t).all()
                        ):
                            raise ValueError("detector or dark image contains non-finite values")
                        ds_t = torch.as_tensor(
                            np.ascontiguousarray(sub_ds[:, None, None], dtype=np.float64),
                            device=dev,
                        )
                        ns_t = torch.as_tensor(
                            np.ascontiguousarray(sub_ns[:, None, None], dtype=np.float64),
                            device=dev,
                        )
                        sn_t = (s_t - d_t.unsqueeze(0) * ds_t) / ns_t
                        if not bool(torch.isfinite(sn_t).all()):
                            raise ValueError("normalized detector image contains non-finite values")
                        val_t = sn_t
                        if bg_arr is not None:
                            bg_t = torch.as_tensor(
                                np.ascontiguousarray(bg_arr, dtype=np.float64), device=dev
                            )
                            if mask_t is not None:
                                bg_t = torch.where(mask_t, 0.0, bg_t)
                            if not bool(torch.isfinite(bg_t).all()):
                                raise ValueError("background image contains non-finite values")
                            val_t = val_t - alpha_val * bg_t.unsqueeze(0)
                        val_t = val_t * torch.as_tensor(
                            np.ascontiguousarray(sub_as[:, None, None], dtype=np.float64),
                            device=dev,
                        )
                        if not bool(torch.isfinite(val_t).all()):
                            raise ValueError("net detector image contains non-finite values")
                        if eff_flat is not None:
                            fl_t = torch.as_tensor(
                                np.ascontiguousarray(eff_flat, dtype=np.float64), device=dev
                            )
                            valid = torch.isfinite(fl_t) & (fl_t > 0.0)
                            safe_fl = torch.where(valid, fl_t, torch.ones_like(fl_t)).unsqueeze(0)
                            val_t = torch.where(
                                valid.unsqueeze(0),
                                val_t / safe_fl,
                                torch.full_like(val_t, float("nan")),
                            )
                        if mask_t is not None and masked_fill is not None:
                            val_t = torch.where(mask_t.unsqueeze(0), float(masked_fill), val_t)
                            if return_sample_normed:
                                sn_t = torch.where(mask_t.unsqueeze(0), float(masked_fill), sn_t)
                        out_abs[idx:end] = val_t.cpu().numpy()
                        if return_sample_normed:
                            out_norm[idx:end] = sn_t.cpu().numpy()
                    backend_used = "torch"
                else:
                    assert eff_policy.opencl_target is not None
                    executor = _get_opencl_executor(eff_policy.opencl_target)
                    for local_i in range(end - idx):
                        fi = idx + local_i
                        if return_sample_normed:
                            sn_i, fl_sn = executor.execute(
                                stack[fi],
                                dark_arr,
                                dark_scale_sample=float(ds_arr[fi]),
                                norm_sample=float(ns_arr[fi]),
                                bg_ref=None,
                                bg_mode=0,
                                alpha=1.0,
                                dark_scale_bg=0.0,
                                norm_bg=1.0,
                                abs_scale=1.0,
                                flat=None,
                                mask=mask_arr,
                                masked_fill=masked_fill,
                            )
                            if fl_sn != 0:
                                s_err = stack[fi]
                                d_err = dark_arr
                                if mask_arr is not None:
                                    m_b = mask_arr != 0
                                    if np.any(m_b):
                                        s_err = np.where(m_b, 0.0, stack[fi])
                                        d_err = np.where(m_b, 0.0, dark_arr)
                                _raise_for_nonfinite_flag(fl_sn, s_err, d_err, 0)
                            out_norm[fi] = sn_i
                        abs_i, fl_abs = executor.execute(
                            stack[fi],
                            dark_arr,
                            dark_scale_sample=float(ds_arr[fi]),
                            norm_sample=float(ns_arr[fi]),
                            bg_ref=bg_arr,
                            bg_mode=1 if bg_arr is not None else 0,
                            alpha=alpha_val,
                            dark_scale_bg=0.0,
                            norm_bg=1.0,
                            abs_scale=float(abs_scales[fi]),
                            flat=eff_flat,
                            mask=mask_arr,
                            masked_fill=masked_fill,
                        )
                        if fl_abs != 0:
                            s_err = stack[fi]
                            d_err = dark_arr
                            if mask_arr is not None:
                                m_b = mask_arr != 0
                                if np.any(m_b):
                                    s_err = np.where(m_b, 0.0, stack[fi])
                                    d_err = np.where(m_b, 0.0, dark_arr)
                            _raise_for_nonfinite_flag(
                                fl_abs, s_err, d_err, 1 if bg_arr is not None else 0
                            )
                        out_abs[fi] = abs_i
                    backend_used = "opencl"
                gpu_active = True
                device_used = eff_policy.gpu_device_name
                idx = end
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _is_oom_error(exc) and chunk > 1:
                    chunk = max(1, chunk // 2)
                    continue
                if _is_explicit_gpu_request(eff_policy) and not _is_oom_error(exc):
                    raise
                gpu_failed = True
                fallback_reason = (
                    f"batched 2D {eff_policy.array_backend} error ({exc}); fell back to CPU"
                )
                break

        if gpu_failed:
            backend_used = "cpu"
            gpu_active = False
            device_used = None
    else:
        fallback_reason = eff_policy.fallback_reason

    if not gpu_active:
        if mask_arr is not None:
            mask_bool = mask_arr != 0
            if np.any(mask_bool):
                stack = np.where(mask_bool[None, :, :], 0.0, stack)
                dark_arr = np.where(mask_bool, 0.0, dark_arr)
                if bg_arr is not None:
                    bg_arr = np.where(mask_bool, 0.0, bg_arr)
        if not np.all(np.isfinite(stack)) or not np.all(np.isfinite(dark_arr)):
            raise ValueError("detector or dark image contains non-finite values")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sn_cpu = (stack - dark_arr[None, :, :] * ds_arr[:, None, None]) / ns_arr[:, None, None]
            if not np.all(np.isfinite(sn_cpu)):
                raise ValueError("normalized detector image contains non-finite values")
            val_cpu = sn_cpu
            if bg_arr is not None:
                if not np.all(np.isfinite(bg_arr)):
                    raise ValueError("background image contains non-finite values")
                val_cpu = val_cpu - alpha_val * bg_arr[None, :, :]
            val_cpu = val_cpu * abs_scales[:, None, None]
            if not np.all(np.isfinite(val_cpu)):
                raise ValueError("net detector image contains non-finite values")
            if eff_flat is not None:
                valid = np.isfinite(eff_flat) & (eff_flat > 0.0)
                val_cpu = np.where(valid[None, :, :], val_cpu / eff_flat[None, :, :], np.nan)
        out_abs[:] = val_cpu
        if return_sample_normed:
            out_norm[:] = sn_cpu
        if mask_bool is not None and masked_fill is not None:
            out_abs = np.where(mask_bool[None, :, :], float(masked_fill), out_abs)
            if return_sample_normed:
                out_norm = np.where(mask_bool[None, :, :], float(masked_fill), out_norm)

    details = ArrayExecutionDetails(
        backend=backend_used,
        gpu_active=gpu_active,
        device_name=device_used,
        fallback_reason=fallback_reason if not gpu_active else eff_policy.fallback_reason,
    )
    if return_sample_normed:
        return out_abs, out_norm, details
    return out_abs, details


# ---------------------------------------------------------------------------
# Live GPU vs CPU diagnostic benchmark
# ---------------------------------------------------------------------------


def run_hardware_benchmark(
    *,
    shape: tuple[int, int] = (1679, 1475),
    npt: int = 5500,
    repeats: int = 5,
    batch_size: int = 8,
    porod_curves: int = 256,
    compute: str | None = None,
    gpu_device: str | None = None,
) -> dict[str, Any]:
    """Run live synthetic Pilatus-2M GPU vs CPU benchmarks for 2D/batch reduction, pyFAI 1D, and Porod."""
    reps = max(1, int(repeats))
    eff_batch = max(1, int(batch_size))
    eff_curves = max(1, int(porod_curves))
    caps = detect_compute_capabilities()
    policy = resolve_compute_policy(compute, gpu_device=gpu_device, capabilities=caps)
    rng = np.random.default_rng(2026)
    sample = rng.uniform(50.0, 2000.0, size=shape).astype(np.float64)
    dark = rng.uniform(0.0, 5.0, size=shape).astype(np.float64)
    bg_normed = rng.uniform(0.001, 0.02, size=shape).astype(np.float64)
    flat = rng.uniform(0.95, 1.05, size=shape).astype(np.float64)
    # Mark static references read-only just like real batch sessions so GPU resident cache engages
    dark.setflags(write=False)
    bg_normed.setflags(write=False)
    flat.setflags(write=False)

    req_norm = normalize_compute_backend(compute)
    candidate_policies: list[tuple[str, ComputePolicy]] = []
    if policy.array_backend != "cpu":
        if req_norm in {"auto", "gpu"}:
            if caps.cupy_available:
                cp_pol = resolve_compute_policy(
                    "cuda", gpu_device=gpu_device, capabilities=caps
                )
                if cp_pol.array_backend == "cupy":
                    candidate_policies.append(("cupy", cp_pol))
            if caps.recommended_opencl_device is not None:
                ocl_pol = resolve_compute_policy(
                    "opencl", gpu_device=gpu_device, capabilities=caps
                )
                if ocl_pol.array_backend == "opencl":
                    candidate_policies.append(("opencl", ocl_pol))
            if not candidate_policies:
                candidate_policies.append((policy.array_backend, policy))
        else:
            candidate_policies.append((policy.array_backend, policy))

    # 1. 2D fused reduction benchmark (single frame)
    cpu_policy = resolve_compute_policy("cpu", capabilities=policy.capabilities)
    ref_2d = reduce_detector_frame_gpu(
        sample,
        dark,
        dark_scale_sample=1.0,
        norm_sample=1000.0,
        background_normed=bg_normed,
        alpha=1.0,
        k_factor=2.5,
        thickness_cm=0.1,
        flat=flat,
        apply_flat=True,
        policy=cpu_policy,
        min_pixels=0,
    )
    t0 = time.perf_counter()
    for _ in range(reps):
        reduce_detector_frame_gpu(
            sample,
            dark,
            dark_scale_sample=1.0,
            norm_sample=1000.0,
            background_normed=bg_normed,
            alpha=1.0,
            k_factor=2.5,
            thickness_cm=0.1,
            flat=flat,
            apply_flat=True,
            policy=cpu_policy,
            min_pixels=0,
        )
    cpu_2d_ms = (time.perf_counter() - t0) * 1000.0 / reps

    gpu_2d_backends: dict[str, dict[str, Any]] = {}
    for b_name, b_pol in candidate_policies:
        b_out, b_used = reduce_detector_frame_gpu(
            sample,
            dark,
            dark_scale_sample=1.0,
            norm_sample=1000.0,
            background_normed=bg_normed,
            alpha=1.0,
            k_factor=2.5,
            thickness_cm=0.1,
            flat=flat,
            apply_flat=True,
            policy=b_pol,
            min_pixels=0,
            return_backend=True,
        )
        if b_used != "cpu":
            t0 = time.perf_counter()
            for _ in range(reps):
                reduce_detector_frame_gpu(
                    sample,
                    dark,
                    dark_scale_sample=1.0,
                    norm_sample=1000.0,
                    background_normed=bg_normed,
                    alpha=1.0,
                    k_factor=2.5,
                    thickness_cm=0.1,
                    flat=flat,
                    apply_flat=True,
                    policy=b_pol,
                    min_pixels=0,
                )
            b_ms = (time.perf_counter() - t0) * 1000.0 / reps
            b_diff = float(np.max(np.abs(b_out - ref_2d)))
            b_spd = cpu_2d_ms / b_ms if b_ms > 0 else None
            gpu_2d_backends[b_used] = {
                "gpu_ms_per_frame": round(b_ms, 3),
                "speedup": round(b_spd, 2) if b_spd is not None else None,
                "max_abs_diff": b_diff,
            }

    primary_2d_name = policy.array_backend if policy.array_backend in gpu_2d_backends else (
        next(iter(gpu_2d_backends)) if gpu_2d_backends else "cpu"
    )
    primary_2d = gpu_2d_backends.get(primary_2d_name)
    reduction_bench = {
        "shape": list(shape),
        "repeats": reps,
        "cpu_ms_per_frame": round(cpu_2d_ms, 3),
        "gpu_backend": primary_2d_name,
        "gpu_ms_per_frame": primary_2d["gpu_ms_per_frame"] if primary_2d is not None else None,
        "speedup": primary_2d["speedup"] if primary_2d is not None else None,
        "max_abs_diff": primary_2d["max_abs_diff"] if primary_2d is not None else None,
        "backends": gpu_2d_backends,
    }

    # 2. Batched 2D detector reduction benchmark (reduce_detector_batch_gpu)
    offsets = np.linspace(0.0, 25.0, eff_batch, dtype=np.float64)[:, None, None]
    stack = np.ascontiguousarray(sample[None, :, :] + offsets, dtype=np.float64)
    dark_scales = np.full(eff_batch, 1.0, dtype=np.float64)
    norm_samples = np.full(eff_batch, 1000.0, dtype=np.float64)
    thicknesses_cm = np.full(eff_batch, 0.1, dtype=np.float64)

    ref_batch, _ = reduce_detector_batch_gpu(
        stack,
        dark,
        dark_scales=dark_scales,
        norm_samples=norm_samples,
        background_normed=bg_normed,
        alpha=1.0,
        k_factor=2.5,
        thicknesses_cm=thicknesses_cm,
        flat=flat,
        apply_flat=True,
        policy=cpu_policy,
        min_pixels=0,
    )
    t0 = time.perf_counter()
    for _ in range(reps):
        reduce_detector_batch_gpu(
            stack,
            dark,
            dark_scales=dark_scales,
            norm_samples=norm_samples,
            background_normed=bg_normed,
            alpha=1.0,
            k_factor=2.5,
            thicknesses_cm=thicknesses_cm,
            flat=flat,
            apply_flat=True,
            policy=cpu_policy,
            min_pixels=0,
        )
    cpu_batch_ms = (time.perf_counter() - t0) * 1000.0 / reps

    batch_backends: dict[str, dict[str, Any]] = {}
    for b_name, b_pol in candidate_policies:
        b_out, b_det = reduce_detector_batch_gpu(
            stack,
            dark,
            dark_scales=dark_scales,
            norm_samples=norm_samples,
            background_normed=bg_normed,
            alpha=1.0,
            k_factor=2.5,
            thicknesses_cm=thicknesses_cm,
            flat=flat,
            apply_flat=True,
            policy=b_pol,
            min_pixels=0,
        )
        if b_det.gpu_active and b_det.backend != "cpu":
            t0 = time.perf_counter()
            for _ in range(reps):
                reduce_detector_batch_gpu(
                    stack,
                    dark,
                    dark_scales=dark_scales,
                    norm_samples=norm_samples,
                    background_normed=bg_normed,
                    alpha=1.0,
                    k_factor=2.5,
                    thicknesses_cm=thicknesses_cm,
                    flat=flat,
                    apply_flat=True,
                    policy=b_pol,
                    min_pixels=0,
                )
            b_ms = (time.perf_counter() - t0) * 1000.0 / reps
            b_diff = float(np.max(np.abs(b_out - ref_batch)))
            b_spd = cpu_batch_ms / b_ms if b_ms > 0 else None
            batch_backends[b_det.backend] = {
                "gpu_ms_per_batch": round(b_ms, 3),
                "gpu_ms_per_frame": round(b_ms / eff_batch, 3),
                "speedup": round(b_spd, 2) if b_spd is not None else None,
                "max_abs_diff": b_diff,
            }

    primary_batch_name = policy.array_backend if policy.array_backend in batch_backends else (
        next(iter(batch_backends)) if batch_backends else "cpu"
    )
    primary_batch = batch_backends.get(primary_batch_name)
    batch_reduction_bench = {
        "batch_size": eff_batch,
        "shape": list(shape),
        "repeats": reps,
        "cpu_ms_per_batch": round(cpu_batch_ms, 3),
        "cpu_ms_per_frame": round(cpu_batch_ms / eff_batch, 3),
        "gpu_backend": primary_batch_name,
        "gpu_ms_per_batch": primary_batch["gpu_ms_per_batch"] if primary_batch is not None else None,
        "gpu_ms_per_frame": primary_batch["gpu_ms_per_frame"] if primary_batch is not None else None,
        "speedup": primary_batch["speedup"] if primary_batch is not None else None,
        "max_abs_diff": primary_batch["max_abs_diff"] if primary_batch is not None else None,
        "backends": batch_backends,
    }

    # 3. pyFAI 1D azimuthal integration benchmark
    pyfai_bench: dict[str, Any] = {"available": False}
    if policy.capabilities.pyfai_available:
        try:
            from pyFAI.integrator.azimuthal import AzimuthalIntegrator

            ai = AzimuthalIntegrator(
                dist=2.0,
                poni1=shape[0] * 172e-6 * 0.5,
                poni2=shape[1] * 172e-6 * 0.5,
                pixel1=172e-6,
                pixel2=172e-6,
                wavelength=4.13e-11,
            )
            img32 = ref_2d.astype(np.float32)
            # Warmup CPU
            res_cpu = ai.integrate1d(
                img32,
                int(npt),
                unit="q_A^-1",
                method=("bbox", "csr", "cython"),
                correctSolidAngle=True,
            )
            t0 = time.perf_counter()
            for _ in range(reps):
                ai.integrate1d(
                    img32,
                    int(npt),
                    unit="q_A^-1",
                    method=("bbox", "csr", "cython"),
                    correctSolidAngle=True,
                )
            cpu_1d_ms = (time.perf_counter() - t0) * 1000.0 / reps

            gpu_1d_ms: float | None = None
            gpu_1d_speedup: float | None = None
            gpu_1d_max_abs_diff: float | None = None
            gpu_1d_q_max_diff: float | None = None
            gpu_1d_method = "cpu"
            if policy.pyfai_backend == "opencl":
                resolved = resolve_pyfai_method("csr", policy=policy, dim=1, integrator=ai)
                if resolved.gpu_active:
                    # Warmup OpenCL CSR plan & kernel compilation
                    with _warnings.catch_warnings():
                        _warnings.filterwarnings("ignore", message="Non-empty compiler output encountered.*")
                        res_gpu = ai.integrate1d(
                            img32,
                            int(npt),
                            unit="q_A^-1",
                            method=resolved.method,
                            correctSolidAngle=True,
                        )
                    t0 = time.perf_counter()
                    for _ in range(reps):
                        ai.integrate1d(
                            img32,
                            int(npt),
                            unit="q_A^-1",
                            method=resolved.method,
                            correctSolidAngle=True,
                        )
                    gpu_1d_ms = (time.perf_counter() - t0) * 1000.0 / reps
                    gpu_1d_method = str(getattr(res_gpu, "method", resolved.method))
                    gpu_1d_max_abs_diff = float(
                        np.max(np.abs(np.asarray(res_gpu.intensity) - np.asarray(res_cpu.intensity)))
                    )
                    gpu_1d_q_max_diff = float(
                        np.max(np.abs(np.asarray(res_gpu.radial) - np.asarray(res_cpu.radial)))
                    )
                    gpu_1d_speedup = cpu_1d_ms / gpu_1d_ms if gpu_1d_ms > 0 else None

            pyfai_bench = {
                "available": True,
                "shape": list(shape),
                "npt": int(npt),
                "repeats": reps,
                "cpu_ms_per_frame": round(cpu_1d_ms, 3),
                "gpu_method": gpu_1d_method,
                "gpu_ms_per_frame": round(gpu_1d_ms, 3) if gpu_1d_ms is not None else None,
                "speedup": round(gpu_1d_speedup, 2) if gpu_1d_speedup is not None else None,
                "intensity_max_abs_diff": gpu_1d_max_abs_diff,
                "q_max_abs_diff": gpu_1d_q_max_diff,
            }
        except Exception as exc:
            pyfai_bench = {"available": True, "error": str(exc)}

    # 4. Batched Porod invariant & Kratky integral benchmark (compute_porod_invariant_batch)
    from .porod_invariant import compute_porod_invariant_batch

    eff_q_pts = max(32, int(npt))
    q_grid = np.linspace(0.01, 0.50, eff_q_pts, dtype=np.float64)
    i_base = 1.2e-4 / np.power(np.hypot(q_grid, 0.03), 4) + 0.015
    curve_scales = np.linspace(0.5, 2.5, eff_curves, dtype=np.float64)[:, None]
    i_mat = np.ascontiguousarray(curve_scales * i_base[None, :], dtype=np.float64)
    e_mat = np.ascontiguousarray(0.01 * i_mat, dtype=np.float64)
    abs_meta = {"intensity_state": "absolute_cm^-1", "intensity_unit": "1/cm"}

    ref_porod = compute_porod_invariant_batch(
        q_grid,
        i_mat,
        e_mat,
        sample_profile=abs_meta,
        q_window=(0.01, 0.50),
        porod_q_window=(0.30, 0.50),
        include_porod_tail=True,
        policy=cpu_policy,
        min_elements_for_gpu=1,
    )
    t0 = time.perf_counter()
    for _ in range(reps):
        compute_porod_invariant_batch(
            q_grid,
            i_mat,
            e_mat,
            sample_profile=abs_meta,
            q_window=(0.01, 0.50),
            porod_q_window=(0.30, 0.50),
            include_porod_tail=True,
            policy=cpu_policy,
            min_elements_for_gpu=1,
        )
    cpu_porod_ms = (time.perf_counter() - t0) * 1000.0 / reps

    porod_backends: dict[str, dict[str, Any]] = {}
    for b_name, b_pol in candidate_policies:
        if b_pol.array_backend not in {"cupy", "opencl"}:
            continue
        b_res = compute_porod_invariant_batch(
            q_grid,
            i_mat,
            e_mat,
            sample_profile=abs_meta,
            q_window=(0.01, 0.50),
            porod_q_window=(0.30, 0.50),
            include_porod_tail=True,
            policy=b_pol,
            min_elements_for_gpu=1,
        )
        if b_res.gpu_active and b_res.compute_backend != "cpu":
            t0 = time.perf_counter()
            for _ in range(reps):
                compute_porod_invariant_batch(
                    q_grid,
                    i_mat,
                    e_mat,
                    sample_profile=abs_meta,
                    q_window=(0.01, 0.50),
                    porod_q_window=(0.30, 0.50),
                    include_porod_tail=True,
                    policy=b_pol,
                    min_elements_for_gpu=1,
                )
            b_ms = (time.perf_counter() - t0) * 1000.0 / reps
            int_rel_diff = float(
                np.max(
                    np.abs(b_res.q_window_integrals - ref_porod.q_window_integrals)
                    / np.maximum(np.abs(ref_porod.q_window_integrals), 1e-30)
                )
            )
            kp_rel_diff = 0.0
            if b_res.porod_constants is not None and ref_porod.porod_constants is not None:
                kp_rel_diff = float(
                    np.max(
                        np.abs(b_res.porod_constants - ref_porod.porod_constants)
                        / np.maximum(np.abs(ref_porod.porod_constants), 1e-30)
                    )
                )
            b_spd = cpu_porod_ms / b_ms if b_ms > 0 else None
            porod_backends[b_res.compute_backend] = {
                "gpu_ms_per_batch": round(b_ms, 3),
                "speedup": round(b_spd, 2) if b_spd is not None else None,
                "integral_max_rel_diff": int_rel_diff,
                "porod_constant_max_rel_diff": kp_rel_diff,
            }

    primary_porod_name = policy.array_backend if policy.array_backend in porod_backends else (
        next(iter(porod_backends)) if porod_backends else "cpu"
    )
    primary_porod = porod_backends.get(primary_porod_name)
    porod_bench = {
        "n_curves": eff_curves,
        "npt": eff_q_pts,
        "repeats": reps,
        "cpu_ms_per_batch": round(cpu_porod_ms, 3),
        "gpu_backend": primary_porod_name,
        "gpu_ms_per_batch": primary_porod["gpu_ms_per_batch"] if primary_porod is not None else None,
        "speedup": primary_porod["speedup"] if primary_porod is not None else None,
        "integral_max_rel_diff": (
            primary_porod["integral_max_rel_diff"] if primary_porod is not None else None
        ),
        "porod_constant_max_rel_diff": (
            primary_porod["porod_constant_max_rel_diff"] if primary_porod is not None else None
        ),
        "backends": porod_backends,
    }

    return {
        "policy": policy.to_dict(),
        "detector_2d_reduction": reduction_bench,
        "detector_2d_batch_reduction": batch_reduction_bench,
        "pyfai_integrate1d": pyfai_bench,
        "porod_invariant_batch": porod_bench,
    }


__all__ = [
    "ArrayExecutionDetails",
    "ComputeCapabilities",
    "ComputePolicy",
    "DEFAULT_GPU_PIXEL_THRESHOLD",
    "ENV_COMPUTE_BACKEND",
    "ENV_GPU_DEVICE",
    "ENV_WORKERS",
    "GPUDeviceInfo",
    "MAX_WORKERS_LIMIT",
    "PyFAIMethodResolution",
    "VALID_COMPUTE_BACKENDS",
    "assess_blackwell_sm120_readiness",
    "blas_thread_guard",
    "classify_gpu_device",
    "clear_compute_cache",
    "compute_vram_batch_size",
    "detect_compute_capabilities",
    "integrate1d_with_policy",
    "normalize_compute_backend",
    "normalize_gpu_device_selector",
    "parse_workers_arg",
    "query_gpu_vram_bytes",
    "rank_gpu_devices",
    "reduce_detector_batch_gpu",
    "reduce_detector_frame_gpu",
    "resolve_compute_policy",
    "resolve_pyfai_method",
    "resolve_workers",
    "run_hardware_benchmark",
    "scale_detector_image_gpu",
    "score_gpu_device",
    "summarize_batch_compute",
]
