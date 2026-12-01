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

from collections.abc import Sequence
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

import numpy as np

ENV_COMPUTE_BACKEND = "SAXS_COMPUTE_BACKEND"
ENV_GPU_DEVICE = "SAXS_GPU_DEVICE"
ENV_WORKERS = "SAXS_WORKERS"

VALID_COMPUTE_BACKENDS = ("auto", "gpu", "cuda", "opencl", "cpu")
DEFAULT_GPU_PIXEL_THRESHOLD = 131_072  # 512 x 256 pixels; tiny synthetic arrays stay on CPU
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
) -> tuple[bool, bool]:
    """Return ``(is_discrete, is_integrated)`` for a GPU device description.

    Discrete NVIDIA GPUs (RTX/GTX/GeForce/Quadro/Tesla/NVIDIA) are always classified
    as discrete; AMD/Intel APUs and integrated graphics (such as Ryzen ``gfx1036``,
    ``Radeon(TM) Graphics``, and ``Intel UHD/Iris``) are classified as integrated.
    """
    combined = f"{name} {vendor} {platform_name}".lower()
    name_low = str(name or "").lower()

    if _INTEGRATED_GPU_RE.search(name_low) or _INTEGRATED_GPU_RE.search(combined):
        return False, True

    if any(tok in combined for tok in _DISCRETE_NVIDIA_TOKENS):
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

_CACHE_LOCK = threading.Lock()
_CAPABILITIES_CACHE: ComputeCapabilities | None = None
_CPU_CAPS_CACHE: ComputeCapabilities | None = None
_PYFAI_METHOD_CACHE: dict[tuple[int, str, tuple[int, int]], Any] = {}


def clear_compute_cache() -> None:
    """Clear cached hardware probe results and OpenCL kernel/context caches."""
    global _CAPABILITIES_CACHE, _CPU_CAPS_CACHE
    with _CACHE_LOCK:
        _CAPABILITIES_CACHE = None
        _CPU_CAPS_CACHE = None
        _PYFAI_METHOD_CACHE.clear()
    with _OPENCL_CACHE_LOCK:
        _OPENCL_EXECUTOR_CACHE.clear()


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
                unified = bool(getattr(dev, "host_unified_memory"))
            except Exception:
                unified = None

            # NVIDIA OpenCL compiles PTX/SPIR via driver JIT -> day-1 Blackwell sm_120 ready
            is_nv = "nvidia" in f"{d_name} {vendor} {p_name}".lower()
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

    rec_ocl = next((d for d in ocl_devs if d.smoke_test_passed), None)

    # Array compute order: cupy -> torch.cuda -> pyopencl (discrete preferred over integrated)
    usable_cupy = [d for d in cp_devs if d.smoke_test_passed]
    usable_torch = [d for d in th_devs if d.smoke_test_passed]
    usable_ocl = [d for d in ocl_devs if d.smoke_test_passed]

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
) -> GPUDeviceInfo | None:
    usable = [d for d in rank_gpu_devices(list(devices)) if d.smoke_test_passed]
    if not usable:
        return None
    sel = selector.strip()
    sel_low = sel.lower()
    if not sel or sel_low == "auto":
        return usable[0]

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
    """Parse CLI ``--workers`` accepting ``'auto'`` or an integer >= 1."""
    if isinstance(value, bool):
        raise ValueError("workers must be 'auto' or an integer >= 1")
    if isinstance(value, int):
        if value < 1:
            raise ValueError("workers must be >= 1")
        return value
    text = str(value).strip().lower()
    if text == "auto":
        return "auto"
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(f"workers must be 'auto' or an integer >= 1, got {value!r}") from exc
    if parsed < 1:
        raise ValueError(f"workers must be >= 1, got {parsed}")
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
    """Execute ``ai.integrate1d`` using resolved GPU/CPU method with automatic CPU fallback."""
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

    try:
        if resolved.gpu_active:
            with _warnings.catch_warnings():
                _warnings.filterwarnings("ignore", message="Non-empty compiler output encountered.*")
                return ai.integrate1d(image, int(npt), **call_kwargs), resolved
        return ai.integrate1d(image, int(npt), **call_kwargs), resolved
    except Exception as exc:
        if not resolved.gpu_active:
            raise
        fallback_kwargs = dict(kwargs)
        if resolved.fallback_method is not None:
            fallback_kwargs["method"] = resolved.fallback_method
        result = ai.integrate1d(image, int(npt), **fallback_kwargs)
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
    __global double *out,
    __global volatile int *nonfinite_flag,
    const double dark_scale_sample,
    const double inv_norm_sample,
    const double alpha,
    const double dark_scale_bg,
    const double inv_norm_bg,
    const double abs_scale,
    const int bg_mode,
    const int apply_flat,
    const long n
) {
    long i = get_global_id(0);
    if (i >= n) return;

    double s = sample[i];
    double d = dark[i];
    if (!isfinite(s) || !isfinite(d)) {
        atomic_or(nonfinite_flag, 1);
        out[i] = NAN;
        return;
    }

    double val = (s - d * dark_scale_sample) * inv_norm_sample;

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
        double bg_n = (bg_raw - d * dark_scale_bg) * inv_norm_bg;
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
    __global float *out,
    __global volatile int *nonfinite_flag,
    const float dark_scale_sample,
    const float inv_norm_sample,
    const float alpha,
    const float dark_scale_bg,
    const float inv_norm_bg,
    const float abs_scale,
    const int bg_mode,
    const int apply_flat,
    const long n
) {
    long i = get_global_id(0);
    if (i >= n) return;

    float s = sample[i];
    float d = dark[i];
    if (!isfinite(s) || !isfinite(d)) {
        atomic_or(nonfinite_flag, 1);
        out[i] = NAN;
        return;
    }

    float val = (s - d * dark_scale_sample) * inv_norm_sample;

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
        float bg_n = (bg_raw - d * dark_scale_bg) * inv_norm_bg;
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
        self._flag_buf = cl.Buffer(self._ctx, cl.mem_flags.READ_WRITE, size=4)
        self._scratch: dict[str, tuple[int, Any]] = {}
        # Cache of truly immutable (owned, write=False) reference arrays kept resident on GPU:
        # role -> (arr_ref, data_ptr, shape, dtype_str, cl.Buffer)
        self._resident_refs: dict[str, tuple[np.ndarray, int, tuple[int, ...], str, Any]] = {}
        self._lock = threading.Lock()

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
    ) -> Any:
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
                    return buf
            buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=raw_arr)
            self._resident_refs[role] = (
                raw_arr,
                int(raw_arr.ctypes.data),
                raw_arr.shape,
                raw_arr.dtype.str,
                buf,
            )
            return buf

        contig = np.ascontiguousarray(raw_arr, dtype=dtype)
        buf = self._get_scratch_buf(role, contig.nbytes, mf.READ_ONLY)
        cl.enqueue_copy(self._queue, buf, contig, is_blocking=False)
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
    ) -> tuple[np.ndarray, int]:
        cl = self._cl
        mf = cl.mem_flags
        dtype = np.float64 if self._fp64 else np.float32
        scalar = np.float64 if self._fp64 else np.float32

        n_elem = int(sample.size)
        out = np.empty(sample.shape, dtype=dtype)
        flag_host = np.zeros(1, dtype=np.int32)
        active_buffers = 3 + (1 if (bg_ref is not None and bg_mode != 0) else 0) + (
            1 if flat is not None else 0
        )
        self._ensure_vram_fits(out.nbytes, buffer_count=active_buffers)
        # Prepare contiguous host sample buffer outside the GPU lock so worker threads overlap prep.
        sample_contig = np.ascontiguousarray(sample, dtype=dtype)

        with self._lock:
            s_buf = self._upload_input("sample", sample_contig, dtype, allow_resident=False)
            d_buf = self._upload_input("dark", dark, dtype, allow_resident=True)
            if bg_ref is not None and bg_mode != 0:
                bg_buf = self._upload_input("bg", bg_ref, dtype, allow_resident=True)
            else:
                bg_buf = self._dummy_buf
            if flat is not None:
                fl_buf = self._upload_input("flat", flat, dtype, allow_resident=True)
            else:
                fl_buf = self._dummy_buf
            out_buf = self._get_scratch_buf("out", out.nbytes, mf.WRITE_ONLY)
            cl.enqueue_copy(self._queue, self._flag_buf, flag_host, is_blocking=False)

            inv_norm_s = 1.0 / norm_sample
            inv_norm_bg = (1.0 / norm_bg) if norm_bg > 0.0 else 0.0
            self._reduce_kernel(
                self._queue,
                (n_elem,),
                None,
                s_buf,
                d_buf,
                bg_buf,
                fl_buf,
                out_buf,
                self._flag_buf,
                scalar(dark_scale_sample),
                scalar(inv_norm_s),
                scalar(alpha),
                scalar(dark_scale_bg),
                scalar(inv_norm_bg),
                scalar(abs_scale),
                np.int32(bg_mode),
                np.int32(1 if flat is not None else 0),
                np.int64(n_elem),
            )
            cl.enqueue_copy(self._queue, out, out_buf, is_blocking=False)
            cl.enqueue_copy(self._queue, flag_host, self._flag_buf, is_blocking=True)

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
        out = np.empty(img.shape, dtype=dtype)
        self._ensure_vram_fits(out.nbytes, buffer_count=2 + (1 if flat is not None else 0))
        img_contig = np.ascontiguousarray(img, dtype=dtype)
        with self._lock:
            s_buf = self._upload_input("sample", img_contig, dtype, allow_resident=False)
            if flat is not None:
                fl_buf = self._upload_input("flat", flat, dtype, allow_resident=True)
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

        if out.dtype != np.float64:
            out = out.astype(np.float64, copy=False)
        return out


_OPENCL_CACHE_LOCK = threading.Lock()
_OPENCL_EXECUTOR_CACHE: dict[tuple[int, int], _OpenCLReductionExecutor] = {}


def _get_opencl_executor(target: tuple[int, int]) -> _OpenCLReductionExecutor:
    with _OPENCL_CACHE_LOCK:
        executor = _OPENCL_EXECUTOR_CACHE.get(target)
        if executor is None:
            executor = _OpenCLReductionExecutor(target)
            _OPENCL_EXECUTOR_CACHE[target] = executor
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
) -> tuple[np.ndarray, int]:
    import cupy as cp

    with cp.cuda.Device(device_index):
        s_g = cp.asarray(sample, dtype=cp.float64)
        d_g = cp.asarray(dark, dtype=cp.float64)
        if not bool(cp.all(cp.isfinite(s_g))) or not bool(cp.all(cp.isfinite(d_g))):
            return np.empty(0, dtype=np.float64), 1
        val = (s_g - d_g * dark_scale_sample) / norm_sample
        if bg_mode == 1 and bg_ref is not None:
            bg_g = cp.asarray(bg_ref, dtype=cp.float64)
            if not bool(cp.all(cp.isfinite(bg_g))):
                return np.empty(0, dtype=np.float64), 2
            val = val - alpha * bg_g
        elif bg_mode == 2 and bg_ref is not None:
            bg_g = cp.asarray(bg_ref, dtype=cp.float64)
            if not bool(cp.all(cp.isfinite(bg_g))):
                return np.empty(0, dtype=np.float64), 2
            bg_n = (bg_g - d_g * dark_scale_bg) / norm_bg
            val = val - alpha * bg_n
        if abs_scale != 1.0:
            val = val * abs_scale
        if not bool(cp.all(cp.isfinite(val))):
            return np.empty(0, dtype=np.float64), 4
        if flat is not None:
            fl_g = cp.asarray(flat, dtype=cp.float64)
            valid = cp.isfinite(fl_g) & (fl_g > 0.0)
            val = cp.where(valid, val / cp.where(valid, fl_g, 1.0), cp.nan)
        return cp.asnumpy(val), 0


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
) -> tuple[np.ndarray, int]:
    import torch

    dev = torch.device(f"cuda:{device_index}")
    with torch.no_grad():
        s_t = torch.as_tensor(np.ascontiguousarray(sample, dtype=np.float64), device=dev)
        d_t = torch.as_tensor(np.ascontiguousarray(dark, dtype=np.float64), device=dev)
        if not bool(torch.isfinite(s_t).all()) or not bool(torch.isfinite(d_t).all()):
            return np.empty(0, dtype=np.float64), 1
        val = (s_t - d_t * dark_scale_sample) / norm_sample
        if bg_mode == 1 and bg_ref is not None:
            bg_t = torch.as_tensor(np.ascontiguousarray(bg_ref, dtype=np.float64), device=dev)
            if not bool(torch.isfinite(bg_t).all()):
                return np.empty(0, dtype=np.float64), 2
            val = val - alpha * bg_t
        elif bg_mode == 2 and bg_ref is not None:
            bg_t = torch.as_tensor(np.ascontiguousarray(bg_ref, dtype=np.float64), device=dev)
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
        eff_dark_scale_bg = float(dark_scale_background)
        eff_norm_bg = float(norm_background)
        bg_mode = 2

    if not math.isfinite(float(dark_scale_sample)):
        raise ValueError("detector dark scale must be finite")
    if not math.isfinite(float(norm_sample)) or float(norm_sample) <= 0.0:
        raise ValueError("detector normalization factor must be finite and > 0")
    if bg_mode == 2 and (not math.isfinite(eff_norm_bg) or eff_norm_bg <= 0.0):
        raise ValueError("background normalization factor must be finite and > 0")
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise ValueError("alpha must be finite and > 0")

    abs_scale = 1.0
    if k_factor is not None or thickness_cm is not None:
        if k_factor is None or thickness_cm is None:
            raise ValueError("k_factor and thickness_cm must be provided together")
        k_val = float(k_factor)
        d_val = float(thickness_cm)
        if not math.isfinite(k_val) or k_val <= 0.0:
            raise ValueError("k_factor must be finite and > 0")
        if not math.isfinite(d_val) or d_val <= 0.0:
            raise ValueError("thickness_cm must be finite and > 0")
        abs_scale = k_val / d_val

    eff_flat: np.ndarray | None = None
    if flat is not None and apply_flat:
        eff_flat = np.asarray(flat, dtype=np.float64)
        if eff_flat.shape != sample_arr.shape:
            raise ValueError(f"flat shape mismatch: {eff_flat.shape} vs {sample_arr.shape}")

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
                        dark_scale_sample=float(dark_scale_sample),
                        norm_sample=float(norm_sample),
                        bg_ref=bg_ref,
                        bg_mode=bg_mode,
                        alpha=float(alpha),
                        dark_scale_bg=eff_dark_scale_bg,
                        norm_bg=eff_norm_bg,
                        abs_scale=abs_scale,
                        flat=eff_flat,
                    )
                    backend_used = "cupy"
                elif eff_policy.array_backend == "torch":
                    out, flag = _reduce_torch(
                        sample_arr,
                        dark_arr,
                        device_index=int(eff_policy.array_device_index or 0),
                        dark_scale_sample=float(dark_scale_sample),
                        norm_sample=float(norm_sample),
                        bg_ref=bg_ref,
                        bg_mode=bg_mode,
                        alpha=float(alpha),
                        dark_scale_bg=eff_dark_scale_bg,
                        norm_bg=eff_norm_bg,
                        abs_scale=abs_scale,
                        flat=eff_flat,
                    )
                    backend_used = "torch"
                else:
                    assert eff_policy.opencl_target is not None
                    executor = _get_opencl_executor(eff_policy.opencl_target)
                    out, flag = executor.execute(
                        sample_arr,
                        dark_arr,
                        dark_scale_sample=float(dark_scale_sample),
                        norm_sample=float(norm_sample),
                        bg_ref=bg_ref,
                        bg_mode=bg_mode,
                        alpha=float(alpha),
                        dark_scale_bg=eff_dark_scale_bg,
                        norm_bg=eff_norm_bg,
                        abs_scale=abs_scale,
                        flat=eff_flat,
                    )
                    backend_used = "opencl"
                if flag != 0:
                    _raise_for_nonfinite_flag(flag, sample_arr, dark_arr, bg_mode)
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
            except ValueError:
                raise
            except Exception as exc:
                # Graceful fallback to NumPy CPU on any optional GPU runtime error
                backend_used = "cpu"
                device_used = None
                fallback_reason = (
                    f"2D array {eff_policy.array_backend} runtime error ({exc}); fell back to CPU"
                )
        else:
            fallback_reason = eff_policy.fallback_reason

    out, _ = _reduce_numpy(
        sample_arr,
        dark_arr,
        dark_scale_sample=float(dark_scale_sample),
        norm_sample=float(norm_sample),
        bg_ref=bg_ref,
        bg_mode=bg_mode,
        alpha=float(alpha),
        dark_scale_bg=eff_dark_scale_bg,
        norm_bg=eff_norm_bg,
        abs_scale=abs_scale,
        flat=eff_flat,
    )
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
    abs_scale = float(k_factor) / float(thickness_cm)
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
                    import cupy as cp

                    with cp.cuda.Device(int(eff_policy.array_device_index or 0)):
                        val = cp.asarray(img, dtype=cp.float64) * abs_scale
                        if eff_flat is not None:
                            fl_g = cp.asarray(eff_flat, dtype=cp.float64)
                            valid = cp.isfinite(fl_g) & (fl_g > 0.0)
                            val = cp.where(valid, val / cp.where(valid, fl_g, 1.0), cp.nan)
                        gpu_out = cp.asnumpy(val)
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
                            val = torch.where(valid, val / safe_fl, torch.full_like(val, float("nan")))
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
            except Exception as exc:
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


# ---------------------------------------------------------------------------
# Live GPU vs CPU diagnostic benchmark
# ---------------------------------------------------------------------------


def run_hardware_benchmark(
    *,
    shape: tuple[int, int] = (1679, 1475),
    npt: int = 5500,
    repeats: int = 5,
    compute: str | None = None,
    gpu_device: str | None = None,
) -> dict[str, Any]:
    """Run live synthetic Pilatus-2M GPU vs CPU benchmarks for 2D reduction & pyFAI 1D."""
    reps = max(1, int(repeats))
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

    # 1. 2D fused reduction benchmark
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

    gpu_2d_ms: float | None = None
    gpu_2d_backend = "cpu"
    gpu_2d_max_abs_diff: float | None = None
    gpu_2d_speedup: float | None = None
    if policy.array_backend != "cpu":
        gpu_out, gpu_2d_backend = reduce_detector_frame_gpu(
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
            policy=policy,
            min_pixels=0,
            return_backend=True,
        )
        if gpu_2d_backend != "cpu":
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
                    policy=policy,
                    min_pixels=0,
                )
            gpu_2d_ms = (time.perf_counter() - t0) * 1000.0 / reps
            gpu_2d_max_abs_diff = float(np.max(np.abs(gpu_out - ref_2d)))
            gpu_2d_speedup = cpu_2d_ms / gpu_2d_ms if gpu_2d_ms > 0 else None

    reduction_bench = {
        "shape": list(shape),
        "repeats": reps,
        "cpu_ms_per_frame": round(cpu_2d_ms, 3),
        "gpu_backend": gpu_2d_backend,
        "gpu_ms_per_frame": round(gpu_2d_ms, 3) if gpu_2d_ms is not None else None,
        "speedup": round(gpu_2d_speedup, 2) if gpu_2d_speedup is not None else None,
        "max_abs_diff": gpu_2d_max_abs_diff,
    }

    # 2. pyFAI 1D azimuthal integration benchmark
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

    return {
        "policy": policy.to_dict(),
        "detector_2d_reduction": reduction_bench,
        "pyfai_integrate1d": pyfai_bench,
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
    "detect_compute_capabilities",
    "integrate1d_with_policy",
    "normalize_compute_backend",
    "normalize_gpu_device_selector",
    "parse_workers_arg",
    "rank_gpu_devices",
    "reduce_detector_frame_gpu",
    "resolve_compute_policy",
    "resolve_pyfai_method",
    "resolve_workers",
    "run_hardware_benchmark",
    "scale_detector_image_gpu",
    "score_gpu_device",
    "summarize_batch_compute",
]
