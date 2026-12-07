"""Comprehensive tests for GPU OpenCL/CUDA acceleration, discrete-GPU ranking, and multi-core workers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from saxsabs import CalibrationProfile, CalibrationSession
from saxsabs.cli import build_parser, main as cli_main
from saxsabs.core import compute as compute_mod
from saxsabs.core.compute import (
    ArrayExecutionDetails,
    ComputeCapabilities,
    GPUDeviceInfo,
    assess_blackwell_sm120_readiness,
    classify_gpu_device,
    clear_compute_cache,
    detect_compute_capabilities,
    integrate1d_with_policy,
    parse_workers_arg,
    rank_gpu_devices,
    reduce_detector_frame_gpu,
    resolve_compute_policy,
    resolve_pyfai_method,
    resolve_workers,
    score_gpu_device,
    summarize_batch_compute,
)
from saxsabs.core.detector_reduction import build_nist_net_image, normalize_detector_frame
from saxsabs.io.calibrated2d import build_absolute_detector_image


def _make_caps(
    *,
    physical_cores: int = 16,
    logical_cores: int = 32,
    opencl_devices: tuple[GPUDeviceInfo, ...] = (),
    cupy_devices: tuple[GPUDeviceInfo, ...] = (),
    torch_devices: tuple[GPUDeviceInfo, ...] = (),
    pyfai_available: bool = True,
    pyfai_opencl_available: bool = True,
) -> ComputeCapabilities:
    ranked_ocl = tuple(rank_gpu_devices(list(opencl_devices)))
    ranked_cp = tuple(rank_gpu_devices(list(cupy_devices)))
    ranked_th = tuple(rank_gpu_devices(list(torch_devices)))
    rec_ocl = next((d for d in ranked_ocl if d.smoke_test_passed), None)
    all_usable = [d for d in rank_gpu_devices([*ranked_cp, *ranked_th, *ranked_ocl]) if d.smoke_test_passed]
    return ComputeCapabilities(
        cpu_physical_cores=physical_cores,
        cpu_logical_cores=logical_cores,
        cpu_model="AMD Ryzen 9 9950X3D 16-Core Processor",
        os_name="Windows 11",
        opencl_available=bool(rec_ocl),
        opencl_version="2026.1.1" if ranked_ocl else None,
        opencl_devices=ranked_ocl,
        cupy_available=any(d.smoke_test_passed for d in ranked_cp),
        cupy_version="13.4.0" if ranked_cp else None,
        cupy_devices=ranked_cp,
        torch_cuda_available=any(d.smoke_test_passed for d in ranked_th),
        torch_version="2.7.0+cu128" if ranked_th else None,
        torch_cuda_version="12.8" if ranked_th else None,
        torch_devices=ranked_th,
        pyfai_available=pyfai_available,
        pyfai_version="2025.12.1" if pyfai_available else None,
        pyfai_opencl_available=pyfai_opencl_available and bool(rec_ocl),
        recommended_gpu=all_usable[0] if all_usable else None,
        recommended_opencl_device=rec_ocl,
        recommended_array_device=all_usable[0] if all_usable else None,
        blackwell_sm120_status=assess_blackwell_sm120_readiness(
            opencl_devices=ranked_ocl,
            cupy_meta={"sm120_ready": bool(ranked_cp), "cuda_runtime_version": "13.0" if ranked_cp else None},
            torch_meta={"sm120_ready": any(d.blackwell_sm120_ready for d in ranked_th), "cuda_version": "12.8" if ranked_th else None},
        ),
        warnings=(),
    )


# ---------------------------------------------------------------------------
# 1. Discrete-GPU-over-iGPU ranking & RTX 5060 Ti (sm_120) forward compat
# ---------------------------------------------------------------------------


def test_discrete_nvidia_gpu_strictly_outranks_integrated_gpus_even_with_larger_shared_ram():
    # Simulated Ryzen 9950X3D host: 1-CU AMD gfx1036 reports 36+ GB shared host RAM!
    igpu_amd = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="1:0",
        name="gfx1036",
        vendor="Advanced Micro Devices, Inc.",
        platform_name="AMD Accelerated Parallel Processing",
        platform_index=1,
        device_index=0,
        compute_units=1,
        memory_mb=36899,
        fp64_supported=True,
    )
    igpu_radeon = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="2:0",
        name="AMD Radeon(TM) Graphics",
        vendor="AMD",
        platform_name="AMD Accelerated Parallel Processing",
        platform_index=2,
        device_index=0,
        compute_units=2,
        memory_mb=32768,
        fp64_supported=True,
    )
    igpu_intel = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="3:0",
        name="Intel(R) UHD Graphics 770",
        vendor="Intel(R) Corporation",
        platform_name="Intel(R) OpenCL HD Graphics",
        platform_index=3,
        device_index=0,
        compute_units=32,
        memory_mb=16384,
        fp64_supported=False,
    )
    gtx_1070 = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce GTX 1070",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=15,
        memory_mb=8191,
        fp64_supported=True,
        cuda_compute_capability=(6, 1),
    )
    rtx_5060_ti = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:1",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=1,
        compute_units=36,
        memory_mb=16384,
        fp64_supported=True,
        cuda_compute_capability=(12, 0),
        blackwell_sm120_ready=True,
    )

    assert igpu_amd.is_integrated and not igpu_amd.is_discrete
    assert igpu_radeon.is_integrated and not igpu_radeon.is_discrete
    assert igpu_intel.is_integrated and not igpu_intel.is_discrete
    assert gtx_1070.is_discrete and not gtx_1070.is_integrated
    assert rtx_5060_ti.is_discrete and not rtx_5060_ti.is_integrated

    ranked = rank_gpu_devices([igpu_amd, igpu_intel, gtx_1070, igpu_radeon, rtx_5060_ti])
    assert [d.name for d in ranked[:2]] == [
        "NVIDIA GeForce RTX 5060 Ti",
        "NVIDIA GeForce GTX 1070",
    ]
    assert rtx_5060_ti.rank_score > gtx_1070.rank_score > igpu_intel.rank_score
    assert gtx_1070.rank_score > igpu_amd.rank_score
    assert classify_gpu_device("gfx1036", "AMD", "AMD Accelerated Parallel Processing", compute_units=1) == (
        False,
        True,
    )
    assert score_gpu_device(
        name="NVIDIA GeForce RTX 5060 Ti",
        is_discrete=True,
        is_integrated=False,
        compute_units=36,
        memory_mb=16384,
        fp64_supported=True,
        cuda_compute_capability=(12, 0),
        smoke_test_passed=False,
    ) < 0


def test_blackwell_sm120_torch_smoke_failure_falls_back_cleanly_to_opencl():
    # Simulate an RTX 5060 Ti where installed PyTorch wheel lacks sm_120 kernels (smoke test fails)
    # while OpenCL NVIDIA driver JIT succeeds day-1!
    failed_torch_5060 = compute_mod._make_gpu_device_info(
        backend="torch",
        device_id="cuda:0",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA (PyTorch)",
        device_index=0,
        compute_units=36,
        memory_mb=16384,
        fp64_supported=True,
        cuda_compute_capability=(12, 0),
        blackwell_sm120_ready=False,
        smoke_test_passed=False,
        notes=("no kernel image is available for execution on the device (sm_120)",),
    )
    working_opencl_5060 = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=36,
        memory_mb=16384,
        fp64_supported=True,
        blackwell_sm120_ready=True,
        smoke_test_passed=True,
    )
    igpu = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="1:0",
        name="gfx1036",
        vendor="AMD",
        platform_name="AMD Accelerated Parallel Processing",
        platform_index=1,
        device_index=0,
        compute_units=1,
        memory_mb=36899,
        fp64_supported=True,
    )
    caps = _make_caps(
        opencl_devices=(igpu, working_opencl_5060),
        torch_devices=(failed_torch_5060,),
    )
    assert caps.blackwell_sm120_status["ready"] is True
    assert caps.blackwell_sm120_status["opencl_jit_ready"] is True

    policy_auto = resolve_compute_policy("auto", capabilities=caps)
    assert policy_auto.gpu_active is True
    assert policy_auto.effective_backend == "opencl"
    assert policy_auto.pyfai_backend == "opencl"
    assert policy_auto.opencl_target == (0, 0)
    assert policy_auto.gpu_device_name == "NVIDIA GeForce RTX 5060 Ti"

    # Even if user asks for cuda explicitly, missing working CuPy/Torch falls back to OpenCL cleanly
    policy_cuda = resolve_compute_policy("cuda", capabilities=caps)
    assert policy_cuda.effective_backend == "opencl"
    assert policy_cuda.gpu_device_name == "NVIDIA GeForce RTX 5060 Ti"
    assert policy_cuda.fallback_reason is not None


def test_graceful_cpu_fallback_when_no_gpu_or_disabled_by_env(monkeypatch: pytest.MonkeyPatch):
    empty_caps = _make_caps(
        opencl_devices=(),
        cupy_devices=(),
        torch_devices=(),
        pyfai_opencl_available=False,
    )
    for req in ("auto", "gpu", "opencl", "cuda", "cpu"):
        pol = resolve_compute_policy(req, capabilities=empty_caps)
        assert pol.gpu_active is False
        assert pol.effective_backend == "cpu"
        assert pol.pyfai_backend == "cpu"
        assert pol.array_backend == "cpu"
        if req != "cpu":
            assert pol.fallback_reason

    monkeypatch.setenv("SAXS_COMPUTE_BACKEND", "cpu")
    pol_env = resolve_compute_policy(None)
    assert pol_env.requested_backend == "cpu"
    assert pol_env.gpu_active is False

    with pytest.raises(ValueError, match="invalid compute backend"):
        resolve_compute_policy("tpu", capabilities=empty_caps)


def test_device_selector_matches_platform_device_and_name_substring():
    nv = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=36,
        memory_mb=16384,
        fp64_supported=True,
    )
    igpu = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="1:0",
        name="gfx1036",
        vendor="AMD",
        platform_name="AMD Accelerated Parallel Processing",
        platform_index=1,
        device_index=0,
        compute_units=1,
        memory_mb=36899,
        fp64_supported=True,
    )
    caps = _make_caps(opencl_devices=(nv, igpu))

    pol_substr = resolve_compute_policy("opencl", gpu_device="RTX 5060", capabilities=caps)
    assert pol_substr.opencl_target == (0, 0)
    assert pol_substr.gpu_device_name == "NVIDIA GeForce RTX 5060 Ti"

    pol_explicit = resolve_compute_policy("opencl", gpu_device="1:0", capabilities=caps)
    assert pol_explicit.opencl_target == (1, 0)
    assert pol_explicit.gpu_device_name == "gfx1036"

    pol_missing = resolve_compute_policy("opencl", gpu_device="NonExistentGPU", capabilities=caps)
    assert pol_missing.gpu_active is False
    assert pol_missing.fallback_reason is not None


# ---------------------------------------------------------------------------
# 2. Worker resolution (backward compatibility + auto physical cores)
# ---------------------------------------------------------------------------


def test_resolve_workers_preserves_explicit_one_and_scales_auto_smartly(
    monkeypatch: pytest.MonkeyPatch,
):
    caps16 = _make_caps(physical_cores=16, logical_cores=32)

    # Explicit integer 1 MUST ALWAYS stay 1
    assert resolve_workers(1, n_items=100, gpu_active=False, capabilities=caps16) == 1
    assert resolve_workers(1, n_items=100, gpu_active=True, capabilities=caps16) == 1
    assert resolve_workers(4, n_items=2, gpu_active=False, capabilities=caps16) == 4
    assert resolve_workers(99, n_items=100, gpu_active=False, capabilities=caps16) == 32

    # Auto / 0 selects physical cores capped by n_items and GPU safety ceiling
    assert resolve_workers("auto", n_items=100, gpu_active=False, capabilities=caps16) == 16
    assert resolve_workers(0, n_items=100, gpu_active=False, capabilities=caps16) == 16
    assert resolve_workers("auto", n_items=100, gpu_active=True, capabilities=caps16) == 8
    assert resolve_workers("auto", n_items=3, gpu_active=False, capabilities=caps16) == 3
    assert resolve_workers("auto", n_items=3, gpu_active=True, capabilities=caps16) == 3

    monkeypatch.setenv("SAXS_WORKERS", "6")
    assert resolve_workers(None, n_items=20, gpu_active=False, capabilities=caps16) == 6
    assert parse_workers_arg("auto") == "auto"
    assert parse_workers_arg("4") == 4

    for invalid in (True, False, -1, "bogus", 1.5):
        with pytest.raises(ValueError):
            resolve_workers(invalid, capabilities=caps16)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Live GPU vs CPU parity (pyFAI 1D OpenCL & 2D detector reduction)
# ---------------------------------------------------------------------------


def test_live_host_prefers_discrete_nvidia_gpu_when_present():
    clear_compute_cache()
    caps = detect_compute_capabilities(force_refresh=True)
    assert caps.cpu_physical_cores >= 1
    assert caps.cpu_logical_cores >= caps.cpu_physical_cores

    discrete_nv = [
        d for d in caps.opencl_devices if d.is_discrete and "nvidia" in d.name.lower()
    ]
    if discrete_nv:
        assert caps.recommended_opencl_device is not None
        assert caps.recommended_opencl_device.is_discrete is True
        assert "nvidia" in caps.recommended_opencl_device.name.lower()
        assert "gfx1036" not in caps.recommended_opencl_device.name.lower()


def test_live_pyfai_opencl_1d_parity_vs_cpu_and_runtime_fallback():
    pyFAI = pytest.importorskip("pyFAI")
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    caps = detect_compute_capabilities()
    if not caps.pyfai_opencl_available or caps.recommended_opencl_device is None:
        pytest.skip("No OpenCL pyFAI GPU available on host")

    # Build a smooth synthetic SAXS-like 2D ring image (typical ~10 cm^-1 scale)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(yy - h * 0.5, xx - w * 0.5)
    image = (10.0 * np.exp(-((rr - 40.0) ** 2) / 50.0) + 0.5).astype(np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[:8, :] = 1

    ai = AzimuthalIntegrator(
        dist=1.5,
        poni1=h * 172e-6 * 0.5,
        poni2=w * 172e-6 * 0.5,
        pixel1=172e-6,
        pixel2=172e-6,
        wavelength=4.13e-11,
    )
    assert pyFAI is not None

    for req_method in ("csr", ("full", "csr", "cython")):
        res_cpu, meta_cpu = integrate1d_with_policy(
            ai,
            image,
            200,
            requested_method=req_method,
            compute="cpu",
            unit="q_A^-1",
            mask=mask,
            correctSolidAngle=True,
        )
        res_gpu, meta_gpu = integrate1d_with_policy(
            ai,
            image,
            200,
            requested_method=req_method,
            compute="auto",
            unit="q_A^-1",
            mask=mask,
            correctSolidAngle=True,
        )
        assert meta_cpu.gpu_active is False
        assert meta_gpu.gpu_active is True
        assert meta_gpu.backend == "opencl"
        assert meta_gpu.opencl_device == (
            caps.recommended_opencl_device.platform_index,
            caps.recommended_opencl_device.device_index,
        )
        assert np.max(np.abs(np.asarray(res_gpu.radial) - np.asarray(res_cpu.radial))) == 0.0
        max_diff = float(
            np.max(np.abs(np.asarray(res_gpu.intensity) - np.asarray(res_cpu.intensity)))
        )
        assert max_diff < 1e-4

    # Custom/fake integrators pass requested_method through unchanged
    fake_ai = SimpleNamespace(
        integrate1d=lambda img, npt, **kw: SimpleNamespace(
            radial=np.linspace(0.01, 0.5, npt),
            intensity=np.ones(npt),
            seen_kwargs=kw,
        )
    )
    resolved_fake = resolve_pyfai_method("csr", compute="auto", integrator=fake_ai)
    assert resolved_fake.method == "csr"
    assert resolved_fake.gpu_active is False

    # Simulated runtime OpenCL error falls back automatically to CPU without crashing
    class _FlakyOpenCLIntegrator:
        __module__ = "pyFAI.integrator.azimuthal"

        def __init__(self) -> None:
            self.methods_seen: list[object] = []

        def integrate1d(self, img, npt, **kw):
            self.methods_seen.append(kw.get("method"))
            if len(self.methods_seen) == 1:
                raise RuntimeError("simulated OpenCL driver error")
            return SimpleNamespace(radial=np.linspace(0.01, 0.5, npt), intensity=np.full(npt, 7.0))

    flaky = _FlakyOpenCLIntegrator()
    out_res, out_meta = integrate1d_with_policy(
        flaky,
        image,
        64,
        requested_method="csr",
        compute="auto",
        unit="q_A^-1",
    )
    assert len(flaky.methods_seen) == 2
    assert out_meta.gpu_active is False
    assert out_meta.backend == "cpu"
    assert "fell back to CPU" in (out_meta.fallback_reason or "")
    np.testing.assert_allclose(out_res.intensity, 7.0)


def test_live_gpu_vs_cpu_2d_detector_reduction_parity_and_validation():
    caps = detect_compute_capabilities()
    policy_gpu = resolve_compute_policy("auto", capabilities=caps)
    if not policy_gpu.gpu_active or policy_gpu.array_backend == "cpu":
        pytest.skip("No GPU array backend available on host")

    rng = np.random.default_rng(1234)
    shape = (512, 512)  # 262,144 pixels >= DEFAULT_GPU_PIXEL_THRESHOLD
    sample = rng.uniform(50.0, 1500.0, size=shape).astype(np.float64)
    dark = rng.uniform(0.5, 4.0, size=shape).astype(np.float64)
    bg_raw = rng.uniform(10.0, 60.0, size=shape).astype(np.float64)
    flat = rng.uniform(0.9, 1.1, size=shape).astype(np.float64)
    flat[0, 0] = 0.0
    flat[0, 1] = np.nan

    # 1. normalize_detector_frame GPU vs CPU
    norm_cpu = normalize_detector_frame(
        sample,
        dark,
        image_exposure_s=10.0,
        dark_exposure_s=2.0,
        monitor=500.0,
        transmission=0.6,
        monitor_mode="rate",
        compute="cpu",
    )
    norm_gpu = normalize_detector_frame(
        sample,
        dark,
        image_exposure_s=10.0,
        dark_exposure_s=2.0,
        monitor=500.0,
        transmission=0.6,
        monitor_mode="rate",
        compute="auto",
    )
    np.testing.assert_allclose(norm_gpu.image, norm_cpu.image, rtol=1e-6, atol=1e-9)

    # 2. build_nist_net_image GPU vs CPU
    net_cpu = build_nist_net_image(
        sample,
        bg_raw,
        dark,
        sample_exposure_s=10.0,
        background_exposure_s=8.0,
        dark_exposure_s=2.0,
        sample_monitor=500.0,
        background_monitor=480.0,
        sample_transmission=0.6,
        monitor_mode="rate",
        alpha=0.95,
        compute="cpu",
    )
    net_gpu = build_nist_net_image(
        sample,
        bg_raw,
        dark,
        sample_exposure_s=10.0,
        background_exposure_s=8.0,
        dark_exposure_s=2.0,
        sample_monitor=500.0,
        background_monitor=480.0,
        sample_transmission=0.6,
        monitor_mode="rate",
        alpha=0.95,
        compute="auto",
    )
    np.testing.assert_allclose(net_gpu.image, net_cpu.image, rtol=1e-6, atol=1e-9)

    # 3. Fused reduce_detector_frame_gpu (including flat with zero/NaN) + read-only resident refs
    dark_ro = dark.copy()
    dark_ro.setflags(write=False)
    bg_norm_ro = normalize_detector_frame(
        bg_raw,
        dark,
        image_exposure_s=8.0,
        dark_exposure_s=2.0,
        monitor=480.0,
        transmission=1.0,
        monitor_mode="rate",
        compute="cpu",
    ).image.copy()
    bg_norm_ro.setflags(write=False)
    flat_ro = flat.copy()
    flat_ro.setflags(write=False)

    fused_gpu, used_backend = reduce_detector_frame_gpu(
        sample,
        dark_ro,
        dark_scale_sample=5.0,
        norm_sample=3000.0,
        background_normed=bg_norm_ro,
        alpha=0.95,
        k_factor=2.5,
        thickness_cm=0.1,
        flat=flat_ro,
        apply_flat=True,
        compute="auto",
        min_pixels=0,
        return_backend=True,
    )
    assert used_backend in {"cupy", "torch", "opencl"}
    expected_abs = build_absolute_detector_image(
        net_cpu.image,
        k_factor=2.5,
        thickness_cm=0.1,
        flat=flat,
        apply_flat=True,
        compute="cpu",
    )
    np.testing.assert_allclose(fused_gpu, expected_abs, rtol=1e-6, atol=1e-9, equal_nan=True)
    assert np.isnan(fused_gpu[0, 0]) and np.isnan(fused_gpu[0, 1])

    # 4. build_absolute_detector_image GPU vs CPU
    abs_gpu = build_absolute_detector_image(
        net_cpu.image,
        k_factor=2.5,
        thickness_cm=0.1,
        flat=flat_ro,
        apply_flat=True,
        compute="auto",
    )
    np.testing.assert_allclose(abs_gpu, expected_abs, rtol=1e-6, atol=1e-9, equal_nan=True)

    # 5. Non-finite sample input MUST still fail closed on GPU path
    bad_sample = sample.copy()
    bad_sample[10, 10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        reduce_detector_frame_gpu(
            bad_sample,
            dark_ro,
            dark_scale_sample=5.0,
            norm_sample=3000.0,
            compute="auto",
            min_pixels=0,
        )


# ---------------------------------------------------------------------------
# 4. End-to-end CalibrationSession & CLI hardware / auto-workers tests
# ---------------------------------------------------------------------------


def test_calibration_session_2d_batch_gpu_auto_workers_matches_cpu_serial(tmp_path: Path):
    pytest.importorskip("pyFAI")
    tifffile = pytest.importorskip("tifffile")
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    poni = tmp_path / "setup.poni"
    ai = AzimuthalIntegrator(
        dist=1.0,
        poni1=0.0055,
        poni2=0.0055,
        pixel1=172e-6,
        pixel2=172e-6,
        wavelength=1e-10,
    )
    ai.save(str(poni))

    shape = (64, 64)
    dark_p = tmp_path / "dark001.tif"
    bg_p = tmp_path / "BG001.tif"
    s1_p = tmp_path / "sample_001.tif"
    s2_p = tmp_path / "sample_002.tif"
    tifffile.imwrite(dark_p, np.full(shape, 2.0, dtype=np.float32), description="# Exposure_time 1.0 s\n")
    tifffile.imwrite(
        bg_p,
        np.full(shape, 12.0, dtype=np.float32),
        description="# Exposure_time 1.0 s\n# MON = 10\n# ABS = 1.0\n",
    )
    tifffile.imwrite(
        s1_p,
        np.full(shape, 62.0, dtype=np.float32),
        description="# Exposure_time 1.0 s\n# MON = 10\n# ABS = 0.5\n",
    )
    tifffile.imwrite(
        s2_p,
        np.full(shape, 87.0, dtype=np.float32),
        description="# Exposure_time 1.0 s\n# MON = 10\n# ABS = 0.5\n",
    )

    profile = CalibrationProfile(
        name="gpu_batch_test",
        k_factor=2.0,
        sample_thickness_cm=0.1,
        poni_path=str(poni),
        background_path=str(bg_p),
        dark_path=str(dark_p),
        npt=50,
        correct_solid_angle=False,
    )
    sess = CalibrationSession(profile)
    res_cpu = sess.calibrate_2d_batch(
        [s1_p, s2_p],
        tmp_path / "out_cpu",
        workers=1,
        compute="cpu",
    )
    res_auto = sess.calibrate_2d_batch(
        [s1_p, s2_p],
        tmp_path / "out_auto",
        workers="auto",
        compute="auto",
    )

    assert res_cpu.succeeded == 2 and res_auto.succeeded == 2
    assert res_cpu.workers_used == 1
    assert res_cpu.compute_backend == "cpu"
    assert res_auto.workers_used >= 1
    assert res_auto.workers_used <= 2
    assert res_auto.to_dict()["compute_backend"] == res_auto.compute_backend

    from saxsabs.io.parsers import read_external_1d_profile

    for cpu_item, auto_item in zip(res_cpu.items, res_auto.items, strict=True):
        p_cpu = read_external_1d_profile(cpu_item.output_paths["csv"])
        p_auto = read_external_1d_profile(auto_item.output_paths["csv"])
        np.testing.assert_allclose(p_auto["x"], p_cpu["x"], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(p_auto["i_abs"], p_cpu["i_abs"], rtol=1e-4, atol=1e-4)


def test_cli_workers_default_auto_and_hardware_subcommand(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    parser = build_parser()
    ns_1d = parser.parse_args(
        ["calibrate-1d-batch", "--k-factor", "2.0", "--inputs", "a.csv", "--output-dir", "out"]
    )
    assert ns_1d.workers == "auto"
    assert ns_1d.compute is None

    ns_2d = parser.parse_args(
        [
            "calibrate-2d-batch",
            "--profile",
            "p.json",
            "--inputs",
            "a.tif",
            "--output-dir",
            "out",
            "--compute",
            "cpu",
            "--workers",
            "3",
        ]
    )
    assert ns_2d.workers == 3
    assert ns_2d.compute == "cpu"

    ns_bl = parser.parse_args(
        [
            "bl19b2-abs2d",
            "--input-root",
            "in",
            "--poni",
            "g.poni",
            "--mu",
            "10.0",
            "--monitor-mode",
            "rate",
        ]
    )
    assert ns_bl.workers == "auto"
    assert ns_bl.compute is None

    # Text output of `saxsabs hardware`
    monkeypatch.setattr(sys, "argv", ["saxsabs", "hardware"])
    cli_main()
    text_out = capsys.readouterr().out
    assert "AbsSAXS Hardware & Compute Diagnostics" in text_out
    assert "RTX 5060 Ti" in text_out
    assert "physical cores" in text_out

    # JSON output of `saxsabs hardware --compute cpu --json`
    monkeypatch.setattr(sys, "argv", ["saxsabs", "hardware", "--compute", "cpu", "--json"])
    cli_main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["policy"]["effective_backend"] == "cpu"
    assert payload["capabilities"]["cpu"]["physical_cores"] >= 1
    assert "blackwell_sm120_status" in payload["capabilities"]


def test_bl19b2_integrate1d_gpu_parity_and_cross_backend_resume(tmp_path: Path):
    pytest.importorskip("pyFAI")
    pytest.importorskip("fabio")
    import csv
    import hashlib
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    from saxsabs.workflows import bl19b2_integrate1d as integration
    from saxsabs.workflows._bl19b2.common import _array_sha256, _write_edf_array

    def _build_real_pkg(root: Path) -> Path:
        pkg = root / "pkg"
        rel = Path("series") / "frame_001.tif"
        edf = pkg / "images_edf" / rel.parent / "frame_001_abs2d_cm-1.edf"
        meta_path = pkg / "metadata" / rel.parent / "frame_001_abs2d.json"
        mask_path = pkg / "masks" / "bl19b2_mask.npy"
        poni_path = pkg / "config" / "geometry" / "geometry.poni"
        manifest = pkg / "manifests" / "processing_manifest.csv"
        for p in (edf, meta_path, mask_path, poni_path, manifest):
            p.parent.mkdir(parents=True, exist_ok=True)

        shape = (64, 64)
        ai = AzimuthalIntegrator(
            dist=1.5,
            poni1=shape[0] * 172e-6 * 0.5,
            poni2=shape[1] * 172e-6 * 0.5,
            pixel1=172e-6,
            pixel2=172e-6,
            wavelength=4.13e-11,
        )
        ai.save(str(poni_path))
        mask = np.zeros(shape, dtype=np.uint8)
        np.save(mask_path, mask)

        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
        rr = np.hypot(yy - shape[0] * 0.5, xx - shape[1] * 0.5)
        img = (100.0 * np.exp(-((rr - 12.0) ** 2) / 18.0) + 5.0).astype(np.float32)

        poni_sha = hashlib.sha256(poni_path.read_bytes()).hexdigest()
        proc_payload = {
            "safe_poni_checksum_sha256": poni_sha,
            "correct_solid_angle_for_k": True,
            "polarization_factor": None,
        }
        proc_sig = integration._processing_signature_digest(proc_payload)
        frame_sig = "frame-sig-gpu-test"
        _write_edf_array(
            edf,
            img,
            header={
                "ProcessingSignature": proc_sig,
                "FrameSignature": frame_sig,
                "IntensityUnit": "cm^-1",
            },
        )
        edf_sha = hashlib.sha256(edf.read_bytes()).hexdigest()
        meta_doc = {
            "schema": "saxsabs.bl19b2_abs2d.v4",
            "processing_signature": proc_sig,
            "processing_signature_payload": proc_payload,
            "frame_signature": frame_sig,
            "intensity_unit": "cm^-1",
            "outputs": {
                "edf": edf.relative_to(pkg).as_posix(),
                "edf_sha256": edf_sha,
            },
            "output_image": {"sha256": _array_sha256(img)},
            "mask": {
                "npy": mask_path.relative_to(pkg).as_posix(),
                "checksum_sha256": integration._mask_checksum(mask),
            },
            "geometry": {"poni": poni_path.relative_to(pkg).as_posix()},
            "corrections_applied_in_image": {
                "dark": True,
                "background": True,
                "monitor": True,
                "transmission": True,
                "absolute_k": True,
                "thickness": True,
                "mask": False,
                "solid_angle": False,
                "polarization": False,
            },
            "recommended_reintegration": {
                "dark": None,
                "flat": None,
                "normalization_factor": 1.0,
                "correctSolidAngle": True,
                "polarization_factor": None,
                "do_not_repeat": [
                    "dark",
                    "background",
                    "transmission",
                    "monitor",
                    "thickness",
                    "K",
                ],
            },
        }
        meta_path.write_text(json.dumps(meta_doc), encoding="utf-8")
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["relative_path", "status", "edf", "metadata", "processing_signature"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "relative_path": rel.as_posix(),
                    "status": "processed",
                    "edf": edf.relative_to(pkg).as_posix(),
                    "metadata": meta_path.relative_to(pkg).as_posix(),
                    "processing_signature": proc_sig,
                }
            )
        return pkg

    import shutil

    pkg_cpu = _build_real_pkg(tmp_path / "run_cpu")
    pkg_gpu = tmp_path / "run_gpu" / "pkg"
    shutil.copytree(pkg_cpu, pkg_gpu)

    res_cpu = integration.run_bl19b2_integrate1d(
        integration.Integrate1DConfig(pkg_cpu, compute="cpu", workers=1)
    )
    res_gpu = integration.run_bl19b2_integrate1d(
        integration.Integrate1DConfig(pkg_gpu, compute="auto", workers="auto")
    )
    assert res_cpu["processed"] == 1 and res_gpu["processed"] == 1
    assert res_cpu["compute_backend"] == "cpu"
    assert res_gpu["run_signature"] == res_cpu["run_signature"]

    # Cross-backend resume: resume a CPU package on GPU/auto without invalidating SHA-256 signature
    resumed = integration.run_bl19b2_integrate1d(
        integration.Integrate1DConfig(pkg_cpu, compute="auto", workers="auto", resume=True)
    )
    assert resumed["skipped"] == 1
    assert resumed["processed"] == 0
    assert resumed["run_signature"] == res_cpu["run_signature"]

    # Numerical parity of 5500-point 1D CSR curve between CPU and GPU
    q_cpu, i_cpu = integration._read_profile(
        pkg_cpu / "integration" / "profiles" / "series" / "frame_001_abs1d_cm-1.csv", 5500
    )
    q_gpu, i_gpu = integration._read_profile(
        pkg_gpu / "integration" / "profiles" / "series" / "frame_001_abs1d_cm-1.csv", 5500
    )
    assert np.max(np.abs(q_gpu - q_cpu)) == 0.0
    assert float(np.max(np.abs(i_gpu - i_cpu))) < 1e-4


def test_import_saxsabs_and_compute_loads_zero_optional_gpu_dependencies():
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, PYTHONPATH=repo_src)
    code = (
        "import sys, saxsabs, saxsabs.core.compute; "
        "optional = ('pyopencl', 'cupy', 'torch', 'pyFAI', 'psutil', 'fabio', 'h5py', 'matplotlib'); "
        "loaded = [m for m in optional if m in sys.modules]; "
        "assert not loaded, f'unexpected eager optional deps: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 5. Round-2 hardening: honest backend reporting, dynamic sizing, & workbench wiring
# ---------------------------------------------------------------------------


def test_batch_1d_is_strictly_cpu_only_and_never_claims_gpu(tmp_path: Path):
    from saxsabs.core.execution_policy import RunPolicy

    q = np.linspace(0.01, 0.20, 25)
    p1 = tmp_path / "rel_001.csv"
    p1.write_text(
        "# intensity_state: relative\n"
        "Q_A^-1,I_rel,err_rel\n"
        + "\n".join(f"{x:.6f},{10.0 + x:.6f},0.1" for x in q)
        + "\n",
        encoding="utf-8",
    )
    profile = CalibrationProfile(
        name="cpu_only_1d_test",
        k_factor=2.5,
        sample_thickness_cm=0.1,
    )
    sess = CalibrationSession(profile)
    out_dir = tmp_path / "out_1d"

    for compute_req in ("auto", "gpu", "opencl"):
        res = sess.calibrate_1d_batch(
            [p1],
            out_dir / compute_req,
            workers="auto",
            compute=compute_req,
        )
        assert res.succeeded == 1
        assert res.compute_backend == "cpu"
        assert res.gpu_device is None
        assert res.gpu_frames == 0
        assert res.cpu_frames == 1
        assert res.fallback_reasons
        assert "CPU-only" in res.fallback_reasons[0]
        assert res.to_dict()["compute_backend"] == "cpu"
        assert res.to_dict()["gpu_device"] is None

    # All-skipped 1D batch also never claims GPU
    res_skip = sess.calibrate_1d_batch(
        [p1],
        out_dir / "auto",
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
        compute="auto",
    )
    assert res_skip.skipped == 1
    assert res_skip.succeeded == 0
    assert res_skip.compute_backend == "cpu"
    assert res_skip.gpu_device is None
    assert res_skip.gpu_frames == 0


def test_batch_2d_all_skipped_and_runtime_opencl_fallback_report_honestly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("pyFAI")
    tifffile = pytest.importorskip("tifffile")
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    from saxsabs.core.execution_policy import RunPolicy

    poni = tmp_path / "setup.poni"
    ai = AzimuthalIntegrator(
        dist=1.0,
        poni1=0.0055,
        poni2=0.0055,
        pixel1=172e-6,
        pixel2=172e-6,
        wavelength=1e-10,
    )
    ai.save(str(poni))

    shape = (64, 64)
    dark_p = tmp_path / "dark.tif"
    bg_p = tmp_path / "bg.tif"
    s1_p = tmp_path / "s1.tif"
    s2_p = tmp_path / "s2.tif"
    tifffile.imwrite(dark_p, np.full(shape, 2.0, dtype=np.float32), description="# Exposure_time 1.0 s\n")
    tifffile.imwrite(
        bg_p,
        np.full(shape, 12.0, dtype=np.float32),
        description="# Exposure_time 1.0 s\n# MON = 10\n# ABS = 1.0\n",
    )
    tifffile.imwrite(
        s1_p,
        np.full(shape, 62.0, dtype=np.float32),
        description="# Exposure_time 1.0 s\n# MON = 10\n# ABS = 0.5\n",
    )
    tifffile.imwrite(
        s2_p,
        np.full(shape, 82.0, dtype=np.float32),
        description="# Exposure_time 1.0 s\n# MON = 10\n# ABS = 0.5\n",
    )

    profile = CalibrationProfile(
        name="honest_2d_test",
        k_factor=2.0,
        sample_thickness_cm=0.1,
        poni_path=str(poni),
        background_path=str(bg_p),
        dark_path=str(dark_p),
        npt=50,
        correct_solid_angle=False,
    )
    sess = CalibrationSession(profile)
    out_dir = tmp_path / "out_2d"

    # First run populates outputs
    first = sess.calibrate_2d_batch([s1_p, s2_p], out_dir, compute="auto", workers=1)
    assert first.succeeded == 2

    # Second run skips everything -> MUST report "skipped", gpu_device=None, NEVER "opencl"
    second = sess.calibrate_2d_batch(
        [s1_p, s2_p],
        out_dir,
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
        compute="auto",
        workers="auto",
    )
    assert second.skipped == 2
    assert second.succeeded == 0
    assert second.compute_backend == "skipped"
    assert second.gpu_device is None
    assert second.gpu_frames == 0
    assert second.cpu_frames == 0

    # Empty sample list -> reports "none", gpu_device=None
    empty = sess.calibrate_2d_batch([], tmp_path / "out_empty", compute="auto")
    assert empty.compute_backend == "none"
    assert empty.gpu_device is None
    assert empty.gpu_frames == 0

    # Runtime OpenCL fallback on EVERY processed frame -> MUST report "cpu", gpu_device=None,
    # and non-empty fallback_reasons (NEVER claiming GPU!)
    nv_dev = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce Test GPU",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=16,
        memory_mb=8192,
        fp64_supported=True,
    )
    gpu_caps = _make_caps(opencl_devices=(nv_dev,))
    fake_gpu_policy = resolve_compute_policy("auto", capabilities=gpu_caps)
    assert fake_gpu_policy.gpu_active is True

    class _AlwaysFailingOpenCLIntegrator:
        __module__ = "pyFAI.integrator.azimuthal"

        def integrate1d(self, image, npt, **kwargs):
            method = kwargs.get("method")
            if "opencl" in str(method).lower():
                raise RuntimeError("simulated OpenCL kernel failure")
            return SimpleNamespace(
                radial=np.linspace(0.01, 0.5, int(npt)),
                intensity=np.full(int(npt), 12.0, dtype=np.float64),
                method="cython-fallback",
            )

    monkeypatch.setattr(sess, "resolve_compute_policy", lambda **_kw: fake_gpu_policy)
    monkeypatch.setattr(
        compute_mod,
        "resolve_pyfai_method",
        lambda *_a, **_kw: compute_mod.PyFAIMethodResolution(
            method="opencl-simulated",
            fallback_method=("bbox", "csr", "cython"),
            backend="opencl",
            gpu_active=True,
            opencl_device=(0, 0),
            device_name="NVIDIA GeForce Test GPU",
        ),
    )

    fb_res = sess.calibrate_2d_batch(
        [s1_p, s2_p],
        tmp_path / "out_fallback",
        compute="auto",
        workers=1,
        integrator=_AlwaysFailingOpenCLIntegrator(),
    )
    assert fb_res.succeeded == 2
    assert fb_res.compute_backend == "cpu"
    assert fb_res.gpu_device is None
    assert fb_res.gpu_frames == 0
    assert fb_res.cpu_frames == 2
    assert fb_res.fallback_reasons
    assert any("fell back to CPU" in msg for msg in fb_res.fallback_reasons)
    assert fb_res.to_dict()["compute_backend"] == "cpu"
    assert fb_res.to_dict()["gpu_device"] is None


def test_bl19b2_integrate1d_all_skipped_and_runtime_fallback_report_honestly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("pyFAI")
    pytest.importorskip("fabio")
    import csv
    import hashlib
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    from saxsabs.workflows import bl19b2_integrate1d as integration
    from saxsabs.workflows._bl19b2.common import _array_sha256, _write_edf_array

    pkg = tmp_path / "pkg"
    rel = Path("series") / "frame_001.tif"
    edf = pkg / "images_edf" / rel.parent / "frame_001_abs2d_cm-1.edf"
    meta_path = pkg / "metadata" / rel.parent / "frame_001_abs2d.json"
    mask_path = pkg / "masks" / "bl19b2_mask.npy"
    poni_path = pkg / "config" / "geometry" / "geometry.poni"
    manifest = pkg / "manifests" / "processing_manifest.csv"
    for p in (edf, meta_path, mask_path, poni_path, manifest):
        p.parent.mkdir(parents=True, exist_ok=True)

    shape = (32, 32)
    ai = AzimuthalIntegrator(
        dist=1.5,
        poni1=shape[0] * 172e-6 * 0.5,
        poni2=shape[1] * 172e-6 * 0.5,
        pixel1=172e-6,
        pixel2=172e-6,
        wavelength=4.13e-11,
    )
    ai.save(str(poni_path))
    mask = np.zeros(shape, dtype=np.uint8)
    np.save(mask_path, mask)
    img = np.full(shape, 15.0, dtype=np.float32)

    poni_sha = hashlib.sha256(poni_path.read_bytes()).hexdigest()
    proc_payload = {
        "safe_poni_checksum_sha256": poni_sha,
        "correct_solid_angle_for_k": True,
        "polarization_factor": None,
    }
    proc_sig = integration._processing_signature_digest(proc_payload)
    frame_sig = "frame-sig-honest"
    _write_edf_array(
        edf,
        img,
        header={
            "ProcessingSignature": proc_sig,
            "FrameSignature": frame_sig,
            "IntensityUnit": "cm^-1",
        },
    )
    edf_sha = hashlib.sha256(edf.read_bytes()).hexdigest()
    meta_doc = {
        "schema": "saxsabs.bl19b2_abs2d.v4",
        "processing_signature": proc_sig,
        "processing_signature_payload": proc_payload,
        "frame_signature": frame_sig,
        "intensity_unit": "cm^-1",
        "outputs": {"edf": edf.relative_to(pkg).as_posix(), "edf_sha256": edf_sha},
        "output_image": {"sha256": _array_sha256(img)},
        "mask": {
            "npy": mask_path.relative_to(pkg).as_posix(),
            "checksum_sha256": integration._mask_checksum(mask),
        },
        "geometry": {"poni": poni_path.relative_to(pkg).as_posix()},
        "corrections_applied_in_image": {
            "dark": True,
            "background": True,
            "monitor": True,
            "transmission": True,
            "absolute_k": True,
            "thickness": True,
            "mask": False,
            "solid_angle": False,
            "polarization": False,
        },
        "recommended_reintegration": {
            "dark": None,
            "flat": None,
            "normalization_factor": 1.0,
            "correctSolidAngle": True,
            "polarization_factor": None,
            "do_not_repeat": ["dark", "background", "transmission", "monitor", "thickness", "K"],
        },
    }
    meta_path.write_text(json.dumps(meta_doc), encoding="utf-8")
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["relative_path", "status", "edf", "metadata", "processing_signature"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "relative_path": rel.as_posix(),
                "status": "processed",
                "edf": edf.relative_to(pkg).as_posix(),
                "metadata": meta_path.relative_to(pkg).as_posix(),
                "processing_signature": proc_sig,
            }
        )

    # Simulate an OpenCL runtime failure during integration -> MUST report "cpu", gpu_device=None
    nv_dev = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce Test GPU",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=16,
        memory_mb=8192,
        fp64_supported=True,
    )
    gpu_policy = resolve_compute_policy("auto", capabilities=_make_caps(opencl_devices=(nv_dev,)))

    class _FlakyAI:
        __module__ = "pyFAI.integrator.azimuthal"

        def integrate1d(self, _image, npt, **kwargs):
            if "opencl" in str(kwargs.get("method")).lower():
                raise RuntimeError("simulated BL19B2 OpenCL failure")
            return SimpleNamespace(
                radial=np.linspace(0.01, 0.5, int(npt)),
                intensity=np.full(int(npt), 15.0, dtype=np.float64),
            )

    monkeypatch.setattr(integration, "resolve_compute_policy", lambda *_a, **_kw: gpu_policy)
    monkeypatch.setattr(integration, "_load_integrator", lambda _p: _FlakyAI())
    monkeypatch.setattr(
        compute_mod,
        "resolve_pyfai_method",
        lambda *_a, **_kw: compute_mod.PyFAIMethodResolution(
            method="opencl-simulated",
            fallback_method=("bbox", "csr", "cython"),
            backend="opencl",
            gpu_active=True,
            opencl_device=(0, 0),
            device_name="NVIDIA GeForce Test GPU",
        ),
    )

    first = integration.run_bl19b2_integrate1d(
        integration.Integrate1DConfig(pkg, compute="auto", workers=1)
    )
    assert first["processed"] == 1
    assert first["compute_backend"] == "cpu"
    assert first["gpu_device"] is None
    assert first["gpu_frames"] == 0
    assert first["cpu_frames"] == 1
    assert "fell back to CPU" in (first["fallback_reason"] or "")

    # Second run skips all frames -> MUST report "skipped", gpu_device=None
    resumed = integration.run_bl19b2_integrate1d(
        integration.Integrate1DConfig(pkg, compute="auto", workers="auto", resume=True)
    )
    assert resumed["skipped"] == 1
    assert resumed["processed"] == 0
    assert resumed["compute_backend"] == "skipped"
    assert resumed["gpu_device"] is None
    assert resumed["gpu_frames"] == 0
    assert resumed["cpu_frames"] == 0


def test_reduce_detector_frame_gpu_runtime_fallback_details_and_batch_summary(
    monkeypatch: pytest.MonkeyPatch,
):
    nv_dev = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce Test GPU",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=16,
        memory_mb=8192,
        fp64_supported=True,
    )
    gpu_policy = resolve_compute_policy("auto", capabilities=_make_caps(opencl_devices=(nv_dev,)))
    monkeypatch.setattr(
        compute_mod,
        "_get_opencl_executor",
        lambda _target: (_ for _ in ()).throw(RuntimeError("simulated OCL OOM")),
    )
    sample = np.full((32, 32), 50.0, dtype=np.float64)
    dark = np.full((32, 32), 2.0, dtype=np.float64)
    out, details = reduce_detector_frame_gpu(
        sample,
        dark,
        dark_scale_sample=1.0,
        norm_sample=4.0,
        policy=gpu_policy,
        min_pixels=0,
        return_details=True,
    )
    assert isinstance(details, ArrayExecutionDetails)
    assert details.backend == "cpu"
    assert details.gpu_active is False
    assert details.device_name is None
    assert "fell back to CPU" in (details.fallback_reason or "")
    np.testing.assert_allclose(out, 12.0)

    # Verify summarize_batch_compute across mixed/skipped/cpu/gpu cases
    mixed = summarize_batch_compute(
        ["opencl", "cpu"],
        gpu_devices=["NVIDIA GeForce GTX 1070", None],
        policy=gpu_policy,
        fallback_reasons=["frame 2 fell back"],
    )
    assert mixed["compute_backend"] == "mixed"
    assert mixed["gpu_frames"] == 1
    assert mixed["cpu_frames"] == 1
    assert mixed["gpu_device"] == "NVIDIA GeForce GTX 1070"

    skipped_only = summarize_batch_compute([], skipped_count=5, policy=gpu_policy)
    assert skipped_only["compute_backend"] == "skipped"
    assert skipped_only["gpu_device"] is None
    assert skipped_only["gpu_frames"] == 0


def test_dynamic_worker_and_vram_sizing_scales_from_queried_hardware():
    # 32-core / 128 GiB host CPU scales beyond 16 up to physical cores (no hardcoded 16!)
    caps_32 = ComputeCapabilities(
        **{
            **_make_caps(physical_cores=32, logical_cores=64).__dict__,
            "host_memory_mb": 131_072,
        }
    )
    assert resolve_workers("auto", n_items=100, gpu_active=False, capabilities=caps_32) == 32

    # 16-core / 4 GiB RAM host caps CPU workers dynamically by host RAM
    caps_low_ram = ComputeCapabilities(
        **{
            **_make_caps(physical_cores=16, logical_cores=32).__dict__,
            "host_memory_mb": 4096,
        }
    )
    assert resolve_workers("auto", n_items=100, gpu_active=False, capabilities=caps_low_ram) == 4

    # 16-core / 64 GiB host + 4 GiB VRAM discrete GPU caps GPU workers to 4 from queried VRAM
    gpu_4gb = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce GTX 1650",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=14,
        memory_mb=4096,
        fp64_supported=True,
    )
    caps_4gb = ComputeCapabilities(
        **{
            **_make_caps(physical_cores=16, logical_cores=32, opencl_devices=(gpu_4gb,)).__dict__,
            "host_memory_mb": 65_536,
        }
    )
    assert resolve_workers("auto", n_items=100, gpu_active=True, capabilities=caps_4gb) == 4

    # Blackwell readiness distinguishes verified host GPU vs installed Blackwell GPU
    gtx_1070 = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce GTX 1070",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=15,
        memory_mb=8191,
        fp64_supported=True,
    )
    status_1070 = assess_blackwell_sm120_readiness(
        opencl_devices=(gtx_1070,),
        cupy_meta={"sm120_ready": False},
        torch_meta={"sm120_ready": False},
    )
    assert status_1070["ready"] is True
    assert status_1070["host_blackwell_gpu_present"] is False
    assert status_1070["verified_host_gpus"] == ["NVIDIA GeForce GTX 1070"]


def test_workbench_default_workers_and_integrate1d_sector_use_compute_policy(
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("fabio")
    pytest.importorskip("pyFAI")
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "SASAbs.py"
    spec = importlib.util.spec_from_file_location("saxsabs_workbench_gpu_test", script_path)
    assert spec is not None and spec.loader is not None
    wb_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = wb_mod
    spec.loader.exec_module(wb_mod)

    app = wb_mod.SAXSAbsWorkbenchApp.__new__(wb_mod.SAXSAbsWorkbenchApp)

    # 1. default_batch_workers derives dynamically from compute policy & resolve_workers
    caps_gpu = _make_caps(
        physical_cores=16,
        logical_cores=32,
        opencl_devices=(
            compute_mod._make_gpu_device_info(
                backend="opencl",
                device_id="0:0",
                name="NVIDIA GeForce GTX 1070",
                vendor="NVIDIA Corporation",
                platform_name="NVIDIA CUDA",
                platform_index=0,
                device_index=0,
                compute_units=15,
                memory_mb=8191,
                fp64_supported=True,
            ),
        ),
    )
    pol_gpu = resolve_compute_policy("auto", capabilities=caps_gpu)
    monkeypatch.setattr(wb_mod, "resolve_compute_policy", lambda *_a, **_kw: pol_gpu)
    monkeypatch.setattr(
        wb_mod,
        "resolve_workers",
        lambda w, n=None, **kw: resolve_workers(w, n, capabilities=caps_gpu, **kw),
    )
    assert app.default_batch_workers() == 8

    # 2. integrate1d_sector routes through integrate1d_with_policy (single & wrapped segments)
    policy_calls: list[dict[str, object]] = []

    def _spy_integrate1d(ai, img, npt, **kwargs):
        policy_calls.append({"ai": ai, "npt": npt, **kwargs})
        res = SimpleNamespace(
            radial=np.array([0.01, 0.02, 0.03]),
            intensity=np.array([4.0, 5.0, 6.0]),
            sigma=np.array([0.1, 0.1, 0.1]),
            count=np.array([10.0, 10.0, 10.0]),
        )
        meta = compute_mod.PyFAIMethodResolution(
            method="opencl-test",
            fallback_method=("bbox", "csr", "cython"),
            backend="opencl",
            gpu_active=True,
            opencl_device=(0, 0),
            device_name="NVIDIA GeForce GTX 1070",
        )
        return res, meta

    monkeypatch.setattr(wb_mod, "integrate1d_with_policy", _spy_integrate1d)
    fake_ai = object()
    img = np.ones((8, 8), dtype=np.float64)

    res1, s1, s2, wrap1, metas1 = app.integrate1d_sector(
        fake_ai, img, 100, -20.0, 20.0, return_resolution=True
    )
    assert wrap1 is False
    assert (s1, s2) == (-20.0, 20.0)
    assert len(metas1) == 1 and metas1[0].backend == "opencl"
    assert len(policy_calls) == 1
    assert policy_calls[0]["compute"] == "auto"
    assert policy_calls[0]["azimuth_range"] == (-20.0, 20.0)

    # Wrapped sector across +-180 splits into 2 policy-routed segments and merges them
    res2, _, _, wrap2, metas2 = app.integrate1d_sector(
        fake_ai, img, 100, 170.0, -170.0, return_resolution=True
    )
    assert wrap2 is True
    assert len(metas2) == 2
    assert len(policy_calls) == 3
    np.testing.assert_allclose(res2.intensity, [4.0, 5.0, 6.0])


# ---------------------------------------------------------------------------
# 6. Round-3 GPU default acceleration: gfx1036 avoidance, VRAM batching, & Porod invariant
# ---------------------------------------------------------------------------


def test_auto_policy_strictly_avoids_sole_integrated_gfx1036_and_honors_pci_vendor_id():
    # Even if ONLY AMD gfx1036 (36 GiB shared RAM, 1 CU) is present, auto MUST NOT select it!
    sole_igpu = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="gfx1036",
        vendor="Advanced Micro Devices, Inc.",
        platform_name="AMD Accelerated Parallel Processing",
        platform_index=0,
        device_index=0,
        compute_units=1,
        memory_mb=36899,
        fp64_supported=True,
        host_unified_memory=True,
    )
    caps_igpu_only = ComputeCapabilities(
        **{
            **_make_caps(opencl_devices=(sole_igpu,)).__dict__,
            "recommended_gpu": None,
            "recommended_opencl_device": None,
            "recommended_array_device": None,
        }
    )
    pol_auto = resolve_compute_policy("auto", capabilities=caps_igpu_only)
    assert pol_auto.gpu_active is False
    assert pol_auto.effective_backend == "cpu"
    assert pol_auto.opencl_target is None

    # PCI vendor_id == 0x10DE is classified as discrete NVIDIA even with minimal vendor text
    assert classify_gpu_device("Generic Graphics Device", vendor_id=0x10DE) == (True, False)


def test_vram_batch_sizing_and_batched_masked_2d_reduction_gpu_vs_cpu_parity():
    from saxsabs import compute_vram_batch_size, query_gpu_vram_bytes, reduce_detector_batch_gpu

    pol_auto = resolve_compute_policy("auto")
    free_b, total_b = query_gpu_vram_bytes(pol_auto)
    if pol_auto.gpu_active:
        assert total_b > 0
    batch_sz = compute_vram_batch_size(512 * 512, bytes_per_element=40, max_batch=32, policy=pol_auto)
    assert 1 <= batch_sz <= 32

    rng = np.random.default_rng(202612)
    stack = rng.uniform(80.0, 1200.0, size=(4, 256, 256)).astype(np.float64)
    dark = rng.uniform(1.0, 4.0, size=(256, 256)).astype(np.float64)
    bg_norm = rng.uniform(0.002, 0.015, size=(256, 256)).astype(np.float64)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[0:4, 0:4] = 1
    # Inject hot/NaN masked pixels: masked pixels must not fail closed and must be filled cleanly
    stack_masked = stack.copy()
    stack_masked[:, 0:2, 0:2] = np.nan

    abs_cpu, norm_cpu, det_cpu = reduce_detector_batch_gpu(
        stack_masked,
        dark,
        dark_scales=[1.0, 1.2, 0.8, 1.5],
        norm_samples=[500.0, 520.0, 480.0, 510.0],
        background_normed=bg_norm,
        alpha=0.98,
        k_factor=2.4,
        thicknesses_cm=[0.10, 0.11, 0.09, 0.12],
        mask=mask,
        masked_fill=np.nan,
        return_sample_normed=True,
        compute="cpu",
        min_pixels=0,
    )
    abs_gpu, norm_gpu, det_gpu = reduce_detector_batch_gpu(
        stack_masked,
        dark,
        dark_scales=[1.0, 1.2, 0.8, 1.5],
        norm_samples=[500.0, 520.0, 480.0, 510.0],
        background_normed=bg_norm,
        alpha=0.98,
        k_factor=2.4,
        thicknesses_cm=[0.10, 0.11, 0.09, 0.12],
        mask=mask,
        masked_fill=np.nan,
        return_sample_normed=True,
        compute="auto",
        min_pixels=0,
    )
    assert det_cpu.backend == "cpu"
    if pol_auto.array_backend != "cpu":
        assert det_gpu.gpu_active is True
        assert det_gpu.backend in {"cupy", "torch", "opencl"}
        assert "gfx1036" not in (det_gpu.device_name or "").lower()
    np.testing.assert_allclose(abs_gpu, abs_cpu, rtol=1e-11, atol=1e-11, equal_nan=True)
    np.testing.assert_allclose(norm_gpu, norm_cpu, rtol=1e-11, atol=1e-11, equal_nan=True)
    assert np.all(np.isnan(abs_gpu[:, 0:4, 0:4]))


def test_porod_invariant_gpu_vs_cpu_parity_missingness_and_tail_analysis():
    from saxsabs import compute_porod_invariant, compute_porod_invariant_batch

    q = np.linspace(0.01, 0.50, 2000, dtype=np.float64)
    kp_true = 1.2e-4
    bg_true = 0.015
    # Analytic Porod-dominated curve I(q) = kp / q^4 + bg at high q, smooth Guinier rolloff at low q
    i_curve = kp_true / np.power(np.hypot(q, 0.03), 4) + bg_true
    err_curve = 0.01 * i_curve
    abs_meta = {"intensity_state": "absolute_cm^-1", "intensity_unit": "1/cm"}

    res_cpu = compute_porod_invariant(
        q,
        i_curve,
        err_curve,
        sample_profile=abs_meta,
        q_window=(0.01, 0.50),
        porod_q_window=(0.30, 0.50),
        include_porod_tail=True,
        compute="cpu",
    )
    res_gpu = compute_porod_invariant(
        q,
        i_curve,
        err_curve,
        sample_profile=abs_meta,
        q_window=(0.01, 0.50),
        porod_q_window=(0.30, 0.50),
        include_porod_tail=True,
        compute="auto",
        min_points_for_gpu=64,
    )
    assert res_cpu.compute_backend == "cpu"
    pol = resolve_compute_policy("auto")
    if pol.array_backend in {"cupy", "opencl"}:
        assert res_gpu.gpu_active is True
        assert res_gpu.compute_backend in {"cupy", "opencl"}
        assert "gfx1036" not in (res_gpu.gpu_device or "").lower()

    assert res_gpu.q_window_integral == pytest.approx(res_cpu.q_window_integral, rel=1e-12)
    assert res_gpu.q_window_uncertainty == pytest.approx(res_cpu.q_window_uncertainty, rel=1e-12)
    assert res_gpu.invariant_q_star == pytest.approx(res_cpu.invariant_q_star, rel=1e-12)
    assert res_gpu.porod_constant == pytest.approx(res_cpu.porod_constant, rel=1e-11)
    assert res_gpu.porod_background == pytest.approx(bg_true, rel=2e-2)
    assert res_gpu.total_integral is not None and res_gpu.total_integral > res_gpu.q_window_integral
    assert res_gpu.specific_surface_cm_inv is not None and res_gpu.specific_surface_cm_inv > 0

    # Missing uncertainty stays explicitly None (never fabricated as zero)
    err_partial = err_curve.copy()
    err_partial[100] = np.nan
    res_missing = compute_porod_invariant(
        q, i_curve, err_partial, sample_profile=abs_meta, compute="auto"
    )
    assert res_missing.q_window_uncertainty is None
    assert res_missing.invariant_q_star_uncertainty is None

    # Multi-curve batch (64 curves x 2000 q-points) GPU vs CPU parity
    scales = np.linspace(0.5, 2.5, 64, dtype=np.float64)[:, None]
    batch_i = scales * i_curve[None, :]
    batch_e = scales * err_curve[None, :]
    b_cpu = compute_porod_invariant_batch(
        q,
        batch_i,
        batch_e,
        sample_profile=abs_meta,
        porod_q_window=(0.30, 0.50),
        include_porod_tail=True,
        compute="cpu",
    )
    b_gpu = compute_porod_invariant_batch(
        q,
        batch_i,
        batch_e,
        sample_profile=abs_meta,
        porod_q_window=(0.30, 0.50),
        include_porod_tail=True,
        compute="auto",
    )
    np.testing.assert_allclose(b_gpu.q_window_integrals, b_cpu.q_window_integrals, rtol=1e-12)
    np.testing.assert_allclose(b_gpu.q_window_uncertainties, b_cpu.q_window_uncertainties, rtol=1e-12)
    assert b_gpu.porod_constants is not None and b_cpu.porod_constants is not None
    np.testing.assert_allclose(b_gpu.porod_constants, b_cpu.porod_constants, rtol=1e-11)


# ---------------------------------------------------------------------------
# 7. Adversarial edge-cases, ValueError preservation, & multithreaded safety
# ---------------------------------------------------------------------------


def test_gpu_reduction_and_scale_adversarial_edge_cases_and_valueerror_preservation():
    from saxsabs import reduce_detector_batch_gpu
    from saxsabs.core.compute import scale_detector_image_gpu

    pol_ocl = resolve_compute_policy("opencl")
    pol_auto = resolve_compute_policy("auto")
    policies = [resolve_compute_policy("cpu")]
    if pol_auto.array_backend != "cpu":
        policies.append(pol_auto)
    if pol_ocl.array_backend == "opencl":
        policies.append(pol_ocl)

    # Empty frames MUST raise ValueError (never hit OpenCL INVALID_GLOBAL_WORK_SIZE)
    with pytest.raises(ValueError, match="empty"):
        reduce_detector_frame_gpu(
            np.empty((0, 0), dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
            dark_scale_sample=1.0,
            norm_sample=1.0,
            compute="auto",
            min_pixels=0,
        )
    with pytest.raises(ValueError, match="non-empty"):
        reduce_detector_batch_gpu(
            np.empty((2, 0, 8), dtype=np.float64),
            np.empty((0, 8), dtype=np.float64),
            dark_scales=[1.0, 1.0],
            norm_samples=[1.0, 1.0],
            compute="auto",
            min_pixels=0,
        )

    # Validation errors MUST NOT be swallowed or accept bools / non-finite scalars
    one = np.ones((4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="not bool"):
        reduce_detector_frame_gpu(
            one, one, dark_scale_sample=True, norm_sample=1.0, compute="auto", min_pixels=0
        )
    with pytest.raises(ValueError, match="background dark scale"):
        reduce_detector_frame_gpu(
            one,
            one,
            dark_scale_sample=1.0,
            norm_sample=1.0,
            background_raw=one,
            dark_scale_background=float("nan"),
            norm_background=1.0,
            compute="auto",
            min_pixels=0,
        )
    with pytest.raises(ValueError, match="thickness_cm"):
        scale_detector_image_gpu(one, k_factor=2.0, thickness_cm=0.0, compute="auto", min_pixels=0)
    with pytest.raises(ValueError, match="not bool"):
        scale_detector_image_gpu(one, k_factor=True, thickness_cm=0.1, compute="auto", min_pixels=0)

    # Empty scale returns empty float64 array safely without touching OpenCL
    empty_scaled = scale_detector_image_gpu(
        np.empty((0, 4), dtype=np.float64),
        k_factor=2.0,
        thickness_cm=0.1,
        compute="auto",
        min_pixels=0,
    )
    assert empty_scaled.shape == (0, 4)

    # 1x1 pixel, all-masked, uint16, negative-stride non-contiguous, read-only views
    rng = np.random.default_rng(777)
    base_u16 = rng.integers(50, 1500, size=(32, 32), dtype=np.uint16)
    dark_i32 = rng.integers(1, 10, size=(32, 32), dtype=np.int32)
    flat_neg = rng.uniform(0.8, 1.2, size=(32, 32))[::-1, ::-1]
    sample_neg = base_u16[::-1, ::-1]
    dark_ro = np.ascontiguousarray(dark_i32, dtype=np.float64)
    dark_ro.setflags(write=False)

    ref = reduce_detector_frame_gpu(
        sample_neg,
        dark_ro,
        dark_scale_sample=1.5,
        norm_sample=125.0,
        k_factor=2.2,
        thickness_cm=0.1,
        flat=flat_neg,
        compute="cpu",
        min_pixels=0,
    )
    for pol in policies:
        out = reduce_detector_frame_gpu(
            sample_neg,
            dark_ro,
            dark_scale_sample=1.5,
            norm_sample=125.0,
            k_factor=2.2,
            thickness_cm=0.1,
            flat=flat_neg,
            policy=pol,
            min_pixels=0,
        )
        np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)

        # 1-pixel frame parity
        out_1px = reduce_detector_frame_gpu(
            np.array([[100]], dtype=np.uint16),
            np.array([[10]], dtype=np.uint16),
            dark_scale_sample=2.0,
            norm_sample=4.0,
            policy=pol,
            min_pixels=0,
        )
        np.testing.assert_allclose(out_1px, [[20.0]], rtol=1e-12, atol=1e-12)

        # All-masked frame with NaN pixels succeeds cleanly and fills masked_fill
        all_nan = np.full((8, 8), np.nan, dtype=np.float64)
        all_mask = np.ones((8, 8), dtype=np.uint8)
        out_masked = reduce_detector_frame_gpu(
            all_nan,
            all_nan,
            dark_scale_sample=1.0,
            norm_sample=1.0,
            mask=all_mask,
            masked_fill=np.nan,
            policy=pol,
            min_pixels=0,
        )
        assert out_masked.shape == (8, 8)
        assert np.all(np.isnan(out_masked))

        # Unmasked all-NaN raises ValueError cleanly
        with pytest.raises(ValueError, match="non-finite"):
            reduce_detector_frame_gpu(
                all_nan,
                np.ones((8, 8)),
                dark_scale_sample=1.0,
                norm_sample=1.0,
                policy=pol,
                min_pixels=0,
            )


def test_porod_invariant_edge_cases_opencl_caching_and_valueerror_preservation():
    from saxsabs import compute_porod_invariant, compute_porod_invariant_batch
    from saxsabs.core import porod_invariant as pi_mod

    abs_meta = {"intensity_state": "absolute_cm^-1", "intensity_unit": "1/cm"}
    q = np.linspace(0.01, 0.40, 256, dtype=np.float64)
    i_ok = 1e-4 / np.power(np.hypot(q, 0.03), 4) + 0.01

    # Empty, 1-point, all-NaN curves MUST raise ValueError
    with pytest.raises(ValueError, match="empty"):
        compute_porod_invariant(np.array([]), np.array([]), sample_profile=abs_meta)
    with pytest.raises(ValueError, match="at least 3"):
        compute_porod_invariant(np.array([0.05]), np.array([1.0]), sample_profile=abs_meta)
    with pytest.raises(ValueError, match="at least 3"):
        compute_porod_invariant(q, np.full_like(q, np.nan), sample_profile=abs_meta)

    # Non-bool allow_relative MUST raise ValueError (not silently coerce truthy strings/ints)
    with pytest.raises(ValueError, match="allow_relative must be a bool"):
        compute_porod_invariant(q, i_ok, allow_relative="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allow_relative must be a bool"):
        compute_porod_invariant_batch(q, i_ok[None, :], allow_relative=1)  # type: ignore[arg-type]

    # Non-finite intensity in batch MUST raise ValueError even on GPU path
    i_bad = np.vstack([i_ok, i_ok])
    i_bad[1, 10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_porod_invariant_batch(
            q, i_bad, sample_profile=abs_meta, compute="auto", min_elements_for_gpu=1
        )

    # Negative-stride / integer batch parity across CPU, auto (CuPy), and explicit OpenCL
    i_int = np.round(np.vstack([i_ok, 1.5 * i_ok]) * 100.0).astype(np.int32)[::-1, :]
    e_neg = (0.05 * i_int.astype(np.float64))[::-1, :]
    res_cpu = compute_porod_invariant_batch(
        q, i_int, e_neg, sample_profile=abs_meta, compute="cpu"
    )
    for mode in ("auto", "opencl"):
        pol = resolve_compute_policy(mode)
        res = compute_porod_invariant_batch(
            q, i_int, e_neg, sample_profile=abs_meta, policy=pol, min_elements_for_gpu=1
        )
        np.testing.assert_allclose(res.q_window_integrals, res_cpu.q_window_integrals, rtol=1e-12)
        np.testing.assert_allclose(
            res.q_window_uncertainties, res_cpu.q_window_uncertainties, rtol=1e-12
        )
        if mode == "opencl" and pol.array_backend == "opencl":
            assert res.compute_backend == "opencl"
            assert pol.opencl_target in pi_mod._OPENCL_POROD_CACHE


def test_integrate1d_with_policy_preserves_valueerror_without_gpu_fallback():
    class _ShapeCheckingPyFAIDouble:
        __module__ = "pyFAI.integrator.azimuthal"

        def __init__(self) -> None:
            self.calls = 0

        def integrate1d(self, image, npt, **kwargs):
            self.calls += 1
            raise ValueError("shape mismatch between image and mask")

    ai_double = _ShapeCheckingPyFAIDouble()
    with pytest.raises(ValueError, match="shape mismatch"):
        integrate1d_with_policy(
            ai_double,
            np.ones((16, 16), dtype=np.float32),
            32,
            requested_method="csr",
            compute="auto",
        )
    # ValueError must NOT trigger a second CPU retry!
    assert ai_double.calls == 1

    with pytest.raises(ValueError, match="empty"):
        integrate1d_with_policy(ai_double, np.empty((0, 0)), 32, compute="cpu")
    with pytest.raises(ValueError, match="npt"):
        integrate1d_with_policy(ai_double, np.ones((4, 4)), 0, compute="cpu")
    with pytest.raises(ValueError, match="not bool"):
        integrate1d_with_policy(ai_double, np.ones((4, 4)), True, compute="cpu")


def test_multithreaded_gpu_concurrency_reduction_porod_and_pyfai():
    from concurrent.futures import ThreadPoolExecutor

    from saxsabs import compute_porod_invariant_batch

    # 1. Concurrent OpenCL + CuPy 2D reduction with non-contiguous writable arrays
    rng = np.random.default_rng(202606)
    shape = (128, 128)
    samples = [rng.uniform(20.0, 500.0, size=shape).astype(np.float32)[::-1, :] for _ in range(12)]
    dark = rng.uniform(1.0, 5.0, size=shape).astype(np.float32)
    flat = rng.uniform(0.9, 1.1, size=shape).astype(np.float32)

    refs = [
        reduce_detector_frame_gpu(
            s,
            dark,
            dark_scale_sample=1.0,
            norm_sample=100.0,
            k_factor=2.0,
            thickness_cm=0.1,
            flat=flat,
            compute="cpu",
            min_pixels=0,
        )
        for s in samples
    ]
    for mode in ("auto", "opencl"):
        pol = resolve_compute_policy(mode)
        if pol.array_backend == "cpu":
            continue

        def _worker_reduce(idx: int, policy=pol) -> np.ndarray:
            return reduce_detector_frame_gpu(
                samples[idx],
                dark,
                dark_scale_sample=1.0,
                norm_sample=100.0,
                k_factor=2.0,
                thickness_cm=0.1,
                flat=flat,
                policy=policy,
                min_pixels=0,
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            outs = list(pool.map(_worker_reduce, range(len(samples))))
        for out, ref in zip(outs, refs, strict=True):
            np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)

    # 2. Concurrent Porod invariant batch on OpenCL & auto (CuPy)
    q = np.linspace(0.01, 0.50, 512, dtype=np.float64)
    base = 1e-4 / np.power(np.hypot(q, 0.03), 4) + 0.01
    abs_meta = {"intensity_state": "absolute_cm^-1", "intensity_unit": "1/cm"}
    batches = [np.vstack([(1.0 + 0.1 * k) * base for _ in range(8)]) for k in range(10)]
    porod_refs = [
        compute_porod_invariant_batch(q, b, sample_profile=abs_meta, compute="cpu")
        for b in batches
    ]
    for mode in ("auto", "opencl"):
        pol = resolve_compute_policy(mode)
        if pol.array_backend == "cpu":
            continue

        def _worker_porod(idx: int, policy=pol):
            return compute_porod_invariant_batch(
                q,
                batches[idx],
                sample_profile=abs_meta,
                policy=policy,
                min_elements_for_gpu=1,
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            p_outs = list(pool.map(_worker_porod, range(len(batches))))
        for p_out, p_ref in zip(p_outs, porod_refs, strict=True):
            np.testing.assert_allclose(
                p_out.q_window_integrals, p_ref.q_window_integrals, rtol=1e-12
            )

    # 3. Concurrent pyFAI integrate1d_with_policy sharing ONE AzimuthalIntegrator instance
    caps = detect_compute_capabilities()
    if caps.pyfai_available and caps.pyfai_opencl_available and caps.recommended_opencl_device:
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator

        ai = AzimuthalIntegrator(
            dist=1.5,
            poni1=shape[0] * 172e-6 * 0.5,
            poni2=shape[1] * 172e-6 * 0.5,
            pixel1=172e-6,
            pixel2=172e-6,
            wavelength=4.13e-11,
        )
        frames = [
            np.ascontiguousarray(s, dtype=np.float32) for s in samples[:8]
        ]
        cpu_1d = [
            integrate1d_with_policy(ai, f, 128, requested_method="csr", compute="cpu", unit="q_A^-1")[0]
            for f in frames
        ]

        def _worker_1d(idx: int):
            return integrate1d_with_policy(
                ai, frames[idx], 128, requested_method="csr", compute="auto", unit="q_A^-1"
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            gpu_1d = list(pool.map(_worker_1d, range(len(frames))))
        for (res_g, meta_g), res_c in zip(gpu_1d, cpu_1d, strict=True):
            assert meta_g.gpu_active is True
            assert meta_g.backend == "opencl"
            np.testing.assert_allclose(res_g.radial, res_c.radial, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(res_g.intensity, res_c.intensity, rtol=1e-4, atol=1e-3)


def test_cupy_and_opencl_resident_ref_caching_with_mask_and_cross_backend_parity():
    from saxsabs import reduce_detector_batch_gpu
    from saxsabs.core.compute import clear_compute_cache, scale_detector_image_gpu

    clear_compute_cache()
    caps = detect_compute_capabilities()
    rng = np.random.default_rng(20261207)
    shape = (64, 64)

    dark = np.ascontiguousarray(rng.uniform(0.5, 4.0, size=shape), dtype=np.float64)
    bg_norm = np.ascontiguousarray(rng.uniform(0.002, 0.02, size=shape), dtype=np.float64)
    flat = np.ascontiguousarray(rng.uniform(0.9, 1.1, size=shape), dtype=np.float64)
    flat[2, 2] = 0.0
    flat[2, 3] = np.nan
    mask = np.zeros(shape, dtype=np.uint8)
    mask[0:4, 0:4] = 1
    mask[2, 2] = 1

    # Inject NaN into masked pixels of immutable refs & samples to ensure mask prevents failure
    # without creating host np.where copies that would break GPU resident caching.
    dark[0:2, 0:2] = np.nan
    bg_norm[0:2, 0:2] = np.nan
    dark.setflags(write=False)
    bg_norm.setflags(write=False)
    flat.setflags(write=False)
    mask.setflags(write=False)

    s1 = rng.uniform(50.0, 1200.0, size=shape).astype(np.float64)
    s2 = rng.uniform(60.0, 1400.0, size=shape).astype(np.float64)
    s1[0:3, 0:3] = np.nan
    s2[0:3, 0:3] = np.inf

    for fill_val in (np.nan, None):
        ref1 = reduce_detector_frame_gpu(
            s1,
            dark,
            dark_scale_sample=1.2,
            norm_sample=500.0,
            background_normed=bg_norm,
            alpha=0.95,
            k_factor=2.5,
            thickness_cm=0.1,
            mask=mask,
            masked_fill=fill_val,
            flat=flat,
            compute="cpu",
            min_pixels=0,
        )
        ref2 = reduce_detector_frame_gpu(
            s2,
            dark,
            dark_scale_sample=1.2,
            norm_sample=500.0,
            background_normed=bg_norm,
            alpha=0.95,
            k_factor=2.5,
            thickness_cm=0.1,
            mask=mask,
            masked_fill=fill_val,
            flat=flat,
            compute="cpu",
            min_pixels=0,
        )

        for mode in ("cuda", "opencl"):
            pol = resolve_compute_policy(mode, capabilities=caps)
            if pol.array_backend == "cpu":
                continue
            out1, b1 = reduce_detector_frame_gpu(
                s1,
                dark,
                dark_scale_sample=1.2,
                norm_sample=500.0,
                background_normed=bg_norm,
                alpha=0.95,
                k_factor=2.5,
                thickness_cm=0.1,
                mask=mask,
                masked_fill=fill_val,
                flat=flat,
                policy=pol,
                min_pixels=0,
                return_backend=True,
            )
            assert b1 == pol.array_backend
            if pol.array_backend == "cupy":
                exec_obj = compute_mod._get_cupy_executor(int(pol.array_device_index or 0))
            else:
                assert pol.opencl_target is not None
                exec_obj = compute_mod._get_opencl_executor(pol.opencl_target)
            cached_ids_1 = {
                role: id(entry[-1]) for role, entry in exec_obj._resident_refs.items()
            }
            assert set(cached_ids_1.keys()) == {"dark", "bg", "flat", "mask"}

            out2, b2 = reduce_detector_frame_gpu(
                s2,
                dark,
                dark_scale_sample=1.2,
                norm_sample=500.0,
                background_normed=bg_norm,
                alpha=0.95,
                k_factor=2.5,
                thickness_cm=0.1,
                mask=mask,
                masked_fill=fill_val,
                flat=flat,
                policy=pol,
                min_pixels=0,
                return_backend=True,
            )
            assert b2 == pol.array_backend
            cached_ids_2 = {
                role: id(entry[-1]) for role, entry in exec_obj._resident_refs.items()
            }
            assert cached_ids_2 == cached_ids_1

            np.testing.assert_allclose(out1, ref1, rtol=1e-12, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(out2, ref2, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Error isolation: masked NaN in sample + unmasked NaN in dark must attribute to dark
    dark_unmasked_bad = np.ones(shape, dtype=np.float64)
    dark_unmasked_bad[10, 10] = np.nan
    for mode in ("cuda", "opencl"):
        pol = resolve_compute_policy(mode, capabilities=caps)
        if pol.array_backend == "cpu":
            continue
        with pytest.raises(ValueError, match="dark image contains non-finite"):
            reduce_detector_frame_gpu(
                s1,
                dark_unmasked_bad,
                dark_scale_sample=1.0,
                norm_sample=100.0,
                mask=mask,
                policy=pol,
                min_pixels=0,
            )

    # Batch reduction & scale parity across cupy, opencl, and cpu (including masked_fill=None)
    stack = np.stack([s1, s2], axis=0)
    batch_cpu, norm_cpu, _ = reduce_detector_batch_gpu(
        stack,
        dark,
        dark_scales=[1.0, 1.2],
        norm_samples=[500.0, 600.0],
        background_normed=bg_norm,
        alpha=0.95,
        k_factor=2.5,
        thicknesses_cm=[0.1, 0.12],
        mask=mask,
        masked_fill=None,
        flat=flat,
        return_sample_normed=True,
        compute="cpu",
        min_pixels=0,
    )
    scale_cpu = scale_detector_image_gpu(
        ref1, k_factor=2.0, thickness_cm=0.2, flat=flat, compute="cpu", min_pixels=0
    )
    for mode in ("cuda", "opencl"):
        pol = resolve_compute_policy(mode, capabilities=caps)
        if pol.array_backend == "cpu":
            continue
        batch_g, norm_g, det_g = reduce_detector_batch_gpu(
            stack,
            dark,
            dark_scales=[1.0, 1.2],
            norm_samples=[500.0, 600.0],
            background_normed=bg_norm,
            alpha=0.95,
            k_factor=2.5,
            thicknesses_cm=[0.1, 0.12],
            mask=mask,
            masked_fill=None,
            flat=flat,
            return_sample_normed=True,
            policy=pol,
            min_pixels=0,
        )
        assert det_g.gpu_active is True
        assert det_g.backend == pol.array_backend
        np.testing.assert_allclose(batch_g, batch_cpu, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(norm_g, norm_cpu, rtol=1e-12, atol=1e-12, equal_nan=True)

        scale_g, sb = scale_detector_image_gpu(
            ref1,
            k_factor=2.0,
            thickness_cm=0.2,
            flat=flat,
            policy=pol,
            min_pixels=0,
            return_backend=True,
        )
        assert sb == pol.array_backend
        np.testing.assert_allclose(scale_g, scale_cpu, rtol=1e-12, atol=1e-12, equal_nan=True)

    clear_compute_cache()
    assert compute_mod._OPENCL_EXECUTOR_CACHE == {}
    assert compute_mod._CUPY_EXECUTOR_CACHE == {}


def test_run_hardware_benchmark_reports_cpu_and_gpu_subentries():
    from saxsabs import run_hardware_benchmark

    bench_cpu = run_hardware_benchmark(
        shape=(64, 64),
        npt=64,
        repeats=1,
        batch_size=2,
        porod_curves=8,
        compute="cpu",
    )
    assert set(bench_cpu.keys()) >= {
        "policy",
        "detector_2d_reduction",
        "detector_2d_batch_reduction",
        "pyfai_integrate1d",
        "porod_invariant_batch",
    }
    assert bench_cpu["detector_2d_reduction"]["gpu_backend"] == "cpu"
    assert bench_cpu["detector_2d_reduction"]["backends"] == {}
    assert bench_cpu["detector_2d_batch_reduction"]["gpu_backend"] == "cpu"
    assert bench_cpu["porod_invariant_batch"]["gpu_backend"] == "cpu"

    pol_auto = resolve_compute_policy("auto")
    if pol_auto.array_backend != "cpu":
        bench_gpu = run_hardware_benchmark(
            shape=(64, 64),
            npt=64,
            repeats=1,
            batch_size=2,
            porod_curves=8,
            compute="auto",
        )
        red = bench_gpu["detector_2d_reduction"]
        batch_red = bench_gpu["detector_2d_batch_reduction"]
        porod = bench_gpu["porod_invariant_batch"]
        assert red["gpu_backend"] == pol_auto.array_backend
        assert red["max_abs_diff"] is not None and red["max_abs_diff"] < 1e-11
        assert batch_red["gpu_backend"] == pol_auto.array_backend
        assert batch_red["max_abs_diff"] is not None and batch_red["max_abs_diff"] < 1e-11
        assert porod["gpu_backend"] == pol_auto.array_backend
        assert (
            porod["integral_max_rel_diff"] is not None
            and porod["integral_max_rel_diff"] < 1e-11
        )
        assert pol_auto.array_backend in red["backends"]
        assert pol_auto.array_backend in batch_red["backends"]
        assert pol_auto.array_backend in porod["backends"]


def test_resolve_compute_policy_sets_opencl_target_even_without_pyfai_opencl(
    monkeypatch: pytest.MonkeyPatch,
):
    from saxsabs import compute_porod_invariant_batch, reduce_detector_batch_gpu
    from saxsabs.core import porod_invariant as pi_mod
    from saxsabs.core.compute import scale_detector_image_gpu

    nv_ocl = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=36,
        memory_mb=16283,
        fp64_supported=True,
    )
    caps_no_pyfai_ocl = _make_caps(
        opencl_devices=(nv_ocl,),
        pyfai_available=False,
        pyfai_opencl_available=False,
    )
    for req in ("auto", "gpu", "opencl", "cuda"):
        pol = resolve_compute_policy(req, capabilities=caps_no_pyfai_ocl)
        assert pol.gpu_active is True
        assert pol.pyfai_backend == "cpu"
        assert pol.array_backend == "opencl"
        assert pol.opencl_target == (0, 0)

    seen_targets: list[tuple[int, int]] = []

    class _FakeOpenCLExecutor:
        def execute(self, sample, *_args, **_kwargs):
            return np.full_like(sample, 42.0, dtype=np.float64), 0

        def execute_scale(self, img, *_args, **_kwargs):
            return np.full_like(img, 7.0, dtype=np.float64)

    class _FakeOpenCLPorodExecutor:
        def execute(self, i_win, *_args, **_kwargs):
            n = i_win.shape[0]
            return np.full(n, 3.0, dtype=np.float64), np.full(n, 0.1, dtype=np.float64)

    def _fake_get_ocl_exec(target: tuple[int, int]):
        seen_targets.append(target)
        return _FakeOpenCLExecutor()

    def _fake_get_ocl_porod_exec(target: tuple[int, int]):
        seen_targets.append(target)
        return _FakeOpenCLPorodExecutor()

    monkeypatch.setattr(compute_mod, "_get_opencl_executor", _fake_get_ocl_exec)
    monkeypatch.setattr(pi_mod, "_get_opencl_porod_executor", _fake_get_ocl_porod_exec)

    pol_ocl = resolve_compute_policy("opencl", capabilities=caps_no_pyfai_ocl)
    arr = np.ones((4, 4), dtype=np.float64)
    _, det_frame = reduce_detector_frame_gpu(
        arr,
        arr,
        dark_scale_sample=1.0,
        norm_sample=1.0,
        policy=pol_ocl,
        min_pixels=0,
        return_details=True,
    )
    assert det_frame.backend == "opencl" and det_frame.gpu_active is True

    _, det_scale = scale_detector_image_gpu(
        arr,
        k_factor=2.0,
        thickness_cm=0.1,
        policy=pol_ocl,
        min_pixels=0,
        return_details=True,
    )
    assert det_scale.backend == "opencl" and det_scale.gpu_active is True

    _, det_batch = reduce_detector_batch_gpu(
        arr[None, :, :],
        arr,
        dark_scales=[1.0],
        norm_samples=[1.0],
        policy=pol_ocl,
        min_pixels=0,
    )
    assert det_batch.backend == "opencl" and det_batch.gpu_active is True

    q = np.linspace(0.01, 0.5, 16, dtype=np.float64)
    porod_res = compute_porod_invariant_batch(
        q,
        np.ones((2, 16), dtype=np.float64),
        allow_relative=True,
        policy=pol_ocl,
        min_elements_for_gpu=1,
    )
    assert porod_res.compute_backend == "opencl" and porod_res.gpu_active is True
    assert seen_targets == [(0, 0), (0, 0), (0, 0), (0, 0)]


def test_explicit_backend_or_device_propagates_non_oom_errors_while_auto_falls_back(
    monkeypatch: pytest.MonkeyPatch,
):
    from saxsabs import compute_porod_invariant_batch, reduce_detector_batch_gpu
    from saxsabs.core import porod_invariant as pi_mod
    from saxsabs.core.compute import scale_detector_image_gpu

    nv_cp = compute_mod._make_gpu_device_info(
        backend="cupy",
        device_id="cuda:0",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA (CuPy)",
        device_index=0,
        compute_units=36,
        memory_mb=16283,
        fp64_supported=True,
        cuda_compute_capability=(12, 0),
        blackwell_sm120_ready=True,
    )
    nv_ocl = compute_mod._make_gpu_device_info(
        backend="opencl",
        device_id="0:0",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=36,
        memory_mb=16283,
        fp64_supported=True,
    )
    caps_both = _make_caps(cupy_devices=(nv_cp,), opencl_devices=(nv_ocl,))

    def _boom(*_args, **_kwargs):
        raise RuntimeError("CL_INVALID_KERNEL_ARGS / driver fault")

    monkeypatch.setattr(compute_mod, "_get_cupy_executor", _boom)
    monkeypatch.setattr(compute_mod, "_get_opencl_executor", _boom)
    monkeypatch.setattr(pi_mod, "_eval_batch_gpu_cupy", _boom)
    monkeypatch.setattr(pi_mod, "_get_opencl_porod_executor", _boom)

    sample = np.full((8, 8), 20.0, dtype=np.float64)
    dark = np.full((8, 8), 2.0, dtype=np.float64)
    stack = np.stack([sample, sample], axis=0)
    q = np.linspace(0.01, 0.5, 16, dtype=np.float64)
    i_mat = np.ones((2, 16), dtype=np.float64)

    # 1. Auto backend + auto device gracefully falls back to CPU
    pol_auto = resolve_compute_policy("auto", gpu_device="auto", capabilities=caps_both)
    out_auto, det_auto = reduce_detector_frame_gpu(
        sample, dark, dark_scale_sample=1.0, norm_sample=2.0, policy=pol_auto, min_pixels=0, return_details=True
    )
    assert det_auto.backend == "cpu" and "fell back to CPU" in (det_auto.fallback_reason or "")
    np.testing.assert_allclose(out_auto, 9.0)

    _, det_scale_auto = scale_detector_image_gpu(
        sample, k_factor=2.0, thickness_cm=0.1, policy=pol_auto, min_pixels=0, return_details=True
    )
    assert det_scale_auto.backend == "cpu" and "fell back to CPU" in (det_scale_auto.fallback_reason or "")

    _, det_batch_auto = reduce_detector_batch_gpu(
        stack, dark, dark_scales=[1.0, 1.0], norm_samples=[2.0, 2.0], policy=pol_auto, min_pixels=0
    )
    assert det_batch_auto.backend == "cpu" and "fell back to CPU" in (det_batch_auto.fallback_reason or "")

    porod_auto = compute_porod_invariant_batch(
        q, i_mat, allow_relative=True, policy=pol_auto, min_elements_for_gpu=1
    )
    assert porod_auto.compute_backend == "cpu" and "fell back to CPU" in (porod_auto.fallback_reason or "")

    # 2. Explicit backend or explicit non-auto device MUST propagate non-OOM RuntimeError
    explicit_policies = [
        resolve_compute_policy("cuda", capabilities=caps_both),
        resolve_compute_policy("opencl", capabilities=caps_both),
        resolve_compute_policy("gpu", capabilities=caps_both),
        resolve_compute_policy("auto", gpu_device="0:0", capabilities=caps_both),
    ]
    for exp_pol in explicit_policies:
        with pytest.raises(RuntimeError, match="CL_INVALID_KERNEL_ARGS"):
            reduce_detector_frame_gpu(
                sample, dark, dark_scale_sample=1.0, norm_sample=2.0, policy=exp_pol, min_pixels=0
            )
        with pytest.raises(RuntimeError, match="CL_INVALID_KERNEL_ARGS"):
            scale_detector_image_gpu(
                sample, k_factor=2.0, thickness_cm=0.1, policy=exp_pol, min_pixels=0
            )
        with pytest.raises(RuntimeError, match="CL_INVALID_KERNEL_ARGS"):
            reduce_detector_batch_gpu(
                stack, dark, dark_scales=[1.0, 1.0], norm_samples=[2.0, 2.0], policy=exp_pol, min_pixels=0
            )
        with pytest.raises(RuntimeError, match="CL_INVALID_KERNEL_ARGS"):
            compute_porod_invariant_batch(
                q, i_mat, allow_relative=True, policy=exp_pol, min_elements_for_gpu=1
            )

    # 3. integrate1d_with_policy: explicit backend/device propagates non-OOM error, auto falls back
    class _FailingOpenCLAI:
        __module__ = "pyFAI.integrator.azimuthal"

        def integrate1d(self, _img, npt, **kwargs):
            if "opencl" in str(kwargs.get("method")).lower():
                raise RuntimeError("CL_INVALID_KERNEL_ARGS / pyFAI fault")
            return SimpleNamespace(radial=np.linspace(0.01, 0.5, npt), intensity=np.full(npt, 5.0))

    monkeypatch.setattr(
        compute_mod,
        "resolve_pyfai_method",
        lambda *_a, **_kw: compute_mod.PyFAIMethodResolution(
            method="opencl-simulated",
            fallback_method=("bbox", "csr", "cython"),
            backend="opencl",
            gpu_active=True,
            opencl_device=(0, 0),
            device_name="NVIDIA GeForce RTX 5060 Ti",
        ),
    )
    pol_ocl_explicit = resolve_compute_policy("opencl", gpu_device="0:0", capabilities=caps_both)
    with pytest.raises(RuntimeError, match="CL_INVALID_KERNEL_ARGS"):
        integrate1d_with_policy(
            _FailingOpenCLAI(),
            np.ones((16, 16), dtype=np.float32),
            32,
            requested_method="csr",
            policy=pol_ocl_explicit,
        )
    monkeypatch.setenv("SAXS_COMPUTE_BACKEND", "opencl")
    with pytest.raises(RuntimeError, match="CL_INVALID_KERNEL_ARGS"):
        integrate1d_with_policy(
            _FailingOpenCLAI(),
            np.ones((16, 16), dtype=np.float32),
            32,
            requested_method="csr",
        )
    monkeypatch.delenv("SAXS_COMPUTE_BACKEND", raising=False)

    # 4. OOM on explicit backend still halves batch chunks cleanly and succeeds
    OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
    seen_chunks: list[int] = []

    class _ChunkHalvingCuPyExec:
        def execute_batch(self, chunk_stack, *_args, out_abs_slice=None, **_kwargs):
            seen_chunks.append(chunk_stack.shape[0])
            if chunk_stack.shape[0] > 2:
                raise OutOfMemoryError("CUDA out of memory")
            if out_abs_slice is not None:
                out_abs_slice[...] = 9.0
            return 0

    monkeypatch.setattr(compute_mod, "_get_cupy_executor", lambda _idx: _ChunkHalvingCuPyExec())
    monkeypatch.setattr(compute_mod, "compute_vram_batch_size", lambda *_a, **_kw: 5)
    stack5 = np.stack([sample] * 5, axis=0)
    pol_cuda_explicit = resolve_compute_policy("cuda", gpu_device="cuda:0", capabilities=caps_both)
    out5, det5 = reduce_detector_batch_gpu(
        stack5,
        dark,
        dark_scales=[1.0] * 5,
        norm_samples=[2.0] * 5,
        policy=pol_cuda_explicit,
        min_pixels=0,
    )
    assert seen_chunks == [5, 2, 2, 1]
    assert det5.backend == "cupy" and det5.gpu_active is True
    np.testing.assert_allclose(out5, 9.0)


def test_workers_zero_is_consistent_across_cli_and_resolve_workers(
    monkeypatch: pytest.MonkeyPatch,
):
    from saxsabs.cli import _effective_cli_workers

    caps16 = _make_caps(physical_cores=16, logical_cores=32)
    assert parse_workers_arg(0) == "auto"
    assert parse_workers_arg("0") == "auto"
    assert parse_workers_arg("  0 ") == "auto"

    parser = build_parser()
    ns_zero = parser.parse_args(
        [
            "calibrate-1d-batch",
            "--k-factor",
            "2.0",
            "--inputs",
            "a.csv",
            "--output-dir",
            "out",
            "--workers",
            "0",
        ]
    )
    assert ns_zero.workers == "auto"

    monkeypatch.setenv("SAXS_WORKERS", "0")
    ns_env = parser.parse_args(
        ["calibrate-1d-batch", "--k-factor", "2.0", "--inputs", "a.csv", "--output-dir", "out"]
    )
    assert _effective_cli_workers(ns_env) == "auto"
    assert resolve_workers(None, n_items=100, gpu_active=False, capabilities=caps16) == 16

    for bad in (-1, "-1", "bogus", True):
        with pytest.raises(ValueError):
            parse_workers_arg(bad)
