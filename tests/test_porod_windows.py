"""Trace window boundaries, NaNs and dispatch through the public Porod API."""

import numpy as np
import pytest

from saxsabs.core import porod_invariant as porod


def test_small_default_avoids_gpu_discovery_and_preserves_explicit_cutoff(monkeypatch):
    monkeypatch.delenv("SAXS_GPU_DEVICE", raising=False)
    q = np.linspace(0.01, 0.55, 2000)
    intensities = 0.1 + 0.002 / q**4
    seen = []

    def resolve(backend, **kwargs):
        seen.append(backend)
        raise RuntimeError("device discovery")

    monkeypatch.setattr(porod, "resolve_compute_policy", resolve)
    result = porod.compute_porod_invariant(q, intensities, allow_relative=True, compute="auto")
    assert result.compute_backend == "cpu"
    assert not result.gpu_active
    assert result.fallback_reason == "below_porod_gpu_threshold"
    assert result.to_dict()["fallback_reason"] == result.fallback_reason
    assert not seen
    with pytest.raises(RuntimeError, match="device discovery"):
        porod.compute_porod_invariant(
            q, intensities, allow_relative=True, compute="auto", min_points_for_gpu=1
        )
    with pytest.raises(RuntimeError, match="device discovery"):
        porod.compute_porod_invariant(q, intensities, allow_relative=True, compute="cuda")
    monkeypatch.setenv("SAXS_GPU_DEVICE", "0")
    with pytest.raises(RuntimeError, match="device discovery"):
        porod.compute_porod_invariant(q, intensities, allow_relative=True, compute="auto")
    assert seen == ["auto", "cuda", "auto"]


@pytest.mark.parametrize("backend", ["cpu", "cuda", "opencl"])
@pytest.mark.parametrize("fit_bounds", [(80, 150), (140, 200), (208, 241), (12, 64)])
def test_porod_slice_projection_and_missingness(backend, fit_bounds):
    policy = porod.resolve_compute_policy(backend)
    expected = {"cpu": "cpu", "cuda": "cupy", "opencl": "opencl"}[backend]
    if policy.array_backend != expected:
        pytest.skip(f"{expected} not available")
    q = np.linspace(0.02, 0.6, 257)
    kp = np.array([0.0031, 0.0025, 0.0017, 0.0011])
    background = np.array([0.8, 0.2, 0.3, 0.5])
    values = np.empty((len(kp), q.size * 2))
    curves = values[:, ::-2]
    curves[:] = kp[:, None] / q**4 + background[:, None]
    errors = curves * 0.01
    errors[0, 56] = np.nan
    errors[1, 170] = np.nan
    errors[2, 200] = np.nan
    curves.flags.writeable = errors.flags.writeable = False
    start, stop = fit_bounds
    result = porod.compute_porod_invariant_batch(
        q, curves, errors, policy=policy, allow_relative=True,
        q_window=(q[56], q[170]), porod_q_window=(q[start], q[stop]),
        include_porod_tail=True, min_elements_for_gpu=0,
    )
    assert result.compute_backend == expected
    assert result.n_points == 115
    weights = np.diff(q[56:171]) * 0.5
    scale = q[56:171]**2 * (np.r_[weights, 0] + np.r_[0, weights])
    integral = np.sum(curves[:, 56:171] * scale, axis=1)
    sigma = np.sqrt(np.sum((errors[:, 56:171] * scale)**2, axis=1))
    np.testing.assert_allclose(result.q_window_integrals, integral, rtol=1e-12)
    np.testing.assert_allclose(result.q_window_uncertainties, sigma, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(result.porod_constants, kp, rtol=1e-11)
    np.testing.assert_allclose(result.porod_backgrounds, background, rtol=1e-11)
    np.testing.assert_allclose(result.total_integrals, integral + kp / q[170], rtol=1e-11)
    result_without_errors = porod.compute_porod_invariant_batch(
        q, curves, policy=policy, allow_relative=True, min_elements_for_gpu=0,
        q_window=(q[56], q[170]), porod_q_window=(q[start], q[stop]),
    )
    assert result_without_errors.compute_backend == expected
    assert np.isnan(result_without_errors.q_window_uncertainties).all()
    np.testing.assert_allclose(result_without_errors.porod_constants, kp, rtol=1e-11)
    np.testing.assert_allclose(result_without_errors.q_window_integrals, integral, rtol=1e-12)


def test_cuda_upload_keeps_strided_views_and_uncertainties_intact(monkeypatch):
    policy = porod.resolve_compute_policy("cuda")
    if policy.array_backend != "cupy":
        pytest.skip("CuPy backend not available")
    import cupy as cp

    q = np.linspace(0.02, 0.6, 512)
    factors = np.linspace(0.78, 1.16, 17)
    values = factors[:, None] * (0.2 + 0.002 / q**4)
    curves = np.asfortranarray(values)[::-1]
    errors = np.ascontiguousarray((values * 0.02)[:, ::-1])[::-1, ::-1]
    errors[2, 50] = np.nan
    errors[4, 330] = np.nan
    curves.flags.writeable = errors.flags.writeable = False
    prior = (curves.copy(), errors.copy())
    options = dict(
        q_window=(q[50], q[210]),
        porod_q_window=(q[300], q[440]),
        allow_relative=True,
        include_porod_tail=True,
    )
    reference = porod.compute_porod_invariant_batch(q, curves, errors, compute="cpu", **options)
    # Use several chunks, including a short final block, on a non-default stream.
    monkeypatch.setattr(porod, "compute_vram_batch_size", lambda *args, **kwargs: 5)
    with cp.cuda.Device(int(policy.array_device_index or 0)), cp.cuda.Stream(non_blocking=True):
        result = porod.compute_porod_invariant_batch(q, curves, errors, policy=policy, **options)
    assert result.compute_backend == "cupy"
    np.testing.assert_array_equal(curves, prior[0])
    np.testing.assert_array_equal(errors, prior[1])
    np.testing.assert_array_equal(np.isnan(result.q_window_uncertainties), np.arange(17) == 2)
    for field in ("q_window_integrals", "q_window_uncertainties"):
        np.testing.assert_allclose(getattr(result, field), getattr(reference, field), rtol=1e-12)
    for field in ("porod_constants", "porod_backgrounds", "total_integrals"):
        np.testing.assert_allclose(getattr(result, field), getattr(reference, field), rtol=1e-11)


def test_auto_dispatch_uses_fit_size_and_window_layout(monkeypatch):
    monkeypatch.delenv("SAXS_GPU_DEVICE", raising=False)
    monkeypatch.setattr(porod, "_AUTO_GPU_FIT_ELEMENTS", 128)
    q = np.linspace(0.01, 0.55, 128)
    data = np.tile(0.1 + 0.002 / q**4, (2, 1))

    def discover(*args, **kwargs):
        raise RuntimeError("probing a GPU")

    monkeypatch.setattr(porod, "resolve_compute_policy", discover)
    for limits in ({}, {"porod_q_window": (q[65], q[-1])},
                   {"porod_q_window": (q[64], q[-1]), "q_window": (q[3], q[-1])}):
        result = porod.compute_porod_invariant_batch(
            q, data, compute="auto", allow_relative=True, **limits,
        )
        assert not result.gpu_active
    with pytest.raises(RuntimeError, match="probing a GPU"):
        porod.compute_porod_invariant_batch(
            q, data, compute="auto", allow_relative=True, porod_q_window=(q[64], q[-1]),
        )


def test_cpu_regression_keeps_a_short_final_block_and_strided_input():
    q = np.linspace(0.01, 0.6, 2057)
    kp = np.linspace(0.001, 0.005, 133)
    bg = np.linspace(0.1, 0.8, 133)
    matrix = np.zeros((kp.size, 2 * q.size))
    curves = matrix[:, ::2]
    curves[:] = kp[:, None] / q**4 + bg[:, None]
    curves.flags.writeable = False
    result = porod.compute_porod_invariant_batch(
        q, curves, allow_relative=True, compute="cpu", porod_q_window=(q[0], q[-1]),
    )
    np.testing.assert_allclose(result.porod_constants, kp, rtol=1e-11)
    np.testing.assert_allclose(result.porod_backgrounds, bg, rtol=1e-11)


def test_porod_oom_does_not_mix_completed_and_recomputed_rows(monkeypatch):
    from types import SimpleNamespace

    q = np.linspace(0.01, 0.4, 1024)
    curves = np.arange(1, 7)[:, None] / q**2
    policy = SimpleNamespace(
        array_backend="cupy", array_device_index=0, gpu_device_name="mock",
        requested_backend="auto", requested_device="auto", fallback_reason=None,
    )
    calls = []

    def injected(chunk, *args, **kwargs):
        calls.append(len(chunk))
        if len(calls) == 1:
            return np.full(3, -99.), np.zeros(3), None, None
        raise MemoryError("out of memory")

    monkeypatch.setattr(porod, "_eval_batch_gpu_cupy", injected)
    monkeypatch.setattr(porod, "compute_vram_batch_size", lambda *a, **k: 3)
    result = porod.compute_porod_invariant_batch(
        q, curves, policy=policy, allow_relative=True, min_elements_for_gpu=1,
    )
    assert calls == [3, 3, 1]
    assert result.compute_backend == "cpu"
    assert not result.gpu_active
    assert "fell back to CPU" in result.fallback_reason
    np.testing.assert_allclose(result.q_window_integrals, np.arange(1, 7) * 0.39, rtol=1e-12)


@pytest.mark.parametrize("backend", ["cpu", "auto", "cuda"])
@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
def test_explicit_intensity_gap_stops_before_integration_or_device_dispatch(backend, missing):
    q = np.array([2.0, 1.0, 3.0, 5.0, 4.0, 7.0, 6.0])
    y = np.array([0.0, 1.0, 4.0, 2.0, missing, -1.0, 3.0])
    q.flags.writeable = y.flags.writeable = False
    with pytest.raises(ValueError, match="internal intensity gap"):
        porod.compute_porod_invariant(q, y, allow_relative=True, compute=backend)
    left = porod.compute_porod_invariant(q, y, allow_relative=True, q_window=(1, 4), compute="cpu")
    right = porod.compute_porod_invariant(q, y, allow_relative=True, q_window=(4, 7), compute="cpu")
    assert left.n_points == right.n_points == 3
    assert left.q_window_integral == pytest.approx(0.5 * (1.0 + 36.0))
    assert right.q_window_integral == pytest.approx(0.5 * (50.0 + 216.0 - 49.0))


def test_duplicate_q_with_a_valid_measurement_is_supported():
    q = np.array([1.0, 2.0, 2.0, 3.0, 3.0])
    intensity = np.array([2.0, np.nan, 0.0, 6.0, 4.0])
    result = porod.compute_porod_invariant(q, intensity, allow_relative=True, compute="cpu")
    assert result.n_points == 3
    assert result.q_window_integral == pytest.approx(0.5 * (2.0 + 45.0))


def test_sorted_immutable_input_keeps_partial_uncertainty_and_intensity():
    q = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    intensity = 1 / q**2
    errors = np.array([0.1, 0.1, np.nan, 0.1, 0.1])
    q.flags.writeable = intensity.flags.writeable = errors.flags.writeable = False
    result = porod.compute_porod_invariant(q, intensity, errors, allow_relative=True, compute="cpu")
    assert result.q_window_integral == pytest.approx(4.0)
    assert result.q_window_uncertainty is None
    np.testing.assert_array_equal(intensity, 1 / q**2)
