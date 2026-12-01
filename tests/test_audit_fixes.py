"""Regression tests for scientific calculation, I/O, and workflow audit fixes."""

from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from saxsabs.constants import NIST_SRM3600_DATA, water_dsdw
from saxsabs.core.buffer_subtraction import subtract_buffer
from saxsabs.core.calibration import estimate_k_factor_robust
from saxsabs.core.fluorescence_subtraction import subtract_fluorescence
from saxsabs.core.material_attenuation import parse_weight_composition_string
from saxsabs.core.mu_calculator import calculate_mu, mu_rho_single, parse_composition_string
from saxsabs.core.normalization import compute_norm_factor
from saxsabs.core.reference_matching import select_best_reference
from saxsabs.core.session_grouper import cluster_by_acquisition_time
from saxsabs.io.parsers import _try_parse_datetime, parse_header_values
from saxsabs.io.writers import write_cansas1d_xml, write_nxcansas_h5
from saxsabs.workflows import bl19b2_abs2d


def _abs_profile_meta() -> dict[str, object]:
    return {
        "intensity_state": "absolute_cm^-1",
        "intensity_unit": "1/cm",
        "operator_provenance": {
            "intensity_state": "absolute_cm^-1",
            "intensity_unit": "1/cm",
            "corrections_applied": '["k","thickness"]',
        },
    }


def test_parse_header_values_does_not_misclassify_ms_or_us_substrings():
    exp1, mon1, trans1 = parse_header_values(
        {"params_exposure": "2.5 s", "monitor": "1000", "transmission": "0.8"}
    )
    assert exp1 == pytest.approx(2.5)
    assert mon1 == pytest.approx(1000.0)
    assert trans1 == pytest.approx(0.8)

    exp2, _, _ = parse_header_values(
        {"custom_exposure": "3.0", "monitor": "1000", "transmission": "0.8"}
    )
    assert exp2 == pytest.approx(3.0)

    exp3, _, _ = parse_header_values(
        {"ExposureTime (ms)": "250", "monitor": "1000", "transmission": "0.8"}
    )
    assert exp3 == pytest.approx(0.25)

    exp4, _, _ = parse_header_values(
        {"ExposureTime": "500 µs", "monitor": "1000", "transmission": "0.8"}
    )
    assert exp4 == pytest.approx(0.0005)


def test_try_parse_datetime_supports_timezone_aware_iso8601():
    ts_utc = _try_parse_datetime("2026-05-01T12:30:00Z")
    ts_jst = _try_parse_datetime("2026-05-01T21:30:00+09:00")
    expected = _dt.datetime(2026, 5, 1, 12, 30, 0, tzinfo=_dt.timezone.utc).timestamp()
    assert ts_utc == pytest.approx(expected)
    assert ts_jst == pytest.approx(expected)


def test_zero_weight_trailing_element_never_rounds_negative():
    comp_mu = parse_composition_string("Ti:0.3, Al:0.3, V:0.4, Fe:0.0")
    assert comp_mu["Fe"] == 0.0
    assert all(v >= 0.0 for v in comp_mu.values())
    assert math.isclose(math.fsum(comp_mu.values()), 1.0, abs_tol=1e-15)

    comp_att = parse_weight_composition_string("Ti:30, Al:30, V:40, Sn:0")
    assert comp_att["Sn"] == 0.0
    assert all(v >= 0.0 for v in comp_att.values())
    assert math.isclose(math.fsum(comp_att.values()), 1.0, abs_tol=1e-15)


def test_boolean_scalars_are_rejected_in_physical_calculators():
    assert math.isnan(compute_norm_factor(True, 10.0, 0.5, "rate"))
    assert math.isnan(compute_norm_factor(1.0, True, 0.5, "rate"))
    assert math.isnan(compute_norm_factor(1.0, 10.0, True, "integrated"))

    with pytest.raises(ValueError, match="temperature"):
        water_dsdw(True)
    with pytest.raises(ValueError, match="Energy"):
        mu_rho_single("Fe", True)
    with pytest.raises(ValueError, match="Density"):
        calculate_mu({"Fe": 1.0}, density_g_cm3=True, energy_keV=10.0)


def test_vectorized_duplicate_q_reduction_matches_exact_variance_and_nan_rules():
    q_s = np.array([0.05, 0.10, 0.15, 0.20])
    i_s = np.array([10.0, 8.0, 6.0, 4.0])
    e_s = np.array([0.1, 0.1, 0.1, 0.1])

    # Duplicate q=0.05 (finite) and duplicate q=0.15 (one NaN uncertainty -> unknown mean var)
    q_b = np.array([0.05, 0.05, 0.10, 0.15, 0.15, 0.20])
    i_b = np.array([2.0, 4.0, 2.0, 1.0, 3.0, 1.0])
    e_b = np.array([0.3, 0.4, 0.2, 0.1, np.nan, 0.2])

    res_buf = subtract_buffer(
        q_s,
        i_s,
        e_s,
        q_b,
        i_b,
        e_b,
        alpha=1.0,
        alpha_uncertainty=0.0,
        sample_profile=_abs_profile_meta(),
        buffer_profile=_abs_profile_meta(),
    )
    # Mean buffer at q=0.05 is 3.0 with var = (0.09 + 0.16) / 4 = 0.0625
    np.testing.assert_allclose(res_buf.i_subtracted, [7.0, 6.0, 4.0, 3.0])
    assert res_buf.err_subtracted[0] == pytest.approx(math.sqrt(0.01 + 0.0625))
    assert np.isnan(res_buf.err_subtracted[2])

    res_fluo = subtract_fluorescence(
        q_s,
        i_s,
        e_s,
        sample_profile=_abs_profile_meta(),
        method="measured_profile",
        beta=1.0,
        beta_uncertainty=0.0,
        q_fluorescence=q_b,
        i_fluorescence=i_b,
        err_fluorescence=e_b,
        fluorescence_profile=_abs_profile_meta(),
    )
    np.testing.assert_allclose(res_fluo.i_subtracted, [7.0, 6.0, 4.0, 3.0])
    assert res_fluo.err_subtracted[0] == pytest.approx(math.sqrt(0.01 + 0.0625))
    assert np.isnan(res_fluo.err_subtracted[2])


def test_vectorized_k_regularize_averages_duplicate_q():
    q_ref = NIST_SRM3600_DATA[:, 0]
    i_ref = NIST_SRM3600_DATA[:, 1]
    q_dup = np.concatenate([q_ref, q_ref[:5]])
    i_dup = np.concatenate([i_ref / 2.0, i_ref[:5] / 2.0])
    res = estimate_k_factor_robust(q_dup, i_dup, q_window=(0.01, 0.2))
    assert res.k_factor == pytest.approx(2.0, rel=1e-12)


def test_session_grouper_validates_args_and_deduplicates_group_ids(tmp_path: Path):
    p1 = tmp_path / "sample_frame_a.tif"
    p2 = tmp_path / "sample_frame_b.tif"
    p1.touch()
    p2.touch()

    with pytest.raises(ValueError, match="gap_minutes"):
        cluster_by_acquisition_time([p1], gap_minutes=-1.0)
    with pytest.raises(ValueError, match="min_group_size"):
        cluster_by_acquisition_time([p1], min_group_size=0)

    # Two distinct sessions starting in the same UTC minute (20 s apart with 0.1 min gap)
    ts_map = {str(p1): 1_700_000_000.0, str(p2): 1_700_000_020.0}
    groups = cluster_by_acquisition_time(
        [p1, p2],
        gap_minutes=0.1,
        use_header_timestamps=True,
        header_ts_extractor=lambda p: ts_map[str(Path(p))],
    )
    assert len(groups) == 2
    assert len({g.group_id for g in groups}) == 2


def test_select_best_reference_prefers_same_session_when_enabled():
    sample = {"exp": 1.0, "mon": 1000, "trans": 0.8, "shape": (4, 4), "group_id": "sess_A"}
    refs = [
        {"path": "other.tif", "exp": 1.0, "mon": 1000, "trans": 0.8, "shape": (4, 4), "group_id": "sess_B"},
        {"path": "same.tif", "exp": 1.05, "mon": 1020, "trans": 0.8, "shape": (4, 4), "group_id": "sess_A"},
    ]
    best_default, _ = select_best_reference(sample, refs, kind="bg")
    assert best_default is not None and best_default["path"] == "other.tif"

    best_sess, _ = select_best_reference(sample, refs, kind="bg", prefer_same_session=True)
    assert best_sess is not None and best_sess["path"] == "same.tif"


def test_writers_handle_none_optional_metadata_and_reject_invalid_values(tmp_path: Path):
    q = np.array([0.01, 0.02, 0.03])
    i_abs = np.array([10.0, 5.0, 2.0])
    meta_none = {
        "intensity_state": "absolute_cm^-1",
        "intensity_unit": "1/cm",
        "wavelength_A": None,
        "sdd_m": None,
    }
    xml_path = write_cansas1d_xml(tmp_path / "out.xml", q, i_abs, metadata=meta_none)
    assert xml_path.is_file()

    meta_bad = {**meta_none, "wavelength_A": -1.0}
    with pytest.raises(ValueError, match="wavelength_A"):
        write_cansas1d_xml(tmp_path / "bad.xml", q, i_abs, metadata=meta_bad)

    h5py = pytest.importorskip("h5py")
    assert h5py is not None
    h5_path = write_nxcansas_h5(tmp_path / "out.h5", q, i_abs, metadata=meta_none)
    assert h5_path.is_file()


def test_bl19b2_parallelism_boundary_and_precomputed_uncertainty_match():
    tol = 0.05
    cal = SimpleNamespace(
        k_factor=2.0,
        k_std=0.01,
        k_statistical_standard_uncertainty=0.005,
        k_standard_uncertainty=None,
        k_expanded_uncertainty=None,
        coverage_factor=None,
        reference_coverage_factor=2.4231,
        uncertainty_status="partial",
        expanded_uncertainty_status="unavailable",
        k_independent_standard_uncertainty=None,
        k_alpha_relative_sensitivity=None,
        k_calibration_background_monitor_relative_sensitivity=None,
        uncertainty_components={},
        uncertainty_unknown_components=(),
        parallelism_max_relative_deviation=tol + 0.5 * np.finfo(np.float64).eps,
        parallelism_relative_tolerance=tol,
        parallelism_check_passed=True,
    )
    payload = {
        "k_factor": cal.k_factor,
        "k_std": cal.k_std,
        "k_std_semantics": bl19b2_abs2d.K_STD_SEMANTICS,
        "k_statistical_standard_uncertainty": cal.k_statistical_standard_uncertainty,
        "k_standard_uncertainty": None,
        "k_expanded_uncertainty": None,
        "coverage_factor": None,
        "reference_coverage_factor": 2.4231,
        "uncertainty_status": "partial",
        "expanded_uncertainty_status": "unavailable",
        "k_independent_standard_uncertainty": None,
        "k_alpha_relative_sensitivity": None,
        "k_calibration_background_monitor_relative_sensitivity": None,
        "uncertainty_components": {},
        "uncertainty_unknown_components": [],
        "parallelism_max_relative_deviation": cal.parallelism_max_relative_deviation,
        "parallelism_relative_tolerance": tol,
        "parallelism_check_passed": True,
    }
    validated = bl19b2_abs2d._k_calibration_contract(payload, require_complete=True)
    assert validated["parallelism_check_passed"] is True

    sample = np.array([[120.0, 220.0], [320.0, 420.0]])
    bg = np.array([[30.0, 40.0], [50.0, 60.0]])
    dark = np.array([[2.0, 2.0], [2.0, 2.0]])
    s_norm = (sample - dark * 2.0) / 10.0
    b_norm = (bg - dark * 1.0) / 5.0
    i_abs = (s_norm - 1.0 * b_norm) * (2.5 / 0.1)

    common = dict(
        sample_raw=sample,
        background_raw=bg,
        dark_raw=dark,
        sample_exposure_s=2.0,
        background_exposure_s=1.0,
        dark_exposure_s=1.0,
        norm_sample=10.0,
        norm_background=5.0,
        alpha=1.0,
        k_factor=2.5,
        thickness_cm=0.1,
        transmission=0.5,
        mu_cm_inv=None,
        k_statistical_standard_uncertainty=0.01,
        k_standard_uncertainty=0.05,
        standard_thickness_relative_standard_uncertainty=0.0,
        transmission_abs_uncertainty=0.005,
        monitor_relative_standard_uncertainty=0.002,
        thickness_relative_standard_uncertainty=0.01,
        mu_relative_standard_uncertainty=None,
        alpha_standard_uncertainty=0.0,
        coverage_factor=2.0,
        k_independent_standard_uncertainty=0.05,
        k_alpha_relative_sensitivity=0.1,
        k_calibration_background_monitor_relative_sensitivity=0.1,
        calibration_background_monitor_relative_standard_uncertainty=0.002,
    )
    b_ref = bl19b2_abs2d.compute_bl19b2_uncertainty_budget(i_abs, **common)
    b_fast = bl19b2_abs2d.compute_bl19b2_uncertainty_budget(
        i_abs,
        **common,
        precomputed_sample_normed=s_norm,
        precomputed_background_normed=b_norm,
    )
    np.testing.assert_array_equal(b_fast.combined_standard_uncertainty, b_ref.combined_standard_uncertainty)
    np.testing.assert_array_equal(b_fast.statistical, b_ref.statistical)
    np.testing.assert_array_equal(b_fast.transmission, b_ref.transmission)
    np.testing.assert_array_equal(b_fast.monitor, b_ref.monitor)


def test_build_reference_library_header_only_falls_back_when_tifffile_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import sys

    from saxsabs.core import reference_matching
    from saxsabs.io.detector_images import DetectorImageLoad

    tif_path = tmp_path / "BG_fallback.tif"
    tif_path.write_bytes(b"placeholder")

    # Simulate an environment with fabio/load_detector_image but without tifffile.
    monkeypatch.setitem(sys.modules, "tifffile", None)
    called = {"n": 0}

    def fake_load(path, *, dtype=None, open_image_fn=None):
        called["n"] += 1
        return DetectorImageLoad(
            data=np.zeros((8, 12), dtype=np.float32),
            header={"Exposure_time": "2.0 s", "MON": "100", "ABS": "1.0"},
        )

    monkeypatch.setattr(reference_matching, "load_detector_image", fake_load)

    refs, rejected = reference_matching.build_reference_library(
        [tif_path],
        parse_header_fn=lambda _p, header_dict=None: (2.0, 100.0, 1.0),
        header_only=True,
        return_rejections=True,
    )
    assert called["n"] == 1
    assert rejected == []
    assert len(refs) == 1
    assert refs[0]["shape"] == (8, 12)
    assert refs[0]["exp"] == pytest.approx(2.0)


def test_nxcansas_uncertainties_attr_all_nan_omission_and_overwrite_guard(tmp_path: Path):
    h5py = pytest.importorskip("h5py")
    from saxsabs.io.parsers import read_nxcansas_h5

    q = np.array([0.01, 0.02, 0.05, 0.10], dtype=np.float64)
    i_abs = np.array([100.0, 80.0, 40.0, 20.0], dtype=np.float64)
    err = np.array([1.0, 0.8, 0.5, 0.3], dtype=np.float64)
    meta = {
        "intensity_state": "absolute_cm^-1",
        "intensity_unit": "1/cm",
        "run": None,
        "sample_name": None,
        "process_name": None,
        "operator_provenance": {
            "intensity_state": "absolute_cm^-1",
            "intensity_unit": "1/cm",
            "corrections_applied": '["k","thickness"]',
        },
    }

    with_err = write_nxcansas_h5(tmp_path / "with_err.h5", q, i_abs, err, metadata=meta)
    with h5py.File(with_err, "r") as f:
        data = f["sasentry01/sasdata01"]
        assert data["I"].attrs["uncertainties"] == "Idev"
        assert "Idev" in data
        assert f["sasentry01/run"][()].decode("utf-8") == "001"
        assert f["sasentry01/sassample01/name"][()].decode("utf-8") == "unknown"
        assert (
            f["sasentry01/sasprocess01/name"][()].decode("utf-8")
            == "SAXSAbs absolute calibration"
        )

    parsed_with_err = read_nxcansas_h5(with_err)
    np.testing.assert_allclose(parsed_with_err["err_abs"], err)

    all_nan = np.full_like(err, np.nan)
    without_err = write_nxcansas_h5(tmp_path / "all_nan.h5", q, i_abs, all_nan, metadata=meta)
    with h5py.File(without_err, "r") as f:
        data = f["sasentry01/sasdata01"]
        assert "uncertainties" not in data["I"].attrs
        assert "Idev" not in data

    parsed_all_nan = read_nxcansas_h5(without_err)
    assert np.all(np.isnan(parsed_all_nan["err_abs"]))
    assert parsed_all_nan["err_col"] == ""

    with pytest.raises(FileExistsError):
        write_nxcansas_h5(with_err, q, i_abs, err, metadata=meta, overwrite=False)

    xml_path = write_cansas1d_xml(tmp_path / "one.xml", q, i_abs, err, metadata=meta)
    with pytest.raises(FileExistsError):
        write_cansas1d_xml(xml_path, q, i_abs, err, metadata=meta, overwrite=False)


def test_nxcansas_reader_handles_1d_provenance_arrays_and_custom_uncertainties_attr(
    tmp_path: Path,
):
    h5py = pytest.importorskip("h5py")
    from saxsabs.io.parsers import read_nxcansas_h5

    h5_path = tmp_path / "custom_unc.h5"
    with h5py.File(h5_path, "w") as f:
        entry = f.create_group("sasentry01")
        data = entry.create_group("sasdata01")
        data.attrs["canSAS_class"] = "SASdata"
        ds_q = data.create_dataset("Q", data=np.array([0.01, 0.02, 0.03]))
        ds_q.attrs["units"] = "1/angstrom"
        ds_i = data.create_dataset("I", data=np.array([10.0, 8.0, 6.0]))
        ds_i.attrs["units"] = "1/cm"
        ds_i.attrs["uncertainties"] = "dI"
        ds_e = data.create_dataset("dI", data=np.array([0.2, 0.2, 0.2]))
        ds_e.attrs["units"] = "1/cm"
        proc = entry.create_group("sasprocess01")
        proc.attrs["canSAS_class"] = "SASprocess"
        proc.create_dataset("intensity_state", data=np.array([b"absolute_cm^-1"]))
        proc.create_dataset("intensity_unit", data=np.array([b"1/cm"]))

    parsed = read_nxcansas_h5(h5_path)
    assert parsed["err_col"] == "dI"
    np.testing.assert_allclose(parsed["err_abs"], [0.2, 0.2, 0.2])
    assert parsed["operator_provenance"]["intensity_state"] == "absolute_cm^-1"


def test_interop_q_unit_headers_inv_suffixes_and_engine_fail_closed(tmp_path: Path):
    from saxsabs.core._engine_io import normalize_q_to_angstrom_inv
    from saxsabs.core.intensity_state import is_cm_inv_intensity_unit
    from saxsabs.io.parsers import canonicalize_q_unit, read_external_1d_profile

    assert canonicalize_q_unit("q_A_inv") == "A^-1"
    assert canonicalize_q_unit("q_nm_inv") == "nm^-1"
    assert canonicalize_q_unit("q_m_inv") == "m^-1"
    assert canonicalize_q_unit("q_cm_inv") is None
    assert is_cm_inv_intensity_unit("cm_inv") is True
    assert is_cm_inv_intensity_unit("cm-inv") is True
    assert is_cm_inv_intensity_unit("cm1") is False

    sascurve_export = tmp_path / "sascurve_nm.csv"
    sascurve_export.write_text(
        "# q_unit: nm^-1\n"
        "# intensity_unit: cm_inv\n"
        "# intensity_state: absolute_cm^-1\n"
        "q,I,error\n"
        "0.1,100.0,1.0\n"
        "0.2,80.0,0.8\n"
        "0.3,60.0,0.6\n",
        encoding="utf-8",
    )
    parsed = read_external_1d_profile(sascurve_export)
    assert parsed["x_unit"] == "nm^-1"
    assert parsed["intensity_state"] == "absolute_cm^-1"
    q_a, orig_unit, conv = normalize_q_to_angstrom_inv(parsed, profile_label="sascurve_nm.csv")
    assert orig_unit == "nm^-1"
    assert conv == "nm^-1_to_A^-1"
    np.testing.assert_allclose(q_a, [0.01, 0.02, 0.03])

    conflict = tmp_path / "conflict.csv"
    conflict.write_text(
        "# q_unit: nm^-1\nQ_A^-1,I\n0.01,10\n0.02,9\n0.03,8\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting Q unit"):
        read_external_1d_profile(conflict)

    unsupported = tmp_path / "unsupported.csv"
    unsupported.write_text(
        "# q_unit: furlong\nq,I\n0.01,10\n0.02,9\n0.03,8\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported Q unit"):
        read_external_1d_profile(unsupported)

    bare_length = tmp_path / "bare_nm.csv"
    bare_length.write_text("Q (nm),I\n0.1,10\n0.2,9\n0.3,8\n", encoding="utf-8")
    parsed_bare = read_external_1d_profile(bare_length)
    with pytest.raises(ValueError, match="reciprocal length"):
        normalize_q_to_angstrom_inv(parsed_bare, profile_label="bare_nm.csv")

    with pytest.raises(ValueError, match="unsupported Q unit"):
        normalize_q_to_angstrom_inv(
            {
                "x": np.array([0.1, 0.2, 0.3]),
                "x_col": "Q (mm^-1)",
                "x_unit": None,
                "x_unit_raw": "mm^-1",
            },
            profile_label="bad_hint",
        )


def test_calibration_asset_cache_gc_and_single_flight_concurrency(tmp_path: Path):
    import gc
    import threading
    import weakref
    from concurrent.futures import ThreadPoolExecutor

    from saxsabs.core.calibration_profile import CalibrationAssetCache

    img_file = tmp_path / "frame.edf"
    img_file.write_bytes(b"dummy")

    def long_lived_opener(_path):
        return SimpleNamespace(data=np.ones((4, 4), dtype=np.float64), header={"Exposure_time": "1"})

    cache = CalibrationAssetCache()
    cache_ref = weakref.ref(cache)
    cache.get_detector_image(img_file, open_image_fn=long_lived_opener)
    del cache
    gc.collect()
    assert cache_ref() is None

    # Concurrent cold misses on the same asset invoke opener exactly once.
    calls = {"n": 0}
    calls_lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    def slow_opener(_path):
        with calls_lock:
            calls["n"] += 1
        entered.set()
        release.wait(timeout=5.0)
        return SimpleNamespace(data=np.full((4, 4), 7.0, dtype=np.float64), header={})

    shared_cache = CalibrationAssetCache()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(shared_cache.get_detector_image, img_file, open_image_fn=slow_opener)
            for _ in range(6)
        ]
        assert entered.wait(timeout=5.0)
        release.set()
        results = [f.result(timeout=5.0) for f in futs]

    assert calls["n"] == 1
    assert shared_cache.stats()["misses"] == 1
    assert shared_cache.stats()["hits"] == 5
    for res in results:
        np.testing.assert_array_equal(res.data, np.full((4, 4), 7.0))

    # clear() during an in-flight compute must not pollute the cleared cache.
    entered_clear = threading.Event()
    release_clear = threading.Event()

    def gated_builder():
        entered_clear.set()
        release_clear.wait(timeout=5.0)
        return "stale_value"

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(shared_cache._get_or_compute, ("custom", "k"), gated_builder)
        assert entered_clear.wait(timeout=5.0)
        shared_cache.clear()
        release_clear.set()
        assert fut.result(timeout=5.0) == "stale_value"
    assert shared_cache.stats()["entries"] == 0
    assert shared_cache.stats()["misses"] == 0


def test_always_run_concurrent_1d_outputs_and_preflight_bad_thickness(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    from saxsabs.core._engine_io import write_1d_outputs
    from saxsabs.core.calibration_engine import CalibrationSession
    from saxsabs.core.calibration_profile import CalibrationProfile
    from saxsabs.core.execution_policy import RunPolicy

    q = np.array([0.01, 0.02, 0.05], dtype=np.float64)
    i_abs = np.array([10.0, 8.0, 5.0], dtype=np.float64)
    err_comb = np.array([0.2, 0.2, 0.2], dtype=np.float64)
    err_stat = np.array([0.1, 0.1, 0.1], dtype=np.float64)
    policy = RunPolicy(resume_enabled=False, overwrite_existing=False)
    prov = {
        "intensity_state": "absolute_cm^-1",
        "intensity_unit": "1/cm",
        "corrections_applied": '["k","thickness"]',
        "do_not_repeat": '["k","thickness"]',
    }

    def _write_once(_idx: int):
        written, skipped = write_1d_outputs(
            output_dir=tmp_path,
            stem="same_sample",
            q=q,
            i_abs=i_abs,
            err_combined=err_comb,
            err_statistical=err_stat,
            formats=("csv", "cansas_xml"),
            policy=policy,
            provenance=prov,
            sample_name="same_sample",
        )
        assert skipped is False
        return written

    with ThreadPoolExecutor(max_workers=6) as pool:
        outs = list(pool.map(_write_once, range(6)))

    csv_paths = [o["csv"] for o in outs]
    xml_paths = [o["cansas_xml"] for o in outs]
    assert len(set(csv_paths)) == 6
    assert len(set(xml_paths)) == 6

    # Non-numeric thickness in preflight_1d must report a failed item, not crash.
    sample_file = tmp_path / "rel.csv"
    sample_file.write_text(
        "# intensity_state: relative\nQ_A^-1,I_rel\n0.01,1\n0.02,2\n0.03,3\n",
        encoding="utf-8",
    )
    session = CalibrationSession(CalibrationProfile(name="p", k_factor=2.0))
    gate, reports = session.preflight_1d([sample_file], sample_thickness_cm="not-a-number")  # type: ignore[arg-type]
    assert gate.is_blocked
    assert len(reports) == 1
    assert reports[0]["status"] == "failed"


def test_cal2d_edf_header_alignment_and_batch_flat_path_provenance(tmp_path: Path):
    import json

    fabio = pytest.importorskip("fabio")
    from saxsabs.core.calibration_context import CalibrationContext
    from saxsabs.core.calibration_engine import CalibrationSession
    from saxsabs.core.calibration_profile import CalibrationProfile
    from saxsabs.core.execution_policy import RunPolicy

    poni = tmp_path / "geom.poni"
    poni.write_text("poni_version: 2\nDetector: Detector\n", encoding="utf-8")
    flat_file = tmp_path / "flat.edf"
    flat_file.write_bytes(b"flat")
    mask_file = tmp_path / "mask.npy"
    np.save(mask_file, np.zeros((4, 4), dtype=np.uint8))
    bg_file = tmp_path / "bg.tif"
    dark_file = tmp_path / "dark.tif"
    sample_file = tmp_path / "sample.tif"
    for p in (bg_file, dark_file, sample_file):
        p.write_bytes(b"frame")

    def fake_open(path):
        name = Path(path).name
        if name == "flat.edf":
            return SimpleNamespace(data=np.full((4, 4), 2.0, dtype=np.float64), header={})
        if name == "dark.tif":
            return SimpleNamespace(
                data=np.full((4, 4), 1.0, dtype=np.float64),
                header={"Exposure_time": "1.0 s"},
            )
        if name == "bg.tif":
            return SimpleNamespace(
                data=np.full((4, 4), 3.0, dtype=np.float64),
                header={"Exposure_time": "1.0 s", "MON": "10.0", "ABS": "1.0"},
            )
        return SimpleNamespace(
            data=np.full((4, 4), 13.0, dtype=np.float64),
            header={"Exposure_time": "1.0 s", "MON": "10.0", "ABS": "0.5"},
        )

    class DummyIntegrator:
        def integrate1d(self, image, npt, **kwargs):
            return SimpleNamespace(
                radial=np.array([0.01, 0.02, 0.05], dtype=np.float64),
                intensity=np.full(3, float(np.mean(image)), dtype=np.float64),
            )

    ctx = CalibrationContext(
        formula_version="v3_nist_blank_exposure_matched",
        monitor_mode="rate",
        poni_sha256="a" * 64,
        mask_sha256=None,
        flat_sha256=None,
        correct_solid_angle=True,
        polarization_factor=0.95,
        standard_key="SRM3600",
        standard_thickness_cm=0.1055,
    )
    profile = CalibrationProfile(
        name="p2d",
        k_factor=2.0,
        poni_path=str(poni),
        mask_path=str(mask_file),
        flat_path=str(flat_file),
        polarization_factor=0.95,
        calibration_context=ctx,
    )
    session = CalibrationSession(profile)
    out_dir = tmp_path / "batch_out"
    summary = session.calibrate_2d_batch(
        [sample_file, sample_file],
        output_dir=out_dir,
        backgrounds=[bg_file],
        darks=[dark_file],
        sample_thickness_cm=0.1,
        export_1d=True,
        export_2d=True,
        cal2d_apply_flat=False,
        policy=RunPolicy(resume_enabled=False, overwrite_existing=False),
        workers=2,
        integrator=DummyIntegrator(),
        open_image_fn=fake_open,
    )
    assert summary.succeeded == 2
    assert summary.failed == 0
    edf_paths = [item.output_paths["cal2d_edf"] for item in summary.items]
    assert len(set(edf_paths)) == 2

    meta = json.loads(Path(summary.items[0].output_paths["cal2d_metadata"]).read_text("utf-8"))
    assert meta["recommended_pyfai_reintegration"]["flat"] == str(flat_file)
    assert meta["calibration_context_fingerprint"] == ctx.fingerprint()

    handle = fabio.open(summary.items[0].output_paths["cal2d_edf"])
    try:
        hdr = dict(handle.header)
    finally:
        handle.close()
    assert hdr["IntensityUnit"] == "cm^-1"
    assert hdr["SolidAngleAppliedInImage"] == "false"
    assert hdr["PolarizationAppliedInImage"] == "false"
    assert hdr["FlatAppliedInImage"] == "false"
    assert hdr["MaskPath"].startswith("masks/")

    csv_text = Path(summary.items[0].output_paths["csv"]).read_text("utf-8")
    assert f"# calibration_context_fingerprint: {ctx.fingerprint()}" in csv_text
    assert "# poni_sha256: " in csv_text
    assert "# mask_sha256: " in csv_text
    assert "# flat_sha256: " in csv_text
    assert "# uncertainty_model: detector_2d_1d_uncertainty_unavailable_nan" in csv_text


def test_cli_gates_srm3600_thickness_q_metadata_partial_ledger_and_method_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    import sys

    from saxsabs import cli

    # 1. Built-in SRM 3600 rejects non-certified --thickness-cm via CLI.
    srm_q = NIST_SRM3600_DATA[:8, 0]
    srm_i = NIST_SRM3600_DATA[:8, 1] / 2.0 * 0.2
    meas = tmp_path / "srm_meas.csv"
    lines = ["# intensity_state: relative\n", "Q_A^-1,I_rel\n"]
    lines.extend(f"{q_v:.8g},{i_v:.8g}\n" for q_v, i_v in zip(srm_q, srm_i, strict=True))
    meas.write_text("".join(lines), encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        ["saxsabs", "estimate-k", "--meas", str(meas), "--thickness-cm", "0.2"],
    )
    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code == 1
    assert "0.1055" in capsys.readouterr().err

    # 2. --q-col Q preserves unit metadata when selecting a unitful Q column,
    #    and --q-col / --i-col overrides preserve # q_unit header metadata.
    unitful_q = tmp_path / "unitful_q.csv"
    unitful_q.write_text(
        "Q (nm^-1),I_other,I_meas\n"
        "0.1,1,10\n"
        "0.2,2,9\n"
        "0.3,3,8\n",
        encoding="utf-8",
    )
    prof_q = cli._read_profile_for_estimate(
        unitful_q, q_col="Q", i_col="I_meas", profile_label="measured"
    )
    assert prof_q["x_unit"] == "nm^-1"

    hdr_q = tmp_path / "hdr_q.csv"
    hdr_q.write_text(
        "# q_unit: nm^-1\n"
        "q,I_first,I_second\n"
        "0.1,1,10\n"
        "0.2,2,9\n"
        "0.3,3,8\n",
        encoding="utf-8",
    )
    prof_i = cli._read_profile_for_estimate(
        hdr_q, q_col=None, i_col="I_second", profile_label="measured"
    )
    assert prof_i["x_unit"] == "nm^-1"
    prof_qi = cli._read_profile_for_estimate(
        hdr_q, q_col="q", i_col="I_second", profile_label="measured"
    )
    assert prof_qi["x_unit"] == "nm^-1"

    # 3. _apply_declared_intensity_state accepts partial non-conflicting ledger.
    partial_profile = {
        "x": np.array([0.01, 0.02, 0.03]),
        "intensity": np.array([10.0, 9.0, 8.0]),
        "i_col": "I",
        "operator_provenance": {"corrections_applied": '["dark","background"]'},
    }
    updated = cli._apply_declared_intensity_state(partial_profile, "relative")
    assert updated["intensity_state"] == "relative"

    # 4. CLI parsers accept measured_profile alias alongside measured.
    parser = cli.build_parser()
    ns1 = parser.parse_args(
        ["subtract-fluorescence", "--sample", str(meas), "--method", "measured_profile"]
    )
    assert ns1.method == "measured_profile"
    ns2 = parser.parse_args(
        [
            "calibrate-1d-batch",
            "--k-factor",
            "2.0",
            "--inputs",
            str(meas),
            "--output-dir",
            str(tmp_path / "out"),
            "--fluorescence-method",
            "measured_profile",
        ]
    )
    assert ns2.fluorescence_method == "measured_profile"


def test_json_safe_and_workbench_save_profile_table_sanitization(tmp_path: Path):
    import json

    from saxsabs.workflows._bl19b2.common import _json_safe

    payload = {
        "scalar_nan": np.float64(np.nan),
        "scalar_inf": np.float32(np.inf),
        "arr": np.array([1.0, np.nan, -np.inf, 2.5]),
        "path": tmp_path / "x.h5",
    }
    cleaned = _json_safe(payload)
    assert cleaned["scalar_nan"] is None
    assert cleaned["scalar_inf"] is None
    assert cleaned["arr"] == [1.0, None, None, 2.5]
    json.dumps(cleaned, allow_nan=False)

    pytest.importorskip("fabio")
    pytest.importorskip("pyFAI")
    from saxsabs.workbench import _runtime as wb_rt
    from saxsabs.workbench.helpers import WorkbenchScientificHelpersMixin

    assert wb_rt._cal2d_contract_value({"a": np.float64(np.nan), "b": np.array([np.inf, 1.0])}) == {
        "a": None,
        "b": [None, 1.0],
    }

    class DummyApp(WorkbenchScientificHelpersMixin):
        pass

    from saxsabs.core.calibration_context import CalibrationContext

    ctx = CalibrationContext(
        formula_version="v3_nist_blank",
        monitor_mode="rate",
        poni_sha256="0" * 64,
        mask_sha256=None,
        flat_sha256=None,
        correct_solid_angle=True,
        polarization_factor=None,
        standard_key="SRM3600",
        standard_thickness_cm=0.1055,
    )
    app = DummyApp()
    out = app.save_profile_table(
        tmp_path / "sanitized.csv",
        np.array([0.01, 0.02, 0.03]),
        np.array([10.0, 9.0, 8.0]),
        np.array([0.1, 0.1, 0.1]),
        "Q_A^-1",
        output_format="csv",
        calibration_context=ctx,
        thickness_cm=0.1,
        thickness_source="line1\n0.99,999,1,1,1\r\nline2",
    )
    text = out.read_text(encoding="utf-8-sig")
    data_lines = [ln for ln in text.splitlines() if not ln.startswith("#")]
    assert len(data_lines) == 4  # header + 3 points (no injected fake row!)
    assert "# thickness_source: line1 0.99,999,1,1,1 line2" in text
    assert not list(tmp_path.glob(f".{out.name}.*.tmp"))


def test_calibrate_1d_batch_exports_full_context_and_subtraction_provenance(tmp_path: Path):
    from saxsabs.core.calibration_context import CalibrationContext
    from saxsabs.core.calibration_engine import CalibrationSession
    from saxsabs.core.calibration_profile import CalibrationProfile
    from saxsabs.io.parsers import read_cansas1d_xml

    ctx = CalibrationContext(
        formula_version="v3_nist_blank_exposure_matched",
        monitor_mode="rate",
        poni_sha256="b" * 64,
        mask_sha256=None,
        flat_sha256=None,
        correct_solid_angle=True,
        polarization_factor=None,
        standard_key="SRM3600",
        standard_thickness_cm=0.1055,
    )
    sample = tmp_path / "sample_rel.csv"
    sample.write_text(
        "# intensity_state: relative\n"
        "Q_A^-1,I_rel,Error\n"
        "0.01,10.0,0.2\n"
        "0.05,5.0,0.1\n"
        "0.16,2.0,0.05\n"
        "0.19,2.0,0.05\n"
        "0.22,2.0,0.05\n",
        encoding="utf-8",
    )
    buf = tmp_path / "buffer_abs.csv"
    buf.write_text(
        "# intensity_state: absolute_cm^-1\n"
        "# intensity_unit: 1/cm\n"
        '# corrections_applied: ["k","thickness"]\n'
        f"# calibration_context_fingerprint: {ctx.fingerprint()}\n"
        "# k_factor: 2.0\n"
        "Q_A^-1,I_abs_cm^-1,Error_cm^-1\n"
        "0.01,1.0,0.05\n"
        "0.05,1.0,0.05\n"
        "0.16,1.0,0.05\n"
        "0.19,1.0,0.05\n"
        "0.22,1.0,0.05\n",
        encoding="utf-8",
    )
    session = CalibrationSession(
        CalibrationProfile(name="p1d", k_factor=2.0, calibration_context=ctx)
    )
    out_const = tmp_path / "out_const"
    summary_const = session.calibrate_1d_batch(
        [sample],
        output_dir=out_const,
        sample_thickness_cm=0.1,
        buffer_path=buf,
        buffer_alpha=1.0,
        buffer_alpha_uncertainty=0.02,
        fluorescence_method="constant",
        fluorescence_f0=0.5,
        fluorescence_f0_uncertainty=0.05,
        fluorescence_beta=1.0,
        fluorescence_beta_uncertainty=0.01,
        output_formats=("csv", "cansas_xml"),
    )
    assert summary_const.succeeded == 1
    csv_const = Path(summary_const.items[0].output_paths["csv"]).read_text("utf-8")
    assert f"# calibration_context_fingerprint: {ctx.fingerprint()}" in csv_const
    assert "# buffer_alpha_uncertainty: 0.02" in csv_const
    assert "# fluorescence_f0_uncertainty: 0.05" in csv_const
    assert "# fluorescence_beta_uncertainty: 0.01" in csv_const

    xml_const = read_cansas1d_xml(summary_const.items[0].output_paths["cansas_xml"])
    prov = xml_const["operator_provenance"]
    assert prov["calibration_context_fingerprint"] == ctx.fingerprint()
    assert prov["buffer_alpha_uncertainty"] == "0.02"
    assert prov["fluorescence_f0_uncertainty"] == "0.05"
    assert prov["fluorescence_beta_uncertainty"] == "0.01"

    out_hq = tmp_path / "out_hq"
    summary_hq = session.calibrate_1d_batch(
        [sample],
        output_dir=out_hq,
        sample_thickness_cm=0.1,
        fluorescence_method="high_q_mean",
        fluorescence_high_q_window=(0.15, 0.25),
        output_formats=("csv", "cansas_xml"),
    )
    assert summary_hq.succeeded == 1
    csv_hq = Path(summary_hq.items[0].output_paths["csv"]).read_text("utf-8")
    assert "# fluorescence_high_q_window: [0.15,0.25]" in csv_hq
    xml_hq = read_cansas1d_xml(summary_hq.items[0].output_paths["cansas_xml"])
    assert xml_hq["operator_provenance"]["fluorescence_high_q_window"] == "[0.15,0.25]"
