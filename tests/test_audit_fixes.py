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
