import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from saxsabs.core.calibration_context import (
    CalibrationContext,
    builtin_reference_identity,
    canonical_reference_sha256,
    sha256_file,
)
from saxsabs.core.calibration import estimate_k_factor_robust
from saxsabs.constants import get_reference_data
from saxsabs.core.execution_policy import RunPolicy


def _load_workbench_module():
    pytest.importorskip("fabio")
    pytest.importorskip("pyFAI")

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "SASAbs.py"
    spec = importlib.util.spec_from_file_location("saxsabs_workbench_scientific_test", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _trust_cached_record_for_gate_unit_test(app):
    """Keep narrow gate unit tests focused on post-record operator checks."""
    app._refresh_and_verify_active_calibration_record = (
        lambda *, k_factor: SimpleNamespace(k_factor=k_factor)
    )

def test_workbench_uses_certified_srm3600_thickness_default():
    module = _load_workbench_module()

    assert module.DEFAULT_STANDARD_THICKNESS_MM == pytest.approx(1.055)


@pytest.mark.parametrize(
    "standard_alias",
    [
        "SRM3600",
        "srm-3600",
        "nist_srm3600",
        "NIST SRM 3600",
        "NIST-SRM-3600",
    ],
)
def test_workbench_srm3600_aliases_lock_certificate_thickness(standard_alias: str):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)

    assert module.DEFAULT_STANDARD_THICKNESS_MM / 10.0 == pytest.approx(0.1055)
    assert app.validate_standard_thickness_mm(
        standard_alias,
        1.055,
    ) == pytest.approx(1.055)
    with pytest.raises(ValueError, match="SRM 3600.*1.055"):
        app.validate_standard_thickness_mm(standard_alias, 1.0)


def test_tab3_requires_calibrated_k_source(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.calibration_context = None
    app.calibration_k_value = None

    with pytest.raises(ValueError, match="CalibrationContext|标定"):
        app.require_trusted_k_for_external(1.0)

    source_paths = []
    for name in ("poni", "standard", "background", "dark"):
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        source_paths.append(path)
    poni, standard, background, dark = source_paths
    app.calibration_context = _calibration_context(module, poni, complete=False)
    app.calibration_k_value = 2.5
    with pytest.raises(ValueError, match="来源不完整|缺少"):
        app.require_trusted_k_for_external(2.5)

    app.calibration_context = _calibration_context(module, poni)
    app.calibration_record_provenance_complete = True
    app.calibration_record_source_files_verified = True
    app.calibration_k_value = 2.5
    _trust_cached_record_for_gate_unit_test(app)
    assert app.require_trusted_k_for_external(2.5) is app.calibration_context
    with pytest.raises(ValueError, match="修改|匹配"):
        app.require_trusted_k_for_external(2.6)

def test_tab3_raw_pipeline_is_disabled_until_shared_reduction_is_validated(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")
    app.calibration_context = _calibration_context(module, poni)
    app.calibration_record_provenance_complete = True
    app.calibration_record_source_files_verified = True
    app.calibration_k_value = 2.5
    _trust_cached_record_for_gate_unit_test(app)

    with pytest.raises(ValueError, match="legacy raw 1D pipeline is disabled"):
        app.require_trusted_k_for_external(
            2.5, pipeline_mode="raw", monitor_mode="integrated"
        )
    assert app.require_trusted_k_for_external(
        2.5, pipeline_mode="scaled", monitor_mode="integrated"
    ) is app.calibration_context


def test_tab3_two_theta_requires_wavelength_and_converts_to_q():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {"x": np.array([1.0, 2.0, 3.0]), "x_col": "2theta"}

    with pytest.raises(ValueError, match="波长|wavelength"):
        app.resolve_external_x_axis("profile.dat", profile, mode="auto", wavelength_a="")

    q, label, conversion = app.resolve_external_x_axis(
        "profile.dat", profile, mode="auto", wavelength_a="1.0"
    )
    np.testing.assert_allclose(q, 4.0 * np.pi * np.sin(np.deg2rad(profile["x"] / 2.0)))
    assert label == "Q_A^-1"
    assert conversion == "two_theta_deg_to_q_a^-1"


def test_workbench_custom_reference_converts_nm_q_and_rejects_two_theta(
    monkeypatch: pytest.MonkeyPatch,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t1_std_type = _Var("Custom")
    app.t1_std_ref_path = _Var("reference.dat")
    profiles = {
        "q": {
            "x": np.array([0.1, 0.2, 0.3]),
            "x_col": "q",
            "x_unit": "nm^-1",
            "x_unit_raw": "nm^-1",
            "intensity": np.array([1.0, 2.0, 3.0]),
        },
        "two_theta": {
            "x": np.array([1.0, 2.0, 3.0]),
            "x_col": "2theta",
            "intensity": np.array([1.0, 2.0, 3.0]),
        },
    }
    captured = {}
    monkeypatch.setattr(
        "saxsabs.io.parsers.read_external_1d_profile",
        lambda _path: profiles["q"],
    )
    monkeypatch.setattr(
        module,
        "get_reference_data",
        lambda _key, q_user, i_user: (captured.setdefault("q", q_user), i_user),
    )

    app._get_std_reference_data()
    np.testing.assert_allclose(captured["q"], np.array([0.01, 0.02, 0.03]))

    monkeypatch.setattr(
        "saxsabs.io.parsers.read_external_1d_profile",
        lambda _path: profiles["two_theta"],
    )
    with pytest.raises(ValueError, match="2theta|标准参考曲线"):
        app._get_std_reference_data()


def test_theme_control_reports_unavailable_without_sv_ttk(monkeypatch: pytest.MonkeyPatch):
    module = _load_workbench_module()
    if not hasattr(module, "_sv_ttk"):
        pytest.skip("shared saxs_ui_kit theme backend is active")
    module._sv_ttk = None
    root = SimpleNamespace()
    status = []
    app = SimpleNamespace(_report_theme_unavailable=lambda: status.append("unavailable"))
    root._app_ref = app

    assert module.toggle_theme(root) is False
    assert status == ["unavailable"]


@pytest.mark.parametrize(
    ("x_col", "mode", "wavelength"),
    [
        ("2theta", "chi_deg", "1.0"),
        ("chi", "q_a^-1", ""),
        ("q_A^-1", "chi_deg", ""),
        ("q_A^-1", "two_theta_deg", "1.0"),
    ],
)
def test_tab3_rejects_named_axis_conflicting_with_explicit_mode(x_col, mode, wavelength):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {"x": np.array([1.0, 2.0, 3.0]), "x_col": x_col}

    with pytest.raises(ValueError, match="冲突|conflict|不能"):
        app.resolve_external_x_axis(
            "profile.dat", profile, mode=mode, wavelength_a=wavelength
        )


def test_tab3_auto_prefers_explicit_q_header_over_chi_suffix():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {"x": np.array([0.01, 0.02, 0.03]), "x_col": "q_A^-1"}

    x, label, conversion = app.resolve_external_x_axis(
        "misleading.chi", profile, mode="auto", wavelength_a=""
    )

    np.testing.assert_array_equal(x, profile["x"])
    assert label == "Q_A^-1"
    assert conversion == "none"


def test_tab3_rejects_cross_axis_profile_subtraction():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    sample = {"x_label": "Q_A^-1", "x_conversion": "none"}
    background = {"x_label": "Chi_deg", "x_conversion": "none"}

    with pytest.raises(ValueError, match="物理轴|axis|Q_A"):
        app.assert_external_profile_axis_compatible(sample, background, "BG")

    converted_q = {
        "x_label": "Q_A^-1",
        "x_conversion": "two_theta_deg_to_q_a^-1",
    }
    app.assert_external_profile_axis_compatible(sample, converted_q, "Buffer")


def test_tab3_q_nm_inverse_converts_to_q_angstrom_inverse():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {"x": np.array([1.0, 2.0, 3.0]), "x_col": "q_nm^-1"}

    q, label, conversion = app.resolve_external_x_axis(
        "profile.dat", profile, mode="auto", wavelength_a=""
    )

    np.testing.assert_allclose(q, [0.1, 0.2, 0.3])
    assert label == "Q_A^-1"
    assert conversion == "q_nm^-1_to_q_a^-1"


@pytest.mark.parametrize(
    "x_col",
    [
        "Q_nm1",
        "Q_A1",
        "Q (nm)",
        "Q (mm^-1)",
        "Q_nm^-1_",
        "Q_nm^-1-",
        "Q (nm^-1))",
    ],
)
def test_tab3_rejects_sign_stripped_or_unsupported_q_unit_headers(x_col):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {"x": np.array([0.01, 0.02, 0.03]), "x_col": x_col}

    with pytest.raises(ValueError, match="单位|unit|歧义|reciprocal|倒数"):
        app.resolve_external_x_axis("profile.dat", profile, mode="auto", wavelength_a="")


@pytest.mark.parametrize("header", ["Q_[(nm^-1)]", "Q_Q (nm^-1)"])
def test_tab3_parser_to_workbench_rejects_lossy_q_unit_hints(
    tmp_path: Path,
    header: str,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile_path = tmp_path / "malformed_q_header.dat"
    profile_path.write_text(
        f"{header} I\n0.1 10\n0.2 9\n0.3 8\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported or malformed Q-unit header"):
        app.read_external_1d_profile(profile_path)


@pytest.mark.parametrize("comment_header", [False, True])
def test_tab3_parser_to_workbench_converts_space_separated_q_unit_header(
    tmp_path: Path,
    comment_header: bool,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile_path = tmp_path / "space_q_unit.dat"
    prefix = "# " if comment_header else ""
    profile_path.write_text(
        f"{prefix}Q 1/nm I\n0.10 10\n0.20 9\n0.30 8\n",
        encoding="utf-8",
    )

    profile = app.read_external_1d_profile(profile_path)
    q, label, conversion = app.resolve_external_x_axis(
        profile_path,
        profile,
        mode="auto",
        wavelength_a="",
    )

    np.testing.assert_allclose(q, [0.01, 0.02, 0.03])
    assert label == "Q_A^-1"
    assert conversion == "q_nm^-1_to_q_a^-1"


@pytest.mark.parametrize("comment_header", [False, True])
def test_tab3_parser_to_workbench_converts_quoted_q_unit_header(
    tmp_path: Path,
    comment_header: bool,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile_path = tmp_path / "quoted_q_unit.csv"
    prefix = "# " if comment_header else ""
    profile_path.write_text(
        f'{prefix}"Q 1/nm",I\n1.0,100\n2.0,90\n3.0,80\n',
        encoding="utf-8",
    )

    profile = app.read_external_1d_profile(profile_path)
    q, label, conversion = app.resolve_external_x_axis(
        profile_path,
        profile,
        mode="auto",
        wavelength_a="",
    )

    np.testing.assert_allclose(q, [0.1, 0.2, 0.3])
    assert label == "Q_A^-1"
    assert conversion == "q_nm^-1_to_q_a^-1"


@pytest.mark.parametrize("header", ["Q (nm^-1) [A^-1] I", "Q nm^-10 I"])
def test_tab3_parser_to_workbench_rejects_invalid_space_q_unit_header(
    tmp_path: Path,
    header: str,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile_path = tmp_path / "invalid_space_q_unit.dat"
    profile_path.write_text(
        f"{header}\n0.10 10\n0.20 9\n0.30 8\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported or malformed Q-unit header"):
        app.read_external_1d_profile(profile_path)


def test_tab3_preserves_explicit_x_unit_and_rejects_unsupported_raw_hint():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {
        "x": np.array([1.0, 2.0, 3.0]),
        "x_col": "Q_nm1",
        "x_unit": "nm^-1",
        "x_unit_raw": "nm1",
    }
    q, label, conversion = app.resolve_external_x_axis(
        "profile.dat", profile, mode="auto", wavelength_a=""
    )
    np.testing.assert_allclose(q, [0.1, 0.2, 0.3])
    assert label == "Q_A^-1"
    assert conversion == "q_nm^-1_to_q_a^-1"

    unsupported = {
        "x": np.array([0.01, 0.02, 0.03]),
        "x_col": "Q",
        "x_unit_raw": "nm",
    }
    with pytest.raises(ValueError, match="单位|unit|歧义|reciprocal|倒数"):
        app.resolve_external_x_axis(
            "profile.dat", unsupported, mode="auto", wavelength_a=""
        )


@pytest.mark.parametrize("mode", ["auto", "q_a^-1"])
def test_tab3_ambiguous_named_q_unit_fails_closed(mode):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {"x": np.array([1.0, 2.0, 3.0]), "x_col": "q"}

    with pytest.raises(ValueError, match="单位|unit|歧义"):
        app.resolve_external_x_axis("profile.dat", profile, mode=mode, wavelength_a="")


def test_tab3_profile_x_unit_contract_has_priority_and_supports_unicode_headers():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)

    profile = {
        "x": np.array([1.0, 2.0, 3.0]),
        "x_col": "Q (misleading Chi label)",
        "x_unit": "nm^-1",
    }
    q, label, conversion = app.resolve_external_x_axis(
        "profile.dat", profile, mode="auto", wavelength_a=""
    )
    np.testing.assert_allclose(q, [0.1, 0.2, 0.3])
    assert label == "Q_A^-1"
    assert conversion == "q_nm^-1_to_q_a^-1"

    unicode_header = {
        "x": np.array([0.01, 0.02, 0.03]),
        "x_col": "Q (Å⁻¹)",
    }
    q, label, conversion = app.resolve_external_x_axis(
        "profile.dat", unicode_header, mode="auto", wavelength_a=""
    )
    np.testing.assert_array_equal(q, unicode_header["x"])
    assert label == "Q_A^-1"
    assert conversion == "none"


def test_tab3_legacy_q_unit_fallback_uses_strict_full_token_grammar(monkeypatch):
    module = _load_workbench_module()
    monkeypatch.setattr(module, "_core_canonicalize_q_unit", None)
    monkeypatch.setattr(module, "_core_q_axis_kind", None)
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)

    for raw_unit in (
        "Q_A^-1",
        "q_nm^-1",
        "Q (nm^-1)",
        "Q {Å⁻¹}",
        "nm-1",
        "A-1",
        "angstrom-1",
    ):
        q, label, _conversion = app.resolve_external_x_axis(
            "profile.dat",
            {"x": np.array([1.0]), "x_col": "Q", "x_unit": raw_unit},
            mode="auto",
            wavelength_a="",
        )
        assert label == "Q_A^-1"
        assert np.isfinite(q).all()

    for raw_unit in ("nm^-10", "Q_nonsense_nm^-1", "1/nm A^-1"):
        with pytest.raises(ValueError):
            app.resolve_external_x_axis(
                "profile.dat",
                {"x": np.array([1.0]), "x_col": "Q", "x_unit": raw_unit},
                mode="auto",
                wavelength_a="",
            )


def test_workbench_merge_ignores_nan_intensity_and_keeps_unknown_sigma():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    radial = np.array([0.1, 0.2, 0.3])
    merged = app.merge_integrate1d_results(
        [
            SimpleNamespace(
                radial=radial,
                intensity=np.array([10.0, np.nan, np.nan]),
                count=np.array([2.0, 2.0, 1.0]),
                sigma=np.array([1.0, 2.0, 3.0]),
            ),
            SimpleNamespace(
                radial=radial,
                intensity=np.array([20.0, 30.0, 40.0]),
                count=np.array([1.0, 1.0, 0.0]),
                sigma=np.array([np.nan, 4.0, 5.0]),
            ),
        ]
    )

    np.testing.assert_allclose(merged.count, [3.0, 1.0, 0.0])
    np.testing.assert_allclose(merged.intensity[:2], [40.0 / 3.0, 30.0])
    assert np.isnan(merged.intensity[2])
    assert np.isnan(merged.sigma[0])
    assert merged.sigma[1] == pytest.approx(4.0)
    assert np.isnan(merged.sigma[2])


@pytest.mark.parametrize(
    "count",
    [2.0, np.array([2.0, 2.0])],
)
def test_workbench_merge_uses_unit_weights_for_wrong_shaped_count(count):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    result = app.merge_integrate1d_results(
        [
            SimpleNamespace(
                radial=np.array([0.01, 0.02, 0.03]),
                intensity=np.array([10.0, 20.0, 30.0]),
                count=count,
                sigma=None,
            ),
            SimpleNamespace(
                radial=np.array([0.01, 0.02, 0.03]),
                intensity=np.array([20.0, 40.0, 60.0]),
                count=np.ones(3),
                sigma=None,
            ),
        ]
    )

    np.testing.assert_allclose(result.count, [2.0, 2.0, 2.0])
    np.testing.assert_allclose(result.intensity, [15.0, 30.0, 45.0])


def test_instrument_signature_exposes_only_observed_fields_and_strict_mismatch(
    monkeypatch,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    header = {
        "Wavelength": "0.1 nm",
        "Energy": "12.398 keV",
        "Distance": "1000 mm",
        "Pixel1": "100 um",
        "Pixel2": "200 um",
        "Detector": "Pilatus 1M",
    }
    signature = app.extract_instrument_signature(
        "first.tif", header_dict=header, shape=(10, 12)
    )
    assert signature["path"] == "first.tif"
    assert signature["shape"] == (10, 12)
    assert signature["detector"] == "Pilatus 1M"
    assert signature["distance_m"] == pytest.approx(1.0)
    assert signature["pixel1_m"] == pytest.approx(1.0e-4)
    assert signature["pixel2_m"] == pytest.approx(2.0e-4)
    assert signature["wavelength_a"] == pytest.approx(1.0)
    assert signature["energy_kev"] == pytest.approx(12.398)

    app.session_geometry_fallback = {}

    def fake_loader(path, *, dtype=None):
        del dtype
        if str(path) == "first.tif":
            return SimpleNamespace(data=np.zeros((10, 12)), header=header)
        return SimpleNamespace(
            data=np.zeros((12, 12)),
            header={
                "Wavelength": "0.2 nm",
                "Energy": "6.2 keV",
                "Distance": "1000 mm",
                "Pixel1": "100 um",
                "Pixel2": "200 um",
                "Detector": "Eiger",
            },
        )

    monkeypatch.setattr(module, "_workbench_load_detector_image", fake_loader)
    issues = app.check_instrument_consistency(["first.tif", "second.tif"])
    assert any("图像尺寸不一致" in issue for issue in issues)
    assert any("探测器型号不一致" in issue for issue in issues)
    assert any("波长" in issue for issue in issues)
    assert any("能量" in issue for issue in issues)


def test_instrument_consistency_applies_session_geometry_fallback_to_each_file(
    monkeypatch,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.session_geometry_fallback = {
        "wavelength_a": 1.0,
        "energy_kev": module.HC_KEV_A,
        "distance_m": 0.2,
        "pixel1_m": 1.0e-4,
        "pixel2_m": 1.0e-4,
    }

    monkeypatch.setattr(
        module,
        "_workbench_load_detector_image",
        lambda _path, dtype=None: SimpleNamespace(
            data=np.zeros((10, 10)), header={}
        ),
    )

    assert app.check_instrument_consistency(["first.tif", "second.tif"]) == []


def test_instrument_consistency_reports_unreadable_reference_file(monkeypatch):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.session_geometry_fallback = {}

    def fail_loader(_path, dtype=None):
        raise OSError("cannot read detector image")

    monkeypatch.setattr(module, "_workbench_load_detector_image", fail_loader)
    issues = app.check_instrument_consistency(["first.tif"])

    assert len(issues) == 1
    assert "first.tif" in issues[0]
    assert "cannot read detector image" in issues[0]


def test_instrument_consistency_checks_reliable_poni_distance_and_pixels(monkeypatch):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.session_geometry_fallback = {}
    headers = {
        "Wavelength": "1 A",
        "Distance": "200 mm",
        "Pixel1": "100 um",
        "Pixel2": "100 um",
    }
    monkeypatch.setattr(
        module,
        "_workbench_load_detector_image",
        lambda _path, dtype=None: SimpleNamespace(
            data=np.zeros((10, 10)), header=headers
        ),
    )
    fake_ai = SimpleNamespace(
        wavelength=0.1e-10,
        dist=0.3,
        detector=SimpleNamespace(pixel1=2.0e-4, pixel2=1.0e-4),
    )
    monkeypatch.setattr(module.pyFAI, "load", lambda _path: fake_ai)

    issues = app.check_instrument_consistency(
        ["sample.tif"], poni_path="geometry.poni", tol_pct=0.5
    )
    assert any("poni 样探距" in issue for issue in issues)
    assert any("poni pixel1" in issue for issue in issues)


@pytest.mark.parametrize("tol_pct", [0.0, -0.1, np.nan, np.inf, -np.inf])
def test_instrument_consistency_rejects_nonfinite_or_nonpositive_tolerance(
    monkeypatch, tol_pct
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.session_geometry_fallback = {}
    monkeypatch.setattr(
        module,
        "_workbench_load_detector_image",
        lambda *_args, **_kwargs: pytest.fail(
            "invalid tolerance must fail before loading files"
        ),
    )

    issues = app.check_instrument_consistency(["sample.tif"], tol_pct=tol_pct)

    assert issues
    assert "有限正数" in issues[0]


def test_instrument_signature_rejects_explicit_wavelength_energy_pair_mismatch(
    monkeypatch,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.session_geometry_fallback = {}
    bad_header = {"Wavelength": "1 A", "Energy": "6 keV"}
    monkeypatch.setattr(
        module,
        "_workbench_load_detector_image",
        lambda _path, dtype=None: SimpleNamespace(
            data=np.zeros((10, 10)), header=bad_header
        ),
    )

    issues = app.check_instrument_consistency(["sample.tif"], tol_pct=0.5)
    assert any("波长与能量内部不一致" in issue for issue in issues)


def test_tab3_profile_parser_preserves_operator_fingerprint_header(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    fingerprint = "a" * 64
    profile_path = tmp_path / "profile.dat"
    profile_path.write_text(
        f"# calibration_context_fingerprint: {fingerprint}\n"
        "# q_A^-1 I_rel\n"
        "0.01 1\n0.02 2\n0.03 3\n",
        encoding="utf-8",
    )

    profile = app.read_external_1d_profile(profile_path)

    assert profile["x_col"] == "q_A^-1"
    assert profile["operator_provenance"]["calibration_context_fingerprint"] == fingerprint


def test_tab3_profile_parser_prefers_combined_over_earlier_statistical_column(
    tmp_path,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile_path = tmp_path / "profile_uncertainties.csv"
    profile_path.write_text(
        "q,intensity,Error_Statistical_cm^-1,Error_CombinedStandard_cm^-1\n"
        "0.10,100,1.0,1.5\n"
        "0.20,90,2.0,2.5\n"
        "0.30,80,3.0,3.5\n",
        encoding="utf-8",
    )

    profile = app.read_external_1d_profile(profile_path)

    assert profile["err_col"] == "Error_CombinedStandard_cm^-1"
    np.testing.assert_allclose(profile["uncertainty"], [1.5, 2.5, 3.5])


def test_tab3_formal_external_profile_requires_matching_operator_provenance(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")
    context = _calibration_context(module, poni)
    profile = {"x_label": "Q_A^-1", "x_conversion": "none"}

    with pytest.raises(ValueError, match="operator provenance|来源|fingerprint"):
        app.require_external_profile_operator_provenance(profile, context, "sample.dat")

    profile["operator_provenance"] = {
        "calibration_context_fingerprint": "0" * 64,
    }
    with pytest.raises(ValueError, match="fingerprint|不匹配"):
        app.require_external_profile_operator_provenance(profile, context, "sample.dat")

    profile["operator_provenance"] = {
        "calibration_context_fingerprint": context.fingerprint(),
    }
    assert app.require_external_profile_operator_provenance(
        profile, context, "sample.dat"
    ) == context.fingerprint()


def test_tab3_auto_axis_fails_closed_for_unknown_x_column():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {"x": np.array([1.0, 2.0, 3.0]), "x_col": "x"}

    with pytest.raises(ValueError, match="X轴|axis"):
        app.resolve_external_x_axis("profile.dat", profile, mode="auto", wavelength_a="")


def test_tab3_raw_fallback_parameters_must_be_explicit():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.get_external_meta_for_file = lambda *_args: None
    app.parse_external_1d_header_meta = lambda *_args: {
        "exp": None,
        "mon": None,
        "trans": None,
        "thk_mm": None,
    }
    app.t3_sample_exp = _Var("")
    app.t3_sample_i0 = _Var("")
    app.t3_sample_t = _Var("")

    with pytest.raises(ValueError, match="显式|explicit"):
        app.resolve_external_sample_params("profile.dat", {}, "rate")

    app.t3_sample_exp.set("2")
    app.t3_sample_i0.set("3")
    app.t3_sample_t.set("0.5")
    result = app.resolve_external_sample_params("profile.dat", {}, "rate")
    assert result["norm"] == pytest.approx(3.0)
    assert result["source"] == "fixed_explicit"


def test_tab2_auto_references_do_not_require_fixed_bg_or_dark(monkeypatch):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t2_bg_candidates = ["auto-bg.tif"]
    app.t2_dark_candidates = ["auto-dark.tif"]
    app.build_reference_library = lambda paths: [
        {"path": path, "exp": 1.0, "mon": 10.0, "trans": 1.0}
        for path in paths
    ]

    def fixed_reference_must_not_be_opened(_path):
        raise AssertionError("auto mode opened a fixed reference")

    monkeypatch.setattr(module.fabio, "open", fixed_reference_must_not_be_opened)
    result = app.prepare_batch_references(
        ref_mode="auto",
        bg_path="",
        dark_path="",
        monitor_mode="rate",
    )

    assert result["ref_mode"] == "auto"
    assert result["fixed_bg_net"] is None
    assert result["fixed_dark_data"] is None
    assert result["bg_library"][0]["path"] == "auto-bg.tif"
    assert result["dark_library"][0]["path"] == "auto-dark.tif"


def test_tab2_fixed_references_still_fail_closed_when_paths_are_missing():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)

    with pytest.raises(ValueError, match="固定参考模式.*背景或暗场"):
        app.prepare_batch_references(
            ref_mode="fixed",
            bg_path="",
            dark_path="",
            monitor_mode="rate",
        )


def test_tab2_fixed_reference_dry_check_rejects_sample_shape_mismatch(
    monkeypatch: pytest.MonkeyPatch,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    monkeypatch.setattr(
        module,
        "_workbench_load_detector_image",
        lambda _path, dtype=None: SimpleNamespace(data=np.zeros((3, 4))),
    )
    payload = {"fixed_dark_data": np.zeros((2, 2))}

    with pytest.raises(ValueError, match="sample/reference shape mismatch"):
        app.validate_fixed_reference_shape("sample.tif", payload)


def test_tab2_radial_chi_with_fluorescence_fails_closed():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)

    with pytest.raises(ValueError, match="radial_chi.*fluorescence"):
        app.validate_t2_mode_contract(["radial_chi"], True)

    app.validate_t2_mode_contract(["radial_chi"], False)


def test_tab2_queue_normalization_removes_duplicate_paths_before_approval():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t2_files = ["sample.tif", "sample.tif", "other.tif"]
    app.refresh_queue_status = lambda: None
    invalidated = []
    app._invalidate_workbench_preflight = invalidated.append

    normalized, changed = app.normalize_t2_queue()

    assert changed is True
    assert normalized == [str(Path("sample.tif")), str(Path("other.tif"))]
    assert app.t2_files == normalized
    assert invalidated == ["t2"]


def test_tab3_queue_change_invalidates_old_approval_before_execution():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t3_files = ["sample.dat", "sample.dat"]
    app.t3_resume_enabled = _Var(False)
    app.refresh_external_1d_status = lambda: None
    invalidated = []
    app._invalidate_workbench_preflight = invalidated.append
    observed = {}

    def require(tab):
        observed["tab"] = tab
        observed["files"] = list(app.t3_files)
        raise RuntimeError("stale preflight approval")

    app._require_current_workbench_preflight = require
    errors = []
    app.show_error = lambda _title, message: errors.append(message)

    app.run_external_1d_batch()

    assert observed == {"tab": "t3", "files": ["sample.dat"]}
    assert invalidated == ["t3"]
    assert errors and "stale preflight" in errors[0]

def test_tab2_dry_run_marks_calibration_gate_failure_as_blocked():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t2_files = ["sample.tif"]
    app.global_vars = {
        "k_factor": _Var(2.5),
        "poni_path": _Var("geometry.poni"),
        "bg_exp": _Var(1.0),
        "bg_i0": _Var(10.0),
    }
    app.t2_calc_mode = _Var("fixed")
    app.t2_mu = _Var("")
    app.t2_fixed_thk = _Var(1.0)
    app.t2_mask_path = _Var("")
    app.t2_flat_path = _Var("")
    app.t2_apply_solid_angle = _Var(True)
    app.t2_workers = _Var(1)
    app.t2_ref_mode = _Var("fixed")
    app.t2_strict_instrument = _Var(False)
    app.get_monitor_mode = lambda: "rate"
    app.get_selected_modes = lambda: ["1d_full"]
    app.resolve_t2_polarization = lambda: (False, None)
    app.resolve_sample_thickness_config = lambda **_kwargs: {
        "mode": "fixed",
        "mu_cm_inv": None,
        "fixed_thickness_cm": 0.1,
    }
    app.compute_norm_factor = lambda *_args: 1.0
    app.parse_header = lambda _path: (1.0, 10.0, 0.5)

    def reject_context(**_kwargs):
        raise ValueError("CalibrationContext missing")

    app.require_calibration_context_for_batch = reject_context
    captured = {}

    class StopAfterGate(Exception):
        pass

    def capture_gate(**kwargs):
        captured.update(kwargs)
        raise StopAfterGate

    app._evaluate_preflight_gate = capture_gate
    with pytest.raises(StopAfterGate):
        app.dry_run()

    assert captured["total_files"] == 1
    assert captured["failed_files"] == 1
    assert captured["warnings_count"] >= 1


@pytest.mark.parametrize(
    ("mode", "resume_enabled"),
    [("auto", False), ("fixed", True)],
)
def test_tab2_dry_run_blocks_disabled_formal_configurations(mode, resume_enabled):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t2_files = ["sample.tif"]
    app.global_vars = {
        "k_factor": _Var(2.5),
        "poni_path": _Var("geometry.poni"),
        "bg_exp": _Var(1.0),
        "bg_i0": _Var(10.0),
        "bg_t": _Var(1.0),
    }
    app.t2_calc_mode = _Var(mode)
    app.t2_resume_enabled = _Var(resume_enabled)
    app.t2_mu = _Var("20.0")
    app.t2_fixed_thk = _Var(1.0)
    app.t2_mask_path = _Var("")
    app.t2_flat_path = _Var("")
    app.t2_apply_solid_angle = _Var(True)
    app.t2_workers = _Var(1)
    app.t2_ref_mode = _Var("fixed")
    app.t2_strict_instrument = _Var(False)
    app.get_monitor_mode = lambda: "rate"
    app.get_selected_modes = lambda: ["1d_full"]
    app.resolve_t2_polarization = lambda: (False, None)
    app.compute_norm_factor = lambda *_args: 1.0
    app.parse_header = lambda _path: (1.0, 10.0, 0.5)
    app.require_calibration_context_for_batch = lambda **_kwargs: object()
    captured = {}

    class StopAfterGate(Exception):
        pass

    def capture_gate(**kwargs):
        captured.update(kwargs)
        raise StopAfterGate

    app._evaluate_preflight_gate = capture_gate
    with pytest.raises(StopAfterGate):
        app.dry_run()

    assert captured["total_files"] == 1
    assert captured["failed_files"] == 1
    assert captured["warnings_count"] >= 1


def test_tab2_dry_run_reuses_fluorescence_validation_and_blocks_missing_f0():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t2_files = ["sample.tif"]
    app.global_vars = {
        "k_factor": _Var(2.5),
        "poni_path": _Var("geometry.poni"),
        "bg_exp": _Var(1.0),
        "bg_i0": _Var(10.0),
        "bg_t": _Var(1.0),
    }
    app.t2_calc_mode = _Var("fixed")
    app.t2_mu = _Var("")
    app.t2_fixed_thk = _Var(1.0)
    app.t2_mask_path = _Var("")
    app.t2_flat_path = _Var("")
    app.t2_apply_solid_angle = _Var(True)
    app.t2_workers = _Var(1)
    app.t2_ref_mode = _Var("fixed")
    app.t2_strict_instrument = _Var(False)
    app.t2_resume_enabled = _Var(False)
    app.t2_fluo_enabled = _Var(True)
    app.t2_fluo_method = _Var("constant")
    app.t2_fluo_f0 = _Var("")
    app.t2_fluo_f0_uncertainty = _Var("")
    app.t2_fluo_beta = _Var(1.0)
    app.t2_fluo_beta_uncertainty = _Var("")
    app.t2_fluo_qmin = _Var("")
    app.t2_fluo_qmax = _Var("")
    app.t2_fluo_path = _Var("")
    app.t2_fluo_status = _Var("")
    app.get_monitor_mode = lambda: "rate"
    app.get_selected_modes = lambda: ["1d_full"]
    app.resolve_t2_polarization = lambda: (False, None)
    app.resolve_sample_thickness_config = lambda **_kwargs: {
        "mode": "fixed",
        "mu_cm_inv": None,
        "fixed_thickness_cm": 0.1,
    }
    app.compute_norm_factor = lambda *_args: 1.0
    app.parse_header = lambda _path: (1.0, 10.0, 0.5)
    app.require_calibration_context_for_batch = lambda **_kwargs: object()

    captured = {}

    class StopAfterGate(Exception):
        pass

    def capture_gate(**kwargs):
        captured.update(kwargs)
        raise StopAfterGate

    app._evaluate_preflight_gate = capture_gate
    with pytest.raises(StopAfterGate):
        app.dry_run()

    assert captured["failed_files"] == 1
    assert captured["warnings_count"] >= 1


def test_tab2_dry_run_blocks_structured_format_for_radial_chi():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t2_files = ["sample.tif"]
    app.global_vars = {
        "k_factor": _Var(2.5),
        "poni_path": _Var("geometry.poni"),
        "bg_exp": _Var(1.0),
        "bg_i0": _Var(10.0),
        "bg_t": _Var(1.0),
    }
    app.t2_calc_mode = _Var("fixed")
    app.t2_mu = _Var("")
    app.t2_fixed_thk = _Var(1.0)
    app.t2_mask_path = _Var("")
    app.t2_flat_path = _Var("")
    app.t2_apply_solid_angle = _Var(True)
    app.t2_workers = _Var(1)
    app.t2_ref_mode = _Var("fixed")
    app.t2_strict_instrument = _Var(False)
    app.t2_output_format = _Var("cansas_xml")
    app.t2_rad_qmin = _Var(0.01)
    app.t2_rad_qmax = _Var(0.03)
    app.get_monitor_mode = lambda: "rate"
    app.get_selected_modes = lambda: ["radial_chi"]
    app.resolve_t2_polarization = lambda: (False, None)
    app.resolve_sample_thickness_config = lambda **_kwargs: {
        "mode": "fixed",
        "mu_cm_inv": None,
        "fixed_thickness_cm": 0.1,
    }
    app.compute_norm_factor = lambda *_args: 1.0
    app.parse_header = lambda _path: (1.0, 10.0, 0.5)
    app.require_calibration_context_for_batch = lambda **_kwargs: object()
    captured = {}

    class StopAfterGate(Exception):
        pass

    def capture_gate(**kwargs):
        captured.update(kwargs)
        raise StopAfterGate

    app._evaluate_preflight_gate = capture_gate
    with pytest.raises(StopAfterGate):
        app.dry_run()

    assert captured["failed_files"] == 1
    assert captured["warnings_count"] >= 1


@pytest.mark.parametrize(
    ("export_cal2d", "expected_failed_files"),
    # Cal2D execution still consumes fixed BG/Dark references; missing or
    # unreadable references must block every formal output mode.
    [(False, 1), (True, 1)],
)
def test_tab2_dry_run_empty_modes_blocks_unless_cal2d_export_is_enabled(
    export_cal2d, expected_failed_files
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t2_files = ["sample.tif"]
    app.global_vars = {
        "k_factor": _Var(2.5),
        "poni_path": _Var("geometry.poni"),
        "bg_exp": _Var(1.0),
        "bg_i0": _Var(10.0),
        "bg_t": _Var(1.0),
    }
    app.t2_calc_mode = _Var("fixed")
    app.t2_mu = _Var("")
    app.t2_fixed_thk = _Var(1.0)
    app.t2_mask_path = _Var("")
    app.t2_flat_path = _Var("")
    app.t2_apply_solid_angle = _Var(True)
    app.t2_workers = _Var(1)
    app.t2_ref_mode = _Var("fixed")
    app.t2_strict_instrument = _Var(False)
    app.t2_output_format = _Var("tsv")
    app.t2_export_cal2d = _Var(export_cal2d)
    app.get_monitor_mode = lambda: "rate"
    app.get_selected_modes = lambda: []
    app.resolve_t2_polarization = lambda: (False, None)
    app.resolve_sample_thickness_config = lambda **_kwargs: {
        "mode": "fixed",
        "mu_cm_inv": None,
        "fixed_thickness_cm": 0.1,
    }
    app.compute_norm_factor = lambda *_args: 1.0
    app.parse_header = lambda _path: (1.0, 10.0, 0.5)
    app.require_calibration_context_for_batch = lambda **_kwargs: object()
    captured = {}

    class StopAfterGate(Exception):
        pass

    def capture_gate(**kwargs):
        captured.update(kwargs)
        raise StopAfterGate

    app._evaluate_preflight_gate = capture_gate
    with pytest.raises(StopAfterGate):
        app.dry_run()

    assert captured["failed_files"] == expected_failed_files


def test_tab2_dry_run_strict_instrument_mismatch_is_blocking():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t2_files = ["sample.tif"]
    app.global_vars = {
        "k_factor": _Var(2.5),
        "poni_path": _Var("geometry.poni"),
        "bg_exp": _Var(1.0),
        "bg_i0": _Var(10.0),
        "bg_t": _Var(1.0),
    }
    app.t2_calc_mode = _Var("fixed")
    app.t2_mu = _Var("")
    app.t2_fixed_thk = _Var(1.0)
    app.t2_mask_path = _Var("")
    app.t2_flat_path = _Var("")
    app.t2_apply_solid_angle = _Var(True)
    app.t2_workers = _Var(1)
    app.t2_ref_mode = _Var("fixed")
    app.t2_strict_instrument = _Var(True)
    app.t2_instr_tol_pct = _Var(0.5)
    app.t2_output_format = _Var("tsv")
    app.get_monitor_mode = lambda: "rate"
    app.get_selected_modes = lambda: ["1d_full"]
    app.resolve_t2_polarization = lambda: (False, None)
    app.resolve_sample_thickness_config = lambda **_kwargs: {
        "mode": "fixed",
        "mu_cm_inv": None,
        "fixed_thickness_cm": 0.1,
    }
    app.compute_norm_factor = lambda *_args: 1.0
    app.parse_header = lambda _path: (1.0, 10.0, 0.5)
    app.require_calibration_context_for_batch = lambda **_kwargs: object()
    app.check_instrument_consistency = lambda *_args, **_kwargs: [
        "sample.tif: wavelength mismatch"
    ]
    captured = {}

    class StopAfterGate(Exception):
        pass

    def capture_gate(**kwargs):
        captured.update(kwargs)
        raise StopAfterGate

    app._evaluate_preflight_gate = capture_gate
    with pytest.raises(StopAfterGate):
        app.dry_run()

    assert captured["failed_files"] == 1
    assert captured["warnings_count"] >= 1


def test_tab3_dry_run_blocks_structured_format_for_chi_profile(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    fingerprint = "d" * 64
    sample = tmp_path / "chi_profile.dat"
    sample.write_text(
        f"# calibration_context_fingerprint: {fingerprint}\n"
        "# intensity_state: relative\n"
        "# corrections_applied: []\n"
        "# chi I_rel Error\n"
        "0 10 0.1\n10 9 0.1\n20 8 0.1\n",
        encoding="utf-8",
    )
    app.t3_files = [str(sample)]
    app.t3_pipeline_mode = _Var("scaled")
    app.t3_corr_mode = _Var("k_only")
    app.t3_fixed_thk = _Var(1.0)
    app.t3_resume_enabled = _Var(False)
    app.t3_output_format = _Var("cansas_xml")
    app.t3_x_mode = _Var("auto")
    app.t3_wavelength_a = _Var("")
    app.t3_buffer_enabled = _Var(False)
    app.t3_buffer_status = _Var("")
    app.t3_fluo_enabled = _Var(False)
    app.global_vars = {"k_factor": _Var(2.5)}
    app.get_monitor_mode = lambda: "rate"
    context = SimpleNamespace(fingerprint=lambda: fingerprint)
    app.require_trusted_k_for_external = lambda *_args, **_kwargs: context
    app.require_external_profile_operator_provenance = lambda *_args, **_kwargs: fingerprint
    captured = {}

    class StopAfterGate(Exception):
        pass

    def capture_gate(**kwargs):
        captured.update(kwargs)
        raise StopAfterGate

    app._evaluate_preflight_gate = capture_gate
    with pytest.raises(StopAfterGate):
        app.dry_run_external_1d()

    assert captured["failed_files"] == 1
    assert captured["warnings_count"] >= 0


def test_t2_measured_fluorescence_uses_auto_q_without_tab3_axis_state(monkeypatch):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t2_fluo_enabled = _Var(True)
    app.t2_fluo_method = _Var("measured")
    app.t2_fluo_f0 = _Var("")
    app.t2_fluo_f0_uncertainty = _Var("")
    app.t2_fluo_beta = _Var(1.0)
    app.t2_fluo_beta_uncertainty = _Var("0")
    app.t2_fluo_qmin = _Var("")
    app.t2_fluo_qmax = _Var("")
    app.t2_fluo_path = _Var("measured.dat")
    app.t2_fluo_status = _Var("")
    calls = {}

    def capture_axis(path, profile, *, mode=None, wavelength_a=None):
        calls.update(mode=mode, wavelength_a=wavelength_a)
        return {
            **profile,
            "x_label": "Q_A^-1",
            "x_conversion": "q_nm^-1_to_q_a^-1",
        }

    app.read_external_1d_profile = lambda _path: {
        "x": np.array([0.1, 0.2, 0.3]),
        "x_col": "Q",
        "x_unit": "nm^-1",
    }
    app.prepare_external_profile_axis = capture_axis
    app.require_external_profile_operator_provenance = lambda *_args, **_kwargs: "f" * 64
    monkeypatch.setattr(
        module,
        "require_absolute_input_for_fluorescence_subtraction",
        lambda *_args, **_kwargs: None,
    )
    app._optional_file_sha256 = lambda _path: "a" * 64
    context = SimpleNamespace()

    payload = app.prepare_workbench_fluorescence(
        source="t2",
        pipeline_mode="scaled",
        calibration_context=context,
        k_factor=2.5,
        require_scaled_pipeline=False,
    )

    assert payload["enabled"] is True
    assert calls == {"mode": "auto", "wavelength_a": ""}


@pytest.mark.parametrize(
    ("thickness_mm", "resume_enabled"),
    [(0.0, False), (1.0, True)],
)
def test_tab3_dry_run_blocks_zero_thickness_and_exists_only_resume(
    tmp_path,
    thickness_mm,
    resume_enabled,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    fingerprint = "c" * 64
    sample = tmp_path / "sample.dat"
    sample.write_text(
        f"# calibration_context_fingerprint: {fingerprint}\n"
        "# intensity_state: relative\n"
        "# corrections_applied: []\n"
        "# q_A^-1 I_rel Error\n"
        "0.01 10 0.1\n0.02 9 0.1\n0.03 8 0.1\n",
        encoding="utf-8",
    )
    app.t3_files = [str(sample)]
    app.t3_pipeline_mode = _Var("scaled")
    app.t3_corr_mode = _Var("k_over_d")
    app.t3_fixed_thk = _Var(thickness_mm)
    app.t3_resume_enabled = _Var(resume_enabled)
    app.t3_buffer_enabled = _Var(False)
    app.t3_buffer_path = _Var("")
    app.t3_buffer_status = _Var("")
    app.t3_alpha = _Var(1.0)
    app.t3_x_mode = _Var("auto")
    app.t3_wavelength_a = _Var("")
    app.global_vars = {"k_factor": _Var(2.5)}
    app.get_monitor_mode = lambda: "rate"
    context = SimpleNamespace(fingerprint=lambda: fingerprint)
    app.require_trusted_k_for_external = lambda *_args, **_kwargs: context
    captured = {}

    class StopAfterGate(Exception):
        pass

    def capture_gate(**kwargs):
        captured.update(kwargs)
        raise StopAfterGate

    app._evaluate_preflight_gate = capture_gate
    with pytest.raises(StopAfterGate):
        app.dry_run_external_1d()

    assert captured["total_files"] == 1
    assert captured["failed_files"] == 1
    assert captured["warnings_count"] >= 1


@pytest.mark.parametrize(
    ("mode", "resume_enabled", "expected"),
    [
        ("auto", False, "requires fixed thickness"),
        ("fixed", True, "exists-only resume"),
    ],
)
def test_tab2_run_hard_rejects_disabled_paths(mode, resume_enabled, expected):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t2_calc_mode = _Var(mode)
    app.t2_resume_enabled = _Var(resume_enabled)
    app._require_current_workbench_preflight = lambda _tab: None
    errors = []
    app.show_error = lambda _title, message: errors.append(message)

    app.run_batch()

    assert errors and expected in errors[0]


def test_tab3_run_hard_rejects_exists_only_resume():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t3_resume_enabled = _Var(True)
    app._require_current_workbench_preflight = lambda _tab: None
    errors = []
    app.show_error = lambda _title, message: errors.append(message)

    app.run_external_1d_batch()

    assert errors and "exists-only resume" in errors[0]


def test_reference_library_mutations_immediately_invalidate_tab2_preflight(
    monkeypatch,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t2_bg_candidates = []
    app.t2_dark_candidates = []
    app.t2_bg_lib_info = _Var("")
    app.t2_dark_lib_info = _Var("")
    invalidations = []
    app._invalidate_workbench_preflight = invalidations.append
    app.log = lambda _message: None
    app.confirm_action = lambda _key: True

    selections = iter([("bg.tif",), ("dark.tif",)])
    monkeypatch.setattr(
        module.filedialog,
        "askopenfilenames",
        lambda **_kwargs: next(selections),
    )
    app.add_bg_library_files()
    app.add_dark_library_files()

    monkeypatch.setattr(module.filedialog, "askdirectory", lambda: "library")
    recursive = iter([["bg-recursive.tif"], ["dark-recursive.tif"]])
    app._collect_image_files_recursive = lambda _directory: next(recursive)
    app.add_bg_library_folder_recursive()
    app.add_dark_library_folder_recursive()
    app.clear_reference_libraries()

    assert invalidations == ["t2"] * 5


def test_workbench_safety_copy_and_legacy_resume_default_are_explicit():
    module = _load_workbench_module()

    assert module.DEFAULT_LEGACY_RESUME_ENABLED is False
    assert module.DEFAULT_SAMPLE_THICKNESS_MODE == "fixed"
    assert module.WORKBENCH_MIN_SIZE == (900, 600)
    assert module.WORKBENCH_MIN_SIZE[0] <= 980
    assert module.WORKBENCH_MIN_SIZE[1] <= 640
    assert "Disabled diagnostic" in module.I18N["en"]["rb_t2_auto_thk"]
    assert "Per-frame T normalization remains active" in module.I18N["en"][
        "tip_t2_fix_thk"
    ]
    assert "Disabled" in module.I18N["en"]["cb_t3_resume"]
    assert "xraydb mu_elam / Elam" in module.I18N["en"]["lbl_mu_source"]
    assert "reduced relative" in module.I18N["en"]["hint_t3_global"]
    assert "provenance-aware diagnostic" in module.I18N["en"]["tip_t2_mu_est"]
    assert "optional" in module.I18N["en"]["lbl_t3_alpha_uncertainty"]
    assert "stays NaN" in module.I18N["en"]["hint_t3_alpha_uncertainty"]
    assert "\u539f\u4f4d" in module.I18N["zh"]["hint_t2_thickness"]


def test_workbench_ui_contract_keeps_labels_tooltips_and_stable_format_tokens():
    module = _load_workbench_module()

    assert module.OUTPUT_FORMAT_TOKENS == ("tsv", "csv", "cansas_xml", "nxcansas_h5")
    for language in ("en", "zh"):
        pack = module.I18N[language]
        for key in (
            "lbl_t2_fluo_method",
            "lbl_t2_fluo_f0",
            "lbl_t2_fluo_f0_uncertainty",
            "lbl_t2_fluo_beta",
            "lbl_t2_fluo_beta_uncertainty",
            "lbl_t2_fluo_qmin",
            "lbl_t2_fluo_qmax",
            "lbl_t3_fluo_beta_uncertainty",
            "lbl_t3_fluo_qmin",
            "lbl_t3_fluo_qmax",
            "tip_output_format",
            "tip_browse_file",
            "tip_browse_dir",
        ):
            assert pack[key]
    assert module.I18N["en"]["lbl_t1_std_file"] == "Standard image:"
    assert "NIST matching" not in module.I18N["en"]["tip_t1_calibrate"]
    assert "orange reference markers" in module.I18N["en"]["tip_t1_plot"]
    assert "橙色参考点" in module.I18N["zh"]["tip_t1_plot"]
    assert "0 < T ≤ 1" in module.I18N["en"]["hint_t1_phys"]
    assert "0 < T ≤ 1" in module.I18N["zh"]["hint_t1_phys"]
    assert set(module.EXTERNAL_1D_FILE_PATTERN.split()) >= {
        "*.dat",
        "*.txt",
        "*.chi",
        "*.csv",
        "*.xml",
        "*.h5",
        "*.hdf5",
        "*.hdf",
        "*.nxs",
    }
    assert ".h5 .hdf5 .hdf .nxs" in module.I18N["en"]["lbl_t3_formats"]
    assert ".h5 .hdf5 .hdf .nxs" in module.I18N["zh"]["lbl_t3_formats"]
    assert "canSAS XML" in module.I18N["en"]["tip_output_format"]
    assert "Q (Å⁻¹)" in module.I18N["en"]["tip_output_format"]
    assert "does not change output routing" in module.I18N["en"]["tip_t2_group"]
    assert "不会改变输出路由" in module.I18N["zh"]["tip_t2_group"]


def test_workbench_minsize_preserves_normal_minimum_and_caps_small_geometry():
    module = _load_workbench_module()
    geometry = SimpleNamespace(width=736, height=520)

    assert module.SAXSAbsWorkbenchApp._window_min_size_for_geometry(geometry) == (
        736,
        520,
    )
    assert module.SAXSAbsWorkbenchApp._window_min_size_for_geometry(
        SimpleNamespace(width=960, height=620)
    ) == module.WORKBENCH_MIN_SIZE
    assert module.SAXSAbsWorkbenchApp._window_min_size_for_geometry(None) == (
        900,
        600,
    )


@pytest.mark.parametrize("output_format", ["cansas_xml", "nxcansas_h5"])
def test_structured_output_formats_fail_closed_for_chi_and_accept_q(output_format):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)

    with pytest.raises(ValueError, match=r"Q_A\^-1|Q.*轴"):
        app.validate_output_format_for_axis(output_format, "Chi_deg")
    assert app.validate_output_format_for_axis(output_format, "Q_A^-1") == output_format
    assert app.validate_output_format_for_axis("tsv", "Chi_deg") == "tsv"


def test_nxcansas_validation_reports_missing_h5py(monkeypatch):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    monkeypatch.setitem(sys.modules, "h5py", None)

    with pytest.raises(ValueError, match=r"h5py.*pip install saxsabs\[hdf5\]"):
        app.validate_output_format_for_axis("nxcansas_h5", "Q_A^-1")


def test_fixed_tab2_preflight_excludes_diagnostic_mu_payload():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t2_files = []
    app.t2_bg_candidates = []
    app.t2_dark_candidates = []
    app.t2_calc_mode = _Var("fixed")
    app.t2_mu = _Var("74.5503553881")
    app.t2_mu_provenance = {"provenance_sha256": "diagnostic"}

    fixed = app._t2_preflight_config()

    assert fixed["t2_mu"] is None
    assert fixed["mu_provenance"] is None

    app.t2_calc_mode.set("auto")
    diagnostic = app._t2_preflight_config()
    assert diagnostic["t2_mu"] == "74.5503553881"
    assert diagnostic["mu_provenance"] == app.t2_mu_provenance


def test_mu_poni_snapshot_detects_path_content_energy_and_read_failures(
    tmp_path,
    monkeypatch,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    poni = tmp_path / "geometry.poni"
    poni.write_text("first", encoding="utf-8")
    app.global_vars = {"poni_path": _Var(str(poni))}
    wavelength_m = (module.HC_KEV_A / 30.0) * 1e-10
    monkeypatch.setattr(
        module.pyFAI,
        "load",
        lambda _path: SimpleNamespace(wavelength=wavelength_m),
    )

    snapshot = app._current_mu_poni_snapshot()
    payload = {
        "geometry_poni_path": snapshot["path"],
        "geometry_poni_sha256": snapshot["sha256"],
        "geometry_energy_kev": snapshot["energy_kev"],
    }

    assert snapshot["error"] is None
    assert snapshot["energy_kev"] == pytest.approx(30.0)
    assert app._mu_payload_geometry_is_current(payload, snapshot)

    poni.write_text("second-content", encoding="utf-8")
    changed = app._current_mu_poni_snapshot()
    assert changed["sha256"] != snapshot["sha256"]
    assert not app._mu_payload_geometry_is_current(payload, changed)

    def fail_load(_path):
        raise ValueError("bad PONI")

    monkeypatch.setattr(module.pyFAI, "load", fail_load)
    unreadable = app._current_mu_poni_snapshot()
    assert "bad PONI" in unreadable["error"]
    assert not app._mu_payload_geometry_is_current(payload, unreadable)


def test_workbench_blocked_preflight_disables_run_button():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t2_files = []

    class Button:
        def __init__(self):
            self.state = None

        def configure(self, *, state):
            self.state = state

    app.t2_run_button = Button()
    blocked = SimpleNamespace(level="BLOCKED")
    approval = app._record_workbench_preflight("t2", blocked)

    assert approval.level == "BLOCKED"
    assert app.t2_preflight_level == "BLOCKED"
    assert app.t2_preflight_fingerprint == approval.fingerprint
    assert app.t2_run_button.state == "disabled"

    ready = SimpleNamespace(level="READY")
    app._record_workbench_preflight("t2", ready)
    assert app.t2_run_button.state == "normal"


def test_workbench_preflight_is_bound_to_current_gui_configuration():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t2_files = []
    app.t2_fixed_thk = _Var(1.0)
    app.t2_preflight_approval = module.approve_preflight(
        app._t2_preflight_config(), "READY"
    )

    app._require_current_workbench_preflight("t2")
    app.t2_fixed_thk.set(1.1)
    with pytest.raises(RuntimeError, match="configuration changed"):
        app._require_current_workbench_preflight("t2")


def test_workbench_preflight_detects_input_file_change(tmp_path):
    module = _load_workbench_module()
    sample = tmp_path / "sample.tif"
    sample.write_bytes(b"first")
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t2_files = [str(sample)]
    app.t2_preflight_approval = module.approve_preflight(
        app._t2_preflight_config(), "READY"
    )

    sample.write_bytes(b"changed-size")
    with pytest.raises(RuntimeError, match="configuration changed"):
        app._require_current_workbench_preflight("t2")


def test_workbench_language_refresh_keeps_preflight_approvals_and_explicitly_skips_invalidation():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.root = SimpleNamespace(title=Mock())
    app.refresh_help_text = Mock()
    app._refresh_output_format_combos = Mock()
    app.t2_preflight_approval = object()
    app.t3_preflight_approval = object()
    app.refresh_queue_status = Mock()
    app.refresh_external_1d_status = Mock()

    app.refresh_ui_language()

    app.refresh_queue_status.assert_called_once_with(invalidate=False)
    app.refresh_external_1d_status.assert_called_once_with(invalidate=False)
    assert app.t2_preflight_approval is not None
    assert app.t3_preflight_approval is not None


def test_workbench_language_refresh_relocalizes_existing_job_status():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.root = SimpleNamespace(title=Mock())
    app._status_var = _Var(module.I18N["en"]["status_batch_failed"])
    app.t2_job_status = "failed"
    app._workbench_last_job_tab = "t2"
    app.refresh_help_text = Mock()
    app.refresh_queue_status = Mock()
    app.refresh_external_1d_status = Mock()

    app.language = "zh"
    app.refresh_ui_language()

    assert app._status_var.get() == module.I18N["zh"]["status_batch_failed"]
    assert app.t2_job_status == "failed"


def test_workbench_status_refresh_defaults_to_preflight_invalidation():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app._invalidate_workbench_preflight = Mock()

    app.refresh_queue_status()
    app.refresh_external_1d_status()

    assert [item.args for item in app._invalidate_workbench_preflight.call_args_list] == [
        ("t2",),
        ("t3",),
    ]


def test_workbench_preflight_file_identity_hash_detects_same_stat_content_replacement(
    tmp_path,
):
    module = _load_workbench_module()
    sample = tmp_path / "sample.tif"
    sample.write_bytes(b"first!")
    first = module.SAXSAbsWorkbenchApp._preflight_file_identity(sample)
    original_stat = sample.stat()

    sample.write_bytes(b"second")
    os.utime(sample, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    second = module.SAXSAbsWorkbenchApp._preflight_file_identity(sample)

    assert first["identity_valid"] is True
    assert second["identity_valid"] is True
    assert first["size"] == second["size"] == 6
    assert first["mtime_ns"] == second["mtime_ns"]
    assert first["sha256"] != second["sha256"]

    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t2_files = [str(sample)]
    # Approve the original content, then replace it with the same-size content
    # and restore the original timestamp to exercise the hash-only boundary.
    sample.write_bytes(b"first!")
    os.utime(sample, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    app.t2_preflight_approval = module.approve_preflight(
        app._t2_preflight_config(), "READY"
    )
    sample.write_bytes(b"second")
    os.utime(sample, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    with pytest.raises(RuntimeError, match="configuration changed"):
        app._require_current_workbench_preflight("t2")


def test_workbench_preflight_file_identity_fails_closed_for_unreadable_source(
    tmp_path,
    monkeypatch,
):
    module = _load_workbench_module()
    sample = tmp_path / "sample.dat"
    sample.write_bytes(b"profile")

    def refuse_open(_self, *_args, **_kwargs):
        raise PermissionError("permission denied")

    monkeypatch.setattr(module.Path, "open", refuse_open)
    identity = module.SAXSAbsWorkbenchApp._preflight_file_identity(sample)

    assert identity["exists"] is False
    assert identity["identity_valid"] is False
    assert identity["sha256"] is None
    assert "permission denied" in identity["identity_error"]


def test_workbench_preflight_does_not_accept_missing_file_identity(tmp_path):
    module = _load_workbench_module()
    missing = tmp_path / "missing.dat"
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t2_files = [str(missing)]
    app.t2_preflight_approval = module.approve_preflight(
        app._t2_preflight_config(), "READY"
    )

    with pytest.raises(RuntimeError, match="identity.*missing|missing.*identity"):
        app._require_current_workbench_preflight("t2")


def test_tab2_empty_dry_check_reports_localized_prompt():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t2_files = []
    app.show_info = Mock()

    app.dry_run()

    app.show_info.assert_called_once_with(
        "msg_preview_title", module.I18N["en"]["msg_t2_queue_empty"]
    )


def test_tab2_completion_message_is_localized_for_english_and_chinese():
    module = _load_workbench_module()

    assert "批处理完成" not in module.I18N["en"]["msg_batch_done_title"]
    assert "稳健批处理完成" not in module.I18N["en"]["msg_batch_done_body"]
    assert "Batch Completed" == module.I18N["en"]["msg_batch_done_title"]
    assert "批处理完成" == module.I18N["zh"]["msg_batch_done_title"]


def test_tab2_completion_call_uses_real_localized_formatter_path():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.show_info = Mock()

    app._show_batch_completion(
        sample_success=1,
        sample_partial=0,
        sample_skip=0,
        sample_fail=0,
        mode_summary="1d_full: success 1 / skipped 0 / failed 0",
        dir_summary="1d_full -> processed_robust_1d_full",
        report="batch_report.csv",
        cal2d_manifest=None,
        tab3_metadata=None,
        meta="run_meta.json",
    )

    app.show_info.assert_called_once()
    title_key, message = app.show_info.call_args.args
    assert title_key == "msg_batch_done_title"
    assert "Robust batch processing completed." in message
    assert "batch_report.csv" in message
    assert "not enabled" in message
    assert "export failed" in message
    assert "批处理" not in message


def test_tab2_and_tab3_disabled_stale_optional_paths_are_not_hashed_as_active(
    tmp_path,
):
    module = _load_workbench_module()
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")
    missing = tmp_path / "stale-disabled.dat"

    t2 = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    t2.global_vars = {
        "poni_path": _Var(str(poni)),
        "bg_path": _Var(str(missing)),
        "dark_path": _Var(str(missing)),
        "mask_path": _Var(""),
        "flat_path": _Var(""),
    }
    t2.t2_files = []
    t2.t2_ref_mode = _Var("auto")
    t2.t2_mask_path = _Var("")
    t2.t2_flat_path = _Var("")
    t2.t2_fluo_enabled = _Var(False)
    t2.t2_fluo_method = _Var("measured")
    t2.t2_fluo_path = _Var(str(missing))
    t2_config = t2._t2_preflight_config()

    assert t2_config["t2_fluo_path_identity"]["identity_active"] is False
    assert t2_config["global"]["bg_path_identity"][0]["identity_active"] is False
    assert t2_config["global"]["dark_path_identity"][0]["identity_active"] is False
    t2.t2_preflight_approval = module.approve_preflight(t2_config, "READY")
    t2._require_current_workbench_preflight("t2")

    t3 = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    t3.global_vars = {
        "poni_path": _Var(str(poni)),
        "bg_path": _Var(str(missing)),
        "dark_path": _Var(str(missing)),
        "mask_path": _Var(str(missing)),
        "flat_path": _Var(str(missing)),
    }
    t3.t3_files = []
    t3.t3_pipeline_mode = _Var("scaled")
    t3.t3_meta_csv_path = _Var(str(missing))
    t3.t3_bg1d_path = _Var(str(missing))
    t3.t3_dark1d_path = _Var(str(missing))
    t3.t3_buffer_enabled = _Var(False)
    t3.t3_buffer_path = _Var(str(missing))
    t3.t3_fluo_enabled = _Var(False)
    t3.t3_fluo_method = _Var("measured")
    t3.t3_fluo_path = _Var(str(missing))
    t3_config = t3._t3_preflight_config()

    for key in (
        "t3_meta_csv_path_identity",
        "t3_bg1d_path_identity",
        "t3_dark1d_path_identity",
        "t3_buffer_path_identity",
        "t3_fluo_path_identity",
    ):
        assert t3_config[key]["identity_active"] is False
    assert all(
        identity["identity_active"] is False
        for key, identity in (
            ("bg_path_identity", t3_config["global"].get("bg_path_identity", [{}])[0]),
            ("dark_path_identity", t3_config["global"].get("dark_path_identity", [{}])[0]),
        )
    )
    t3.t3_preflight_approval = module.approve_preflight(t3_config, "READY")
    t3._require_current_workbench_preflight("t3")

    # The raw path remains part of the canonical configuration, so changing a
    # disabled value still invalidates an earlier approval without hashing it.
    t3.t3_buffer_path.set(str(tmp_path / "another-disabled.dat"))
    with pytest.raises(RuntimeError, match="configuration changed"):
        t3._require_current_workbench_preflight("t3")


def test_workbench_active_optional_path_missing_still_blocks_run(tmp_path):
    module = _load_workbench_module()
    missing = tmp_path / "missing-buffer.dat"
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t3_files = []
    app.t3_pipeline_mode = _Var("scaled")
    app.t3_buffer_enabled = _Var(True)
    app.t3_buffer_path = _Var(str(missing))
    config = app._t3_preflight_config()
    assert config["t3_buffer_path_identity"]["identity_active"] is True
    assert config["t3_buffer_path_identity"]["identity_valid"] is False
    app.t3_preflight_approval = module.approve_preflight(config, "READY")

    with pytest.raises(RuntimeError, match="identity"):
        app._require_current_workbench_preflight("t3")


@pytest.mark.parametrize(
    ("path_name", "extra_setup"),
    [
        ("t2_mask_path", lambda app, path: setattr(app, "t2_mask_path", _Var(str(path)))),
        ("t2_flat_path", lambda app, path: setattr(app, "t2_flat_path", _Var(str(path)))),
        (
            "t2_fluo_path",
            lambda app, path: (
                setattr(app, "t2_fluo_enabled", _Var(True)),
                setattr(app, "t2_fluo_method", _Var("measured")),
                setattr(app, "t2_fluo_path", _Var(str(path))),
            ),
        ),
    ],
)
def test_tab2_active_missing_optional_path_blocks_run(tmp_path, path_name, extra_setup):
    module = _load_workbench_module()
    missing = tmp_path / f"{path_name}.dat"
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t2_files = []
    app.t2_fluo_enabled = _Var(False)
    app.t2_fluo_method = _Var("constant")
    app.t2_fluo_path = _Var("")
    extra_setup(app, missing)
    config = app._t2_preflight_config()

    assert config[f"{path_name}_identity"]["identity_active"] is True
    assert config[f"{path_name}_identity"]["identity_valid"] is False
    app.t2_preflight_approval = module.approve_preflight(config, "READY")

    with pytest.raises(RuntimeError, match="identity"):
        app._require_current_workbench_preflight("t2")


def test_tab3_raw_active_missing_metadata_path_blocks_run(tmp_path):
    module = _load_workbench_module()
    missing = tmp_path / "missing-metadata.csv"
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t3_files = []
    app.t3_pipeline_mode = _Var("raw")
    app.t3_meta_csv_path = _Var(str(missing))
    config = app._t3_preflight_config()

    assert config["t3_meta_csv_path_identity"]["identity_active"] is True
    assert config["t3_meta_csv_path_identity"]["identity_valid"] is False
    app.t3_preflight_approval = module.approve_preflight(config, "READY")

    with pytest.raises(RuntimeError, match="identity"):
        app._require_current_workbench_preflight("t3")


@pytest.mark.parametrize(
    ("tab", "enabled_name", "path_name", "method_setup"),
    [
        ("t2", "t2_fluo_enabled", "t2_fluo_path", lambda app: setattr(app, "t2_fluo_method", _Var("measured"))),
        ("t3", "t3_buffer_enabled", "t3_buffer_path", lambda _app: None),
    ],
)
def test_workbench_enabled_required_file_slot_with_blank_path_blocks_run(
    tab,
    enabled_name,
    path_name,
    method_setup,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {}
    app.t2_files = []
    app.t3_files = []
    setattr(app, enabled_name, _Var(True))
    setattr(app, path_name, _Var(""))
    method_setup(app)
    config = app._t2_preflight_config() if tab == "t2" else app._t3_preflight_config()

    assert config[f"{path_name}_identity"]["identity_active"] is True
    assert config[f"{path_name}_identity"]["identity_valid"] is False
    setattr(app, f"{tab}_preflight_approval", module.approve_preflight(config, "READY"))

    with pytest.raises(RuntimeError, match="identity"):
        app._require_current_workbench_preflight(tab)


@pytest.mark.parametrize(
    ("axis_header", "x_values", "expected_conversion", "expected_q"),
    [
        ("q_m^-1", [1.0e8, 2.0e8], "q_m^-1_to_q_a^-1", [0.01, 0.02]),
        ("1/m", [1.0e8, 2.0e8], "q_m^-1_to_q_a^-1", [0.01, 0.02]),
    ],
)
def test_tab3_workbench_converts_m_inverse_q_to_angstrom_inverse(
    axis_header,
    x_values,
    expected_conversion,
    expected_q,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {
        "x": np.asarray(x_values),
        "x_col": "q",
        "x_unit": axis_header,
        "x_unit_raw": axis_header,
    }

    q, label, conversion = app.resolve_external_x_axis(
        "profile.dat", profile, mode="auto"
    )

    np.testing.assert_allclose(q, expected_q)
    assert label == "Q_A^-1"
    assert conversion == expected_conversion


def test_tab3_m_inverse_conversion_is_allowed_for_profile_alignment():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    profile = {
        "x": np.array([1.0e8, 2.0e8]),
        "x_col": "q",
        "x_unit": "m^-1",
        "x_unit_raw": "1/m",
    }
    prepared = app.prepare_external_profile_axis("profile.dat", profile, mode="auto")
    app.assert_external_profile_axis_compatible(prepared, prepared, "reference")
class _FakeProgressBar:
    def __init__(self, value=0):
        self.values = {"value": value}

    def __getitem__(self, key):
        return self.values[key]

    def __setitem__(self, key, value):
        self.values[key] = value


@pytest.mark.parametrize(
    ("runner", "bar_name", "files_name", "resume_name"),
    [
        ("run_batch", "prog_bar", "t2_files", "t2_resume_enabled"),
        ("run_external_1d_batch", "t3_prog_bar", "t3_files", "t3_resume_enabled"),
    ],
)
def test_workbench_failed_run_clears_stale_progress_and_marks_failure(
    runner,
    bar_name,
    files_name,
    resume_name,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.root = SimpleNamespace()
    app._status_var = _Var("old status")
    setattr(app, bar_name, _FakeProgressBar(value=100))
    setattr(app, files_name, [])
    setattr(app, resume_name, _Var(False))
    app.normalize_t2_queue = lambda: ([], False)
    app.normalize_t3_queue = lambda: ([], False)
    app.show_error = Mock()

    getattr(app, runner)()

    assert getattr(app, bar_name)["value"] == 0
    assert getattr(app, "t2_job_status", getattr(app, "t3_job_status", None)) == "failed"
    app.show_error.assert_called_once()

def test_workbench_requires_explicit_thickness_after_selecting_non_srm_standard():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)

    class Var:
        def __init__(self, value=None):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    app.t1_std_combo = SimpleNamespace(get=lambda: "Water")
    app._t1_std_option_map = {"Water": "Water_20C"}
    app.t1_std_type = Var("SRM3600")
    app.t1_params = {"std_thk": Var(module.DEFAULT_STANDARD_THICKNESS_MM)}
    app.t1_water_row = SimpleNamespace(pack_forget=lambda: None, pack=lambda **_kwargs: None)
    ref_frame = SimpleNamespace(pack_forget=lambda: None, pack=lambda **_kwargs: None)
    app.t1_ref_row = {"frame": ref_frame}

    app._on_std_type_changed()

    assert app.t1_std_type.get() == "Water_20C"
    assert app.t1_params["std_thk"].get() == 0.0


def test_workbench_blank_normalization_exposure_matches_dark_and_does_not_divide_by_blank_t(
    monkeypatch,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)

    blank = SimpleNamespace(data=np.array([[30.0]]), header={})
    monkeypatch.setattr(module.fabio, "open", lambda _path: blank)
    app._assert_same_shape = lambda *_args: None
    app.parse_header = lambda *_args, **_kwargs: (10.0, 1.0, 0.99)

    image, norms, paths = app.build_composite_bg_net(
        ["blank.tif"],
        np.array([[2.0]]),
        "rate",
        (10.0, 1.0, 0.99),
        dark_exposure_s=1.0,
        ref_shape=(1, 1),
    )

    # Dark contributes 2 counts/s, so the 10 s blank contains 20 dark counts.
    # NIST blank normalization is (30 - 20) / (10 * I0), without division by T_blank.
    np.testing.assert_allclose(image, [[1.0]])
    assert norms == [10.0]
    assert paths == ["blank.tif"]


def test_workbench_requires_dark_exposure_metadata():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.parse_header = lambda *_args, **_kwargs: (None, None, None)

    with pytest.raises(ValueError, match="dark.*exposure|曝光"):
        app.read_required_dark_exposure("dark.tif")


def test_workbench_builds_one_correction_policy_for_calibration_and_batch():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    mask = np.array([[False, True]])
    flat = np.array([[1.0, 1.1]])

    kwargs = app.build_integration_correction_kwargs(
        correct_solid_angle=True,
        error_model="azimuthal",
        mask=mask,
        flat=flat,
        polarization_factor=0.95,
    )

    assert kwargs["correctSolidAngle"] is True
    assert kwargs["error_model"] == "azimuthal"
    assert kwargs["mask"] is mask
    assert kwargs["flat"] is flat
    assert kwargs["polarization_factor"] == pytest.approx(0.95)


def test_workbench_sample_task_uses_exposure_matched_dark_before_integration(
    tmp_path,
    monkeypatch,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    sample_path = tmp_path / "sample.tif"
    sample_path.write_text("sample", encoding="utf-8")
    output_dir = tmp_path / "profiles"
    output_dir.mkdir()
    integrated = {}

    class FakeAI:
        def integrate1d(self, image, _npt, **_kwargs):
            integrated["image"] = np.asarray(image).copy()
            return SimpleNamespace(
                radial=np.array([0.01, 0.02, 0.03]),
                intensity=np.array([9.0, 9.0, 9.0]),
                sigma=None,
            )

    monkeypatch.setattr(
        module.fabio,
        "open",
        lambda _path: SimpleNamespace(data=np.array([[70.0]]), header={}),
    )
    app.parse_header = lambda *_args, **_kwargs: (10.0, 1.0, 0.5)

    context = {
        "selected_modes": ["1d_full"],
        "save_dirs": {"1d_full": output_dir},
        "parallel": False,
        "image_cache": {},
        "cache_lock": SimpleNamespace(__enter__=lambda self: self, __exit__=lambda *args: None),
        "ai_shared": FakeAI(),
        "run_policy": RunPolicy(resume_enabled=False, overwrite_existing=False),
        "resume": False,
        "overwrite": False,
        "export_cal2d": False,
        "poni_path": tmp_path / "geometry.poni",
        "ref_mode": "fixed",
        "fixed_dark_data": np.array([[2.0]]),
        "fixed_dark_exposure_s": 1.0,
        "fixed_bg_norm": 10.0,
        "fixed_bg_net": np.array([[1.0]]),
        "fixed_bg_path": "blank.tif",
        "fixed_dark_path": "dark.tif",
        "mask_arr": None,
        "flat_arr": None,
        "calc_mode": "fixed",
        "fixed_thk_cm": 0.1,
        "monitor_mode": "rate",
        "k_factor": 1.0,
        "apply_solid_angle": False,
        "error_model": "none",
        "polarization_applied": False,
        "polarization": None,
        "bg_alpha": 1.0,
        "output_format": "tsv",
    }

    result = app.process_sample_task(1, str(sample_path), "sample", context)

    # (70 - 2*10)/(10*1*0.5) - 1 = 9
    np.testing.assert_allclose(integrated["image"], [[9.0]])
    assert result["row"]["Status"] == "成功"


def _calibration_context(
    module,
    poni: Path,
    mask: Path | None = None,
    flat: Path | None = None,
    *,
    complete: bool = True,
):
    source_hash = sha256_file(poni)
    reference_identity = builtin_reference_identity("SRM3600")
    provenance = {}
    if complete:
        provenance = {
            "standard_data_sha256": source_hash,
            "background_data_sha256": (source_hash,),
            "dark_data_sha256": (source_hash,),
            "standard_monitor": 10.0,
            "standard_transmission": 0.5,
            "standard_exposure_s": 1.0,
            "background_monitors": (10.0,),
            "background_transmissions": (1.0,),
            "background_exposure_s": (1.0,),
            "dark_exposure_s": (1.0,),
            "q_window": (0.01, 0.2),
            "reference_model_id": reference_identity.model_id,
            "reference_model_version": reference_identity.model_version,
            "reference_canonical_sha256": reference_identity.canonical_sha256,
            "background_scale_alpha": 1.0,
            "background_composition_rule": "arithmetic_mean_of_normalized_backgrounds",
            "integration_unit": "q_A^-1",
            "integration_method": "pyFAI.integrate1d",
            "integration_npt": 1000,
            "integration_engine_version": "test-pyfai",
            "robust_estimator": "median_with_mad_rejection",
            "robust_mad_multiplier": 3.0,
            "robust_positive_floor": 1e-9,
            "robust_min_points": 3,
            "robust_zero_mad_relative_tolerance": 1e-12,
        }
    return CalibrationContext(
        formula_version=module.WORKBENCH_FORMULA_VERSION,
        monitor_mode="rate",
        poni_sha256=source_hash,
        mask_sha256=sha256_file(mask) if mask is not None else None,
        flat_sha256=sha256_file(flat) if flat is not None else None,
        correct_solid_angle=True,
        polarization_factor=None,
        standard_key="SRM3600",
        standard_thickness_cm=0.1055,
        **provenance,
    )

def test_workbench_blocks_manual_k_without_calibration_context(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.calibration_context = None
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")

    with pytest.raises(ValueError, match="CalibrationContext|上下文"):
        app.require_calibration_context_for_batch(
            k_factor=2.5,
            monitor_mode="rate",
            poni_path=poni,
            mask_path=None,
            flat_path=None,
            correct_solid_angle=True,
            polarization_factor=None,
        )


def test_workbench_blocks_incomplete_context_for_formal_tab2_output(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")
    app.calibration_context = _calibration_context(module, poni, complete=False)
    app.calibration_k_value = 2.5

    with pytest.raises(ValueError, match="来源不完整|provenance|缺少"):
        app.require_calibration_context_for_batch(
            k_factor=2.5,
            monitor_mode="rate",
            poni_path=poni,
            mask_path=None,
            flat_path=None,
            correct_solid_angle=True,
            polarization_factor=None,
        )


def test_workbench_blocks_complete_context_without_active_record(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")
    app.calibration_context = _calibration_context(module, poni)
    app.calibration_record_provenance_complete = False
    app.calibration_record_source_files_verified = False
    app.calibration_k_value = 2.5

    with pytest.raises(ValueError, match="CalibrationRecord|记录"):
        app.require_calibration_context_for_batch(
            k_factor=2.5,
            monitor_mode="rate",
            poni_path=poni,
            mask_path=None,
            flat_path=None,
            correct_solid_angle=True,
            polarization_factor=None,
        )


def test_workbench_accepts_only_matching_calibration_context(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    poni = tmp_path / "geometry.poni"
    mask = tmp_path / "mask.npy"
    flat = tmp_path / "flat.npy"
    poni.write_text("poni", encoding="utf-8")
    mask.write_bytes(b"mask")
    flat.write_bytes(b"flat")
    app.calibration_context = _calibration_context(module, poni, mask, flat)
    app.calibration_record_provenance_complete = True
    app.calibration_record_source_files_verified = True
    app.calibration_k_value = 2.5
    _trust_cached_record_for_gate_unit_test(app)

    result = app.require_calibration_context_for_batch(
        k_factor=2.5,
        monitor_mode="rate",
        poni_path=poni,
        mask_path=mask,
        flat_path=flat,
        correct_solid_angle=True,
        polarization_factor=None,
    )

    assert result.fingerprint() == app.calibration_context.fingerprint()

    flat.write_bytes(b"changed-flat")
    with pytest.raises(ValueError, match="flat_sha256"):
        app.require_calibration_context_for_batch(
            k_factor=2.5,
            monitor_mode="rate",
            poni_path=poni,
            mask_path=mask,
            flat_path=flat,
            correct_solid_angle=True,
            polarization_factor=None,
        )


class _Var:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def _record_app(module):
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.global_vars = {
        "k_factor": _Var(1.0),
        "monitor_mode": _Var("integrated"),
        "poni_path": _Var(""),
        "mask_path": _Var(""),
        "flat_path": _Var(""),
        "apply_solid_angle": _Var(False),
        "k_solid_angle": _Var("unknown"),
        "polarization_enabled": _Var(False),
        "polarization_factor": _Var(0.0),
    }
    app.calibration_context = None
    app.calibration_k_value = None
    app.calibration_uncertainty = None
    return app


def test_workbench_k_uncertainty_keeps_srm_builtin_and_marks_unknown_standards():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    q_ref, i_ref = get_reference_data("SRM3600")
    result = estimate_k_factor_robust(
        q_meas=q_ref,
        i_meas_per_cm=i_ref / 2.0,
        q_window=(float(q_ref.min()), float(q_ref.max())),
    )

    srm = app.build_calibration_uncertainty_payload(
        result.k_statistical_standard_uncertainty,
        result.k_standard_uncertainty,
        result.k_expanded_uncertainty,
        result.coverage_factor,
    )
    unknown = app.build_calibration_uncertainty_payload(0.01, None, None, None)

    assert srm["standard_uncertainty_status"] == "available"
    assert srm["k_standard_uncertainty"] is not None
    # The SRM certificate coverage factor describes the reference values only;
    # it is not a system-wide factor for the workbench calibration budget.
    assert result.reference_coverage_factor is not None
    assert srm["k_expanded_uncertainty"] is None
    assert srm["coverage_factor"] is None
    assert unknown["standard_uncertainty_status"] == "unknown"
    assert unknown["k_standard_uncertainty"] is None
    assert unknown["k_expanded_uncertainty"] is None
    assert unknown["coverage_factor"] is None


def test_workbench_non_srm_selection_resets_certificate_thickness():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t1_std_combo = SimpleNamespace(get=lambda: "Custom")
    app._t1_std_option_map = {"Custom": "Custom"}
    app.t1_std_type = _Var("SRM3600")
    app.t1_params = {"std_thk": _Var(module.DEFAULT_STANDARD_THICKNESS_MM)}
    app.t1_water_row = SimpleNamespace(pack_forget=lambda: None, pack=lambda **_kwargs: None)
    frame = SimpleNamespace(pack_forget=lambda: None, pack=lambda **_kwargs: None)
    app.t1_ref_row = {"frame": frame}

    app._on_std_type_changed()

    assert app.t1_std_type.get() == "Custom"
    assert app.t1_params["std_thk"].get() == 0.0


def test_workbench_sample_thickness_modes_are_explicit_and_mutually_exclusive():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    assert module.DEFAULT_SAMPLE_MU_CM_INV is None

    fixed = app.resolve_sample_thickness_config(
        mode="fixed", mu_value="", fixed_thickness_mm=1.2
    )
    assert fixed == {"mode": "fixed", "mu_cm_inv": None, "fixed_thickness_cm": 0.12}

    with pytest.raises(ValueError, match="mu|衰减"):
        app.resolve_sample_thickness_config(
            mode="auto", mu_value="", fixed_thickness_mm=1.2
        )

    beer_lambert = app.resolve_sample_thickness_config(
        mode="auto", mu_value="20.2", fixed_thickness_mm=0
    )
    assert beer_lambert == {
        "mode": "auto",
        "mu_cm_inv": 20.2,
        "fixed_thickness_cm": None,
    }


def test_workbench_calibration_record_round_trips_k_context_and_uncertainty(tmp_path):
    module = _load_workbench_module()
    app = _record_app(module)
    poni = tmp_path / "geometry.poni"
    mask = tmp_path / "mask.npy"
    flat = tmp_path / "flat.npy"
    poni.write_text("poni", encoding="utf-8")
    mask.write_bytes(b"mask")
    flat.write_bytes(b"flat")
    context = _calibration_context(module, poni, mask, flat)
    record_path = tmp_path / "calibration_record.json"
    uncertainty = app.build_calibration_uncertainty_payload(0.01, 0.02, 0.04, 2.0)

    app.save_calibration_record(
        record_path,
        k_factor=2.5,
        calibration_context=context,
        calibration_uncertainty=uncertainty,
        poni_path=poni,
        mask_path=mask,
        flat_path=flat,
    )
    app.load_calibration_record(record_path)

    assert app.global_vars["k_factor"].get() == pytest.approx(2.5)
    assert app.calibration_k_value == pytest.approx(2.5)
    assert app.calibration_context.fingerprint() == context.fingerprint()
    assert app.calibration_uncertainty == uncertainty
    assert app.global_vars["poni_path"].get() == str(poni)
    assert app.global_vars["mask_path"].get() == str(mask)
    assert app.global_vars["flat_path"].get() == str(flat)


@pytest.mark.parametrize("missing_context", [True, False])
def test_workbench_calibration_record_rejects_missing_or_tampered_context(
    tmp_path,
    missing_context,
):
    module = _load_workbench_module()
    app = _record_app(module)
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")
    context = _calibration_context(module, poni)
    record_path = tmp_path / "calibration_record.json"
    app.save_calibration_record(
        record_path,
        k_factor=2.5,
        calibration_context=context,
        calibration_uncertainty=None,
        poni_path=poni,
        mask_path=None,
        flat_path=None,
    )
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    if missing_context:
        payload.pop("calibration_context")
    else:
        payload["calibration_context"]["monitor_mode"] = "integrated"
    record_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="[Cc]ontext|fingerprint|完整性"):
        app.load_calibration_record(record_path)

    assert app.calibration_context is None
    assert app.calibration_k_value is None


def test_apply_session_invalidates_legacy_k_without_context(tmp_path):
    module = _load_workbench_module()
    app = _record_app(module)
    app.language = "en"
    app.calibration_context = object()
    app.calibration_k_value = 2.5
    app.session_geometry_fallback = {}
    app.t1_files = {"std": _Var("")}
    app.show_error = lambda *_args, **_kwargs: None
    shown = []
    app.show_info = lambda _title, message: shown.append(message)
    session_path = tmp_path / "session.json"
    session_path.write_text('{"calibration": {"k_factor": 9.0}}', encoding="utf-8")

    app.apply_session(str(session_path))

    assert app.calibration_context is None
    assert app.calibration_k_value is None
    assert any("ignored" in message.lower() or "忽略" in message for message in shown)


def test_apply_session_safely_loads_complete_relative_calibration_record(tmp_path):
    module = _load_workbench_module()
    app = _record_app(module)
    app.session_geometry_fallback = {}
    app.t1_files = {"std": _Var("")}
    app.show_error = lambda *_args, **_kwargs: None
    shown = []
    app.show_info = lambda _title, message: shown.append(message)
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")
    context = _calibration_context(module, poni)
    record_path = tmp_path / "calibration_record.json"
    app.save_calibration_record(
        record_path,
        k_factor=2.5,
        calibration_context=context,
        calibration_uncertainty=None,
        poni_path=poni,
        mask_path=None,
        flat_path=None,
    )
    session_path = tmp_path / "session.json"
    session_path.write_text(
        json.dumps({"calibration": {"calibration_record_path": record_path.name}}),
        encoding="utf-8",
    )

    app.apply_session(str(session_path))

    assert app.calibration_k_value == pytest.approx(2.5)
    assert app.calibration_context.fingerprint() == context.fingerprint()
    assert any("record loaded" in message.lower() for message in shown)


def test_apply_session_resolves_relative_paths_from_session_directory_and_reports_callback_error(
    tmp_path: Path,
):
    module = _load_workbench_module()
    app = _record_app(module)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    standard = inputs / "standard.tif"
    standard.write_bytes(b"placeholder")
    app.t1_files = {"std": _Var("")}
    app.on_load_std_t1 = lambda path: (_ for _ in ()).throw(RuntimeError("header callback failed"))
    shown = []
    app.show_error = lambda *_args, **_kwargs: None
    app.show_info = lambda _title, message: shown.append(message)
    session_path = tmp_path / "session.json"
    session_path.write_text(
        json.dumps(
            {
                "schema": "saxsabs.session.v1",
                "calibration": {"std_path": "inputs/standard.tif"},
            }
        ),
        encoding="utf-8",
    )

    app.apply_session(str(session_path))

    assert app.t1_files["std"].get() == str(standard.resolve())
    assert any("callback load failed" in message.lower() for message in shown)


def test_apply_session_rejects_invalid_geometry_and_clears_stale_k(tmp_path: Path):
    module = _load_workbench_module()
    app = _record_app(module)
    app.language = "en"
    app.calibration_context = object()
    app.calibration_k_value = 3.0
    shown = []
    app.show_error = lambda _title, message: shown.append(message)
    session_path = tmp_path / "invalid-session.json"
    session_path.write_text(
        json.dumps({"geometry": {"wl_A": 0.0}}),
        encoding="utf-8",
    )

    app.apply_session(str(session_path))

    assert app.calibration_context is None
    assert app.calibration_k_value is None
    assert shown and "geometry" in shown[0].lower()


def test_calibrated_2d_reintegration_matches_direct_absolute_1d_with_same_policy():
    pytest.importorskip("pyFAI")
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    yy, xx = np.indices((64, 64), dtype=np.float64)
    img_net = 2.0 + 0.03 * xx + 0.05 * yy + 0.2 * np.sin(xx / 7.0)
    mask = np.zeros((64, 64), dtype=bool)
    mask[:2, :] = True
    flat = 0.95 + 0.001 * xx
    ai = AzimuthalIntegrator(
        dist=0.2,
        poni1=0.0032,
        poni2=0.0032,
        pixel1=1e-4,
        pixel2=1e-4,
        wavelength=1e-10,
    )
    kwargs = app.build_integration_correction_kwargs(
        correct_solid_angle=True,
        error_model="none",
        mask=mask,
        flat=flat,
        polarization_factor=0.95,
    )
    scale = 2.5 / 0.2

    direct = ai.integrate1d(img_net, 48, unit="q_A^-1", **kwargs)
    calibrated_2d = img_net * scale
    regenerated = ai.integrate1d(calibrated_2d, 48, unit="q_A^-1", **kwargs)

    np.testing.assert_allclose(
        np.asarray(regenerated.intensity),
        np.asarray(direct.intensity) * scale,
        rtol=2e-6,
        atol=1e-6,
    )

def test_tab3_workbench_parser_roundtrips_cansas_xml(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    output = tmp_path / "profile.xml"
    q = np.array([0.01, 0.02, 0.03])
    intensity = np.array([10.0, 9.0, 8.0])
    error = np.array([0.1, 0.2, 0.3])
    module.write_cansas1d_xml(
        output,
        q,
        intensity,
        error,
        metadata={
            "intensity_state": "absolute_cm^-1",
            "intensity_unit": "1/cm",
        },
    )

    profile = app.read_external_1d_profile(output)

    np.testing.assert_allclose(profile["x"], q)
    np.testing.assert_allclose(profile["i_abs"], intensity)
    np.testing.assert_allclose(profile["err_abs"], error)
    assert "i_rel" not in profile
    assert profile["x_col"] == "Q"
    assert profile["i_col"] == "I"
    assert profile["err_col"] == "Idev"
    assert profile["operator_provenance"]["intensity_state"] == "absolute_cm^-1"
    assert profile["operator_provenance"]["intensity_unit"] == "1/cm"


def test_tab3_external_buffer_empty_path_fails_closed_and_updates_status():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t3_buffer_enabled = _Var(True)
    app.t3_buffer_path = _Var("")
    app.t3_alpha = _Var(1.0)
    app.t3_buffer_status = _Var("")
    app.read_external_1d_profile = lambda _path: pytest.fail("parser must not be called")

    with pytest.raises(ValueError, match="Buffer"):
        app.prepare_external_buffer(
            pipeline_mode="scaled",
            calibration_context=SimpleNamespace(fingerprint=lambda: "a" * 64),
            k_factor=2.5,
        )

    assert "Buffer error:" in app.t3_buffer_status.get()


def test_tab3_external_buffer_rejects_relative_curve_even_with_matching_context(
    tmp_path,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    fingerprint = "b" * 64
    buffer_path = tmp_path / "relative_buffer.dat"
    buffer_path.write_text(
        f"# calibration_context_fingerprint: {fingerprint}\n"
        "# intensity_state: relative\n"
        "# corrections_applied: [\"thickness\"]\n"
        "# q_A^-1 I_rel Error\n"
        "0.01 1.0 0.1\n0.02 1.0 0.1\n0.03 1.0 0.1\n",
        encoding="utf-8",
    )
    app.t3_buffer_enabled = _Var(True)
    app.t3_buffer_path = _Var(str(buffer_path))
    app.t3_alpha = _Var(1.0)
    app.t3_buffer_status = _Var("")
    app.t3_x_mode = _Var("auto")
    app.t3_wavelength_a = _Var("")

    with pytest.raises(ValueError, match="must be explicit absolute"):
        app.prepare_external_buffer(
            pipeline_mode="scaled",
            calibration_context=SimpleNamespace(fingerprint=lambda: fingerprint),
            k_factor=2.5,
        )

    assert "Buffer error:" in app.t3_buffer_status.get()


def test_absolute_buffer_requires_full_context_fingerprint_and_matching_k():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    fingerprint = "c" * 64
    operator_payload = {
        "formula_version": "saxsabs-v1",
        "monitor_mode": "rate",
        "poni_sha256": "d" * 64,
        "mask_sha256": None,
        "flat_sha256": None,
        "correct_solid_angle": True,
        "polarization_factor": None,
    }
    context = SimpleNamespace(
        fingerprint=lambda: fingerprint,
        operator_payload=lambda: operator_payload,
    )
    payload_only = {"operator_provenance": dict(operator_payload)}

    with pytest.raises(ValueError, match="explicit full CalibrationContext fingerprint"):
        app.require_external_profile_operator_provenance(
            payload_only,
            context,
            "Buffer",
            require_full_context_fingerprint=True,
            required_k_factor=2.5,
        )

    missing_k = {
        "operator_provenance": {
            "calibration_context_fingerprint": fingerprint,
        }
    }
    with pytest.raises(ValueError, match="missing k_factor provenance"):
        app.require_external_profile_operator_provenance(
            missing_k,
            context,
            "Buffer",
            require_full_context_fingerprint=True,
            required_k_factor=2.5,
        )

    wrong_k = {
        "operator_provenance": {
            "calibration_context_fingerprint": fingerprint,
            "k_factor": "3.0",
        }
    }
    with pytest.raises(ValueError, match="does not match the active K"):
        app.require_external_profile_operator_provenance(
            wrong_k,
            context,
            "Buffer",
            require_full_context_fingerprint=True,
            required_k_factor=2.5,
        )

    matching = {
        "operator_provenance": {
            "calibration_context_fingerprint": fingerprint,
            "k_factor": "2.5",
        }
    }
    assert app.require_external_profile_operator_provenance(
        matching,
        context,
        "Buffer",
        require_full_context_fingerprint=True,
        required_k_factor=2.5,
    ) == fingerprint


def test_formal_buffer_subtraction_has_no_weaker_fallback(monkeypatch):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    buffer_profile = {
        "x": np.array([0.01, 0.02, 0.03]),
        "i_rel": np.array([1.0, 1.0, 1.0]),
        "err_rel": np.array([0.1, 0.1, 0.1]),
    }
    monkeypatch.setattr(module, "subtract_buffer", None)

    with pytest.raises(RuntimeError, match="formal buffer subtraction kernel"):
        app.subtract_external_absolute_buffer(
            np.array([0.01, 0.02, 0.03]),
            np.array([10.0, 9.0, 8.0]),
            np.array([0.2, 0.2, 0.2]),
            buffer_profile,
            0.5,
        )


def test_formal_fluorescence_subtraction_has_no_weaker_fallback(monkeypatch):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    monkeypatch.setattr(module, "subtract_fluorescence", None)
    with pytest.raises(RuntimeError, match="formal fluorescence subtraction kernel"):
        app.subtract_external_absolute_fluorescence(
            np.array([0.01, 0.02, 0.03]),
            np.array([10.0, 9.0, 8.0]),
            np.array([0.2, 0.2, 0.2]),
            {"method": "constant", "f0": 1.0, "beta": 1.0},
        )


def test_workbench_merge_keeps_unknown_when_either_step_is_unknown():
    module = _load_workbench_module()
    merged = module.SAXSAbsWorkbenchApp.merge_uncertainty_metadata(
        {
            "uncertainty_model": "buffer-model",
            "uncertainty_type": "combined_standard_unknown_alpha",
        },
        {
            "uncertainty_model": "fluo-model",
            "uncertainty_type": "combined_standard",
            "fluorescence_method": "constant",
        },
    )
    assert merged["uncertainty_type"] == "combined_standard_unknown"
    assert "buffer-model" in merged["uncertainty_model"]
    assert "fluo-model" in merged["uncertainty_model"]


def test_workbench_constant_fluorescence_kernel_and_disabled_default():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t3_fluo_enabled = _Var(False)
    payload = app.prepare_workbench_fluorescence(source="t3", pipeline_mode="scaled")
    assert payload["enabled"] is False

    result = app.subtract_external_absolute_fluorescence(
        np.array([0.01, 0.02, 0.03]),
        np.array([10.0, 9.0, 8.0]),
        np.array([0.2, 0.2, 0.2]),
        {
            "method": "constant",
            "f0": 2.0,
            "f0_uncertainty": 0.0,
            "beta": 1.0,
            "beta_uncertainty": 0.0,
            "profile": None,
        },
    )
    np.testing.assert_allclose(result.i_subtracted, [8.0, 7.0, 6.0])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", None),
        (None, None),
        ("0", 0.0),
        ("0.05", 0.05),
    ],
)
def test_workbench_parses_optional_buffer_alpha_uncertainty(raw, expected):
    module = _load_workbench_module()

    assert module.SAXSAbsWorkbenchApp.parse_optional_alpha_uncertainty(raw) == expected


@pytest.mark.parametrize("raw", ["bad", "-0.1", "nan", "inf", "-inf"])
def test_workbench_rejects_invalid_buffer_alpha_uncertainty(raw):
    module = _load_workbench_module()

    with pytest.raises(ValueError, match="Buffer alpha uncertainty"):
        module.SAXSAbsWorkbenchApp.parse_optional_alpha_uncertainty(raw)


def test_tab3_run_preloads_buffer_once_and_reports_provenance(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")
    context = _calibration_context(module, poni)
    fingerprint = context.fingerprint()

    def write_profile(
        path,
        values,
        *,
        intensity_state,
        intensity_unit,
        corrections_applied,
        intensity_column,
        k_factor=None,
        thickness_cm=None,
        thickness_source=None,
    ):
        ledger = json.dumps(corrections_applied, separators=(",", ":"))
        k_line = "" if k_factor is None else f"# k_factor: {k_factor:.17g}\n"
        thickness_lines = ""
        if thickness_cm is not None:
            thickness_lines += f"# thickness_cm: {thickness_cm:.17g}\n"
        if thickness_source is not None:
            thickness_lines += f"# thickness_source: {thickness_source}\n"
        path.write_text(
            f"# calibration_context_fingerprint: {fingerprint}\n"
            + k_line
            + thickness_lines
            + f"# intensity_state: {intensity_state}\n"
            f"# intensity_unit: {intensity_unit}\n"
            f"# corrections_applied: {ledger}\n"
            f"# do_not_repeat: {ledger}\n"
            f"# q_A^-1 {intensity_column} Error\n"
            + "\n".join(
                f"{q:.3f} {intensity:.3f} 0.1"
                for q, intensity in zip((0.01, 0.02, 0.03), values, strict=True)
            )
            + "\n",
            encoding="utf-8",
        )

    sample_a = tmp_path / "sample_a.dat"
    sample_b = tmp_path / "sample_b.dat"
    buffer_path = tmp_path / "buffer.dat"
    sample_kwargs = {
        "intensity_state": "relative",
        "intensity_unit": "relative",
        "corrections_applied": ["thickness"],
        "intensity_column": "I_rel",
        "thickness_cm": 0.1,
        "thickness_source": "upstream sample cell record",
    }
    write_profile(sample_a, (10.0, 9.0, 8.0), **sample_kwargs)
    write_profile(sample_b, (12.0, 11.0, 10.0), **sample_kwargs)
    write_profile(
        buffer_path,
        (1.0, 1.0, 1.0),
        intensity_state="absolute_cm^-1",
        intensity_unit="1/cm",
        corrections_applied=["k", "thickness"],
        intensity_column="I_abs_cm^-1",
        k_factor=2.5,
    )

    app.t3_files = [str(sample_a), str(sample_b)]
    app.global_vars = {"k_factor": _Var(2.5)}
    app.t3_pipeline_mode = _Var("scaled")
    app.t3_corr_mode = _Var("k_only")
    app.t3_fixed_thk = _Var(1.0)
    app.t3_buffer_enabled = _Var(True)
    app.t3_buffer_path = _Var(str(buffer_path))
    app.t3_alpha = _Var(0.5)
    app.t3_alpha_uncertainty = _Var("0.05")
    app.t3_buffer_status = _Var("")
    app.t3_output_root = _Var(str(tmp_path / "output"))
    app.t3_resume_enabled = _Var(False)
    app.t3_overwrite = _Var(False)
    app.t3_output_format = _Var("tsv")
    app.t3_x_mode = _Var("auto")
    app.t3_wavelength_a = _Var("")
    app.t3_meta_csv_path = _Var("")
    app.t3_bg1d_path = _Var("")
    app.t3_dark1d_path = _Var("")
    app.t3_prog_bar = {}
    app.root = SimpleNamespace(update_idletasks=lambda: None)
    app.get_monitor_mode = lambda: "rate"
    app.require_trusted_k_for_external = lambda *_args, **_kwargs: context
    app.log = lambda _message: None
    app.show_info = lambda *_args, **_kwargs: None
    app.show_error = lambda _title, message: pytest.fail(message)

    read_counts = {}
    real_read = app.read_external_1d_profile

    def counted_read(path):
        key = str(Path(path).resolve())
        read_counts[key] = read_counts.get(key, 0) + 1
        return real_read(path)

    app.read_external_1d_profile = counted_read
    app.t3_preflight_approval = module.approve_preflight(
        app._t3_preflight_config(), "READY"
    )
    app.run_external_1d_batch()

    resolved_buffer = str(buffer_path.resolve())
    assert read_counts[resolved_buffer] == 1
    assert "Buffer loaded:" in app.t3_buffer_status.get()

    report_dir = tmp_path / "output" / "processed_external_1d_reports"
    report_path = next(report_dir.glob("external1d_report_*.csv"))
    report = __import__("pandas").read_csv(report_path)
    assert report["BufferEnabled"].tolist() == [True, True]
    assert report["BufferApplied"].tolist() == [True, True]
    assert report["BufferPath"].tolist() == [resolved_buffer, resolved_buffer]
    assert report["BufferSHA256"].nunique() == 1
    assert report["BufferAlpha"].tolist() == pytest.approx([0.5, 0.5])
    assert report["BufferAlphaUncertainty"].tolist() == pytest.approx([0.05, 0.05])
    assert report["BufferKFactor"].tolist() == pytest.approx([2.5, 2.5])
    assert report["BufferContextFingerprint"].tolist() == [fingerprint, fingerprint]
    assert all(
        json.loads(value) == ["buffer", "k", "thickness"]
        for value in report["CorrectionsApplied"]
    )
    assert report["BufferIntensityState"].tolist() == [
        "absolute_cm^-1",
        "absolute_cm^-1",
    ]
    assert report["BufferIntensityUnit"].tolist() == ["1/cm", "1/cm"]
    assert all(
        json.loads(value) == ["k", "thickness"]
        for value in report["BufferCorrectionsApplied"]
    )

    sample_output = tmp_path / "output" / "processed_external_1d_abs" / "sample_a.dat"
    output_profile = app.read_external_1d_profile(sample_output)
    assert output_profile["i_abs"][0] == pytest.approx(24.5)
    assert output_profile["operator_provenance"]["buffer_alpha"] == "0.5"
    assert output_profile["operator_provenance"]["buffer_alpha_uncertainty"] == "0.05"
    assert output_profile["operator_provenance"]["buffer_source_name"] == "buffer.dat"
    assert output_profile["operator_provenance"]["buffer_source_sha256"] == sha256_file(
        buffer_path
    )
    assert output_profile["operator_provenance"]["uncertainty_type"] == "combined_standard"
    assert float(output_profile["operator_provenance"]["thickness_cm"]) == pytest.approx(0.1)
    assert (
        output_profile["operator_provenance"]["thickness_source"]
        == "upstream sample cell record"
    )
    output_table = __import__("pandas").read_csv(
        sample_output,
        sep="\t",
        comment="#",
    )
    assert np.all(
        output_table["Error_CombinedStandard_cm^-1"]
        > output_table["Error_Statistical_cm^-1"]
    )
    np.testing.assert_allclose(
        output_table["Error_cm^-1"],
        output_table["Error_CombinedStandard_cm^-1"],
    )

    meta_path = next(report_dir.glob("external1d_meta_*.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["buffer"] == {
        "enabled": True,
        "path": resolved_buffer,
        "sha256": sha256_file(buffer_path),
        "alpha": 0.5,
        "alpha_uncertainty": 0.05,
        "k_factor": 2.5,
        "calibration_context_fingerprint": fingerprint,
        "intensity_state": "absolute_cm^-1",
        "intensity_unit": "1/cm",
        "corrections_applied": ["k", "thickness"],
    }


def test_tab3_high_q_fluorescence_does_not_reuse_first_file_f0(tmp_path):
    """Prepared high_q payload keeps f0=None for every queue file.

    Mutating the shared fluorescence_info['f0'] after file 1 makes file 2+
    hit the kernel's 'refuse a user f0' guard.
    """
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    poni = tmp_path / "geometry.poni"
    poni.write_text("poni", encoding="utf-8")
    context = _calibration_context(module, poni)
    fingerprint = context.fingerprint()

    def write_relative(path, values):
        ledger = '["thickness"]'
        path.write_text(
            f"# calibration_context_fingerprint: {fingerprint}\n"
            "# thickness_cm: 0.1\n"
            "# thickness_source: upstream sample cell record\n"
            "# intensity_state: relative\n"
            "# intensity_unit: relative\n"
            f"# corrections_applied: {ledger}\n"
            f"# do_not_repeat: {ledger}\n"
            "# q_A^-1 I_rel Error\n"
            + "\n".join(
                f"{q:.3f} {intensity:.3f} 0.1"
                for q, intensity in zip((0.01, 0.02, 0.03), values, strict=True)
            )
            + "\n",
            encoding="utf-8",
        )

    sample_a = tmp_path / "fluo_a.dat"
    sample_b = tmp_path / "fluo_b.dat"
    write_relative(sample_a, (10.0, 9.0, 8.0))
    write_relative(sample_b, (12.0, 11.0, 10.0))

    app.t3_files = [str(sample_a), str(sample_b)]
    app.global_vars = {"k_factor": _Var(2.5)}
    app.t3_pipeline_mode = _Var("scaled")
    app.t3_corr_mode = _Var("k_only")
    app.t3_fixed_thk = _Var(1.0)
    app.t3_buffer_enabled = _Var(False)
    app.t3_buffer_path = _Var("")
    app.t3_alpha = _Var(1.0)
    app.t3_alpha_uncertainty = _Var("")
    app.t3_buffer_status = _Var("")
    app.t3_fluo_enabled = _Var(True)
    app.t3_fluo_method = _Var("high_q_mean")
    app.t3_fluo_f0 = _Var("")
    app.t3_fluo_f0_uncertainty = _Var("0")
    app.t3_fluo_beta = _Var(1.0)
    app.t3_fluo_beta_uncertainty = _Var("0")
    app.t3_fluo_qmin = _Var("0.01")
    app.t3_fluo_qmax = _Var("0.03")
    app.t3_fluo_path = _Var("")
    app.t3_fluo_status = _Var("")
    app.t3_output_root = _Var(str(tmp_path / "output"))
    app.t3_resume_enabled = _Var(False)
    app.t3_overwrite = _Var(False)
    app.t3_output_format = _Var("tsv")
    app.t3_x_mode = _Var("auto")
    app.t3_wavelength_a = _Var("")
    app.t3_meta_csv_path = _Var("")
    app.t3_bg1d_path = _Var("")
    app.t3_dark1d_path = _Var("")
    app.t3_prog_bar = {}
    app.root = SimpleNamespace(update_idletasks=lambda: None)
    app.get_monitor_mode = lambda: "rate"
    app.require_trusted_k_for_external = lambda *_args, **_kwargs: context
    app.log = lambda _message: None
    app.show_info = lambda *_args, **_kwargs: None
    app.show_error = lambda _title, message: pytest.fail(message)

    app.t3_preflight_approval = module.approve_preflight(
        app._t3_preflight_config(), "READY"
    )
    prepared = app.prepare_workbench_fluorescence(
        source="t3",
        pipeline_mode="scaled",
        calibration_context=context,
        k_factor=2.5,
    )
    assert prepared["enabled"] is True
    assert prepared["f0"] is None
    assert prepared["method"] == "high_q_mean"

    app.run_external_1d_batch()

    report_dir = tmp_path / "output" / "processed_external_1d_reports"
    report_path = next(report_dir.glob("external1d_report_*.csv"))
    report = __import__("pandas").read_csv(report_path)
    assert report["Status"].tolist() == ["成功", "成功"]
    assert report["FluorescenceApplied"].tolist() == [True, True]
    assert report["FluorescenceF0"].tolist() == pytest.approx([22.5, 27.5])
    assert prepared["f0"] is None

    out_a = app.read_external_1d_profile(
        tmp_path / "output" / "processed_external_1d_abs" / "fluo_a.dat"
    )
    out_b = app.read_external_1d_profile(
        tmp_path / "output" / "processed_external_1d_abs" / "fluo_b.dat"
    )
    np.testing.assert_allclose(out_a["i_abs"], [2.5, 0.0, -2.5])
    np.testing.assert_allclose(out_b["i_abs"], [2.5, 0.0, -2.5])
    assert "fluorescence" in out_a["operator_provenance"]["corrections_applied"]
    assert "fluorescence" in out_b["operator_provenance"]["corrections_applied"]


def _make_complete_custom_record(module, tmp_path):
    files = {}
    for name in ("poni", "standard", "background", "dark", "reference"):
        path = tmp_path / f"{name}.dat"
        path.write_text(f"original-{name}\n", encoding="utf-8")
        files[name] = path

    reference_q = np.array([0.01, 0.02, 0.03], dtype=np.float64)
    reference_i = np.array([100.0, 90.0, 80.0], dtype=np.float64)
    payload = _calibration_context(module, files["poni"]).to_dict()
    payload.update(
        {
            "poni_sha256": sha256_file(files["poni"]),
            "standard_key": "CustomReference",
            "standard_thickness_cm": 0.1,
            "standard_data_sha256": sha256_file(files["standard"]),
            "background_data_sha256": (sha256_file(files["background"]),),
            "dark_data_sha256": (sha256_file(files["dark"]),),
            "reference_curve_sha256": sha256_file(files["reference"]),
            "reference_model_id": "test.custom.reference",
            "reference_model_version": "v1",
            "reference_canonical_sha256": canonical_reference_sha256(
                reference_q, reference_i
            ),
        }
    )
    context = CalibrationContext.from_dict(payload)
    app = _record_app(module)
    record_path = tmp_path / "calibration_record.json"
    app.save_calibration_record(
        record_path,
        k_factor=2.5,
        calibration_context=context,
        calibration_uncertainty=None,
        poni_path=files["poni"],
        mask_path=None,
        flat_path=None,
        standard_data_path=files["standard"],
        background_data_paths=(files["background"],),
        dark_data_paths=(files["dark"],),
        reference_curve_path=files["reference"],
        reference_q=reference_q,
        reference_i=reference_i,
    )
    app.load_calibration_record(record_path)
    files["record"] = record_path
    return app, files


def _require_formal_tab2_context(app, poni_path):
    return app.require_calibration_context_for_batch(
        k_factor=2.5,
        monitor_mode="rate",
        poni_path=poni_path,
        mask_path=None,
        flat_path=None,
        correct_solid_angle=True,
        polarization_factor=None,
    )


@pytest.mark.parametrize("operation", ["modify", "delete"])
@pytest.mark.parametrize(
    "target",
    ["standard", "background", "dark", "reference", "record"],
)
def test_formal_gates_revalidate_record_and_sources_after_load(tmp_path, target, operation):
    module = _load_workbench_module()
    app, files = _make_complete_custom_record(module, tmp_path)

    assert _require_formal_tab2_context(app, files["poni"]) is app.calibration_context
    assert app.require_trusted_k_for_external(2.5) is app.calibration_context

    target_path = files[target]
    if operation == "delete":
        target_path.unlink()
    elif target == "record":
        target_path.write_text("{tampered-record", encoding="utf-8")
    else:
        target_path.write_bytes(target_path.read_bytes() + b"tampered")

    with pytest.raises(ValueError, match="CalibrationRecord"):
        _require_formal_tab2_context(app, files["poni"])
    with pytest.raises(ValueError, match="CalibrationRecord"):
        app.require_trusted_k_for_external(2.5)


@pytest.mark.parametrize(
    ("output_format", "suffix"),
    [
        ("tsv", ".dat"),
        ("csv", ".csv"),
        ("cansas_xml", ".xml"),
        ("nxcansas_h5", ".h5"),
    ],
)
def test_project_owned_absolute_profile_carries_ledger_and_is_rejected_by_tab3_scaling(
    tmp_path,
    output_format,
    suffix,
):
    if output_format == "nxcansas_h5":
        pytest.importorskip("h5py")
    module = _load_workbench_module()
    app, _files = _make_complete_custom_record(module, tmp_path)
    active_context = app.require_trusted_k_for_external(2.5)

    written = app.save_profile_table(
        tmp_path / "absolute.dat",
        np.array([0.01, 0.02, 0.03]),
        np.array([10.0, 9.0, 8.0]),
        np.array([0.1, 0.2, 0.3]),
        "Q_A^-1",
        output_format=output_format,
        calibration_context=active_context,
        corrections_applied=["monitor", "transmission", "k"],
    )
    assert written.suffix == suffix

    profile = app.read_external_1d_profile(written)
    refreshed_context = app.require_trusted_k_for_external(2.5)
    fingerprint = app.require_external_profile_operator_provenance(
        profile,
        refreshed_context,
        written.name,
    )

    assert fingerprint == active_context.fingerprint()
    assert profile["operator_provenance"]["calibration_context_fingerprint"] == fingerprint
    assert profile["operator_provenance"]["intensity_state"] == "absolute_cm^-1"
    assert profile["operator_provenance"]["intensity_unit"] == "1/cm"
    assert float(profile["operator_provenance"]["k_factor"]) == pytest.approx(2.5)
    assert json.loads(profile["operator_provenance"]["corrections_applied"]) == [
        "k",
        "monitor",
        "transmission",
    ]
    assert profile["operator_provenance"]["do_not_repeat"] == (
        profile["operator_provenance"]["corrections_applied"]
    )
    assert "thickness" not in profile["operator_provenance"]["corrections_applied"]
    with pytest.raises(ValueError, match="already absolute intensity"):
        app.require_relative_external_profile_for_scaling(profile, written.name)


@pytest.mark.parametrize("output_format", ["tsv", "csv", "cansas_xml", "nxcansas_h5"])
def test_buffer_combined_uncertainty_and_provenance_roundtrip_all_formats(
    tmp_path,
    output_format,
):
    if output_format == "nxcansas_h5":
        pytest.importorskip("h5py")
    module = _load_workbench_module()
    app, _files = _make_complete_custom_record(module, tmp_path)
    context = app.require_trusted_k_for_external(2.5)
    statistical = np.array([0.1, 0.2, 0.3])
    combined = np.array([0.15, 0.25, 0.35])

    written = app.save_profile_table(
        tmp_path / "buffered.dat",
        np.array([0.01, 0.02, 0.03]),
        np.array([10.0, 9.0, 8.0]),
        statistical,
        "Q_A^-1",
        output_format=output_format,
        calibration_context=context,
        corrections_applied=["buffer", "k", "thickness"],
        combined_uncertainty=combined,
        uncertainty_metadata={
            "buffer_source_name": "buffer.dat",
            "buffer_source_sha256": "a" * 64,
            "buffer_alpha": "0.5",
            "buffer_alpha_uncertainty": "0.05",
            "uncertainty_model": "test-model",
            "uncertainty_type": "combined_standard",
        },
    )

    profile = app.read_external_1d_profile(written)
    np.testing.assert_allclose(profile["err_abs"], combined)
    provenance = profile["operator_provenance"]
    assert provenance["buffer_source_name"] == "buffer.dat"
    assert provenance["buffer_source_sha256"] == "a" * 64
    assert provenance["buffer_alpha"] == "0.5"
    assert provenance["buffer_alpha_uncertainty"] == "0.05"
    assert provenance["uncertainty_model"] == "test-model"
    assert provenance["uncertainty_type"] == "combined_standard"


@pytest.mark.parametrize("output_format", ["tsv", "csv", "cansas_xml", "nxcansas_h5"])
def test_fluorescence_provenance_roundtrip_all_formats(tmp_path, output_format):
    if output_format == "nxcansas_h5":
        pytest.importorskip("h5py")
    module = _load_workbench_module()
    app, _files = _make_complete_custom_record(module, tmp_path)
    context = app.require_trusted_k_for_external(2.5)

    written = app.save_profile_table(
        tmp_path / "fluo.dat",
        np.array([0.01, 0.02, 0.03]),
        np.array([10.0, 9.0, 8.0]),
        np.array([0.1, 0.2, 0.3]),
        "Q_A^-1",
        output_format=output_format,
        calibration_context=context,
        corrections_applied=["fluorescence", "k", "thickness"],
        extra_corrections=(),
        combined_uncertainty=np.array([0.15, 0.25, 0.35]),
        uncertainty_metadata={
            "fluorescence_method": "constant",
            "fluorescence_f0": "2.0",
            "fluorescence_f0_uncertainty": "0.0",
            "fluorescence_beta": "1.0",
            "fluorescence_beta_uncertainty": "0.0",
            "uncertainty_model": "u_combined^2=u_sample^2+beta^2*u_F^2+F^2*u_beta^2",
            "uncertainty_type": "combined_standard",
        },
    )

    profile = app.read_external_1d_profile(written)
    provenance = profile["operator_provenance"]
    assert provenance["fluorescence_method"] == "constant"
    assert provenance["fluorescence_f0"] == "2.0"
    assert "fluorescence" in provenance["corrections_applied"]


@pytest.mark.parametrize("output_format", ["tsv", "csv", "cansas_xml", "nxcansas_h5"])
def test_unknown_buffer_alpha_uncertainty_stays_unknown_all_formats(
    tmp_path,
    output_format,
):
    if output_format == "nxcansas_h5":
        pytest.importorskip("h5py")
    module = _load_workbench_module()
    app, _files = _make_complete_custom_record(module, tmp_path)
    context = app.require_trusted_k_for_external(2.5)
    statistical = np.array([0.1, 0.2, 0.3])
    unknown_combined = np.full(3, np.nan)

    written = app.save_profile_table(
        tmp_path / "buffered_unknown.dat",
        np.array([0.01, 0.02, 0.03]),
        np.array([10.0, 9.0, 8.0]),
        statistical,
        "Q_A^-1",
        output_format=output_format,
        calibration_context=context,
        corrections_applied=["buffer", "k", "thickness"],
        combined_uncertainty=unknown_combined,
        uncertainty_metadata={
            "buffer_source_name": "buffer.dat",
            "buffer_source_sha256": "b" * 64,
            "buffer_alpha": "0.5",
            "buffer_alpha_uncertainty": "unknown",
            "uncertainty_model": "test-model",
            "uncertainty_type": "combined_standard_unknown_alpha",
        },
    )

    profile = app.read_external_1d_profile(written)
    assert np.all(np.isnan(profile["err_abs"]))
    provenance = profile["operator_provenance"]
    assert provenance["buffer_source_name"] == "buffer.dat"
    assert provenance["buffer_source_sha256"] == "b" * 64
    assert provenance["buffer_alpha_uncertainty"] == "unknown"
    assert provenance["uncertainty_type"] == "combined_standard_unknown_alpha"

    if output_format in {"tsv", "csv"}:
        table = __import__("pandas").read_csv(
            written,
            sep="," if output_format == "csv" else "\t",
            comment="#",
        )
        np.testing.assert_allclose(
            table["Error_Statistical_cm^-1"],
            statistical,
        )
        assert np.all(np.isnan(table["Error_CombinedStandard_cm^-1"]))
        assert np.all(np.isnan(table["Error_cm^-1"]))


def test_profile_operator_metadata_default_ledger_matches_detector_context(tmp_path):
    module = _load_workbench_module()
    app, _files = _make_complete_custom_record(module, tmp_path)
    active_context = app.require_trusted_k_for_external(2.5)

    metadata = app.profile_operator_metadata(active_context)
    corrections = set(json.loads(metadata["corrections_applied"]))

    assert {"dark", "background", "monitor", "transmission", "thickness", "k"} <= corrections
    assert "solid_angle" in corrections
    assert "polarization" not in corrections
    assert metadata["do_not_repeat"] == metadata["corrections_applied"]


def test_profile_operator_metadata_records_buffer_without_inventing_thickness(tmp_path):
    module = _load_workbench_module()
    app, _files = _make_complete_custom_record(module, tmp_path)
    active_context = app.require_trusted_k_for_external(2.5)

    metadata = app.profile_operator_metadata(
        active_context,
        corrections_applied=["monitor", "k", "buffer"],
    )

    assert json.loads(metadata["corrections_applied"]) == ["buffer", "k", "monitor"]
    assert "thickness" not in metadata["corrections_applied"]


def test_tab3_requires_explicit_relative_intensity_state_before_scaling():
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)

    with pytest.raises(ValueError, match="intensity state is ambiguous"):
        app.require_relative_external_profile_for_scaling(
            {"i_col": "I", "operator_provenance": {}},
            "ambiguous.dat",
            correction_mode="k_over_d",
        )

    with pytest.raises(ValueError, match="raw counts, not a reduced relative profile"):
        app.require_relative_external_profile_for_scaling(
            {
                "i_col": "raw_intensity",
                "intensity_unit": "counts",
                "operator_provenance": {
                    "intensity_state": "raw",
                    "corrections_applied": "[]",
                },
            },
            "raw-counts.dat",
            correction_mode="k_over_d",
        )

    assessment = app.require_relative_external_profile_for_scaling(
        {
            "i_col": "I_rel",
            "operator_provenance": {
                "intensity_state": "relative",
                "corrections_applied": '["thickness"]',
                "thickness_cm": "0.1",
                "thickness_source": "upstream sample cell record",
            },
        },
        "relative.dat",
        correction_mode="k_only",
    )
    assert assessment.state.value == "relative"

    with pytest.raises(ValueError, match="positive thickness_cm provenance"):
        app.require_relative_external_profile_for_scaling(
            {
                "i_col": "I_rel",
                "operator_provenance": {
                    "intensity_state": "relative",
                    "corrections_applied": '["thickness"]',
                    "thickness_source": "upstream sample cell record",
                },
            },
            "missing-thickness-value.dat",
            correction_mode="k_only",
        )

    with pytest.raises(ValueError, match="thickness_source provenance"):
        app.require_relative_external_profile_for_scaling(
            {
                "i_col": "I_rel",
                "operator_provenance": {
                    "intensity_state": "relative",
                    "corrections_applied": '["thickness"]',
                    "thickness_cm": "0.1",
                },
            },
            "missing-thickness-source.dat",
            correction_mode="k_only",
        )

    with pytest.raises(ValueError, match="missing required existing.*thickness"):
        app.require_relative_external_profile_for_scaling(
            {
                "i_col": "I_rel",
                "operator_provenance": {"intensity_state": "relative"},
            },
            "missing-thickness.dat",
            correction_mode="k_only",
        )

    with pytest.raises(ValueError, match="missing required existing.*thickness"):
        app.require_relative_external_profile_for_scaling(
            {
                "i_col": "I_rel",
                "operator_provenance": {
                    "intensity_state": "relative",
                    "do_not_repeat": '["thickness"]',
                },
            },
            "guard-only-thickness.dat",
            correction_mode="k_only",
        )

    with pytest.raises(ValueError, match="requested correction.*thickness"):
        app.require_relative_external_profile_for_scaling(
            {
                "i_col": "I_rel",
                "operator_provenance": {
                    "intensity_state": "relative",
                    "corrections_applied": '["thickness"]',
                },
            },
            "duplicate-thickness.dat",
            correction_mode="k_over_d",
        )

    with pytest.raises(ValueError, match="requested correction.*buffer"):
        app.require_relative_external_profile_for_scaling(
            {
                "i_col": "I_rel",
                "operator_provenance": {
                    "intensity_state": "relative",
                    "corrections_applied": '["buffer","thickness"]',
                },
            },
            "duplicate-buffer.dat",
            correction_mode="k_only",
            apply_buffer=True,
        )


@pytest.mark.parametrize(
    ("raw_value", "expected_value", "message_key"),
    [
        ("", np.nan, "warn_k_missing_invalid"),
        ("not-a-number", np.nan, "warn_k_missing_invalid"),
        (float("nan"), np.nan, "warn_k_missing_invalid"),
        (0.0, 0.0, "warn_k_le_zero"),
        (2.5, 2.5, None),
    ],
)
def test_tab3_preflight_k_reader_handles_blank_default_without_crashing(
    raw_value,
    expected_value,
    message_key,
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.global_vars = {"k_factor": _Var(raw_value)}

    value, message = app._read_k_for_preflight()

    if np.isnan(expected_value):
        assert np.isnan(value)
    else:
        assert value == pytest.approx(expected_value)
    assert message == (app.tr(message_key) if message_key is not None else None)


def test_workbench_parse_header_closes_fabio_handle_and_reads_values(tmp_path, monkeypatch):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    path = tmp_path / "frame.tif"
    path.write_bytes(b"placeholder")
    opened = SimpleNamespace(
        header={"ExposureTime": "1.0", "Monitor": "100", "Transmission": "0.8"},
        data=np.ones((2, 2)),
        close=Mock(),
    )
    monkeypatch.setattr(module.fabio, "open", lambda _path: opened)

    exp, mon, trans = app.parse_header(str(path))

    assert exp == pytest.approx(1.0)
    assert mon == pytest.approx(100.0)
    assert trans == pytest.approx(0.8)
    opened.close.assert_called_once_with()


def test_workbench_load_optional_array_closes_handle_and_returns_owned_copy(
    tmp_path, monkeypatch
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    path = tmp_path / "mask.edf"
    path.write_bytes(b"placeholder")
    original = np.array([[1, 0]], dtype=np.uint8)
    opened = SimpleNamespace(data=original, header={}, close=Mock())
    monkeypatch.setattr(module.fabio, "open", lambda _path: opened)

    arr = app.load_optional_array(str(path), "Mask")
    original[0, 0] = 99

    np.testing.assert_array_equal(arr, [[1, 0]])
    opened.close.assert_called_once_with()


def test_workbench_load_optional_array_closes_handle_after_read_failure(
    tmp_path, monkeypatch
):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    path = tmp_path / "mask.edf"
    path.write_bytes(b"placeholder")
    opened = SimpleNamespace(close=Mock())

    class BrokenData:
        @property
        def data(self):
            raise RuntimeError("broken mask data")

        header = {}
        close = opened.close

    monkeypatch.setattr(module.fabio, "open", lambda _path: BrokenData())

    with pytest.raises(RuntimeError, match="broken mask data"):
        app.load_optional_array(str(path), "Mask")
    opened.close.assert_called_once_with()


def test_workbench_load_optional_array_refuses_pickled_npy(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    path = tmp_path / "mask.npy"
    np.save(path, np.array([{"unsafe": True}], dtype=object), allow_pickle=True)

    with pytest.raises(ValueError):
        app.load_optional_array(str(path), "Mask")


def _reset_workbench_tk_root(root) -> None:
    """Clear child widgets, global bindings, callbacks, and app refs on a shared Tk root."""
    import tkinter as tk

    controller = getattr(root, "_saxs_help_controller", None)
    if controller is not None:
        pending = getattr(controller, "_pending", None)
        if pending is not None:
            try:
                root.after_cancel(pending)
            except tk.TclError:
                pass
            controller._pending = None
        for commands in getattr(controller, "_dropdown_callbacks", {}).values():
            for cmd in commands:
                try:
                    root.deletecommand(cmd)
                except tk.TclError:
                    pass
        controller._dropdown_callbacks.clear()
    try:
        for after_id in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(after_id)
            except tk.TclError:
                pass
    except tk.TclError:
        pass
    for sequence in ("<Map>", "<MouseWheel>", "<Button-4>", "<Button-5>", "<FocusIn>"):
        try:
            root.unbind_all(sequence)
        except tk.TclError:
            pass
    for child in list(root.winfo_children()):
        try:
            child.destroy()
        except tk.TclError:
            pass
    for attr in (
        "_app_ref",
        "_saxs_help_controller",
        "_saxs_pending_tooltips",
        "_saxs_active_tooltip",
    ):
        if hasattr(root, attr):
            delattr(root, attr)
    try:
        root.update_idletasks()
    except tk.TclError:
        pass


@pytest.fixture(scope="module")
def _shared_workbench_tk_root():
    """Keep one Tcl/Tk interpreter per process to avoid Windows multi-Tk re-init errors."""
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    try:
        yield root
    finally:
        _reset_workbench_tk_root(root)
        try:
            root.destroy()
        except tk.TclError:
            pass


@pytest.fixture
def workbench_tk_root(_shared_workbench_tk_root):
    _reset_workbench_tk_root(_shared_workbench_tk_root)
    try:
        yield _shared_workbench_tk_root
    finally:
        _reset_workbench_tk_root(_shared_workbench_tk_root)


def test_water_selection_polarization_sync_tab3_grid_and_lib_i18n_real_tk(workbench_tk_root):
    module = _load_workbench_module()
    root = workbench_tk_root
    app = module.SAXSAbsWorkbenchApp(root, language="en")

    # Bug #1: selecting Water must pack t1_water_row cleanly without TclError.
    app.t1_std_combo.set(app.tr("opt_std_water"))
    app._on_std_type_changed()
    assert app.t1_std_type.get() == "Water_20C"
    assert app.t1_water_row.winfo_manager() == "pack"
    assert app.t1_ref_row["frame"].winfo_manager() == ""

    app.t1_std_combo.set(app.tr("opt_std_custom"))
    app._on_std_type_changed()
    assert app.t1_std_type.get() == "Custom"
    assert app.t1_water_row.winfo_manager() == ""
    assert app.t1_ref_row["frame"].winfo_manager() == "pack"

    app.t1_std_combo.set(app.tr("opt_std_srm3600"))
    app._on_std_type_changed()
    assert app.t1_std_type.get() == "SRM3600"
    assert app.t1_water_row.winfo_manager() == ""
    assert app.t1_ref_row["frame"].winfo_manager() == ""

    # Bug #8: Tab 1 and Tab 2 polarization entries stay synchronized via shared variable.
    assert len(app._pol_entries) == 2
    assert all(str(e.cget("state")) == "disabled" for e in app._pol_entries)
    app.global_vars["polarization_enabled"].set(True)
    assert all(str(e.cget("state")) == "normal" for e in app._pol_entries)
    app.global_vars["polarization_enabled"].set(False)
    assert all(str(e.cget("state")) == "disabled" for e in app._pol_entries)

    # Bug #3: All 5 Tab 3 cards occupy disjoint grid cells.
    card_map = {key: widget for widget, key in app._i18n_widgets}
    occupied = {}
    for key in (
        "lf_t3_global",
        "lf_t3_execution",
        "lf_t3_raw_params",
        "lf_t3_buffer",
        "lf_t3_fluo",
    ):
        info = card_map[key].grid_info()
        assert info, key
        for r in range(int(info["row"]), int(info["row"]) + int(info.get("rowspan", 1))):
            for c in range(
                int(info["column"]), int(info["column"]) + int(info.get("columnspan", 1))
            ):
                assert (r, c) not in occupied, (occupied[(r, c)], key, (r, c))
                occupied[(r, c)] = key

    # Bug #14: Reference library info labels refresh when toggling UI language.
    bg_en = app.t2_bg_lib_info.get()
    dark_en = app.t2_dark_lib_info.get()
    app.toggle_language()
    assert app.t2_bg_lib_info.get() != bg_en
    assert app.t2_dark_lib_info.get() != dark_en


def test_load_calibration_record_syncs_water_temperature_rows_and_polarization(tmp_path):
    module = _load_workbench_module()
    app = _record_app(module)
    for name in ("geom.poni", "std.tif", "bg.tif", "dark.tif"):
        (tmp_path / name).write_bytes(name.encode("utf-8"))

    ref_identity = builtin_reference_identity("Water_20C", water_temperature_C=27.5)
    ctx = CalibrationContext(
        formula_version=module.WORKBENCH_FORMULA_VERSION,
        monitor_mode="rate",
        poni_sha256=sha256_file(tmp_path / "geom.poni"),
        mask_sha256=None,
        flat_sha256=None,
        correct_solid_angle=True,
        polarization_factor=0.9,
        standard_key="Water_20C",
        standard_thickness_cm=0.2,
        water_temperature_C=27.5,
        standard_data_sha256=sha256_file(tmp_path / "std.tif"),
        background_data_sha256=(sha256_file(tmp_path / "bg.tif"),),
        dark_data_sha256=(sha256_file(tmp_path / "dark.tif"),),
        standard_monitor=10.0,
        standard_transmission=0.5,
        standard_exposure_s=1.0,
        background_monitors=(10.0,),
        background_transmissions=(1.0,),
        background_exposure_s=(1.0,),
        dark_exposure_s=(1.0,),
        q_window=(0.01, 0.2),
        reference_model_id=ref_identity.model_id,
        reference_model_version=ref_identity.model_version,
        reference_canonical_sha256=ref_identity.canonical_sha256,
        background_scale_alpha=1.0,
        background_composition_rule="arithmetic_mean_of_normalized_backgrounds",
        integration_unit="q_A^-1",
        integration_method="pyFAI.integrate1d",
        integration_npt=1000,
        integration_engine_version="test-pyfai",
        robust_estimator="median_with_mad_rejection",
        robust_mad_multiplier=3.0,
        robust_positive_floor=1e-9,
        robust_min_points=3,
        robust_zero_mad_relative_tolerance=1e-12,
    )
    record_path = tmp_path / "water_record.json"
    app.save_calibration_record(
        record_path,
        k_factor=2.5,
        calibration_context=ctx,
        calibration_uncertainty=app.build_calibration_uncertainty_payload(0.01, None, None, None),
        poni_path=tmp_path / "geom.poni",
        mask_path=None,
        flat_path=None,
        standard_data_path=tmp_path / "std.tif",
        background_data_paths=(tmp_path / "bg.tif",),
        dark_data_paths=(tmp_path / "dark.tif",),
    )

    packed = []

    class RowStub:
        def __init__(self, name):
            self.name = name

        def pack_forget(self):
            packed.append(("forget", self.name))

        def pack(self, **_kwargs):
            packed.append(("pack", self.name))

    class EntryStub:
        def __init__(self):
            self.state = "disabled"

        def winfo_exists(self):
            return True

        def configure(self, **kwargs):
            if "state" in kwargs:
                self.state = kwargs["state"]

    app.t1_std_type = _Var("SRM3600")
    app.t1_std_combo = _Var("SRM 3600")
    app._t1_std_option_map = {"SRM 3600": "SRM3600", "Water": "Water_20C"}
    app.t1_water_temp = _Var(20.0)
    app.t1_params = {"std_thk": _Var(1.055)}
    app.t1_water_row = RowStub("water")
    app.t1_ref_row = {"frame": RowStub("ref")}
    pol_entry_t1 = EntryStub()
    pol_entry_t2 = EntryStub()
    app._pol_entries = [pol_entry_t1, pol_entry_t2]

    app.load_calibration_record(record_path)

    assert app.t1_std_type.get() == "Water_20C"
    assert app.t1_water_temp.get() == pytest.approx(27.5)
    assert app.t1_params["std_thk"].get() == pytest.approx(2.0)
    assert ("pack", "water") in packed
    assert ("pack", "ref") not in packed
    assert pol_entry_t1.state == "normal"
    assert pol_entry_t2.state == "normal"


def test_malformed_tk_numeric_vars_and_bad_t2_alpha_fail_closed(tmp_path):
    import tkinter as tk

    module = _load_workbench_module()

    class BrokenTkVar:
        def get(self):
            raise tk.TclError('expected floating-point number but got ""')

    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.t2_polarization_enabled = _Var(True)
    app.t2_polarization = BrokenTkVar()
    with pytest.raises(ValueError, match="Polarization factor"):
        app.resolve_t2_polarization()

    app.t3_buffer_enabled = _Var(True)
    app.t3_buffer_path = _Var(str(tmp_path / "buf.dat"))
    app.t3_alpha = BrokenTkVar()
    with pytest.raises(ValueError, match="alpha"):
        app.prepare_external_buffer(
            pipeline_mode="scaled",
            calibration_context=object(),
            k_factor=2.5,
        )

    app.t3_fluo_enabled = _Var(True)
    app.t3_fluo_method = _Var("constant")
    app.t3_fluo_beta = BrokenTkVar()
    app.t3_fluo_f0 = _Var("0.1")
    with pytest.raises(ValueError, match="beta"):
        app.prepare_workbench_fluorescence(
            source="t3",
            pipeline_mode="scaled",
            calibration_context=object(),
            k_factor=2.5,
        )

    # dry_run catches tk.TclError, invalid t2_alpha, and NaN radial_chi q limits as BLOCKED.
    sample = tmp_path / "sample.tif"
    sample.write_bytes(b"img")
    recorded = {}

    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.t2_files = [str(sample)]
    app.t2_calc_mode = _Var("fixed")
    app.t2_mode_full = _Var(False)
    app.t2_mode_sector = _Var(False)
    app.t2_mode_chi = _Var(True)
    app.t2_rad_qmin = _Var(float("nan"))
    app.t2_rad_qmax = _Var(0.2)
    app.t2_resume_enabled = _Var(False)
    app.t2_output_format = _Var("tsv")
    app.t2_fluo_enabled = _Var(False)
    app.t2_alpha_enabled = _Var(True)
    app.t2_alpha = _Var(-1.0)
    app.t2_workers = BrokenTkVar()
    app.t2_mu = _Var("")
    app.t2_fixed_thk = BrokenTkVar()
    app.t2_ref_mode = _Var("fixed")
    app.t2_strict_instrument = _Var(True)
    app.t2_instr_tol_pct = BrokenTkVar()
    app.t2_mask_path = _Var("")
    app.t2_flat_path = _Var("")
    app.t2_apply_solid_angle = _Var(True)
    app.t2_polarization_enabled = _Var(True)
    app.t2_polarization = BrokenTkVar()
    app.t2_error_model = _Var("azimuthal")
    app.t2_export_cal2d = _Var(False)
    app.global_vars = {
        "k_factor": BrokenTkVar(),
        "monitor_mode": _Var("rate"),
        "poni_path": _Var(""),
        "bg_path": _Var(""),
        "dark_path": _Var(""),
    }
    app.parse_header = lambda _fp: (1.0, 10.0, 0.5)
    app.log = lambda _msg: None
    app._record_workbench_preflight = lambda tab, gate: recorded.update(tab=tab, level=gate.level)
    app._register_native_widget = lambda _w: None
    app._get_ui_font = lambda *_a, **_kw: ("TkDefaultFont", 9)

    class DummyText:
        def __init__(self, *_a, **_kw):
            self.buf = []

        def pack(self, **_kw):
            pass

        def index(self, _pos):
            return "1.0"

        def insert(self, _pos, text):
            self.buf.append(text)

        def tag_add(self, *_a):
            pass

    captured_text = {}

    def fake_text(*args, **kwargs):
        widget = DummyText(*args, **kwargs)
        captured_text["widget"] = widget
        return widget

    class DummyTop:
        def __init__(self, *_a, **_kw):
            pass

        def title(self, _t):
            pass

    app.root = object()
    original_top, original_text = module.tk.Toplevel, module.tk.Text
    module.tk.Toplevel = DummyTop
    module.tk.Text = fake_text
    try:
        app.dry_run()
    finally:
        module.tk.Toplevel = original_top
        module.tk.Text = original_text

    assert recorded == {"tab": "t2", "level": "BLOCKED"}
    report_body = "".join(captured_text["widget"].buf)
    assert "Background scaling factor alpha invalid" in report_body
    assert "Instrument consistency tolerance invalid" in report_body
    assert app.tr("warn_texture_q_invalid") in report_body


def test_parse_header_return_timestamp_does_not_mutate_instance_attribute(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    frame = tmp_path / "sample.tif"
    frame.write_bytes(b"header")

    exp, mon, trans, ts = app.parse_header(
        str(frame),
        header_dict={
            "ExposureTime": "2.0",
            "Monitor": "100.0",
            "Transmission": "0.5",
            "Date": "2026-05-01T10:15:30",
        },
        return_timestamp=True,
    )

    assert exp == pytest.approx(2.0)
    assert mon == pytest.approx(100.0)
    assert trans == pytest.approx(0.5)
    assert ts is not None
    assert not hasattr(app, "_last_parsed_header_ts")


def test_build_composite_bg_net_metadata_single_read_and_wide_q_custom_plus_water_calibration(
    tmp_path, monkeypatch
):
    module = _load_workbench_module()

    # 1) Single-read metadata mode in build_composite_bg_net
    bg_path = tmp_path / "bg.tif"
    bg_path.write_bytes(b"bg-bytes")
    read_calls = []

    def fake_load_bg(path):
        read_calls.append(str(path))
        return SimpleNamespace(
            data=np.array([[22.0]], dtype=np.float64),
            header={"ExposureTime": "10.0", "Monitor": "2.0", "Transmission": "1.0"},
        )

    app_bg = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    monkeypatch.setattr(module, "_workbench_load_detector_image", fake_load_bg)
    bg_net, norms, used, records = app_bg.build_composite_bg_net(
        [str(bg_path)],
        np.array([[2.0]], dtype=np.float64),
        "rate",
        (1.0, 1.0, 1.0),
        dark_exposure_s=1.0,
        ref_shape=(1, 1),
        return_metadata=True,
    )
    assert len(read_calls) == 1
    assert used == [str(bg_path)]
    assert norms == [20.0]
    np.testing.assert_allclose(bg_net, [[0.1]])
    assert len(records) == 1
    assert records[0]["sha256"] == sha256_file(bg_path)
    assert records[0]["exposure_s"] == pytest.approx(10.0)
    assert records[0]["monitor"] == pytest.approx(2.0)

    # 2) Full calibration with Water_20C (zero-MAD constant signal) and wide-q Custom (> 0.2 A^-1)
    for name in ("std.tif", "bg_cal.tif", "dark_cal.tif", "geom.poni"):
        (tmp_path / name).write_bytes(name.encode("utf-8"))
    ref_curve = tmp_path / "custom_wide_q.dat"
    q_wide = np.linspace(0.25, 0.80, 12)
    i_wide = np.linspace(12.0, 4.0, 12)
    ref_curve.write_text(
        "# q_A^-1 I_abs_cm^-1\n"
        + "\n".join(f"{qv:.6f}\t{iv:.6f}" for qv, iv in zip(q_wide, i_wide, strict=True))
        + "\n",
        encoding="utf-8",
    )

    def _run_cal(std_key: str, q_meas: np.ndarray, i_meas: np.ndarray, *, thk_mm: float):
        app = _record_app(module)
        app.language = "en"
        app.t1_std_type = _Var(std_key)
        app.t1_water_temp = _Var(20.0)
        app.t1_std_ref_path = _Var(str(ref_curve) if std_key == "Custom" else "")
        app.t1_files = {
            "std": _Var(str(tmp_path / "std.tif")),
            "bg": _Var(str(tmp_path / "bg_cal.tif")),
            "dark": _Var(str(tmp_path / "dark_cal.tif")),
            "poni": _Var(str(tmp_path / "geom.poni")),
        }
        app.t1_params = {
            "std_exp": _Var(1.0),
            "std_i0": _Var(10.0),
            "std_t": _Var(0.5),
            "std_thk": _Var(thk_mm),
            "bg_exp": _Var(1.0),
            "bg_i0": _Var(10.0),
            "bg_t": _Var(1.0),
        }
        app.global_vars["monitor_mode"].set("rate")
        app.global_vars["apply_solid_angle"].set(True)
        app.global_vars["poni_path"].set(str(tmp_path / "geom.poni"))
        app.global_vars["bg_path"] = _Var(str(tmp_path / "bg_cal.tif"))
        app.global_vars["dark_path"] = _Var(str(tmp_path / "dark_cal.tif"))
        app.report = lambda _msg: None
        app.show_error = lambda title, body: (_ for _ in ()).throw(AssertionError(f"{title}: {body}"))
        app.ax1 = SimpleNamespace(
            clear=lambda: None,
            axvspan=lambda *_a, **_kw: None,
            loglog=lambda *_a, **_kw: None,
            axhline=lambda *_a, **_kw: None,
            set_title=lambda *_a, **_kw: None,
        )
        app.fig1 = object()
        app.canvas1 = SimpleNamespace(draw=lambda: None)
        app._style_axis_for_publication = lambda *_a, **_kw: None
        app._ui_colors = {}
        app._update_calibration_kpis = lambda **_kw: None

        def fake_load_img(path, **_kwargs):
            p = Path(path).name
            if p == "dark_cal.tif":
                return SimpleNamespace(data=np.zeros((4, 4)), header={"ExposureTime": "1.0"})
            if p == "bg_cal.tif":
                return SimpleNamespace(
                    data=np.zeros((4, 4)),
                    header={"ExposureTime": "5.0", "Monitor": "7.0", "Transmission": "1.0"},
                )
            return SimpleNamespace(data=np.ones((4, 4)) * 10.0, header={})

        monkeypatch.setattr(module, "_workbench_load_detector_image", fake_load_img)
        monkeypatch.setattr(
            module,
            "_workbench_load_detector_header",
            lambda _path: {"ExposureTime": "1.0"},
        )
        monkeypatch.setattr(
            module.pyFAI,
            "load",
            lambda _p: SimpleNamespace(
                integrate1d=lambda *_a, **_kw: SimpleNamespace(
                    radial=q_meas,
                    intensity=i_meas,
                    sigma=np.full_like(i_meas, 0.01),
                    method="test",
                )
            ),
        )
        monkeypatch.setattr(module.saxs_mpl_style, "style_canvas_for_theme", lambda *_a, **_kw: None)
        app.run_calibration()
        return app

    # Water calibration with flat intensity => K = water_dsdw(20) / (i_meas / 0.1) = 4.0
    from saxsabs.constants import water_dsdw

    q_w = np.linspace(0.01, 0.20, 20)
    i_w = np.full_like(q_w, water_dsdw(20.0) / 4.0 * 0.1)
    robust_calls = []
    real_est = module.estimate_k_factor_robust

    def spy_est(*args, **kwargs):
        robust_calls.append(kwargs)
        return real_est(*args, **kwargs)

    monkeypatch.setattr(module, "estimate_k_factor_robust", spy_est)
    app_water = _run_cal("Water_20C", q_w, i_w, thk_mm=1.0)
    assert len(robust_calls) == 1
    assert app_water.calibration_k_value == pytest.approx(4.0, rel=1e-9)
    hist_df = __import__("pandas").read_csv(app_water._last_k_history_path)
    # BG header had exp=5.0, monitor=7.0 -> actual norm_bg = 35.0 (not UI fallback 10.0)
    assert float(hist_df.iloc[-1]["BG_Norm"]) == pytest.approx(35.0)

    # Custom wide-q calibration (entirely above 0.2 A^-1)
    app_custom = _run_cal("Custom", q_wide, i_wide / 3.0 * 0.2, thk_mm=2.0)
    assert app_custom.calibration_k_value == pytest.approx(3.0, rel=1e-9)
    assert app_custom.calibration_context.q_window == pytest.approx((0.25, 0.80))


def test_mu_tool_restores_poni_energy_on_elam_switch_and_prunes_widgets_on_destroy(
    workbench_tk_root,
):
    import tkinter as tk
    from tkinter import ttk

    module = _load_workbench_module()
    root = workbench_tk_root
    app = module.SAXSAbsWorkbenchApp(root, language="en")
    app._current_mu_poni_snapshot = lambda: {
        "poni_path": "fake.poni",
        "poni_sha256": "0" * 64,
        "wavelength_m": 1e-10,
        "wavelength_A": 1.0,
        "energy_kev": 12.3984,
        "error": None,
    }
    before_scroll_frames = len(app._scroll_frames)
    before_scroll_canvases = len(app._scroll_canvases)
    before_native = len(app._native_widgets)

    app.open_mu_tool()
    root.update_idletasks()
    dialogs = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]
    assert dialogs
    dialog = dialogs[-1]

    # Walk dialog to find source combobox and energy entry.
    def walk(w):
        for c in w.winfo_children():
            yield c
            yield from walk(c)

    combos = [w for w in walk(dialog) if isinstance(w, ttk.Combobox)]
    entries = [w for w in walk(dialog) if type(w) is ttk.Entry]
    cb_source = combos[0]
    e_energy = entries[0]
    assert float(e_energy.get()) == pytest.approx(30.0)

    # Switching to Elam must restore the PONI initial energy (12.3984 keV), not stay at 30.0.
    cb_source.set(app.tr("opt_mu_source_elam"))
    cb_source.event_generate("<<ComboboxSelected>>")
    root.update_idletasks()
    assert float(e_energy.get()) == pytest.approx(12.3984, abs=1e-4)

    assert len(app._scroll_frames) == before_scroll_frames + 1
    assert len(app._native_widgets) == before_native + 1

    # Closing dialog must prune its scroll frame, canvas, and native Text widget.
    dialog.destroy()
    root.update_idletasks()
    assert len(app._scroll_frames) == before_scroll_frames
    assert len(app._scroll_canvases) == before_scroll_canvases
    assert len(app._native_widgets) == before_native
