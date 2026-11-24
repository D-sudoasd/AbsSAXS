"""Focused UI/UX, styling, discovery, and reusable profile tests for the redesigned workbench."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

import saxs_mpl_style
from saxsabs.workbench_help_text import HELP_TEXT, OPTION_HELP


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_workbench_module():
    pytest.importorskip("fabio")
    pytest.importorskip("pyFAI")
    script_path = REPO_ROOT / "SASAbs.py"
    spec = importlib.util.spec_from_file_location("saxsabs_workbench_redesign_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _DummyVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


def test_dark_canvas_restyles_cleanly_and_exports_white_without_mutating_live_figure(tmp_path):
    fig = saxs_mpl_style.create_figure("raw_inspection")
    ax = fig.add_subplot(111)
    ax.plot([0.01, 0.1, 0.2], [30.0, 20.0, 10.0], color=saxs_mpl_style.SCIENCE_COLORS["blue"], label="K-corrected")
    saxs_mpl_style.style_axes(ax, preset="raw_inspection", xlabel="q", ylabel="I", grid=True)
    saxs_mpl_style.style_legend(ax, preset="raw_inspection")
    ax.set_title("SRM 3600")

    dark_colors = {
        "surface": "#232529",
        "well": "#1e2024",
        "text": "#eef2f8",
        "muted": "#9aa6b8",
        "border": "#363b45",
        "accent": "#57b3ff",
    }
    saxs_mpl_style.style_canvas_for_theme(fig, dark_colors, is_dark=True)
    live_bg = fig.get_facecolor()
    live_title_color = ax.title.get_color()

    out = tmp_path / "calibrated_export.png"
    saved = saxs_mpl_style.save_figure(fig, out, preset="publication")
    assert saved == out and out.is_file() and out.stat().st_size > 0
    # Live Tk figure retains its dark theme after publication-white export.
    assert fig.get_facecolor() == live_bg
    assert ax.title.get_color() == live_title_color


def test_empty_calibration_placeholder_renders_both_annotations_cleanly():
    fig = saxs_mpl_style.create_figure("raw_inspection")
    ax = fig.add_subplot(111)
    colors = {
        "surface": "#ffffff",
        "well": "#f7f9fc",
        "border": "#d6e0ec",
        "accent": "#0f5bb5",
        "text": "#142133",
        "muted": "#566880",
    }
    title_artist, body_artist = saxs_mpl_style.render_empty_calibration_placeholder(
        ax,
        "Calibration results",
        "Select input files, then run K calibration.",
        colors,
    )
    assert title_artist.get_text() == "Calibration results"
    assert body_artist.get_text() == "Select input files, then run K calibration."
    assert getattr(title_artist, "_saxs_placeholder_role", None) == "title"
    assert getattr(body_artist, "_saxs_placeholder_role", None) == "body"
    # Theme sync updates both placeholder text roles without errors.
    saxs_mpl_style.style_canvas_for_theme(
        fig,
        {"surface": "#232529", "well": "#1e2024", "text": "#eef2f8", "muted": "#9aa6b8", "border": "#363b45"},
        is_dark=True,
    )
    assert title_artist.get_color() == "#eef2f8"
    assert body_artist.get_color() == "#9aa6b8"


def test_smart_folder_discovery_fallback_identifies_calibration_assets_without_overwriting(tmp_path):
    module = _load_workbench_module()
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    (tmp_path / "beamline_det.poni").write_text("poni_version: 2\n", encoding="utf-8")
    (tmp_path / "SRM3600_std_001.tif").write_bytes(b"std")
    (tmp_path / "empty_blank_bg.tif").write_bytes(b"bg")
    (tmp_path / "detector_dark_10s.tif").write_bytes(b"dark")
    (tmp_path / "pilatus_mask.edf").write_bytes(b"mask")
    (tmp_path / "detector_flat.tif").write_bytes(b"flat")
    (tmp_path / "alloy_sample_01.tif").write_bytes(b"sample")

    discovered = app._discover_calibration_folder_fallback(tmp_path)
    assert Path(discovered["poni"]).name == "beamline_det.poni"
    assert Path(discovered["std"]).name == "SRM3600_std_001.tif"
    assert Path(discovered["bg"]).name == "empty_blank_bg.tif"
    assert Path(discovered["dark"]).name == "detector_dark_10s.tif"
    assert Path(discovered["mask"]).name == "pilatus_mask.edf"
    assert Path(discovered["flat"]).name == "detector_flat.tif"
    assert len(discovered["samples"]) == 1

    # Verify autofill respects existing non-empty fields unless overwrite_existing=True.
    preset_std = str(tmp_path / "existing_std.tif")
    app.t1_files = {"std": _DummyVar(preset_std)}
    app.global_vars = {
        "bg_path": _DummyVar(""),
        "dark_path": _DummyVar(""),
        "poni_path": _DummyVar(""),
        "mask_path": _DummyVar(""),
        "flat_path": _DummyVar(""),
    }
    app.on_load_std_t1 = lambda _fp: None
    app.on_load_bg_t1 = lambda _fp: None
    reports = []
    app.report = reports.append

    applied = app.autofill_calibration_folder(tmp_path, overwrite_existing=False)
    assert "std" not in applied
    assert app.t1_files["std"].get() == preset_std
    assert Path(app.global_vars["poni_path"].get()).name == "beamline_det.poni"
    assert Path(app.global_vars["bg_path"].get()).name == "empty_blank_bg.tif"
    assert Path(app.global_vars["dark_path"].get()).name == "detector_dark_10s.tif"
    assert any("Auto-detect" in line for line in reports)


def _make_stub_app(module):
    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    app.language = "en"
    app.calibration_context = None
    app.calibration_k_value = None
    app.calibration_uncertainty = None
    app.calibration_record_path = None
    app.calibration_record_provenance_complete = False
    app.calibration_record_source_files_verified = False
    app.global_vars = {
        "k_factor": _DummyVar(""),
        "poni_path": _DummyVar(""),
        "bg_path": _DummyVar(""),
        "dark_path": _DummyVar(""),
        "mask_path": _DummyVar(""),
        "flat_path": _DummyVar(""),
        "monitor_mode": _DummyVar("rate"),
        "apply_solid_angle": _DummyVar(True),
        "polarization_enabled": _DummyVar(False),
        "polarization_factor": _DummyVar(0.0),
    }
    app.t1_files = {"std": _DummyVar("")}
    app.t1_std_type = _DummyVar("SRM3600")
    app.t1_water_temp = _DummyVar(20.0)
    app.t1_params = {"std_thk": _DummyVar(module.DEFAULT_STANDARD_THICKNESS_MM)}
    app.t2_fixed_thk = _DummyVar(0.0)
    app.t2_mode_full = _DummyVar(True)
    app.t2_mode_sector = _DummyVar(False)
    app.t2_mode_chi = _DummyVar(False)
    app.t2_sec_min = _DummyVar(-20.0)
    app.t2_sec_max = _DummyVar(20.0)
    app.t2_sector_ranges_text = _DummyVar("")
    app.t2_sector_save_each = _DummyVar(True)
    app.t2_sector_save_combined = _DummyVar(False)
    app.t2_rad_qmin = _DummyVar(0.5)
    app.t2_rad_qmax = _DummyVar(2.5)
    app.t2_error_model = _DummyVar("azimuthal")
    app.t2_output_format = _DummyVar("tsv")
    app.t2_export_cal2d = _DummyVar(False)
    app.t2_cal2d_dtype = _DummyVar("float32")
    app.t2_cal2d_apply_flat = _DummyVar(True)
    app.t2_ref_mode = _DummyVar("fixed")
    app.t2_strict_instrument = _DummyVar(True)
    app.t3_corr_mode = _DummyVar("k_over_d")
    app.t3_x_mode = _DummyVar("auto")
    app.t3_output_format = _DummyVar("tsv")
    app.t3_fixed_thk = _DummyVar(0.0)
    app.report = lambda _msg: None
    return app


def test_workbench_profile_roundtrip_preserves_settings_and_never_fabricates_k(tmp_path):
    module = _load_workbench_module()
    app = _make_stub_app(module)
    poni = tmp_path / "geom.poni"
    poni.write_text("poni_version: 2\n", encoding="utf-8")
    app.global_vars["poni_path"].set(str(poni))
    app.global_vars["monitor_mode"].set("integrated")
    app.global_vars["apply_solid_angle"].set(False)
    app.global_vars["polarization_enabled"].set(True)
    app.global_vars["polarization_factor"].set(0.95)
    app.t2_mode_sector.set(True)
    app.t2_sector_ranges_text.set("-25~25;45~65")
    app.t2_output_format.set("csv")
    app.t2_export_cal2d.set(True)
    app.t2_cal2d_dtype.set("float64")
    app.t3_corr_mode.set("k_only")

    profile_path = tmp_path / "beamtime_profile.json"
    saved = app.save_workbench_profile(profile_path, name="BL19B2 May Run", description="30 keV")
    assert saved == profile_path.resolve()
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    assert raw["schema"] == "saxsabs.calibration_profile.v1"
    assert raw["name"] == "BL19B2 May Run"

    fresh = _make_stub_app(module)
    loaded_name = fresh.load_workbench_profile(profile_path)
    assert loaded_name == "BL19B2 May Run"
    assert fresh.global_vars["monitor_mode"].get() == "integrated"
    assert fresh.global_vars["apply_solid_angle"].get() is False
    assert fresh.global_vars["polarization_enabled"].get() is True
    assert fresh.global_vars["polarization_factor"].get() == pytest.approx(0.95)
    assert fresh.t2_mode_sector.get() is True
    assert fresh.t2_sector_ranges_text.get() == "-25~25;45~65"
    assert fresh.t2_output_format.get() == "csv"
    assert fresh.t2_export_cal2d.get() is True
    assert fresh.t2_cal2d_dtype.get() == "float64"
    assert fresh.t3_corr_mode.get() == "k_only"
    assert Path(fresh.global_vars["poni_path"].get()) == poni.resolve()
    # Unverified K and measured sample thickness are never fabricated.
    assert fresh.global_vars["k_factor"].get() == ""
    assert fresh.t2_fixed_thk.get() == 0.0
    assert fresh.t3_fixed_thk.get() == 0.0


def test_workbench_profile_rejects_unsupported_schema_and_invalid_polarization(tmp_path):
    module = _load_workbench_module()
    app = _make_stub_app(module)

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(json.dumps({"schema": "unknown.v99"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported profile schema"):
        app.load_workbench_profile(bad_schema)

    bad_pol = tmp_path / "bad_pol.json"
    bad_pol.write_text(
        json.dumps(
            {
                "schema": "saxsabs.workbench.profile.v1",
                "name": "Invalid Polarization",
                "polarization_factor": 2.5,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="polarization_factor"):
        app.load_workbench_profile(bad_pol)

    unfingerprinted_v1 = tmp_path / "unfingerprinted_v1.json"
    unfingerprinted_v1.write_text(
        json.dumps(
            {
                "schema": "saxsabs.calibration_profile.v1",
                "name": "Missing Fingerprint",
                "polarization_factor": 0.95,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fingerprint"):
        app.load_workbench_profile(unfingerprinted_v1)


def test_workflow_presets_configure_modes_without_fabricating_measured_values():
    module = _load_workbench_module()
    app = _make_stub_app(module)

    app.apply_workflow_preset("aniso_2d")
    assert app.t2_mode_full.get() is True
    assert app.t2_mode_sector.get() is True
    assert app.t2_mode_chi.get() is True
    assert app.t2_fixed_thk.get() == 0.0
    assert app.global_vars["k_factor"].get() == ""

    app.apply_workflow_preset("cal2d_pkg")
    assert app.t2_export_cal2d.get() is True
    assert app.t2_cal2d_dtype.get() == "float32"
    assert app.t2_fixed_thk.get() == 0.0

    app.apply_workflow_preset("ext_1d")
    assert app.t3_corr_mode.get() == "k_over_d"
    assert app.t3_x_mode.get() == "auto"
    assert app.t3_fixed_thk.get() == 0.0

    with pytest.raises(ValueError, match="Unknown workflow preset"):
        app.apply_workflow_preset("nonexistent")


def test_workbench_profile_nested_paths_and_legacy_flat_paths_both_reload(tmp_path):
    from saxsabs.core.calibration_profile import CalibrationProfile

    module = _load_workbench_module()
    files = {}
    for name in ("geom.poni", "mask.edf", "flat.tif", "std.tif", "bg.tif", "dark.tif"):
        p = tmp_path / name
        p.write_text(name, encoding="utf-8")
        files[name] = p

    nested_profile = tmp_path / "nested_v1.json"
    CalibrationProfile(
        name="Nested Paths V1",
        standard_key="SRM3600",
        monitor_mode="rate",
        poni_path="geom.poni",
        mask_path="mask.edf",
        flat_path="flat.tif",
        standard_path="std.tif",
        background_path="bg.tif",
        dark_path="dark.tif",
    ).save(nested_profile, overwrite=True)
    saved_payload = json.loads(nested_profile.read_text(encoding="utf-8"))
    assert saved_payload["paths"]["poni"] == "geom.poni"
    app = _make_stub_app(module)
    assert app.load_workbench_profile(nested_profile) == "Nested Paths V1"
    assert Path(app.global_vars["poni_path"].get()) == files["geom.poni"].resolve()
    assert Path(app.global_vars["mask_path"].get()) == files["mask.edf"].resolve()
    assert Path(app.global_vars["flat_path"].get()) == files["flat.tif"].resolve()
    assert Path(app.global_vars["bg_path"].get()) == files["bg.tif"].resolve()
    assert Path(app.global_vars["dark_path"].get()) == files["dark.tif"].resolve()
    assert Path(app.t1_files["std"].get()) == files["std.tif"].resolve()

    legacy_flat = tmp_path / "legacy_flat.json"
    legacy_flat.write_text(
        json.dumps(
            {
                "schema": "saxsabs.workbench.profile.v1",
                "name": "Legacy Flat",
                "poni_path": "geom.poni",
                "background_path": "bg.tif",
            }
        ),
        encoding="utf-8",
    )
    app_legacy = _make_stub_app(module)
    assert app_legacy.load_workbench_profile(legacy_flat) == "Legacy Flat"
    assert Path(app_legacy.global_vars["poni_path"].get()) == files["geom.poni"].resolve()
    assert Path(app_legacy.global_vars["bg_path"].get()) == files["bg.tif"].resolve()


def test_workbench_profile_does_not_bypass_core_integrity_failure(tmp_path, monkeypatch):
    module = _load_workbench_module()
    app = _make_stub_app(module)
    tampered = tmp_path / "tampered.json"
    tampered.write_text(
        json.dumps(
            {
                "schema": "saxsabs.calibration_profile.v1",
                "name": "Tampered Profile",
                "profile_fingerprint": "0" * 64,
            }
        ),
        encoding="utf-8",
    )

    class _FakeCoreProfile:
        @staticmethod
        def load(_path, *, verify_files=False):
            raise ValueError("calibration profile fingerprint integrity check failed")

    monkeypatch.setattr(module, "_CoreCalibrationProfile", _FakeCoreProfile)
    with pytest.raises(ValueError, match="fingerprint integrity check failed"):
        app.load_workbench_profile(tampered)

    # Legacy workbench schema still loads cleanly without invoking core v1 loader.
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps({"schema": "saxsabs.workbench.profile.v1", "name": "Legacy OK"}),
        encoding="utf-8",
    )
    assert app.load_workbench_profile(legacy) == "Legacy OK"


def test_build_profile_payload_never_leaks_srm3600_thickness_to_other_standards():
    module = _load_workbench_module()
    app = _make_stub_app(module)
    app.t1_std_type.set("SRM3600")
    app.t1_params["std_thk"].set(0.0)
    srm_payload = app.build_workbench_profile_payload(name="SRM")
    assert srm_payload["standard_thickness_cm"] == pytest.approx(0.1055)
    assert srm_payload["water_temperature_C"] is None

    app.t1_std_type.set("Custom")
    app.t1_params["std_thk"].set(0.0)
    custom_zero = app.build_workbench_profile_payload(name="Custom Unset")
    assert custom_zero["standard_thickness_cm"] is None
    assert custom_zero["water_temperature_C"] is None

    app.t1_params["std_thk"].set(2.0)
    custom_explicit = app.build_workbench_profile_payload(name="Custom Explicit")
    assert custom_explicit["standard_thickness_cm"] == pytest.approx(0.2)

    app.t1_std_type.set("Water_20C")
    app.t1_params["std_thk"].set(1.5)
    app.t1_water_temp.set(25.0)
    water_payload = app.build_workbench_profile_payload(name="Water")
    assert water_payload["standard_thickness_cm"] == pytest.approx(0.15)
    assert water_payload["water_temperature_C"] == pytest.approx(25.0)


def test_redesign_help_keys_have_full_bilingual_coverage():
    expected_new_keys = {
        "tip_profile_dialog",
        "tip_profile_save",
        "tip_profile_load",
        "tip_profile_preset",
        "tip_t1_autofill",
        "tip_report_copy",
        "tip_help_jump",
        "tip_calibration_badge",
        "tip_workflow_badge",
    }
    assert set(HELP_TEXT["en"]) == set(HELP_TEXT["zh"])
    assert set(OPTION_HELP["en"]) == set(OPTION_HELP["zh"])
    for lang in ("en", "zh"):
        assert expected_new_keys <= HELP_TEXT[lang].keys()
        for key in expected_new_keys:
            assert HELP_TEXT[lang][key].strip()


def test_workbench_profile_roundtrip_restores_custom_thickness_multi_bg_and_rejects_bad_pol(
    tmp_path,
):
    module = _load_workbench_module()
    app = _make_stub_app(module)
    bg1 = tmp_path / "bg1.tif"
    bg2 = tmp_path / "bg2.tif"
    bg1.write_bytes(b"bg1")
    bg2.write_bytes(b"bg2")

    app.t1_std_type.set("Custom")
    app.t1_params["std_thk"].set(2.5)
    app.global_vars["bg_path"].set(f"{bg1};{bg2}")
    profile_path = tmp_path / "custom_multi_bg.json"
    app.save_workbench_profile(profile_path, name="Custom Multi BG")

    fresh = _make_stub_app(module)
    fresh.t1_std_combo = _DummyVar("SRM3600")
    fresh._t1_std_option_map = {"SRM3600": "SRM3600", "Custom": "Custom"}
    fresh.t1_water_row = type("Row", (), {"pack_forget": lambda self: None, "pack": lambda self, **_: None})()
    fresh.t1_ref_row = {"frame": type("Row", (), {"pack_forget": lambda self: None, "pack": lambda self, **_: None})()}

    assert fresh.load_workbench_profile(profile_path) == "Custom Multi BG"
    assert fresh.t1_std_type.get() == "Custom"
    assert fresh.t1_params["std_thk"].get() == pytest.approx(2.5)
    assert fresh.global_vars["bg_path"].get() == f"{bg1.resolve()};{bg2.resolve()}"

    # Enabled polarization with malformed factor must raise rather than silently drop to None.
    app.global_vars["polarization_enabled"].set(True)
    app.global_vars["polarization_factor"].set("not-a-number")
    with pytest.raises(ValueError, match="Polarization factor"):
        app.build_workbench_profile_payload(name="Bad Pol")


def test_apply_session_handles_multi_bg_header_callback_and_edf_data(tmp_path):
    module = _load_workbench_module()
    app = _make_stub_app(module)
    bg1 = tmp_path / "blank_1.tif"
    bg2 = tmp_path / "blank_2.tif"
    std_edf = tmp_path / "std_frame.edf"
    for p in (bg1, bg2, std_edf):
        p.write_bytes(b"img")

    bg_callbacks = []
    std_callbacks = []
    shown = []
    app.on_load_bg_t1 = bg_callbacks.append
    app.on_load_std_t1 = std_callbacks.append
    app.show_info = lambda title, body: shown.append((title, body))
    app.show_error = lambda title, body: (_ for _ in ()).throw(AssertionError(f"{title}: {body}"))

    session_file = tmp_path / "session.json"
    session_file.write_text(
        json.dumps(
            {
                "bg_path": "blank_1.tif;blank_2.tif",
                "data_path": "std_frame.edf",
            }
        ),
        encoding="utf-8",
    )

    app.apply_session(str(session_file))

    assert app.global_vars["bg_path"].get() == f"{bg1.resolve()};{bg2.resolve()}"
    assert bg_callbacks == [str(bg1.resolve())]
    assert Path(app.t1_files["std"].get()) == std_edf.resolve()
    assert std_callbacks == [str(std_edf.resolve())]
    assert shown


def test_localized_status_hints_and_help_copy_have_no_stale_branding(tmp_path):
    module = _load_workbench_module()
    app = _make_stub_app(module)
    app.t3_files = []
    app.t3_queue_info = _DummyVar("")
    app.t3_out_hint = _DummyVar("")
    app.t3_output_root = _DummyVar(str(tmp_path))
    app.refresh_external_1d_status(invalidate=False)
    assert "报告" not in app.t3_out_hint.get()
    assert "Reports:" in app.t3_out_hint.get()

    app.t2_files = []
    app.t2_groups = [{"id": "g1", "size": 1}, {"id": "g2", "size": 1}]
    app.t2_queue_info = _DummyVar("")
    app.t2_out_hint_var = _DummyVar("")
    app.t2_mode_sector.set(True)
    app.t2_sector_ranges_text.set("-20~20")
    app.refresh_queue_status(invalidate=False)
    assert "机时分组" not in app.t2_queue_info.get()
    assert "2 session groups" in app.t2_queue_info.get()
    assert "扇区" not in app.t2_out_hint_var.get()
    assert "(sectors=1)" in app.t2_out_hint_var.get()
    assert "SAXSAbs Workbench User Guide" in app._help_text_en()
