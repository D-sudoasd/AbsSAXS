"""Tests for the reusable intelligent SAXS calibration system (discovery, profile, cache, engine, CLI)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import saxsabs
from saxsabs import (
    AssetRole,
    CALIBRATION_PROFILE_SCHEMA,
    CalibrationAssetCache,
    CalibrationProfile,
    CalibrationSession,
    NIST_SRM3600_DATA,
    RunPolicy,
    discover_dataset,
    pair_sample_references,
)
from saxsabs.cli import main as cli_main
from saxsabs.core.calibration_context import CalibrationContext, sha256_file
from saxsabs.core.calibration_record import write_calibration_record
from saxsabs.io.parsers import read_external_1d_profile


# ---------------------------------------------------------------------------
# Helpers for deterministic synthetic 2D tests (no private beamline data)
# ---------------------------------------------------------------------------

class _FakeRadialIntegrator:
    """Deterministic radial integrator over a synthetic 9x9 detector grid."""

    def __init__(self, q_grid: np.ndarray) -> None:
        self._q = np.asarray(q_grid, dtype=np.float64)

    def integrate1d(self, image: np.ndarray, npt: int, **_kwargs):
        arr = np.asarray(image, dtype=np.float64)
        # Deterministic linear map from detector image to 1D curve on self._q.
        # Each column i stores the value for q_grid[i] (or mean of rows).
        row_mean = np.mean(arr, axis=0)
        if row_mean.size == self._q.size:
            intensity = row_mean
        else:
            intensity = np.full(self._q.size, float(np.mean(arr)), dtype=np.float64)
        return SimpleNamespace(radial=self._q.copy(), intensity=intensity.astype(np.float64))


def _write_synthetic_dataset(tmp_path: Path) -> dict[str, Any]:
    ref_dir = tmp_path / "reference_saxs"
    sample_dir = tmp_path / "samples"
    ignored_dir = tmp_path / "processed_old"
    ref_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    ignored_dir.mkdir(parents=True, exist_ok=True)

    poni = ref_dir / "setup.poni"
    poni.write_text("poni_version: 2\nDistance: 2.0\nWavelength: 4.13e-11\n", encoding="utf-8")
    cali_yaml = ref_dir / "Cali.yaml"
    cali_yaml.write_text(
        "detector_dist: 2.0\ndetector_poni1: 0.1\nxray_wavelength: 0.413\n",
        encoding="utf-8",
    )
    mask = ref_dir / "MASK_file.npy"
    np.save(mask, np.zeros((4, 10), dtype=np.uint8))
    flat = ref_dir / "flat_field.edf"
    flat.write_bytes(b"fake-flat")

    files = {
        "dark": ref_dir / "dark001.tif",
        "bg": ref_dir / "BG001.tif",
        "std": ref_dir / "GC001.tif",
        "direct": ref_dir / "drt001.tif",
        "agbh": ref_dir / "AgBH_qcal.tif",
        "s1": sample_dir / "alloy_001.tif",
        "s2": sample_dir / "alloy_002.tif",
        "ignored": ignored_dir / "old_frame.tif",
        "profile_1d": sample_dir / "curve_001.dat",
        "report_csv": sample_dir / "batch_report.csv",
    }
    for p in files.values():
        p.write_bytes(b"placeholder")
    files["profile_1d"].write_text("Q_A^-1,I_rel\n0.01,10\n0.05,8\n0.10,6\n", encoding="utf-8")
    files["report_csv"].write_text("file,status\na,ok\n", encoding="utf-8")

    # Place s1/bg/dark/std in session 1 and s2 4 hours later in session 2
    base_ts = 1_700_000_000.0
    for key in ("dark", "bg", "std", "direct", "s1"):
        os.utime(files[key], (base_ts + 60, base_ts + 60))
    os.utime(files["s2"], (base_ts + 4 * 3600, base_ts + 4 * 3600))

    return {
        "root": tmp_path,
        "poni": poni,
        "cali_yaml": cali_yaml,
        "mask": mask,
        "flat": flat,
        **files,
    }


# ---------------------------------------------------------------------------
# 1. Discovery & Session-Aware Reference Pairing
# ---------------------------------------------------------------------------

def test_discover_dataset_classifies_roles_sessions_and_excludes_agbh_and_reports(tmp_path: Path):
    ds = _write_synthetic_dataset(tmp_path)

    headers_by_name = {
        "dark001.tif": {"Exposure_time": "10 s", "MON": "1", "ABS": "1.0"},
        "BG001.tif": {"Exposure_time": "10 s", "MON": "1000", "ABS": "0.998"},
        "GC001.tif": {"Exposure_time": "10 s", "MON": "1000", "ABS": "0.75"},
        "drt001.tif": {"Exposure_time": "1 s", "MON": "1000", "ABS": "1.0"},
        "AgBH_qcal.tif": {"Exposure_time": "10 s", "MON": "1000", "ABS": "0.9"},
        "alloy_001.tif": {"Exposure_time": "10 s", "MON": "1000", "ABS": "0.5"},
        "alloy_002.tif": {"Exposure_time": "10 s", "MON": "1000", "ABS": "0.45"},
    }

    def fake_open(path):
        name = Path(path).name
        hdr = headers_by_name.get(name, {})
        desc = "\n".join(f"# {k} = {v}" for k, v in hdr.items())
        return SimpleNamespace(
            data=np.zeros((4, 10), dtype=np.float64),
            header={"ImageDescription": desc},
            close=lambda: None,
        )

    summary = discover_dataset(
        ds["root"],
        session_gap_minutes=60.0,
        open_image_fn=fake_open,
    )

    assert summary.recommended_standard == ds["std"].resolve()
    assert summary.recommended_background == ds["bg"].resolve()
    assert summary.recommended_dark == ds["dark"].resolve()
    assert summary.recommended_geometry == ds["poni"].resolve()  # prefers .poni over Cali.yaml
    assert summary.recommended_mask == ds["mask"].resolve()
    assert summary.recommended_flat == ds["flat"].resolve()
    assert [a.path for a in summary.samples] == [ds["s1"].resolve(), ds["s2"].resolve()]
    assert len(summary.standards) == 1  # AgBH was NOT misclassified as intensity standard
    assert [a.path for a in summary.profiles_1d] == [ds["profile_1d"].resolve()]
    assert len(summary.sessions) == 2
    assert summary.samples[0].group_id != summary.samples[1].group_id
    assert summary.samples[0].role is AssetRole.SAMPLE
    assert summary.to_dict()["counts"]["samples"] == 2


def test_pair_sample_references_prefers_same_session_and_enforces_instrument_consistency():
    samples = [
        {
            "path": "s_sess1.tif",
            "shape": (8, 8),
            "exp": 10.0,
            "mon": 1000.0,
            "trans": 0.6,
            "group_id": "G1",
            "energy_kev": 30.0,
            "distance_mm": 2000.0,
        },
        {
            "path": "s_sess2.tif",
            "shape": (8, 8),
            "exp": 10.0,
            "mon": 1000.0,
            "trans": 0.6,
            "group_id": "G2",
            "energy_kev": 30.0,
            "distance_mm": 2000.0,
        },
    ]
    backgrounds = [
        {
            "path": "bg_g1.tif",
            "shape": (8, 8),
            "exp": 10.5,
            "mon": 1010.0,
            "trans": 1.0,
            "group_id": "G1",
            "energy_kev": 30.0,
            "distance_mm": 2000.0,
        },
        {
            "path": "bg_wrong_energy.tif",
            "shape": (8, 8),
            "exp": 10.0,
            "mon": 1000.0,
            "trans": 1.0,
            "group_id": "G2",
            "energy_kev": 18.0,
            "distance_mm": 2000.0,
        },
        {
            "path": "bg_non_blank.tif",
            "shape": (8, 8),
            "exp": 10.0,
            "mon": 1000.0,
            "trans": 0.5,
            "group_id": "G2",
            "energy_kev": 30.0,
            "distance_mm": 2000.0,
        },
    ]
    darks = [
        {
            "path": "dark_g1.tif",
            "shape": (8, 8),
            "exp": 10.0,
            "mon": 1000.0,
            "group_id": "G1",
            "energy_kev": 30.0,
        }
    ]

    pairings = pair_sample_references(
        samples,
        backgrounds,
        darks,
        prefer_same_session=True,
        enforce_instrument_consistency=True,
        blank_transmission_tolerance=0.02,
    )

    assert len(pairings) == 2
    # Sample 1 matches same-session bg_g1 and dark_g1 cleanly
    assert pairings[0].background_path == Path("bg_g1.tif")
    assert pairings[0].same_session_background is True
    assert pairings[0].dark_path == Path("dark_g1.tif")
    assert pairings[0].same_session_dark is True
    # Sample 2 rejects bg_wrong_energy (energy_kev_mismatch) and bg_non_blank (blank_transmission),
    # and falls back to cross-session bg_g1 with an explicit warning.
    assert pairings[1].background_path == Path("bg_g1.tif")
    assert pairings[1].same_session_background is False
    assert "cross_session_background_fallback" in pairings[1].warnings or any(
        "cross_session" in w for w in pairings[1].warnings
    )
    rejected_reasons = {
        r["path"]: r["reasons"] for r in pairings[1].rejected_backgrounds
    }
    assert "energy_kev_mismatch" in rejected_reasons["bg_wrong_energy.tif"]
    assert "blank_transmission_out_of_tolerance" in rejected_reasons["bg_non_blank.tif"]


# ---------------------------------------------------------------------------
# 2. CalibrationProfile persistence, tamper check, record import & asset cache
# ---------------------------------------------------------------------------

def test_calibration_profile_save_load_tamper_detection_and_file_verification(tmp_path: Path):
    poni = tmp_path / "geom.poni"
    poni.write_text("Distance: 2.0\n", encoding="utf-8")
    poni_sha = sha256_file(poni)

    profile = CalibrationProfile(
        name="BL19B2_30keV_SRM3600",
        description="Test profile",
        k_factor=2.5,
        k_std=0.02,
        k_statistical_standard_uncertainty=0.005,
        k_standard_uncertainty=0.065,
        monitor_mode="rate",
        sample_thickness_cm=0.05,
        poni_path=str(poni),
        poni_sha256=poni_sha,
    )
    assert profile.is_calibrated is True
    assert profile.to_dict()["schema"] == CALIBRATION_PROFILE_SCHEMA

    saved = profile.save(tmp_path / "beamtime.saxsabs-profile.json")
    with pytest.raises(FileExistsError):
        profile.save(saved, overwrite=False)

    reloaded = CalibrationProfile.load(saved, verify_files=True)
    assert reloaded.k_factor == pytest.approx(2.5)
    assert reloaded.fingerprint() == profile.fingerprint()
    assert reloaded.compatibility_issues(profile) == []

    # Modifying the PONI on disk must fail verify_files=True
    poni.write_text("Distance: 3.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        CalibrationProfile.load(saved, verify_files=True)

    # Tampering with saved JSON must fail profile_fingerprint check
    raw = json.loads(saved.read_text(encoding="utf-8"))
    raw["k_factor"] = 999.0
    saved.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        CalibrationProfile.load(saved)


def test_calibration_profile_imports_workbench_v2_record(tmp_path: Path):
    poni = tmp_path / "setup.poni"
    poni.write_text("Distance: 1.5\n", encoding="utf-8")
    ctx = CalibrationContext(
        formula_version="v3_nist_blank_exposure_matched",
        monitor_mode="rate",
        poni_sha256=sha256_file(poni),
        mask_sha256=None,
        flat_sha256=None,
        correct_solid_angle=True,
        polarization_factor=0.95,
        standard_key="SRM3600",
        standard_thickness_cm=0.1055,
    )
    rec = write_calibration_record(
        tmp_path / "calibration_record.json",
        k_factor=3.25,
        calibration_context=ctx,
        calibration_uncertainty={
            "k_statistical_standard_uncertainty": 0.01,
            "k_standard_uncertainty": 0.08,
            "k_expanded_uncertainty": 0.16,
            "coverage_factor": 2.0,
        },
        poni_path=poni,
        mask_path=None,
        flat_path=None,
    )
    imported = CalibrationProfile.from_calibration_record(rec)
    assert imported.k_factor == pytest.approx(3.25)
    assert imported.polarization_factor == pytest.approx(0.95)
    assert imported.poni_sha256 == ctx.poni_sha256


def test_calibration_asset_cache_hits_readonly_and_invalidates_on_file_change(tmp_path: Path):
    img_path = tmp_path / "dark.tif"
    img_path.write_bytes(b"v1")
    bg_path = tmp_path / "bg.tif"
    bg_path.write_bytes(b"bg-v1")

    calls = {"n": 0}

    def opener(path):
        calls["n"] += 1
        val = 2.0 if Path(path).name == "dark.tif" else 22.0
        return SimpleNamespace(
            data=np.full((4, 4), val, dtype=np.float64),
            header={"ExposureTime": "1.0"},
            close=lambda: None,
        )

    cache = CalibrationAssetCache(max_entries=16)
    first = cache.get_detector_image(img_path, open_image_fn=opener)
    second = cache.get_detector_image(img_path, open_image_fn=opener)
    assert calls["n"] == 1
    assert first.data.flags.writeable is False
    np.testing.assert_array_equal(first.data, second.data)

    # Pre-normalized BG cache hits on repeated calls
    bg1 = cache.get_normalized_background(
        bg_path,
        img_path,
        background_exposure_s=1.0,
        dark_exposure_s=1.0,
        background_monitor=10.0,
        monitor_mode="rate",
        open_image_fn=opener,
    )
    bg2 = cache.get_normalized_background(
        bg_path,
        img_path,
        background_exposure_s=1.0,
        dark_exposure_s=1.0,
        background_monitor=10.0,
        monitor_mode="rate",
        open_image_fn=opener,
    )
    assert bg1.image is bg2.image
    np.testing.assert_allclose(bg1.image, 2.0)
    assert cache.stats()["hits"] >= 2

    # Mutate file size/mtime -> automatic invalidation!
    img_path.write_bytes(b"v2-longer-payload")
    cache.get_detector_image(img_path, open_image_fn=opener)
    assert calls["n"] == 3  # dark + bg + reloaded dark


# ---------------------------------------------------------------------------
# 3. CalibrationSession 1D calibration & deterministic parallel 1D batch
# ---------------------------------------------------------------------------

def test_calibration_session_1d_calibrate_preflight_and_parallel_batch(tmp_path: Path):
    q_srm = NIST_SRM3600_DATA[:, 0]
    i_srm = NIST_SRM3600_DATA[:, 1]
    true_k = 4.0

    session = CalibrationSession(CalibrationProfile(name="srm_1d_session", sample_thickness_cm=0.2))
    k_res = session.calibrate_1d(q_srm, i_srm / true_k)
    assert k_res.k_factor == pytest.approx(true_k, rel=1e-12)
    assert session.profile.is_calibrated
    assert session.profile.k_factor == pytest.approx(true_k, rel=1e-12)

    # Create 4 relative 1D inputs in nm^-1 plus 1 already-absolute profile to test isolation
    in_dir = tmp_path / "in_1d"
    in_dir.mkdir()
    rel_files = []
    for idx in range(4):
        p = in_dir / f"sample_{idx}.csv"
        p.write_text(
            "# intensity_state: relative\n"
            "# corrections_applied: [\"dark\",\"background\",\"monitor\",\"transmission\"]\n"
            "Q (nm^-1),I_rel,Error\n"
            f"0.10,{10.0 + idx},0.2\n"
            f"0.20,{8.0 + idx},0.2\n"
            f"0.50,{5.0 + idx},0.1\n"
            f"1.00,{2.0 + idx},0.1\n",
            encoding="utf-8",
        )
        rel_files.append(p)

    already_abs = in_dir / "already_abs.csv"
    already_abs.write_text(
        "# intensity_state: absolute_cm^-1\n"
        "# intensity_unit: 1/cm\n"
        "# corrections_applied: [\"k\",\"thickness\"]\n"
        "Q_A^-1,I_abs_cm^-1\n0.01,100\n0.02,80\n0.05,50\n",
        encoding="utf-8",
    )

    gate, pre_reports = session.preflight_1d([*rel_files, already_abs])
    assert gate.is_blocked is True
    assert gate.failed_files == 1
    assert pre_reports[-1]["status"] == "failed"

    out_serial = tmp_path / "out_serial"
    out_parallel = tmp_path / "out_parallel"

    res_serial = session.calibrate_1d_batch(
        [*rel_files, already_abs],
        out_serial,
        output_formats=("csv", "cansas_xml"),
        fluorescence_method="constant",
        fluorescence_f0=5.0,
        fluorescence_f0_uncertainty=0.0,
        fluorescence_beta=1.0,
        fluorescence_beta_uncertainty=0.0,
        workers=1,
    )
    res_parallel = session.calibrate_1d_batch(
        [*rel_files, already_abs],
        out_parallel,
        output_formats=("csv", "cansas_xml"),
        fluorescence_method="constant",
        fluorescence_f0=5.0,
        fluorescence_f0_uncertainty=0.0,
        fluorescence_beta=1.0,
        fluorescence_beta_uncertainty=0.0,
        workers=4,
    )

    assert res_serial.succeeded == 4
    assert res_serial.failed == 1
    assert res_parallel.succeeded == 4
    assert res_parallel.failed == 1
    assert [it.source_path for it in res_parallel.items] == [it.source_path for it in res_serial.items]
    assert res_serial.manifest_path is not None and res_serial.manifest_path.is_file()
    assert res_serial.summary_json_path is not None and res_serial.summary_json_path.is_file()

    # Verify scientific accuracy: (10.0 * (4.0 / 0.2)) - 5.0 = 195.0 cm^-1, Q nm^-1 -> A^-1
    first_csv = Path(res_serial.items[0].output_paths["csv"])
    re_read = read_external_1d_profile(first_csv)
    assert re_read["intensity_state"] == "absolute_cm^-1"
    np.testing.assert_allclose(re_read["x"], [0.01, 0.02, 0.05, 0.10])
    np.testing.assert_allclose(re_read["i_abs"], [195.0, 155.0, 95.0, 35.0])
    # Parallel output is numerically identical
    first_par_csv = Path(res_parallel.items[0].output_paths["csv"])
    re_read_par = read_external_1d_profile(first_par_csv)
    np.testing.assert_allclose(re_read_par["i_abs"], re_read["i_abs"])

    # Resume-skip second run skips existing outputs cleanly
    res_resume = session.calibrate_1d_batch(
        rel_files,
        out_serial,
        output_formats=("csv", "cansas_xml"),
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
    )
    assert res_resume.skipped == 4
    assert res_resume.succeeded == 0


# ---------------------------------------------------------------------------
# 4. CalibrationSession 2D calibration & cached parallel 2D batch
# ---------------------------------------------------------------------------

def test_calibration_session_2d_calibrate_and_cached_parallel_batch(tmp_path: Path):
    q_grid = NIST_SRM3600_DATA[:25, 0]
    i_ref_srm = NIST_SRM3600_DATA[:25, 1]
    true_k = 3.5
    std_thk = 0.1055
    sample_thk = 0.25

    poni = tmp_path / "det.poni"
    poni.write_text("poni_version: 2\nDistance: 2.0\n", encoding="utf-8")
    dark_path = tmp_path / "dark001.tif"
    bg_path = tmp_path / "BG001.tif"
    std_path = tmp_path / "GC001.tif"
    sample_paths = [tmp_path / f"sample_{idx:03d}.tif" for idx in range(6)]
    for p in (dark_path, bg_path, std_path, *sample_paths):
        p.write_bytes(b"synthetic-frame")

    # Planted detector counts (4 rows x 25 cols matching q_grid):
    # dark = 2 counts @ 1 s
    # bg = dark*10 + 1.0 * (10*100*1.0) => norm_bg = 1000, bg_normed = 1.0
    # std (exp=10, mon=100, T=0.5 => norm=500):
    #   net_std = i_ref_srm * std_thk / true_k
    #   std_normed = net_std + bg_normed
    #   std_counts = std_normed * 500 + dark*10
    dark_arr = np.full((4, 25), 2.0, dtype=np.float64)
    bg_normed = np.full((4, 25), 1.0, dtype=np.float64)
    bg_arr = bg_normed * 1000.0 + dark_arr * 10.0
    std_net = (i_ref_srm * std_thk / true_k)[None, :]
    std_arr = (std_net + bg_normed) * 500.0 + dark_arr * 10.0

    # Planted sample true absolute curve I_true(q) = 50.0 + idx for each sample
    sample_arrays: dict[str, np.ndarray] = {}
    for idx, sp in enumerate(sample_paths):
        i_true = 50.0 + idx
        net_s = np.full((4, 25), i_true * sample_thk / true_k, dtype=np.float64)
        sample_arrays[sp.name] = (net_s + bg_normed) * (10.0 * 100.0 * 0.5) + dark_arr * 10.0

    open_counts: dict[str, int] = {}

    def fake_open(path):
        name = Path(path).name
        open_counts[name] = open_counts.get(name, 0) + 1
        if name == "dark001.tif":
            return SimpleNamespace(
                data=dark_arr,
                header={"ExposureTime": "1.0", "MON": "1", "ABS": "1.0"},
                close=lambda: None,
            )
        if name == "BG001.tif":
            return SimpleNamespace(
                data=bg_arr,
                header={"ExposureTime": "10.0", "MON": "100.0", "ABS": "1.0"},
                close=lambda: None,
            )
        if name == "GC001.tif":
            return SimpleNamespace(
                data=std_arr,
                header={"ExposureTime": "10.0", "MON": "100.0", "ABS": "0.5"},
                close=lambda: None,
            )
        return SimpleNamespace(
            data=sample_arrays[name],
            header={"ExposureTime": "10.0", "MON": "100.0", "ABS": "0.5"},
            close=lambda: None,
        )

    integrator = _FakeRadialIntegrator(q_grid)
    session = CalibrationSession(
        CalibrationProfile(
            name="synthetic_2d_test",
            monitor_mode="rate",
            npt=25,
            q_window=(0.008, 0.25),
            sample_thickness_cm=sample_thk,
        )
    )

    k_res = session.calibrate_2d(
        std_path,
        bg_path,
        dark_path,
        poni,
        open_image_fn=fake_open,
        integrator=integrator,
    )
    assert k_res.k_factor == pytest.approx(true_k, rel=1e-10)
    assert session.profile.calibration_context is not None
    assert session.profile.poni_sha256 == sha256_file(poni)

    # Preflight passes cleanly
    gate, _ = session.preflight_2d(
        sample_paths,
        open_image_fn=fake_open,
    )
    assert gate.level == "READY"

    out_dir = tmp_path / "batch_2d_out"
    summary = session.calibrate_2d_batch(
        sample_paths,
        out_dir,
        workers=4,
        open_image_fn=fake_open,
        integrator=integrator,
    )
    assert summary.succeeded == 6
    assert summary.failed == 0
    assert [it.source_path for it in summary.items] == sample_paths
    # Caching proof: dark and BG were opened ONCE during calibrate_2d and REUSED across all 6 frames!
    assert open_counts["dark001.tif"] == 1
    assert open_counts["BG001.tif"] == 1
    assert summary.cache_stats["hits"] >= 10

    # Verify exact planted absolute intensity for every sample
    for idx, item in enumerate(summary.items):
        prof = read_external_1d_profile(item.output_paths["csv"])
        assert prof["intensity_state"] == "absolute_cm^-1"
        np.testing.assert_allclose(prof["i_abs"], 50.0 + idx, rtol=1e-9)

    # Beer-Lambert mode verification: T=0.5, mu = -ln(0.5)/sample_thk -> identical thickness & I_abs
    mu_exact = -np.log(0.5) / sample_thk
    out_bl = tmp_path / "batch_2d_bl"
    summary_bl = session.calibrate_2d_batch(
        sample_paths[:2],
        out_bl,
        mu_cm_inv=mu_exact,
        open_image_fn=fake_open,
        integrator=integrator,
    )
    assert summary_bl.succeeded == 2
    assert summary_bl.items[0].thickness_cm == pytest.approx(sample_thk, rel=1e-12)
    prof_bl = read_external_1d_profile(summary_bl.items[0].output_paths["csv"])
    np.testing.assert_allclose(prof_bl["i_abs"], 50.0, rtol=1e-9)


# ---------------------------------------------------------------------------
# 5. CLI integration for discover, profile-inspect, calibrate-1d-batch, calibrate-2d-batch
# ---------------------------------------------------------------------------

def test_cli_discover_profile_inspect_and_1d_batch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    ds = _write_synthetic_dataset(tmp_path / "dataset")
    json_out = tmp_path / "discovery.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "saxsabs",
            "discover",
            "--root",
            str(ds["root"]),
            "--no-headers",
            "--json-out",
            str(json_out),
        ],
    )
    cli_main()
    disc = json.loads(capsys.readouterr().out)
    assert disc["counts"]["samples"] == 2
    assert json_out.is_file()

    # Save a CalibrationProfile and inspect it via CLI
    prof_path = tmp_path / "my_profile.json"
    CalibrationProfile(
        name="cli_test_profile",
        k_factor=2.0,
        sample_thickness_cm=0.1,
        poni_path=str(ds["poni"]),
        poni_sha256=sha256_file(ds["poni"]),
    ).save(prof_path)

    monkeypatch.setattr(
        sys,
        "argv",
        ["saxsabs", "profile-inspect", "--profile", str(prof_path), "--verify-files"],
    )
    cli_main()
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["name"] == "cli_test_profile"
    assert inspected["k_factor"] == pytest.approx(2.0)

    # Run calibrate-1d-batch via CLI
    out_1d = tmp_path / "cli_1d_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "saxsabs",
            "calibrate-1d-batch",
            "--profile",
            str(prof_path),
            "--inputs",
            str(ds["profile_1d"]),
            "--output-dir",
            str(out_1d),
            "--intensity-state",
            "relative",
            "--formats",
            "csv,tsv",
            "--workers",
            "2",
        ],
    )
    cli_main()
    batch_out = json.loads(capsys.readouterr().out)
    assert batch_out["counts"]["succeeded"] == 1
    assert Path(batch_out["manifest_path"]).is_file()

    # Ad-hoc --k-factor 1D batch and profile-inspect --from-record
    out_adhoc = tmp_path / "cli_1d_adhoc"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "saxsabs",
            "calibrate-1d-batch",
            "--k-factor",
            "3.0",
            "--thickness-cm",
            "0.2",
            "--inputs",
            str(ds["profile_1d"]),
            "--output-dir",
            str(out_adhoc),
            "--intensity-state",
            "relative",
            "--formats",
            "csv",
        ],
    )
    cli_main()
    adhoc_out = json.loads(capsys.readouterr().out)
    assert adhoc_out["counts"]["succeeded"] == 1
    adhoc_prof = read_external_1d_profile(adhoc_out["items"][0]["output_paths"]["csv"])
    assert adhoc_prof["intensity_state"] == "absolute_cm^-1"
    np.testing.assert_allclose(adhoc_prof["i_abs"], np.array([150.0, 120.0, 90.0]))

    rec_path = tmp_path / "wb_record.json"
    write_calibration_record(
        rec_path,
        k_factor=2.5,
        calibration_context=CalibrationContext(
            formula_version="v3_nist_blank_exposure_matched",
            monitor_mode="rate",
            poni_sha256=sha256_file(ds["poni"]),
            mask_sha256=None,
            flat_sha256=None,
            correct_solid_angle=True,
            polarization_factor=None,
            standard_key="SRM3600",
            standard_thickness_cm=0.1055,
        ),
        calibration_uncertainty={
            "k_statistical_standard_uncertainty": 0.01,
            "k_standard_uncertainty": 0.05,
            "k_expanded_uncertainty": 0.10,
            "coverage_factor": 2.0,
        },
        poni_path=ds["poni"],
        mask_path=None,
        flat_path=None,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["saxsabs", "profile-inspect", "--from-record", str(rec_path)],
    )
    cli_main()
    rec_inspected = json.loads(capsys.readouterr().out)
    assert rec_inspected["k_factor"] == pytest.approx(2.5)
    assert rec_inspected["standard_key"] == "SRM3600"

    # Error paths exit cleanly via SystemExit(1) with an informative stderr message
    monkeypatch.setattr(
        sys,
        "argv",
        ["saxsabs", "discover", "--root", str(tmp_path / "does_not_exist")],
    )
    with pytest.raises(SystemExit) as excinfo:
        cli_main()
    assert excinfo.value.code == 1
    assert "discover failed" in capsys.readouterr().err


def test_session_from_directory_and_cli_2d_batch_with_real_pyfai(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    pyFAI = pytest.importorskip("pyFAI")
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("fabio")
    assert pyFAI is not None

    ds_root = tmp_path / "beamtime_2d"
    ref_dir = ds_root / "reference_saxs"
    ref_dir.mkdir(parents=True)

    poni_path = ref_dir / "beamline.poni"
    poni_path.write_text(
        "poni_version: 2\n"
        "Detector: Detector\n"
        'Detector_config: {"pixel1": 0.000172, "pixel2": 0.000172, "max_shape": [32, 32]}\n'
        "Distance: 1.0\n"
        "Poni1: 0.002752\n"
        "Poni2: 0.002752\n"
        "Rot1: 0.0\n"
        "Rot2: 0.0\n"
        "Rot3: 0.0\n"
        "Wavelength: 1.0e-10\n",
        encoding="utf-8",
    )
    dark_path = ref_dir / "dark001.tif"
    bg_path = ref_dir / "BG001.tif"
    sample1_path = ds_root / "sample_01.tif"
    sample2_path = ds_root / "sample_02.tif"

    tifffile.imwrite(
        dark_path,
        np.full((32, 32), 2.0, dtype=np.float32),
        description="# Exposure_time 1.0 s\n# MON = 1\n# ABS = 1.0\n",
    )
    tifffile.imwrite(
        bg_path,
        np.full((32, 32), 22.0, dtype=np.float32),  # (22 - 2)/10 = 2.0
        description="# Exposure_time 1.0 s\n# MON = 10.0\n# ABS = 1.0\n",
    )
    # Sample: (72 - 2)/(1*10*0.5) = 14.0 -> net = 14.0 - 2.0 = 12.0 -> I_abs = 12 * 2.0 / 0.1 = 240.0
    tifffile.imwrite(
        sample1_path,
        np.full((32, 32), 72.0, dtype=np.float32),
        description="# Exposure_time 1.0 s\n# MON = 10.0\n# ABS = 0.5\n",
    )
    tifffile.imwrite(
        sample2_path,
        np.full((32, 32), 72.0, dtype=np.float32),
        description="# Exposure_time 1.0 s\n# MON = 10.0\n# ABS = 0.5\n",
    )

    session, disc = CalibrationSession.from_directory(
        ds_root,
        monitor_mode="rate",
        sample_thickness_cm=0.1,
    )
    assert disc.recommended_dark == dark_path.resolve()
    assert disc.recommended_background == bg_path.resolve()
    assert disc.recommended_geometry == poni_path.resolve()

    cal_profile = session.profile.with_calibration(k_factor=2.0)
    cal_profile = CalibrationProfile(
        **{
            **{
                k: getattr(cal_profile, k)
                for k in (
                    "name",
                    "description",
                    "k_factor",
                    "monitor_mode",
                    "sample_thickness_cm",
                    "poni_path",
                    "poni_sha256",
                    "background_path",
                    "dark_path",
                )
            },
            "npt": 16,
            "correct_solid_angle": False,
        }
    )
    prof_file = cal_profile.save(tmp_path / "real2d_profile.json")

    out_dir = tmp_path / "cli_2d_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "saxsabs",
            "calibrate-2d-batch",
            "--profile",
            str(prof_file),
            "--inputs",
            str(sample1_path),
            str(sample2_path),
            "--output-dir",
            str(out_dir),
            "--export-2d",
            "--formats",
            "csv,cansas_xml",
            "--workers",
            "2",
        ],
    )
    cli_main()
    out = json.loads(capsys.readouterr().out)
    assert out["counts"]["succeeded"] == 2
    assert out["counts"]["failed"] == 0
    assert Path(out["items"][0]["output_paths"]["cal2d_edf"]).is_file()
    prof_1d = read_external_1d_profile(out["items"][0]["output_paths"]["csv"])
    assert prof_1d["intensity_state"] == "absolute_cm^-1"
    np.testing.assert_allclose(prof_1d["i_abs"], 240.0, rtol=1e-4)


def test_top_level_exports_and_optional_dependencies_stay_lazy():
    for name in (
        "AssetRole",
        "DiscoveredAsset",
        "DatasetDiscoverySummary",
        "ReferencePairing",
        "discover_dataset",
        "pair_sample_references",
        "CALIBRATION_PROFILE_SCHEMA",
        "CalibrationProfile",
        "CalibrationAssetCache",
        "BatchItemReport",
        "BatchRunSummary",
        "CalibrationSession",
    ):
        assert hasattr(saxsabs, name), f"Missing top-level export: {name}"

    # Importing saxsabs in a fresh interpreter must NOT eagerly load optional deps.
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, PYTHONPATH=repo_src)
    code = (
        "import sys, saxsabs; "
        "loaded = [m for m in ('pyFAI','fabio','h5py','tifffile','matplotlib') if m in sys.modules]; "
        "assert not loaded, f'eager optional imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_1d_batch_buffer_keeps_combined_uncertainty_nan_and_fluorescence_beta_override(
    tmp_path: Path,
):
    q = np.array([0.05, 0.10, 0.15])
    sample_path = tmp_path / "sample_rel.csv"
    sample_path.write_text(
        "# intensity_state: relative\n"
        "Q_A^-1,I_rel,Error\n"
        "0.05,10.0,0.5\n"
        "0.10,8.0,0.4\n"
        "0.15,6.0,0.3\n",
        encoding="utf-8",
    )
    buffer_path = tmp_path / "buffer_abs.csv"
    buffer_path.write_text(
        "# intensity_state: absolute_cm^-1\n"
        "# intensity_unit: 1/cm\n"
        "# corrections_applied: k, thickness\n"
        "Q_A^-1,I_abs_cm^-1,Error\n"
        "0.05,5.0,0.2\n"
        "0.10,4.0,0.2\n"
        "0.15,3.0,0.2\n",
        encoding="utf-8",
    )

    # 1) Buffer-only subtraction (no fluorescence step) with finite alpha_uncertainty=0.0
    #    must preserve NaN combined uncertainty because external 1D lacks K/thickness/T/I0
    #    uncertainty budgets, while accurately propagating statistical uncertainty.
    buf_only_session = CalibrationSession(
        CalibrationProfile(
            name="buf_only_profile",
            k_factor=2.0,
            sample_thickness_cm=0.1,
        )
    )
    out_buf = tmp_path / "out_buf"
    summary_buf = buf_only_session.calibrate_1d_batch(
        [sample_path],
        out_buf,
        buffer_path=buffer_path,
        buffer_alpha=1.0,
        buffer_alpha_uncertainty=0.0,
        output_formats=("csv",),
    )
    assert summary_buf.succeeded == 1
    csv_path = Path(summary_buf.items[0].output_paths["csv"])
    text = csv_path.read_text(encoding="utf-8")
    assert "# uncertainty_model: statistical_propagated_combined_unknown_nan" in text
    data_rows = [
        line.split(",")
        for line in text.splitlines()
        if line.strip() and not line.startswith("#") and not line.startswith("Q_")
    ]
    assert len(data_rows) == q.size
    comb_vals = np.array([float(row[2]) for row in data_rows], dtype=np.float64)
    stat_vals = np.array([float(row[3]) for row in data_rows], dtype=np.float64)
    assert np.all(np.isnan(comb_vals))
    expected_stat = np.hypot(np.array([0.5, 0.4, 0.3]) * 20.0, np.array([0.2, 0.2, 0.2]))
    np.testing.assert_allclose(stat_vals, expected_stat, rtol=1e-7)

    # 2) Explicit fluorescence_beta overrides profile.fluorescence_beta even when
    #    fluorescence_method is inherited from the profile (None).
    profile = CalibrationProfile(
        name="fluo_profile",
        k_factor=2.0,
        sample_thickness_cm=0.1,
        fluorescence_method="constant",
        fluorescence_f0=1.5,
        fluorescence_beta=1.2,
    )
    session = CalibrationSession(profile)
    out_inherited = tmp_path / "out_fluo_inherited"
    sum_inh = session.calibrate_1d_batch(
        [sample_path],
        out_inherited,
        output_formats=("csv",),
    )
    prof_inh = read_external_1d_profile(sum_inh.items[0].output_paths["csv"])
    # 20 * [10, 8, 6] - 1.2 * 1.5 = [198.2, 158.2, 118.2]
    np.testing.assert_allclose(prof_inh["i_abs"], np.array([198.2, 158.2, 118.2]))

    out_override = tmp_path / "out_fluo_override"
    sum_ovr = session.calibrate_1d_batch(
        [sample_path],
        out_override,
        fluorescence_beta=2.0,
        output_formats=("csv",),
    )
    prof_ovr = read_external_1d_profile(sum_ovr.items[0].output_paths["csv"])
    # 20 * [10, 8, 6] - 2.0 * 1.5 = [197.0, 157.0, 117.0]
    np.testing.assert_allclose(prof_ovr["i_abs"], np.array([197.0, 157.0, 117.0]))

    # 3) Verify fluorescence_beta override in calibrate_2d_batch when inheriting method.
    poni = tmp_path / "setup_2d.poni"
    poni.write_text("Distance: 1.0\n", encoding="utf-8")
    dark_p = tmp_path / "dark_f.tif"
    bg_p = tmp_path / "bg_f.tif"
    s_p = tmp_path / "sample_f.tif"
    for p in (dark_p, bg_p, s_p):
        p.write_bytes(b"stub")
    frames = {
        str(dark_p.resolve()): (np.full((4, 3), 2.0), {"Exposure_time": "1.0 s"}),
        str(bg_p.resolve()): (
            np.full((4, 3), 22.0),
            {"Exposure_time": "1.0 s", "MON": "10.0", "ABS": "1.0"},
        ),
        str(s_p.resolve()): (
            np.full((4, 3), 72.0),
            {"Exposure_time": "1.0 s", "MON": "10.0", "ABS": "0.5"},
        ),
    }

    def open_2d(path):
        arr, hdr = frames[str(Path(path).resolve())]
        return SimpleNamespace(data=arr, header=hdr)

    session_2d = CalibrationSession(
        CalibrationProfile(
            name="fluo_2d_profile",
            k_factor=2.0,
            monitor_mode="rate",
            sample_thickness_cm=0.1,
            poni_path=str(poni),
            background_path=str(bg_p),
            dark_path=str(dark_p),
            fluorescence_method="constant",
            fluorescence_f0=5.0,
            fluorescence_beta=1.0,
        )
    )
    out_2d_ovr = tmp_path / "out_2d_fluo_ovr"
    sum_2d_ovr = session_2d.calibrate_2d_batch(
        [s_p],
        out_2d_ovr,
        fluorescence_beta=3.0,
        output_formats=("csv",),
        open_image_fn=open_2d,
        integrator=_FakeRadialIntegrator(q),
    )
    assert sum_2d_ovr.succeeded == 1
    prof_2d = read_external_1d_profile(sum_2d_ovr.items[0].output_paths["csv"])
    # net = 12.0 -> I_abs before fluo = 240.0 -> minus 3.0 * 5.0 = 225.0
    np.testing.assert_allclose(prof_2d["i_abs"], np.array([225.0, 225.0, 225.0]))


def test_preflight_2d_enforces_integrated_exposure_and_reference_headers_with_dedup(
    tmp_path: Path,
):
    poni = tmp_path / "setup.poni"
    poni.write_text("Distance: 1.0\n", encoding="utf-8")
    dark_ok = tmp_path / "dark_ok.tif"
    dark_bad = tmp_path / "dark_bad.tif"
    bg_ok = tmp_path / "bg_ok.tif"
    bg_bad_t = tmp_path / "bg_bad_t.tif"
    s1 = tmp_path / "sample_1.tif"
    s2 = tmp_path / "sample_2.tif"
    s_no_exp = tmp_path / "sample_no_exp.tif"
    for p in (dark_ok, dark_bad, bg_ok, bg_bad_t, s1, s2, s_no_exp):
        p.write_bytes(b"stub")

    headers = {
        str(dark_ok.resolve()): {"Exposure_time": "2.0 s"},
        str(dark_bad.resolve()): {"Comment": "no exposure"},
        str(bg_ok.resolve()): {"Exposure_time": "2.0 s", "MON": "100", "ABS": "1.0"},
        str(bg_bad_t.resolve()): {"Exposure_time": "2.0 s", "MON": "100", "ABS": "0.5"},
        str(s1.resolve()): {"Exposure_time": "2.0 s", "MON": "100", "ABS": "0.5"},
        str(s2.resolve()): {"Exposure_time": "2.0 s", "MON": "100", "ABS": "0.5"},
        str(s_no_exp.resolve()): {"MON": "100", "ABS": "0.5"},
    }
    open_counts: dict[str, int] = {}

    def fake_opener(path):
        key = str(Path(path).resolve())
        open_counts[key] = open_counts.get(key, 0) + 1
        return SimpleNamespace(data=np.zeros((4, 4), dtype=np.float64), header=headers[key])

    session = CalibrationSession(
        CalibrationProfile(
            name="integrated_preflight_profile",
            k_factor=2.0,
            monitor_mode="integrated",
            sample_thickness_cm=0.1,
            poni_path=str(poni),
            background_path=str(bg_ok),
            dark_path=str(dark_ok),
        )
    )

    # 1) Valid 2-sample preflight passes AND reads shared BG/dark headers once (deduped).
    gate_ok, rep_ok = session.preflight_2d([s1, s2], open_image_fn=fake_opener)
    assert gate_ok.level == "READY"
    assert all(item["status"] == "ok" for item in rep_ok)
    assert open_counts[str(bg_ok.resolve())] == 1
    assert open_counts[str(dark_ok.resolve())] == 1

    # 2) Even in monitor_mode='integrated', sample missing exposure_s MUST fail preflight.
    gate_no_exp, rep_no_exp = session.preflight_2d([s_no_exp], open_image_fn=fake_opener)
    assert gate_no_exp.level == "BLOCKED"
    assert "Exposure_time" in str(rep_no_exp[0]["error"])

    # 3) Background with out-of-tolerance blank transmission MUST fail preflight.
    gate_bg, rep_bg = session.preflight_2d(
        [s1], backgrounds=[bg_bad_t], darks=[dark_ok], open_image_fn=fake_opener
    )
    assert gate_bg.level == "BLOCKED"
    assert rep_bg[0]["status"] == "failed"

    # 4) Dark missing exposure_s MUST fail preflight.
    gate_dark, rep_dark = session.preflight_2d(
        [s1], backgrounds=[bg_ok], darks=[dark_bad], open_image_fn=fake_opener
    )
    assert gate_dark.level == "BLOCKED"
    assert "dark header" in str(rep_dark[0]["error"])


def test_declared_intensity_state_never_overrides_explicit_file_state(tmp_path: Path):
    abs_minimal = tmp_path / "already_abs.csv"
    abs_minimal.write_text(
        "# intensity_state: absolute_cm^-1\nQ_A^-1,I\n0.01,100\n0.02,80\n0.05,50\n",
        encoding="utf-8",
    )
    raw_minimal = tmp_path / "raw_counts.csv"
    raw_minimal.write_text(
        "# intensity_state: raw_counts\nQ_A^-1,I\n0.01,100\n0.02,80\n0.05,50\n",
        encoding="utf-8",
    )
    ambig_explicit = tmp_path / "ambig_explicit.csv"
    ambig_explicit.write_text(
        "# intensity_state: ambiguous\nQ_A^-1,I\n0.01,10\n0.02,8\n0.05,5\n",
        encoding="utf-8",
    )
    unlabeled = tmp_path / "unlabeled.csv"
    unlabeled.write_text("Q_A^-1,I\n0.01,10\n0.02,8\n0.05,5\n", encoding="utf-8")

    session = CalibrationSession(
        CalibrationProfile(name="state_guard", k_factor=2.0, sample_thickness_cm=0.1)
    )
    gate, pre = session.preflight_1d(
        [abs_minimal, raw_minimal, ambig_explicit, unlabeled],
        declared_intensity_state="relative",
    )
    assert gate.is_blocked is True
    assert pre[0]["status"] == "failed" and "conflicts" in str(pre[0]["error"])
    assert pre[1]["status"] == "failed" and "conflicts" in str(pre[1]["error"])
    assert pre[2]["status"] == "failed" and "conflicts" in str(pre[2]["error"])
    assert pre[3]["status"] == "ok"

    summary = session.calibrate_1d_batch(
        [abs_minimal, raw_minimal, ambig_explicit, unlabeled],
        tmp_path / "out",
        declared_intensity_state="relative",
        output_formats=("csv",),
    )
    assert summary.failed == 3
    assert summary.succeeded == 1
    assert "conflicts" in str(summary.items[0].error)
    assert "conflicts" in str(summary.items[1].error)
    assert "conflicts" in str(summary.items[2].error)


def test_empty_path_guards_never_collapse_to_cwd_and_custom_2d_syncs_thickness(tmp_path: Path):
    sess = CalibrationSession(CalibrationProfile(name="empty_guard", k_factor=2.0, sample_thickness_cm=0.1))
    with pytest.raises(ValueError, match="standard_path, background_path, and dark_path are required"):
        sess.calibrate_2d()
    with pytest.raises(ValueError, match="poni_path is required"):
        sess.calibrate_2d_batch([tmp_path / "s.tif"], tmp_path / "out")
    with pytest.raises(ValueError, match="non-empty 'path'"):
        pair_sample_references([{"path": ""}], [], [])

    q_grid = np.array([0.01, 0.02, 0.05, 0.10, 0.15])
    i_ref = np.array([30.0, 25.0, 20.0, 15.0, 10.0])
    dark_p = tmp_path / "d.tif"
    bg_p = tmp_path / "b.tif"
    std_p = tmp_path / "s.tif"
    for p in (dark_p, bg_p, std_p):
        p.write_bytes(b"x")
    dark = np.full((2, 5), 1.0)
    bg = np.full((2, 5), 11.0)
    std = np.tile((i_ref * 0.2 / 3.0 + 1.0) * 5.0 + 1.0, (2, 1))

    def opener(p):
        name = Path(p).name
        if name == "d.tif":
            return SimpleNamespace(data=dark, header={"Exposure_time": "1.0 s"})
        if name == "b.tif":
            return SimpleNamespace(data=bg, header={"Exposure_time": "1.0 s", "MON": "10", "ABS": "1.0"})
        return SimpleNamespace(data=std, header={"Exposure_time": "1.0 s", "MON": "10", "ABS": "0.5"})

    sess_custom = CalibrationSession(
        CalibrationProfile(name="custom_2d", standard_key="Custom", standard_thickness_cm=None, npt=5)
    )
    res = sess_custom.calibrate_2d(
        std_p,
        bg_p,
        dark_p,
        standard_thickness_cm=0.2,
        q_ref=q_grid,
        i_ref=i_ref,
        open_image_fn=opener,
        integrator=_FakeRadialIntegrator(q_grid),
    )
    assert res.k_factor == pytest.approx(3.0, rel=1e-10)
    assert sess_custom.profile.poni_path is None
    assert sess_custom.profile.standard_thickness_cm == pytest.approx(0.2)


def test_calibrate_2d_preserves_measured_blank_transmission_and_complete_provenance(tmp_path: Path):
    tifffile = pytest.importorskip("tifffile")
    q_grid = NIST_SRM3600_DATA[:20, 0]
    i_ref = NIST_SRM3600_DATA[:20, 1]
    poni = tmp_path / "det.poni"
    poni.write_text("Distance: 1.0\n", encoding="utf-8")
    dark_p = tmp_path / "d.tif"
    bg_p = tmp_path / "b.tif"
    std_p = tmp_path / "s.tif"
    dark = np.full((2, 20), 1.0, dtype=np.float32)
    bg = np.full((2, 20), 11.0, dtype=np.float32)
    std = np.tile((i_ref * 0.1055 / 2.0 + 1.0) * 5.0 + 1.0, (2, 1)).astype(np.float32)
    tifffile.imwrite(dark_p, dark, description="# Exposure_time 1.0 s\n")
    tifffile.imwrite(bg_p, bg, description="# Exposure_time 1.0 s\n# MON = 10\n# ABS = 1.008\n")
    tifffile.imwrite(std_p, std, description="# Exposure_time 1.0 s\n# MON = 10\n# ABS = 0.5\n")

    sess = CalibrationSession(CalibrationProfile(name="prov2d", q_window=(0.008, 0.25), npt=20))
    sess.calibrate_2d(std_p, bg_p, dark_p, poni, integrator=_FakeRadialIntegrator(q_grid))
    ctx = sess.profile.calibration_context
    assert ctx is not None
    assert ctx.background_transmissions == pytest.approx((1.008,))
    assert ctx.integration_method is not None
    assert ctx.integration_engine_version is not None
    assert ctx.provenance_missing_fields() == ()


def test_profile_tamper_fail_closed_validation_and_cache_isolation(tmp_path: Path):
    poni = tmp_path / "geom.poni"
    poni.write_text("Distance: 1.0\n", encoding="utf-8")
    profile = CalibrationProfile(
        name="strict_profile",
        k_factor=2.0,
        poni_path=str(poni),
        poni_sha256=sha256_file(poni),
    )
    payload = profile.to_dict()
    payload["k_factor"] = 999.0
    payload.pop("profile_fingerprint")
    payload.pop("scientific_fingerprint")
    with pytest.raises(ValueError, match="fingerprint"):
        CalibrationProfile.from_dict(payload)

    # Missing poni_path while poni_sha256 is declared must fail verify_files=True
    orphan_hash = CalibrationProfile(name="orphan", poni_sha256="a" * 64)
    orphan_file = orphan_hash.save(tmp_path / "orphan.json")
    with pytest.raises(ValueError, match="poni_sha256"):
        CalibrationProfile.load(orphan_file, verify_files=True)

    # Validation errors must raise ValueError (not AssertionError), reject newlines/bools/stale hashes
    for kw in ({"alpha": None}, {"q_window": None}, {"fluorescence_beta": None}):
        with pytest.raises(ValueError):
            CalibrationProfile(name="x", **kw)
    with pytest.raises(ValueError, match="newline"):
        CalibrationProfile(name="bad\n0.1,999")
    with pytest.raises(ValueError, match="fluorescence method"):
        CalibrationProfile(name="x", fluorescence_method="bogus")
    with pytest.raises(ValueError, match="k_standard_uncertainty"):
        CalibrationProfile(
            name="x",
            k_statistical_standard_uncertainty=0.5,
            k_standard_uncertainty=0.1,
        )
    with pytest.raises(ValueError, match="k_factor"):
        profile.with_calibration(k_factor=True)
    recal = profile.with_calibration(k_factor=3.0, poni_path=str(tmp_path / "other.poni"))
    assert recal.poni_sha256 is None
    assert recal.created_at.endswith("+00:00")

    # CalibrationAssetCache must not suffer id() reuse collisions or header mutation leaks
    frame_file = tmp_path / "f.tif"
    frame_file.write_bytes(b"data")
    cache = CalibrationAssetCache()
    for idx in range(20):
        val = float(idx + 1)
        loaded = cache.get_detector_image(
            frame_file,
            open_image_fn=lambda p, v=val: SimpleNamespace(
                data=np.full((2, 2), v), header={"tag": v}
            ),
        )
        assert loaded.data[0, 0] == pytest.approx(val)

    def stable_opener(_p):
        return SimpleNamespace(data=np.ones((2, 2)), header={"k": "orig"})

    first = cache.get_detector_image(frame_file, open_image_fn=stable_opener)
    first.header["k"] = "mutated"
    second = cache.get_detector_image(frame_file, open_image_fn=stable_opener)
    assert second.header["k"] == "orig"

    # Shared integrator lock across two CalibrationSession instances sharing one cache
    fake_ai = _FakeRadialIntegrator(np.array([0.01, 0.02, 0.03]))
    s_a = CalibrationSession(CalibrationProfile(name="a", k_factor=1.0), cache=cache)
    s_b = CalibrationSession(CalibrationProfile(name="b", k_factor=1.0), cache=cache)
    assert s_a.cache.get_integrator_lock(fake_ai) is s_b.cache.get_integrator_lock(fake_ai)


def test_multiformat_partial_resume_and_header_comment_sanitization(tmp_path: Path):
    inp = tmp_path / "s.csv"
    inp.write_text(
        "# intensity_state: relative\nQ_A^-1,I_rel,Error\n0.01,10,0.1\n0.02,8,0.1\n0.05,5,0.1\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    sess = CalibrationSession(CalibrationProfile(name="resume_p", k_factor=2.0, sample_thickness_cm=0.1))
    r1 = sess.calibrate_1d_batch([inp], out_dir, output_formats=("csv",))
    assert r1.succeeded == 1
    r2 = sess.calibrate_1d_batch(
        [inp],
        out_dir,
        output_formats=("csv", "tsv"),
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
    )
    assert r2.succeeded == 1
    assert r2.failed == 0
    assert Path(r2.items[0].output_paths["csv"]).is_file()
    assert Path(r2.items[0].output_paths["tsv"]).is_file()

    # Multiline provenance values must never inject uncommented CSV data rows
    from saxsabs.core.calibration_engine import _format_1d_table_bytes

    table_text = _format_1d_table_bytes(
        np.array([0.01, 0.02]),
        np.array([1.0, 2.0]),
        np.array([np.nan, np.nan]),
        np.array([0.1, 0.1]),
        delimiter=",",
        provenance={"note": "line1\n0.99,999,0,0"},
    ).decode("utf-8")
    comment_lines = [ln for ln in table_text.splitlines() if not ln.startswith("Q_") and not ln.startswith("0.0")]
    assert all(ln.startswith("# ") for ln in comment_lines)


def test_thickness_mode_beer_lambert_preflight_and_blank_tolerance_forwarding(tmp_path: Path):
    q_grid = np.array([0.01, 0.02, 0.05])
    poni = tmp_path / "p.poni"
    poni.write_text("Distance: 1.0\n", encoding="utf-8")
    dark_p = tmp_path / "dark.tif"
    bg1_p = tmp_path / "bg1.tif"
    bg2_p = tmp_path / "bg2.tif"
    s_p = tmp_path / "sample.tif"
    for p in (dark_p, bg1_p, bg2_p, s_p):
        p.write_bytes(b"stub")

    def make_opener(sample_t: float):
        def _open(path):
            name = Path(path).name
            if name == "dark.tif":
                return SimpleNamespace(data=np.full((2, 3), 1.0), header={"Exposure_time": "1.0 s", "MON": "10"})
            if name == "bg1.tif":
                return SimpleNamespace(data=np.full((2, 3), 11.0), header={"Exposure_time": "1.0 s", "MON": "10", "ABS": "0.96"})
            if name == "bg2.tif":
                return SimpleNamespace(data=np.full((2, 3), 11.0), header={"Exposure_time": "1.0 s", "MON": "10", "ABS": "0.97"})
            return SimpleNamespace(data=np.full((2, 3), 51.0), header={"Exposure_time": "1.0 s", "MON": "10", "ABS": str(sample_t)})
        return _open

    profile = CalibrationProfile(
        name="bl_mode",
        k_factor=2.0,
        thickness_mode="beer_lambert",
        sample_thickness_cm=0.1,
        mu_cm_inv=20.0,
        poni_path=str(poni),
        background_path=str(bg2_p),
        dark_path=str(dark_p),
    )
    sess = CalibrationSession(profile)
    # 1) thickness_mode="beer_lambert" takes precedence over stale sample_thickness_cm
    res = sess.calibrate_2d_batch(
        [s_p],
        tmp_path / "out_bl",
        blank_transmission_tolerance=0.05,
        open_image_fn=make_opener(0.5),
        integrator=_FakeRadialIntegrator(q_grid),
    )
    assert res.succeeded == 1
    assert res.items[0].thickness_cm == pytest.approx(-np.log(0.5) / 20.0)

    # 2) preflight_2d catches ill-conditioned Beer-Lambert override & negative fixed thickness
    fixed_sess = CalibrationSession(
        CalibrationProfile(
            name="fixed_p",
            k_factor=2.0,
            thickness_mode="fixed",
            sample_thickness_cm=0.1,
            poni_path=str(poni),
            background_path=str(bg2_p),
            dark_path=str(dark_p),
        )
    )
    gate_ill, rep_ill = fixed_sess.preflight_2d(
        [s_p], mu_cm_inv=20.0, blank_transmission_tolerance=0.05, open_image_fn=make_opener(0.9995)
    )
    assert gate_ill.level == "BLOCKED"
    assert "ill-conditioned" in str(rep_ill[0]["error"])

    gate_neg, rep_neg = fixed_sess.preflight_2d(
        [s_p], sample_thickness_cm=-5.0, blank_transmission_tolerance=0.05, open_image_fn=make_opener(0.5)
    )
    assert gate_neg.level == "BLOCKED"
    assert "sample_thickness_cm" in str(rep_neg[0]["error"])

    # 3) Multi-reference pairing forwards caller's blank_transmission_tolerance=0.05
    gate_tol, rep_tol = sess.preflight_2d(
        [s_p],
        backgrounds=[bg1_p, bg2_p],
        darks=[dark_p],
        blank_transmission_tolerance=0.05,
        open_image_fn=make_opener(0.5),
    )
    assert gate_tol.level == "READY"
    assert rep_tol[0]["status"] == "ok"


def test_discover_dataset_prunes_ignored_dirs_before_max_files_and_nist_blank_matches_absorbing_alloy(
    tmp_path: Path,
):
    ign = tmp_path / "processed_old"
    ign.mkdir()
    for idx in range(5):
        (ign / f"a{idx}.tif").write_bytes(b"ignored")
    real = tmp_path / "z_real_sample.tif"
    real.write_bytes(b"sample")

    disc = discover_dataset(tmp_path, read_headers=False, max_files=3)
    assert [a.path for a in disc.samples] == [real.resolve()]

    # Absorbing metal alloy (T=0.08) must match same-session NIST blank (T=1.0)
    sample_alloy = {
        "path": "zr_alloy.tif",
        "exp": 10.0,
        "mon": 1000.0,
        "trans": 0.08,
        "shape": (8, 8),
        "group_id": "G1",
    }
    blank_bg = {
        "path": "blank.tif",
        "exp": 12.0,
        "mon": 1150.0,
        "trans": 1.0,
        "shape": (8, 8),
        "group_id": "G1",
    }
    dark = {
        "path": "dark.tif",
        "exp": 10.0,
        "mon": 1000.0,
        "shape": (8, 8),
        "group_id": "G1",
    }
    pairing = pair_sample_references(
        [sample_alloy], [blank_bg], [dark], blank_transmission_tolerance=0.02
    )[0]
    assert pairing.background_path == Path("blank.tif")
    assert pairing.background_score is not None and pairing.background_score < 0.2


def test_resume_skip_fast_path_avoids_reads_and_integration_for_1d_and_2d(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # --- 1) 1D resume-skip avoids read_external_1d_profile; partial multi-format still writes ---
    in1 = tmp_path / "curve_a.csv"
    in2 = tmp_path / "curve_b.csv"
    for p, val in ((in1, 10.0), (in2, 20.0)):
        p.write_text(
            "# intensity_state: relative\n"
            "Q_A^-1,I_rel,Error\n"
            f"0.01,{val},0.1\n"
            f"0.02,{val / 2},0.1\n"
            f"0.05,{val / 4},0.1\n",
            encoding="utf-8",
        )
    out_1d = tmp_path / "out_1d"
    sess_1d = CalibrationSession(
        CalibrationProfile(name="resume_1d", k_factor=2.0, sample_thickness_cm=0.1)
    )
    first_1d = sess_1d.calibrate_1d_batch([in1, in2], out_1d, output_formats=("csv",))
    assert first_1d.succeeded == 2
    csv1_path = Path(first_1d.items[0].output_paths["csv"])
    csv1_bytes_before = csv1_path.read_bytes()

    import saxsabs.core.calibration_engine as engine_mod

    orig_read_1d = engine_mod.read_external_1d_profile
    read_1d_calls: list[Path] = []

    def counting_read_1d(path, *args, **kwargs):
        read_1d_calls.append(Path(path))
        return orig_read_1d(path, *args, **kwargs)

    monkeypatch.setattr(engine_mod, "read_external_1d_profile", counting_read_1d)

    # Full resume-skip: ZERO reads!
    skipped_1d = sess_1d.calibrate_1d_batch(
        [in1, in2],
        out_1d,
        output_formats=("csv",),
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
    )
    assert skipped_1d.skipped == 2
    assert skipped_1d.succeeded == 0
    assert read_1d_calls == []
    assert Path(skipped_1d.items[0].output_paths["csv"]) == csv1_path

    # Partial multi-format resume: csv already exists (kept untouched), tsv is generated!
    partial_1d = sess_1d.calibrate_1d_batch(
        [in1, in2],
        out_1d,
        output_formats=("csv", "tsv"),
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
    )
    assert partial_1d.succeeded == 2
    assert partial_1d.skipped == 0
    assert len(read_1d_calls) == 2
    assert csv1_path.read_bytes() == csv1_bytes_before
    assert Path(partial_1d.items[0].output_paths["tsv"]).is_file()

    # --- 2) 2D resume-skip avoids image reads, mask/flat/integrator loads, and pyFAI integration ---
    q_grid = np.array([0.01, 0.02, 0.05])
    poni = tmp_path / "det.poni"
    poni.write_text("Distance: 1.0\n", encoding="utf-8")
    dark_p = tmp_path / "dark.tif"
    bg_p = tmp_path / "bg.tif"
    s1 = tmp_path / "s1.tif"
    s2 = tmp_path / "s2.tif"
    s3 = tmp_path / "s3.tif"
    for p in (dark_p, bg_p, s1, s2, s3):
        p.write_bytes(b"stub")

    open_calls: list[str] = []

    def counting_opener(path):
        name = Path(path).name
        open_calls.append(name)
        if name == "dark.tif":
            return SimpleNamespace(data=np.full((2, 3), 1.0), header={"Exposure_time": "1.0 s"})
        if name == "bg.tif":
            return SimpleNamespace(
                data=np.full((2, 3), 11.0),
                header={"Exposure_time": "1.0 s", "MON": "10", "ABS": "1.0"},
            )
        return SimpleNamespace(
            data=np.full((2, 3), 51.0),
            header={"Exposure_time": "1.0 s", "MON": "10", "ABS": "0.5"},
        )

    class _CountingIntegrator(_FakeRadialIntegrator):
        def __init__(self, q_arr: np.ndarray) -> None:
            super().__init__(q_arr)
            self.calls = 0

        def integrate1d(self, image: np.ndarray, npt: int, **kwargs):
            self.calls += 1
            return super().integrate1d(image, npt, **kwargs)

    integrator = _CountingIntegrator(q_grid)
    sess_2d = CalibrationSession(
        CalibrationProfile(
            name="resume_2d",
            k_factor=2.0,
            sample_thickness_cm=0.1,
            poni_path=str(poni),
            background_path=str(bg_p),
            dark_path=str(dark_p),
        )
    )
    out_2d = tmp_path / "out_2d"
    run1 = sess_2d.calibrate_2d_batch(
        [s1, s2],
        out_2d,
        output_formats=("csv",),
        open_image_fn=counting_opener,
        integrator=integrator,
    )
    assert run1.succeeded == 2
    assert integrator.calls == 2

    # Full resume-skip on [s1, s2]: ZERO opens and ZERO integrations!
    open_calls.clear()
    integrator.calls = 0
    run_skip = sess_2d.calibrate_2d_batch(
        [s1, s2],
        out_2d,
        output_formats=("csv",),
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
        open_image_fn=counting_opener,
        integrator=integrator,
    )
    assert run_skip.skipped == 2
    assert run_skip.succeeded == 0
    assert open_calls == []
    assert integrator.calls == 0
    assert [it.source_path for it in run_skip.items] == [s1, s2]

    # Mixed batch [s1, s3, s2]: only s3 is opened & integrated; original order preserved!
    open_calls.clear()
    integrator.calls = 0
    run_mixed = sess_2d.calibrate_2d_batch(
        [s1, s3, s2],
        out_2d,
        output_formats=("csv",),
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
        open_image_fn=counting_opener,
        integrator=integrator,
    )
    assert run_mixed.skipped == 2
    assert run_mixed.succeeded == 1
    assert [it.source_path for it in run_mixed.items] == [s1, s3, s2]
    assert [it.status for it in run_mixed.items] == [
        "skipped_existing",
        "success",
        "skipped_existing",
    ]
    assert "s1.tif" not in open_calls
    assert "s2.tif" not in open_calls
    assert open_calls.count("s3.tif") == 1
    assert integrator.calls == 1

    # Partial multi-format 2D->1D resume: csv exists, tsv missing -> writes tsv only
    s1_csv = Path(run1.items[0].output_paths["csv"])
    s1_csv_before = s1_csv.read_bytes()
    open_calls.clear()
    integrator.calls = 0
    run_partial_fmt = sess_2d.calibrate_2d_batch(
        [s1],
        out_2d,
        output_formats=("csv", "tsv"),
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
        open_image_fn=counting_opener,
        integrator=integrator,
    )
    assert run_partial_fmt.succeeded == 1
    assert s1_csv.read_bytes() == s1_csv_before
    assert Path(run_partial_fmt.items[0].output_paths["tsv"]).is_file()
    assert integrator.calls == 1

    # Partial 1D+2D resume (export_1d=True, export_2d=True): when 1D already exists
    # and 2D package does not, skips expensive 1D integration while exporting 2D!
    pytest.importorskip("fabio")
    out_dual = tmp_path / "out_dual"
    (out_dual / "profiles_1d").mkdir(parents=True)
    # Seed 1D output first via export_1d=True, export_2d=True on s1, then delete only 2D package
    dual_seed = sess_2d.calibrate_2d_batch(
        [s1],
        out_dual,
        export_1d=True,
        export_2d=True,
        output_formats=("csv",),
        open_image_fn=counting_opener,
        integrator=integrator,
    )
    assert dual_seed.succeeded == 1
    import shutil

    shutil.rmtree(out_dual / "calibrated_2d")
    integrator.calls = 0
    open_calls.clear()
    dual_resume = sess_2d.calibrate_2d_batch(
        [s1],
        out_dual,
        export_1d=True,
        export_2d=True,
        output_formats=("csv",),
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
        open_image_fn=counting_opener,
        integrator=integrator,
    )
    assert dual_resume.succeeded == 1
    assert integrator.calls == 0  # 1D integration was skipped!
    assert Path(dual_resume.items[0].output_paths["cal2d_edf"]).is_file()
    assert Path(dual_resume.items[0].output_paths["csv"]).is_file()

    # Re-running full 1D+2D now skips EVERYTHING with ZERO opens and ZERO integrations!
    integrator.calls = 0
    open_calls.clear()
    dual_full_skip = sess_2d.calibrate_2d_batch(
        [s1],
        out_dual,
        export_1d=True,
        export_2d=True,
        output_formats=("csv",),
        policy=RunPolicy(resume_enabled=True, overwrite_existing=False),
        open_image_fn=counting_opener,
        integrator=integrator,
    )
    assert dual_full_skip.skipped == 1
    assert dual_full_skip.succeeded == 0
    assert open_calls == []
    assert integrator.calls == 0


def test_atomic_writer_fsyncs_cleans_temp_on_error_and_enforces_no_clobber(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from saxsabs.core._atomic import atomic_write_bytes, atomic_write_json, atomic_write_text

    fsync_calls = {"count": 0}
    real_fsync = os.fsync

    def tracking_fsync(fd: int) -> None:
        fsync_calls["count"] += 1
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", tracking_fsync)

    bin_target = tmp_path / "nested" / "data.bin"
    atomic_write_bytes(bin_target, b"abc", overwrite=True)
    assert bin_target.read_bytes() == b"abc"
    assert fsync_calls["count"] == 1

    txt_target = tmp_path / "nested" / "note.txt"
    atomic_write_text(txt_target, "line1\nline2\n", overwrite=False)
    assert txt_target.read_bytes() == b"line1\nline2\n"
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        atomic_write_text(txt_target, "clobber", overwrite=False)
    assert txt_target.read_bytes() == b"line1\nline2\n"

    json_target = tmp_path / "nested" / "payload.json"
    atomic_write_json(json_target, {"ok": True}, overwrite=True)
    assert json.loads(json_target.read_text(encoding="utf-8")) == {"ok": True}
    assert fsync_calls["count"] == 3

    # Failure during os.replace cleans up temp files and leaves original target intact.
    def boom(_src, _dst):
        raise OSError("disk failure")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk failure"):
        atomic_write_bytes(bin_target, b"corrupt", overwrite=True)
    assert bin_target.read_bytes() == b"abc"
    assert not list((tmp_path / "nested").glob(".*.tmp"))
