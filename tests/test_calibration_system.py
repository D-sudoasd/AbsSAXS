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
