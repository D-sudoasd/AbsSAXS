from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from saxsabs.workflows import bl19b2_integrate1d as integration


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_integration_refuses_interrupted_2d_package(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    (package / ".saxsabs-incomplete").write_text("interrupted 2D\n", encoding="utf-8")
    with pytest.raises(ValueError, match="resume the 2D workflow first"):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    assert not (package / "integration").exists()


def test_preview_repair_does_not_invalidate_scientific_resume_signature():
    metadata = {"outputs": {"edf_sha256": "detector bytes"}, "uncertainty": "partial"}
    expected = integration._metadata_scientific_sha256(metadata)
    metadata["outputs"]["preview_sha256"] = "new display bytes"
    assert integration._metadata_scientific_sha256(metadata) == expected
    metadata["outputs"]["edf_sha256"] = "different detector bytes"
    assert integration._metadata_scientific_sha256(metadata) != expected


def test_integration_recovers_interrupted_bootstrap_and_profile_write(tmp_path, monkeypatch):
    package, _manifest = _build_package(tmp_path)
    ai = SimpleNamespace(integrate1d=lambda image, npt, **kwargs: SimpleNamespace(
        radial=np.linspace(0.001, 1.0, npt), intensity=np.linspace(2.0, 3.0, npt)
    ))
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: ai)
    monkeypatch.setattr(integration, "_load_validate_edf", lambda *args: np.ones((2, 2)))
    out = package / "integration"
    bootstrap = out / "config" / ".run_signature.json.tmp"
    bootstrap.parent.mkdir(parents=True)
    bootstrap.write_bytes(b"interrupted private write")
    first = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    assert first["processed"] == 1
    profile = next((out / "profiles").rglob("*.csv"))
    temporary = profile.with_name(f".{profile.name}.tmp")
    temporary.write_bytes(b"stale write")
    second = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    assert second["skipped"] == 1
    assert not temporary.exists()
    assert not (out / ".saxsabs-incomplete").exists()


def _build_package(
    tmp_path: Path,
    *,
    correct_solid_angle: bool = True,
    polarization_factor: float | None = None,
    signed_contract: bool = False,
) -> tuple[Path, Path]:
    package = tmp_path / "package"
    rel = Path("problem") / "sample_00001.tif"
    edf = package / "images_edf" / rel.parent / "sample_00001_abs2d_cm-1.edf"
    metadata = package / "metadata" / rel.parent / "sample_00001_abs2d.json"
    mask = package / "masks" / "bl19b2_mask.npy"
    poni = package / "config" / "geometry" / "geometry.poni"
    manifest = package / "manifests" / "processing_manifest.csv"
    for path in (edf, metadata, mask, poni, manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
    edf.write_bytes(b"stable synthetic EDF")
    np.save(mask, np.zeros((2, 2), dtype=np.uint8))
    poni.write_text("synthetic poni\n", encoding="utf-8")
    processing_payload = {"safe_poni_checksum_sha256": _sha(poni)}
    if signed_contract:
        processing_payload.update(
            {
                "correct_solid_angle_for_k": correct_solid_angle,
                "polarization_factor": polarization_factor,
            }
        )
    processing_signature = integration._processing_signature_digest(processing_payload)
    metadata.write_text(
        json.dumps(
            {
                "schema": "saxsabs.bl19b2_abs2d.v4",
                "processing_signature": processing_signature,
                "processing_signature_payload": processing_payload,
                "frame_signature": "2d-frame-signature",
                "intensity_unit": "cm^-1",
                "outputs": {"edf": str(edf), "edf_sha256": _sha(edf)},
                "output_image": {"sha256": "validated-by-test-double"},
                "mask": {
                    "npy": str(mask),
                    "checksum_sha256": integration._mask_checksum(
                        np.load(mask, allow_pickle=False)
                    ),
                },
                "geometry": {"poni": str(poni)},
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
                    "correctSolidAngle": correct_solid_angle,
                    "polarization_factor": polarization_factor,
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
        ),
        encoding="utf-8",
    )
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["relative_path", "status", "edf", "metadata", "processing_signature"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "relative_path": rel,
                "status": "processed",
                "edf": edf,
                "metadata": metadata,
                "processing_signature": processing_signature,
            }
        )
    return package, manifest


def test_masked_bins_survive_fluorescence_summary_and_resume(tmp_path, monkeypatch):
    package, _ = _build_package(tmp_path)

    class Integrator:
        def integrate1d(self, image, npt, **kwargs):
            counts = np.ones(npt)
            counts[:2] = [0, 0.125]
            data = np.full(npt, 4.0)
            data[:2] = 0.0
            return SimpleNamespace(radial=np.linspace(0.001, 1.0, npt), intensity=data,
                                   count=counts, sum_normalization=counts * 2)

    monkeypatch.setattr(integration, "_load_integrator", lambda _: Integrator())
    monkeypatch.setattr(integration, "_load_validate_edf", lambda *_: np.ones((2, 2)))
    config = integration.Integrate1DConfig(
        package, compute="cpu", fluorescence_method="constant", fluorescence_f0=1.5,
    )
    assert integration.run_bl19b2_integrate1d(config)["processed"] == 1
    out = config.output_root()
    profile = next((out / "profiles").rglob("*.csv"))
    table = np.loadtxt(profile, delimiter=",", skiprows=1)
    assert table.shape == (5500, 2)
    assert np.isnan(table[0, 1])
    np.testing.assert_array_equal(table[1:3, 1], [-1.5, 2.5])
    mean = np.loadtxt(next(out.rglob("mean_profile.csv")), delimiter=",", skiprows=1)
    assert np.isnan(mean[0, 1]) and np.isnan(mean[:, 2]).all()
    np.testing.assert_array_equal(mean[:3, 3], [0, 1, 1])
    sidecar = next((out / "metadata").rglob("*.json"))
    doc = json.loads(sidecar.read_text(encoding="utf-8"))
    assert doc["empty_bins_0based"] == [0]
    assert integration.run_bl19b2_integrate1d(config)["skipped"] == 1
    doc["empty_bins_0based"] = [1]
    sidecar.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="support mismatch"):
        integration.run_bl19b2_integrate1d(config)


def test_per_bin_sample_deviation_ignores_only_missing_values():
    data = np.array([[np.nan, 0.0, 4.0], [np.nan, np.nan, 2.0], [np.nan, np.nan, np.nan]])
    mean, std, counts = integration._profile_statistics(data)
    np.testing.assert_array_equal(counts, [0, 1, 2])
    np.testing.assert_array_equal(mean, [np.nan, 0, 3])
    np.testing.assert_allclose(std, [np.nan, np.nan, np.sqrt(2)])


@pytest.mark.parametrize("count", [[0, 0], [1], [-1, 1], [1, np.nan], [1, np.inf]])
def test_unusable_support_is_rejected(count):
    with pytest.raises(ValueError, match="pyFAI"):
        integration._supported_bins(SimpleNamespace(count=count), 2, require_support=True)


def test_contradictory_support_and_unproven_legacy_data_are_rejected():
    with pytest.raises(ValueError, match="inconsistent"):
        integration._supported_bins(
            SimpleNamespace(count=[0, 1], sum_normalization=[1, 1]), 2, require_support=True,
        )
    with pytest.raises(ValueError, match="legacy"):
        integration._supported_bins(([1, 2], [0, 1]), 2, require_support=True)


def test_old_signature_does_not_authorize_unsupported_zeros(tmp_path, monkeypatch):
    package, _ = _build_package(tmp_path)
    counts = np.ones(5500)
    ai = SimpleNamespace(integrate1d=lambda image, npt, **kwargs: SimpleNamespace(
        radial=np.linspace(0.001, 1., npt), intensity=np.zeros(npt), count=counts,
    ))
    monkeypatch.setattr(integration, "_load_integrator", lambda _: ai)
    monkeypatch.setattr(integration, "_load_validate_edf", lambda *_: np.ones((2, 2)))
    config = integration.Integrate1DConfig(package, compute="cpu")
    integration.run_bl19b2_integrate1d(config)
    out = config.output_root()
    sig = out / "config" / "run_signature.json"
    old = json.loads(sig.read_text(encoding="utf-8"))
    assert old["payload"].pop("empty_bin_policy") == "nan_from_pyfai_support_v1"
    old["run_signature"] = integration._canonical_hash(old["payload"])
    sig.write_bytes(integration._json_bytes(old))
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    counts[87] = 0
    with pytest.raises(ValueError, match="unsupported bins"):
        integration.run_bl19b2_integrate1d(config)
    assert before == {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}


def test_integration_applies_only_deferred_mask_and_solid_angle_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(tmp_path)
    calls: list[dict[str, object]] = []

    class FakeIntegrator:
        def integrate1d(self, image, npt, **kwargs):
            calls.append({"image": np.asarray(image), "npt": npt, **kwargs})
            return SimpleNamespace(
                radial=np.linspace(0.001, 1.0, npt),
                intensity=np.linspace(2.0, 3.0, npt),
            )

    monkeypatch.setattr(integration, "_load_integrator", lambda _path: FakeIntegrator())
    monkeypatch.setattr(
        integration,
        "_load_validate_edf",
        lambda _item, _metadata, _mask: np.arange(4, dtype=np.float32).reshape(2, 2),
    )
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")

    first = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    assert first["processed"] == 1
    assert first["skipped"] == 0
    assert calls[0]["npt"] == 5500
    assert calls[0]["unit"] == "q_A^-1"
    assert calls[0]["method"] == "csr"
    assert calls[0]["correctSolidAngle"] is True
    assert calls[0]["polarization_factor"] is None
    assert calls[0]["dark"] is None
    assert calls[0]["flat"] is None
    assert calls[0]["normalization_factor"] == 1.0

    profile = package / "integration" / "profiles" / "problem" / "sample_00001_abs1d_cm-1.csv"
    assert profile.read_text(encoding="utf-8").splitlines()[0] == "q_A^-1,I_abs_cm^-1"
    assert (package / "integration" / "matrices" / "problem" / "profiles_matrix.csv").is_file()
    assert (package / "integration" / "matrices" / "problem" / "mean_profile.csv").is_file()
    assert (package / "integration" / "manifests" / "checksums.sha256.csv").is_file()

    second = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    assert second["processed"] == 0
    assert second["skipped"] == 1
    assert len(calls) == 1


def test_integration_honors_signed_2d_solid_angle_and_polarization_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(
        tmp_path,
        correct_solid_angle=False,
        polarization_factor=0.95,
        signed_contract=True,
    )
    calls: list[dict[str, object]] = []

    class FakeIntegrator:
        def integrate1d(self, image, npt, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                radial=np.linspace(0.001, 1.0, npt),
                intensity=np.linspace(2.0, 3.0, npt),
            )

    monkeypatch.setattr(integration, "_load_integrator", lambda _path: FakeIntegrator())
    monkeypatch.setattr(
        integration,
        "_load_validate_edf",
        lambda _item, _metadata, _mask: np.zeros((2, 2), dtype=np.float32),
    )
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")

    result = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))

    assert result["processed"] == 1
    assert calls[0]["correctSolidAngle"] is False
    assert calls[0]["polarization_factor"] == pytest.approx(0.95)
    signature = json.loads(
        (package / "integration" / "config" / "run_signature.json").read_text(
            encoding="utf-8"
        )
    )
    assert signature["payload"]["correctSolidAngle"] is False
    assert signature["payload"]["polarization_factor"] == pytest.approx(0.95)
    readme = (package / "integration" / "README.md").read_text(encoding="utf-8")
    assert "correctSolidAngle=False" in readme
    assert "polarization_factor=0.95" in readme


def test_integration_relocates_package_with_relative_2d_manifest_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, manifest = _build_package(tmp_path, signed_contract=True)
    metadata_path = next((package / "metadata").rglob("*.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["outputs"]["edf"] = "images_edf/problem/sample_00001_abs2d_cm-1.edf"
    metadata["mask"]["npy"] = "masks/bl19b2_mask.npy"
    metadata["geometry"]["poni"] = "config/geometry/geometry.poni"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["edf"] = "images_edf/problem/sample_00001_abs2d_cm-1.edf"
    rows[0]["metadata"] = "metadata/problem/sample_00001_abs2d.json"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    moved = tmp_path / "moved-package"
    shutil.copytree(package, moved)

    class FakeIntegrator:
        def integrate1d(self, image, npt, **kwargs):
            return SimpleNamespace(
                radial=np.linspace(0.001, 1.0, npt),
                intensity=np.linspace(2.0, 3.0, npt),
            )

    monkeypatch.setattr(integration, "_load_integrator", lambda _path: FakeIntegrator())
    monkeypatch.setattr(
        integration,
        "_load_validate_edf",
        lambda _item, _metadata, _mask: np.zeros((2, 2), dtype=np.float32),
    )
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")

    result = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(moved))

    assert result["processed"] == 1
    assert (moved / "integration" / "profiles" / "problem").is_dir()


def test_integration_optional_constant_fluorescence_changes_1d_and_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(tmp_path)

    class FakeIntegrator:
        def integrate1d(self, _image, npt, **_kwargs):
            return SimpleNamespace(
                radial=np.linspace(0.001, 1.0, npt),
                intensity=np.full(npt, 4.0),
            )

    monkeypatch.setattr(integration, "_load_integrator", lambda _path: FakeIntegrator())
    monkeypatch.setattr(
        integration,
        "_load_validate_edf",
        lambda _item, _metadata, _mask: np.arange(4, dtype=np.float32).reshape(2, 2),
    )
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")

    result = integration.run_bl19b2_integrate1d(
        integration.Integrate1DConfig(
            package,
            fluorescence_method="constant",
            fluorescence_f0=1.5,
            fluorescence_f0_uncertainty=0.0,
            fluorescence_beta_uncertainty=0.0,
        )
    )
    assert result["processed"] == 1
    profile = package / "integration" / "profiles" / "problem" / "sample_00001_abs1d_cm-1.csv"
    rows = [line.split(",") for line in profile.read_text(encoding="utf-8").splitlines()[1:]]
    intensities = [float(row[1]) for row in rows]
    assert intensities[0] == pytest.approx(2.5)
    sidecar = json.loads(
        (
            package
            / "integration"
            / "metadata"
            / "problem"
            / "sample_00001_abs1d.json"
        ).read_text(encoding="utf-8")
    )
    assert sidecar["fluorescence"]["method"] == "constant"
    assert sidecar["fluorescence"]["f0"] == pytest.approx(1.5)
    signature = json.loads(
        (package / "integration" / "config" / "run_signature.json").read_text(encoding="utf-8")
    )
    assert signature["payload"]["fluorescence_method"] == "constant"
    assert signature["payload"]["fluorescence_f0"] == pytest.approx(1.5)


def test_resume_uses_canonical_selection_and_scientific_metadata_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, manifest = _build_package(tmp_path)
    original_manifest = manifest.read_bytes()
    calls = 0

    class FakeIntegrator:
        def integrate1d(self, _image, npt, **_kwargs):
            nonlocal calls
            calls += 1
            return SimpleNamespace(
                radial=np.linspace(0.001, 1.0, npt),
                intensity=np.linspace(2.0, 3.0, npt),
            )

    monkeypatch.setattr(integration, "_load_integrator", lambda _path: FakeIntegrator())
    monkeypatch.setattr(
        integration,
        "_load_validate_edf",
        lambda _item, _metadata, _mask: np.ones((2, 2), dtype=np.float32),
    )
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")

    first = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    selection_snapshot = (
        package / "integration" / "manifests" / "input_2d_selection.json"
    ).read_bytes()

    with manifest.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["status"] = "skipped_existing"
    rows[0]["resume_note"] = "status and non-scientific columns may drift"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*rows[0]])
        writer.writeheader()
        writer.writerows(rows)

    metadata_path = next((package / "metadata").rglob("*.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["last_resume_validation"] = {
        "validated_at_utc": "2026-07-13T01:02:03+00:00",
        "status": "success_existing",
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    resumed = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))

    assert resumed["processed"] == 0
    assert resumed["skipped"] == 1
    assert resumed["run_signature"] == first["run_signature"]
    assert calls == 1
    assert (
        package
        / "integration"
        / "manifests"
        / "input_2d_processing_manifest.csv"
    ).read_bytes() == original_manifest
    assert (
        package / "integration" / "manifests" / "input_2d_selection.json"
    ).read_bytes() == selection_snapshot


def test_resume_rejects_any_other_2d_metadata_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(tmp_path)

    class FakeIntegrator:
        def integrate1d(self, _image, npt, **_kwargs):
            return SimpleNamespace(
                radial=np.linspace(0.001, 1.0, npt),
                intensity=np.linspace(2.0, 3.0, npt),
            )

    monkeypatch.setattr(integration, "_load_integrator", lambda _path: FakeIntegrator())
    monkeypatch.setattr(
        integration,
        "_load_validate_edf",
        lambda _item, _metadata, _mask: np.ones((2, 2), dtype=np.float32),
    )
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")
    integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))

    metadata_path = next((package / "metadata").rglob("*.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["scientific_tamper"] = "must change the canonical selection"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="existing integration artifact differs"):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))


@pytest.mark.parametrize("field", ["relative_path", "processing_signature"])
def test_manifest_scientific_selection_changes_fail_closed(
    tmp_path: Path, field: str
):
    package, manifest = _build_package(tmp_path)
    with manifest.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows[0][field] = "other/sample_00001.tif" if field == "relative_path" else "tampered"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*rows[0]])
        writer.writeheader()
        writer.writerows(rows)

    error = "outputs do not match relative_path" if field == "relative_path" else "signature mismatch"
    with pytest.raises(ValueError, match=error):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))


def test_resume_recovers_matching_profile_without_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(tmp_path)
    calls = 0

    class FakeIntegrator:
        def integrate1d(self, _image, npt, **_kwargs):
            nonlocal calls
            calls += 1
            return SimpleNamespace(
                radial=np.linspace(0.001, 1.0, npt),
                intensity=np.linspace(2.0, 3.0, npt),
            )

    monkeypatch.setattr(integration, "_load_integrator", lambda _path: FakeIntegrator())
    monkeypatch.setattr(
        integration,
        "_load_validate_edf",
        lambda _item, _metadata, _mask: np.ones((2, 2), dtype=np.float32),
    )
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")
    integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    sidecar = (
        package
        / "integration"
        / "metadata"
        / "problem"
        / "sample_00001_abs1d.json"
    )
    sidecar.unlink()

    resumed = integration.run_bl19b2_integrate1d(
        integration.Integrate1DConfig(package)
    )

    assert resumed["processed"] == 1
    assert resumed["skipped"] == 0
    assert calls == 2
    assert sidecar.is_file()


def test_resume_rejects_mismatched_profile_without_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(tmp_path)

    class FakeIntegrator:
        def integrate1d(self, _image, npt, **_kwargs):
            return SimpleNamespace(
                radial=np.linspace(0.001, 1.0, npt),
                intensity=np.linspace(2.0, 3.0, npt),
            )

    monkeypatch.setattr(integration, "_load_integrator", lambda _path: FakeIntegrator())
    monkeypatch.setattr(
        integration,
        "_load_validate_edf",
        lambda _item, _metadata, _mask: np.ones((2, 2), dtype=np.float32),
    )
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")
    integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    profile = (
        package
        / "integration"
        / "profiles"
        / "problem"
        / "sample_00001_abs1d_cm-1.csv"
    )
    sidecar = (
        package
        / "integration"
        / "metadata"
        / "problem"
        / "sample_00001_abs1d.json"
    )
    sidecar.unlink()
    profile.write_bytes(profile.read_bytes() + b"0,0\n")

    with pytest.raises(ValueError, match="existing integration artifact differs"):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    assert not sidecar.exists()


def test_manifest_rejects_traversal_before_reading_outputs(tmp_path: Path):
    package, manifest = _build_package(tmp_path)
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames
    assert rows and fieldnames is not None
    rows[0]["relative_path"] = "../sample_00001.tif"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="unsafe relative_path"):
        integration._read_manifest(integration.Integrate1DConfig(package))


@pytest.mark.parametrize(
    ("artifact", "error_match"),
    [
        ("mask", "mask array checksum mismatch"),
        ("poni", "PONI checksum mismatch"),
    ],
)
def test_integration_rejects_replaced_mask_or_poni(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
    error_match: str,
):
    package, _manifest = _build_package(tmp_path)
    if artifact == "mask":
        np.save(
            package / "masks" / "bl19b2_mask.npy",
            np.ones((2, 2), dtype=np.uint8),
        )
    else:
        (package / "config" / "geometry" / "geometry.poni").write_text(
            "replacement poni\n", encoding="utf-8"
        )
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: object())

    with pytest.raises(ValueError, match=error_match):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))


@pytest.mark.parametrize(
    ("field", "value", "error_match"),
    [
        ("correctSolidAngle", False, "correctSolidAngle must be true"),
        ("polarization_factor", 0.95, "polarization_factor must be null"),
        ("dark", "dark.edf", "dark must be null"),
        ("flat", "flat.edf", "flat must be null"),
        ("normalization_factor", 2.0, "normalization must be 1"),
    ],
)
def test_integration_rejects_tampered_reintegration_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    error_match: str,
):
    package, _manifest = _build_package(tmp_path)
    metadata_path = next((package / "metadata").rglob("*.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["recommended_reintegration"][field] = value
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: object())

    with pytest.raises(ValueError, match=error_match):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))


def test_signed_null_polarization_cannot_override_recommended_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(
        tmp_path,
        correct_solid_angle=True,
        polarization_factor=0.95,
        signed_contract=True,
    )
    metadata_path = next((package / "metadata").rglob("*.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["recommended_reintegration"]["polarization_factor"] = None
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: object())

    with pytest.raises(ValueError, match="match signed package settings"):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))


@pytest.mark.parametrize(
    "field",
    ["recommended_reintegration", "processing_signature_payload"],
)
def test_reintegration_polarization_contract_rejects_wrong_types(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
):
    package, manifest = _build_package(
        tmp_path,
        correct_solid_angle=True,
        polarization_factor=0.95,
        signed_contract=True,
    )
    metadata_path = next((package / "metadata").rglob("*.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[field]["polarization_factor"] = "0.95"
    if field != "recommended_reintegration":
        signature = integration._processing_signature_digest(
            metadata["processing_signature_payload"]
        )
        metadata["processing_signature"] = signature
        with manifest.open("r", newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            fieldnames = reader.fieldnames
        assert fieldnames is not None
        rows[0]["processing_signature"] = signature
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(rows)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: object())

    with pytest.raises(ValueError, match="numeric or null"):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))


@pytest.mark.parametrize(
    ("field", "error_match"),
    [
        ("mask_checksum", "mask array checksum mismatch"),
        ("poni_pointer", "PONI pointer mismatch"),
        ("poni_checksum", "payload digest mismatch"),
    ],
)
def test_integration_rejects_tampered_2d_input_binding_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    error_match: str,
):
    package, _manifest = _build_package(tmp_path)
    metadata_path = next((package / "metadata").rglob("*.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if field == "mask_checksum":
        metadata["mask"]["checksum_sha256"] = "tampered"
    elif field == "poni_pointer":
        metadata["geometry"]["poni"] = str(package / "other.poni")
    else:
        metadata["processing_signature_payload"][
            "safe_poni_checksum_sha256"
        ] = "tampered"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: object())

    with pytest.raises(ValueError, match=error_match):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))


def test_manifest_rejects_unlisted_recursive_edf(tmp_path: Path):
    package, _manifest = _build_package(tmp_path)
    extra = package / "images_edf" / "problem" / "nested" / "unlisted_abs2d_cm-1.edf"
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"unlisted")
    with pytest.raises(ValueError, match="manifest/EDF tree mismatch"):
        integration._read_manifest(integration.Integrate1DConfig(package))


def test_resume_rejects_tampered_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    package, _manifest = _build_package(tmp_path)

    class FakeIntegrator:
        def integrate1d(self, _image, npt, **_kwargs):
            return SimpleNamespace(
                radial=np.linspace(0.001, 1.0, npt), intensity=np.ones(npt)
            )

    monkeypatch.setattr(integration, "_load_integrator", lambda _path: FakeIntegrator())
    monkeypatch.setattr(
        integration,
        "_load_validate_edf",
        lambda _item, _metadata, _mask: np.ones((2, 2), dtype=np.float32),
    )
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")
    integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    profile = package / "integration" / "profiles" / "problem" / "sample_00001_abs1d_cm-1.csv"
    profile.write_text(profile.read_text(encoding="utf-8") + "0,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="profile checksum mismatch"):
        integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))


def test_integration_recovers_from_crash_between_signature_and_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(tmp_path)
    ai = SimpleNamespace(
        integrate1d=lambda image, npt, **kwargs: SimpleNamespace(
            radial=np.linspace(0.001, 1.0, npt), intensity=np.linspace(2.0, 3.0, npt)
        )
    )
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: ai)
    monkeypatch.setattr(integration, "_load_validate_edf", lambda *args: np.ones((2, 2)))
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")

    # Run once to capture the valid run_signature.json, then simulate crash right after writing it.
    integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    out = package / "integration"
    sig_bytes = (out / "config" / "run_signature.json").read_bytes()
    shutil.rmtree(out)
    (out / "config").mkdir(parents=True)
    (out / ".saxsabs-incomplete").write_text("1D publication in progress\n", encoding="utf-8")
    (out / "config" / "run_signature.json").write_bytes(sig_bytes)

    resumed = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package, resume=True))
    assert resumed["processed"] == 1
    assert not (out / ".saxsabs-incomplete").exists()


def test_integration_discards_stale_finalization_temps_before_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(tmp_path)
    ai = SimpleNamespace(
        integrate1d=lambda image, npt, **kwargs: SimpleNamespace(
            radial=np.linspace(0.001, 1.0, npt), intensity=np.ones(npt)
        )
    )
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: ai)
    monkeypatch.setattr(integration, "_load_validate_edf", lambda *args: np.ones((2, 2)))
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")

    integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    out = package / "integration"
    (out / "manifests" / "checksums.sha256.csv").unlink()
    (out / "config" / "completion.json").unlink()
    stale_cs = out / "manifests" / ".checksums.sha256.csv.tmp"
    stale_comp = out / "config" / ".completion.json.tmp"
    stale_cs.write_bytes(b"interrupted checksums")
    stale_comp.write_bytes(b"interrupted completion")

    integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    cs_text = (out / "manifests" / "checksums.sha256.csv").read_text(encoding="utf-8")
    assert ".tmp" not in cs_text
    assert not stale_cs.exists()
    assert not stale_comp.exists()

    # Subsequent resume must succeed without checksum drift.
    resumed = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    assert resumed["skipped"] == 1


def test_integration_relocated_output_resumes_and_reports_nan_std_for_single_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, manifest = _build_package(tmp_path, signed_contract=True)
    metadata_path = next((package / "metadata").rglob("*.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["outputs"]["edf"] = "images_edf/problem/sample_00001_abs2d_cm-1.edf"
    metadata["mask"]["npy"] = "masks/bl19b2_mask.npy"
    metadata["geometry"]["poni"] = "config/geometry/geometry.poni"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["edf"] = "images_edf/problem/sample_00001_abs2d_cm-1.edf"
    rows[0]["metadata"] = "metadata/problem/sample_00001_abs2d.json"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ai = SimpleNamespace(
        integrate1d=lambda image, npt, **kwargs: SimpleNamespace(
            radial=np.linspace(0.001, 1.0, npt), intensity=np.full(npt, 5.0)
        )
    )
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: ai)
    monkeypatch.setattr(integration, "_load_validate_edf", lambda *args: np.ones((2, 2)))
    monkeypatch.setattr(integration, "_version", lambda _name: "test-pyfai")

    integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(package))
    mean_rows = list(
        csv.DictReader(
            (package / "integration" / "matrices" / "problem" / "mean_profile.csv").open(
                encoding="utf-8", newline=""
            )
        )
    )
    assert np.isnan(float(mean_rows[0]["I_abs_std_cm^-1"]))

    moved = tmp_path / "relocated-package"
    shutil.copytree(package, moved)
    resumed = integration.run_bl19b2_integrate1d(integration.Integrate1DConfig(moved))
    assert resumed["skipped"] == 1
    assert resumed["processed"] == 0


def test_integration_rejects_explicit_config_conflicting_with_2d_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package, _manifest = _build_package(tmp_path)
    monkeypatch.setattr(integration, "_load_integrator", lambda _path: object())
    with pytest.raises(ValueError, match="correct_solid_angle conflicts"):
        integration.run_bl19b2_integrate1d(
            integration.Integrate1DConfig(package, correct_solid_angle=False)
        )
    with pytest.raises(ValueError, match="polarization_factor conflicts"):
        integration.run_bl19b2_integrate1d(
            integration.Integrate1DConfig(package, polarization_factor=0.5)
        )
