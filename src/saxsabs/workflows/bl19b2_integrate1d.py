"""Fail-closed 1D integration of BL19B2 absolute-corrected 2D packages.

The input EDF pixels are already in ``cm^-1``.  This workflow applies only the
deferred detector mask and solid-angle correction during azimuthal integration;
it deliberately does not repeat dark, background, monitor, transmission,
thickness, or absolute-scale corrections.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from saxsabs.core.compute import (
    ComputePolicy,
    PyFAIMethodResolution,
    blas_thread_guard,
    integrate1d_with_policy,
    resolve_compute_policy,
    resolve_workers,
    summarize_batch_compute,
)
from saxsabs.io.detector_images import load_detector_image, load_detector_pixels
from saxsabs.workflows._bl19b2.common import (
    _array_sha256,
    _canonical_hash,
    _discard_interrupted_write,
    _file_sha256,
    _json_bytes,
    _mask_checksum,
    _package_version as _version,
    _processing_signature_digest,
    _sha256_bytes,
    _write_new_or_verify,
    natural_key as _natural_key,
)
from saxsabs.workflows._output_lock import output_lock


SCHEMA_VERSION = "saxsabs.bl19b2_integrate1d.v1"
SUCCESS_STATUSES = frozenset({"success", "processed", "skipped_existing", "success_existing"})
NON_SUCCESS_STATUSES = frozenset({"failed"})
DO_NOT_REPEAT = frozenset({"dark", "background", "transmission", "monitor", "thickness", "K"})


@dataclass(frozen=True)
class Integrate1DConfig:
    """Configuration for one independent BL19B2 2D output package."""

    package_root: Path
    processing_manifest: Path | None = None
    poni_path: Path | None = None
    mask_path: Path | None = None
    npt: int = 5500
    unit: str = "q_A^-1"
    method: str = "csr"
    correct_solid_angle: bool | None = None
    polarization_factor: float | None = None
    resume: bool = True
    fluorescence_method: str | None = None
    fluorescence_f0: float | None = None
    fluorescence_f0_uncertainty: float | None = None
    fluorescence_beta: float = 1.0
    fluorescence_beta_uncertainty: float | None = None
    fluorescence_qmin: float | None = None
    fluorescence_qmax: float | None = None
    compute: str = "auto"
    gpu_device: str = "auto"
    workers: int | str = "auto"

    def output_root(self) -> Path:
        return Path(self.package_root) / "integration"


@dataclass(frozen=True)
class _InputRow:
    relative_path: Path
    edf: Path
    metadata: Path
    processing_signature: str


def _metadata_scientific_sha256(metadata: dict[str, Any]) -> str:
    scientific = dict(metadata)
    scientific.pop("last_resume_validation", None)
    # Repairing a display-only preview cannot invalidate an already verified
    # absolute 1D profile. Keep all detector and scientific metadata bound.
    if isinstance(scientific.get("outputs"), dict):
        outputs = dict(scientific["outputs"])
        outputs.pop("preview_sha256", None)
        scientific["outputs"] = outputs
    return _canonical_hash(scientific)


def _package_file(path: Path, root: Path, label: str) -> Path:
    root_resolved = root.resolve(strict=True)
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{label} must stay inside package_root: {path}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} is not a regular file: {path}")
    return resolved


def _relative_input_path(value: str) -> Path:
    text = value.strip().replace("\\", "/")
    pure = PurePosixPath(text)
    if (
        not text
        or pure.is_absolute()
        or re.match(r"^[A-Za-z]:", text)
        or any(part in {"", ".", ".."} for part in pure.parts)
    ):
        raise ValueError(f"unsafe relative_path in 2D manifest: {value!r}")
    return Path(*pure.parts)


def _resolve_manifest_output(
    row: dict[str, str],
    names: tuple[str, ...],
    label: str,
    *,
    package_root: Path | None = None,
) -> Path:
    values = [row.get(name, "").strip() for name in names if row.get(name, "").strip()]
    if not values:
        raise ValueError(f"successful 2D manifest row is missing {label}")
    resolved = [
        (
            Path(value)
            if Path(value).is_absolute() or package_root is None
            else package_root / Path(value)
        ).resolve(strict=True)
        for value in values
    ]
    if any(path != resolved[0] for path in resolved[1:]):
        raise ValueError(f"conflicting {label} columns in 2D manifest")
    return resolved[0]


def _find_single(root: Path, pattern: str, label: str) -> Path:
    matches = sorted(path for path in root.glob(pattern) if path.is_file())
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {label}, found {len(matches)} under {root}")
    return matches[0]


def _read_manifest(config: Integrate1DConfig) -> tuple[Path, bytes, list[_InputRow]]:
    package = Path(config.package_root).resolve(strict=True)
    manifest = _package_file(
        Path(config.processing_manifest or package / "manifests" / "processing_manifest.csv"),
        package,
        "processing_manifest",
    )
    raw = manifest.read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if not rows:
        raise ValueError("2D processing manifest is empty")
    required = {"relative_path", "status", "processing_signature"}
    if not required.issubset(rows[0]):
        raise ValueError(f"2D processing manifest is missing columns: {sorted(required - rows[0].keys())}")

    selected: list[_InputRow] = []
    seen_rel: set[str] = set()
    seen_edf: set[Path] = set()
    image_root = (package / "images_edf").resolve(strict=True)
    metadata_root = (package / "metadata").resolve(strict=True)
    for row in rows:
        status = row.get("status", "").strip().lower()
        if status in NON_SUCCESS_STATUSES:
            continue
        if status not in SUCCESS_STATUSES:
            raise ValueError(f"unknown 2D manifest status {status!r}; refusing to omit it")
        rel = _relative_input_path(row.get("relative_path", ""))
        rel_key = rel.as_posix().casefold()
        if rel_key in seen_rel:
            raise ValueError(f"duplicate relative_path in 2D manifest: {rel}")
        seen_rel.add(rel_key)
        edf = _resolve_manifest_output(
            row,
            ("edf", "output_edf"),
            "EDF path",
            package_root=package,
        )
        metadata = _resolve_manifest_output(
            row,
            ("metadata", "output_metadata"),
            "metadata path",
            package_root=package,
        )
        expected_edf = (image_root / rel.parent / f"{rel.stem}_abs2d_cm-1.edf").resolve()
        expected_meta = (metadata_root / rel.parent / f"{rel.stem}_abs2d.json").resolve()
        if edf != expected_edf or metadata != expected_meta:
            raise ValueError(f"2D outputs do not match relative_path mapping for {rel}")
        _package_file(edf, image_root, "EDF")
        _package_file(metadata, metadata_root, "metadata")
        if edf in seen_edf:
            raise ValueError(f"duplicate EDF in 2D manifest: {edf}")
        seen_edf.add(edf)
        signature = row.get("processing_signature", "").strip()
        if not signature:
            raise ValueError(f"missing 2D processing_signature for {rel}")
        selected.append(_InputRow(rel, edf, metadata, signature))

    if not selected:
        raise ValueError("2D manifest contains no successful EDF rows")
    discovered = {path.resolve() for path in image_root.rglob("*.edf") if path.is_file()}
    if discovered != seen_edf:
        missing = sorted(str(path) for path in discovered - seen_edf)
        extra = sorted(str(path) for path in seen_edf - discovered)
        raise ValueError(f"2D manifest/EDF tree mismatch; unlisted={missing}, missing={extra}")
    selected.sort(key=lambda item: _natural_key(item.relative_path.as_posix()))
    return manifest, raw, selected


def _load_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        value = np.load(path, allow_pickle=False)
    else:
        try:
            value = load_detector_pixels(path, dtype=None)
        except ImportError as exc:  # pragma: no cover
            raise ImportError("fabio is required to read the BL19B2 EDF mask") from exc
    if value.ndim != 2 or not np.all(np.isfinite(value)):
        raise ValueError("integration mask must be a finite 2D array")
    return (np.asarray(value) != 0).astype(np.uint8)


def _load_integrator(path: Path) -> Any:
    try:
        import pyFAI
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pyFAI is required for BL19B2 1D integration") from exc
    return pyFAI.load(str(path))


def _absolute_1d_sample_profile() -> dict[str, object]:
    return {
        "intensity_state": "absolute_cm^-1",
        "intensity_unit": "1/cm",
        "operator_provenance": {
            "intensity_state": "absolute_cm^-1",
            "corrections_applied": '["k","thickness"]',
        },
    }


def _fluorescence_config_payload(config: Integrate1DConfig) -> dict[str, Any]:
    return {
        "fluorescence_method": config.fluorescence_method,
        "fluorescence_f0": config.fluorescence_f0,
        "fluorescence_f0_uncertainty": config.fluorescence_f0_uncertainty,
        "fluorescence_beta": config.fluorescence_beta,
        "fluorescence_beta_uncertainty": config.fluorescence_beta_uncertainty,
        "fluorescence_qmin": config.fluorescence_qmin,
        "fluorescence_qmax": config.fluorescence_qmax,
    }


def _apply_optional_fluorescence(
    q: np.ndarray,
    intensity: np.ndarray,
    config: Integrate1DConfig,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    if not config.fluorescence_method:
        return intensity, None
    from saxsabs.core.fluorescence_subtraction import subtract_fluorescence

    window = None
    if config.fluorescence_qmin is not None or config.fluorescence_qmax is not None:
        if config.fluorescence_qmin is None or config.fluorescence_qmax is None:
            raise ValueError("fluorescence_qmin and fluorescence_qmax must be provided together")
        window = (float(config.fluorescence_qmin), float(config.fluorescence_qmax))
    # The correction accepts only measured points. Keep the original grid in
    # the package and restore gaps at the same indices after subtraction.
    valid = np.isfinite(intensity)
    result = subtract_fluorescence(
        q[valid],
        intensity[valid],
        None,
        sample_profile=_absolute_1d_sample_profile(),
        method=config.fluorescence_method,
        f0=config.fluorescence_f0,
        f0_uncertainty=config.fluorescence_f0_uncertainty,
        beta=config.fluorescence_beta,
        beta_uncertainty=config.fluorescence_beta_uncertainty,
        high_q_window=window,
    )
    if not np.all(np.isfinite(result.i_subtracted)):
        raise ValueError("fluorescence produced a non-finite value in a supported bin")
    corrected = np.full_like(intensity, np.nan)
    corrected[valid] = result.i_subtracted
    return corrected, {
        "method": result.method,
        "f0": result.f0,
        "beta": result.beta,
        "negative_fraction": result.negative_fraction,
        "high_q_residual_mean": result.high_q_residual_mean,
        "high_q_check_passed": result.high_q_check_passed,
    }


def _profile_bytes(q: np.ndarray, intensity: np.ndarray) -> bytes:
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["q_A^-1", "I_abs_cm^-1"])
    writer.writerows((f"{x:.17g}", f"{y:.17g}") for x, y in zip(q, intensity, strict=True))
    return text.getvalue().encode("utf-8")


def _read_profile(
    path: Path, npt: int, empty_bins: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["q_A^-1", "I_abs_cm^-1"]:
            raise ValueError(f"invalid 1D profile header: {path}")
        data = np.asarray([[float(x), float(y)] for x, y in reader], dtype=np.float64)
    if (data.shape != (npt, 2) or not np.all(np.isfinite(data[:, 0]))
            or np.any(np.diff(data[:, 0]) <= 0) or np.any(np.isinf(data[:, 1]))
            or not np.any(np.isfinite(data[:, 1]))):
        raise ValueError(f"invalid 1D profile values: {path}")
    missing = np.flatnonzero(np.isnan(data[:, 1])).tolist()
    expected = [] if empty_bins is None else empty_bins
    if (not isinstance(expected, list) or any(type(i) is not int for i in expected)
            or expected != missing):
        raise ValueError(f"1D profile support mismatch: {path}")
    return data[:, 0], data[:, 1]


def _resolve_package_path(value: Any, package_root: Path, *, label: str) -> Path:
    """Resolve a generated package pointer, accepting legacy absolute paths."""
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"2D metadata is missing {label}")
    path = Path(text)
    resolved = (path if path.is_absolute() else package_root / path).resolve()
    return resolved


def _reintegration_contract(metadata: dict[str, Any], item: _InputRow) -> dict[str, Any]:
    recommended = metadata.get("recommended_reintegration", {})
    if not isinstance(recommended, dict):
        raise ValueError(f"2D reintegration contract is missing for {item.relative_path}")
    if "correctSolidAngle" not in recommended:
        raise ValueError(
            f"2D reintegration correctSolidAngle is missing for {item.relative_path}"
        )
    correct_solid_angle = recommended["correctSolidAngle"]
    if not isinstance(correct_solid_angle, bool):
        raise ValueError(
            f"2D reintegration correctSolidAngle must be boolean for {item.relative_path}"
        )
    def _polarization_value(value: Any, label: str) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"2D reintegration {label} must be numeric or null for {item.relative_path}"
            )
        number = float(value)
        if not np.isfinite(number) or number < -1.0 or number > 1.0:
            raise ValueError(
                f"2D reintegration {label} must be in [-1, 1] for {item.relative_path}"
            )
        return number

    polarization = _polarization_value(
        recommended.get("polarization_factor"), "polarization_factor"
    )
    deferred = metadata.get("corrections_deferred_to_integration")
    if isinstance(deferred, dict):
        deferred_solid = deferred.get("solid_angle")
        if deferred_solid is not None and not isinstance(deferred_solid, bool):
            raise ValueError(
                f"2D reintegration solid-angle contract must be boolean for {item.relative_path}"
            )
        if deferred_solid is not None and deferred_solid != correct_solid_angle:
            raise ValueError(
                f"2D reintegration solid-angle contract is inconsistent for {item.relative_path}"
            )
        deferred_pol = deferred.get("polarization_factor")
        deferred_pol = _polarization_value(deferred_pol, "polarization_factor")
        if deferred_pol != polarization:
            raise ValueError(
                f"2D reintegration polarization contract is inconsistent for {item.relative_path}"
            )
    signed_payload = metadata.get("processing_signature_payload", {})
    if isinstance(signed_payload, dict):
        signed_fields = {
            "correct_solid_angle_for_k",
            "polarization_factor",
        }
        signed_fields_present = signed_fields & signed_payload.keys()
        if signed_fields_present and signed_fields_present != signed_fields:
            raise ValueError(
                f"2D reintegration signed settings are incomplete for {item.relative_path}"
            )
        if signed_fields_present == signed_fields:
            signed_solid = signed_payload["correct_solid_angle_for_k"]
            if not isinstance(signed_solid, bool):
                raise ValueError(
                    "2D reintegration signed correct_solid_angle_for_k must be "
                    f"boolean for {item.relative_path}"
                )
            signed_pol = _polarization_value(
                signed_payload["polarization_factor"], "signed polarization_factor"
            )
            if signed_solid != correct_solid_angle:
                raise ValueError(
                    f"2D reintegration correctSolidAngle must match signed package settings "
                    f"for {item.relative_path}"
                )
            if signed_pol != polarization:
                raise ValueError(
                    f"2D reintegration polarization_factor must match signed package settings "
                    f"for {item.relative_path}"
                )
        # Legacy hand-built packages did not sign the deferred correction policy.
        # Keep their historical true/null contract strict so a post-hoc metadata
        # edit cannot silently change the numerical operator.
        if not signed_fields_present:
            if correct_solid_angle is not True:
                raise ValueError(
                    f"2D reintegration correctSolidAngle must be true for {item.relative_path}"
                )
            if polarization is not None:
                raise ValueError(
                    f"2D reintegration polarization_factor must be null for {item.relative_path}"
                )
    return {
        "correctSolidAngle": correct_solid_angle,
        "polarization_factor": polarization,
    }


def _validate_metadata(
    item: _InputRow,
    mask_path: Path,
    *,
    mask_checksum_sha256: str,
    poni_path: Path,
    poni_sha256: str,
    package_root: Path,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    raw = item.metadata.read_bytes()
    try:
        metadata = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"unreadable 2D metadata: {item.metadata}") from exc
    if metadata.get("processing_signature") != item.processing_signature:
        raise ValueError(f"2D processing signature mismatch for {item.relative_path}")
    try:
        recomputed_signature = _processing_signature_digest(
            metadata.get("processing_signature_payload")
        )
    except ValueError as exc:
        raise ValueError(
            f"2D processing signature payload is invalid for {item.relative_path}"
        ) from exc
    if recomputed_signature != metadata.get("processing_signature"):
        raise ValueError(
            f"2D processing signature payload digest mismatch for {item.relative_path}"
        )
    if recomputed_signature != item.processing_signature:
        raise ValueError(
            f"2D processing signature does not match manifest for {item.relative_path}"
        )
    if metadata.get("intensity_unit") != "cm^-1" or not metadata.get("frame_signature"):
        raise ValueError(f"2D metadata lacks absolute-intensity/frame provenance for {item.relative_path}")
    recorded_edf = _resolve_package_path(
        metadata.get("outputs", {}).get("edf"),
        package_root,
        label="EDF output",
    )
    if recorded_edf != item.edf:
        raise ValueError(f"2D metadata EDF pointer mismatch for {item.relative_path}")
    recorded_mask = _resolve_package_path(
        metadata.get("mask", {}).get("npy"),
        package_root,
        label="mask path",
    )
    if recorded_mask != mask_path:
        raise ValueError(f"2D metadata mask pointer mismatch for {item.relative_path}")
    recorded_mask_checksum = str(metadata.get("mask", {}).get("checksum_sha256", ""))
    if not recorded_mask_checksum or recorded_mask_checksum != mask_checksum_sha256:
        raise ValueError(f"2D metadata mask array checksum mismatch for {item.relative_path}")
    recorded_poni = _resolve_package_path(
        metadata.get("geometry", {}).get("poni"),
        package_root,
        label="PONI path",
    )
    if recorded_poni != poni_path:
        raise ValueError(f"2D metadata PONI pointer mismatch for {item.relative_path}")
    recorded_poni_sha = str(
        metadata.get("processing_signature_payload", {}).get(
            "safe_poni_checksum_sha256", ""
        )
    )
    if not recorded_poni_sha or recorded_poni_sha != poni_sha256:
        raise ValueError(f"2D metadata PONI checksum mismatch for {item.relative_path}")
    corrections = metadata.get("corrections_applied_in_image", {})
    for name in ("dark", "background", "monitor", "transmission", "absolute_k", "thickness"):
        if corrections.get(name) is not True:
            raise ValueError(f"2D metadata does not confirm {name} correction for {item.relative_path}")
    for name in ("mask", "solid_angle", "polarization"):
        if corrections.get(name) is not False:
            raise ValueError(f"2D image already applies {name}; refusing double correction")
    recommended = metadata.get("recommended_reintegration", {})
    do_not_repeat = recommended.get("do_not_repeat")
    if (
        not isinstance(do_not_repeat, list)
        or len(do_not_repeat) != len(DO_NOT_REPEAT)
        or set(do_not_repeat) != DO_NOT_REPEAT
    ):
        raise ValueError(f"2D reintegration contract mismatch for {item.relative_path}")
    if "dark" not in recommended or recommended["dark"] is not None:
        raise ValueError(f"2D reintegration dark must be null for {item.relative_path}")
    if "flat" not in recommended or recommended["flat"] is not None:
        raise ValueError(f"2D reintegration flat must be null for {item.relative_path}")
    normalization = recommended.get("normalization_factor")
    if isinstance(normalization, bool) or normalization != 1.0:
        raise ValueError(f"2D reintegration normalization must be 1 for {item.relative_path}")
    contract = _reintegration_contract(metadata, item)
    return metadata, _metadata_scientific_sha256(metadata), contract


def _load_validate_edf(item: _InputRow, metadata: dict[str, Any], mask: np.ndarray) -> np.ndarray:
    try:
        loaded = load_detector_image(item.edf, dtype=None)
    except ImportError as exc:  # pragma: no cover
        raise ImportError("fabio is required for BL19B2 EDF integration") from exc
    image = np.asarray(loaded.data)
    header = loaded.header
    if image.shape != mask.shape:
        raise ValueError(f"EDF/mask shape mismatch for {item.relative_path}: {image.shape} vs {mask.shape}")
    if header.get("ProcessingSignature") != item.processing_signature:
        raise ValueError(f"EDF processing signature mismatch for {item.relative_path}")
    if header.get("FrameSignature") != metadata.get("frame_signature"):
        raise ValueError(f"EDF frame signature mismatch for {item.relative_path}")
    if header.get("IntensityUnit") != "cm^-1":
        raise ValueError(f"EDF intensity unit mismatch for {item.relative_path}")
    expected_array_sha = str(metadata.get("output_image", {}).get("sha256", ""))
    if not expected_array_sha or _array_sha256(image) != expected_array_sha:
        raise ValueError(f"EDF detector array checksum mismatch for {item.relative_path}")
    if np.any(~np.isfinite(image)[mask == 0]):
        raise ValueError(f"EDF contains non-finite unmasked pixels for {item.relative_path}")
    return image


def _supported_bins(result: Any, npt: int, *, require_support: bool) -> np.ndarray:
    """Read CSR support from pyFAI. Fractional pixel contributions are valid."""
    support = None
    for attribute in ("count", "sum_normalization"):
        raw = getattr(result, attribute, None)
        if raw is None or callable(raw):  # Legacy tuple.count is a method.
            continue
        values = np.asarray(raw, dtype=np.float64)
        if values.shape != (npt,) or not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"invalid pyFAI {attribute} in 1D integration")
        valid = values > 0
        if support is not None and not np.array_equal(valid, support):
            raise ValueError("inconsistent pyFAI count and normalization support")
        support = valid
    if support is None:
        if require_support:
            raise ValueError("cannot verify legacy 1D output without pyFAI support")
        # Old tuple-only engines provide no basis for inferring gaps from intensity.
        return np.ones(npt, dtype=bool)
    if not np.any(support):
        raise ValueError("pyFAI returned no supported 1D bins")
    return support


def _integrate_with_meta(
    ai: Any,
    image: np.ndarray,
    mask: np.ndarray,
    config: Integrate1DConfig,
    *,
    policy: ComputePolicy | None = None,
    require_support: bool = False,
) -> tuple[np.ndarray, np.ndarray, PyFAIMethodResolution]:
    result, resolved = integrate1d_with_policy(
        ai,
        image,
        config.npt,
        requested_method=config.method.casefold(),
        compute=config.compute,
        gpu_device=config.gpu_device,
        policy=policy,
        unit=config.unit,
        mask=mask,
        correctSolidAngle=bool(config.correct_solid_angle),
        polarization_factor=config.polarization_factor,
        dark=None,
        flat=None,
        normalization_factor=1.0,
    )
    q_values = result.radial if hasattr(result, "radial") else result[0]
    intensity_values = result.intensity if hasattr(result, "intensity") else result[1]
    q = np.asarray(q_values, dtype=np.float64)
    intensity = np.asarray(intensity_values, dtype=np.float64)
    if q.shape != (config.npt,) or intensity.shape != (config.npt,):
        raise ValueError("pyFAI returned an unexpected 1D shape")
    supported = _supported_bins(result, config.npt, require_support=require_support)
    if (not np.all(np.isfinite(q)) or not np.all(np.isfinite(intensity[supported]))
            or np.any(np.diff(q) <= 0)):
        raise ValueError("pyFAI returned non-finite or non-monotonic 1D data")
    if not np.all(supported):
        intensity = np.where(supported, intensity, np.nan)
    return q, intensity, resolved


def _integrate(
    ai: Any,
    image: np.ndarray,
    mask: np.ndarray,
    config: Integrate1DConfig,
    *,
    policy: ComputePolicy | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    q, intensity, _ = _integrate_with_meta(ai, image, mask, config, policy=policy)
    return q, intensity


def _profile_statistics(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and sample deviation per q, with gaps excluded from the frame count."""
    counts = np.sum(np.isfinite(stack), axis=0)
    mean = np.full(stack.shape[1], np.nan)
    std = np.full_like(mean, np.nan)
    if np.all(counts == len(stack)):
        mean = np.mean(stack, axis=0)
        if len(stack) > 1:
            std = np.std(stack, axis=0, ddof=1)
    else:
        has_data = counts > 0
        replicated = counts > 1
        mean[has_data] = np.nanmean(stack[:, has_data], axis=0)
        std[replicated] = np.nanstd(stack[:, replicated], axis=0, ddof=1)
    return mean, std, counts


def _table_bytes(header: list[str], columns: list[np.ndarray]) -> bytes:
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(tuple(f"{value:.17g}" for value in row) for row in zip(*columns, strict=True))
    return text.getvalue().encode("utf-8")


def run_bl19b2_integrate1d(config: Integrate1DConfig) -> dict[str, Any]:
    """Integrate every successful EDF named by one package's 2D manifest."""
    package = Path(config.package_root).resolve(strict=True)
    with output_lock(package):
        if (package / ".saxsabs-incomplete").exists():
            raise ValueError("2D publication was interrupted; resume the 2D workflow first")
        return _run_bl19b2_integrate1d_locked(config)


def _run_bl19b2_integrate1d_locked(config: Integrate1DConfig) -> dict[str, Any]:
    package = Path(config.package_root).resolve(strict=True)
    if config.npt != 5500 or config.unit != "q_A^-1" or config.method.casefold() != "csr":
        raise ValueError("BL19B2 production integration requires 5500 q_A^-1 points with CSR")
    compute_policy = resolve_compute_policy(config.compute, gpu_device=config.gpu_device)
    _ = resolve_workers(config.workers, n_items=1, gpu_active=compute_policy.gpu_active)
    manifest, manifest_bytes, items = _read_manifest(config)
    poni = _package_file(
        Path(config.poni_path or _find_single(package / "config" / "geometry", "*.poni", "PONI")),
        package,
        "PONI",
    )
    default_mask = package / "masks" / "bl19b2_mask.npy"
    if not default_mask.is_file():
        default_mask = _find_single(package / "masks", "*.edf", "mask")
    mask_path = _package_file(Path(config.mask_path or default_mask), package, "mask")
    mask = _load_mask(mask_path)
    poni_sha256 = _file_sha256(poni)
    mask_array_sha256 = _mask_checksum(mask)
    validated_inputs: dict[Path, tuple[dict[str, Any], str, str, dict[str, Any]]] = {}
    selection_rows: list[dict[str, str]] = []
    reintegration_contract: dict[str, Any] | None = None
    for item in items:
        metadata, metadata_scientific_sha, item_contract = _validate_metadata(
            item,
            mask_path,
            mask_checksum_sha256=mask_array_sha256,
            poni_path=poni,
            poni_sha256=poni_sha256,
            package_root=package,
        )
        if reintegration_contract is None:
            reintegration_contract = item_contract
        elif item_contract != reintegration_contract:
            raise ValueError(
                "selected 2D frames do not share one solid-angle/polarization "
                f"reintegration contract; mismatch at {item.relative_path}"
            )
        edf_sha = _file_sha256(item.edf)
        recorded_edf_sha = str(metadata.get("outputs", {}).get("edf_sha256", ""))
        if not recorded_edf_sha or edf_sha != recorded_edf_sha:
            raise ValueError(f"EDF file checksum mismatch for {item.relative_path}")
        validated_inputs[item.relative_path] = (
            metadata,
            metadata_scientific_sha,
            edf_sha,
            item_contract,
        )
        selection_rows.append(
            {
                "relative_path": item.relative_path.as_posix(),
                "edf": item.edf.relative_to(package).as_posix(),
                "metadata": item.metadata.relative_to(package).as_posix(),
                "processing_signature": item.processing_signature,
                "edf_sha256": edf_sha,
                "metadata_scientific_sha256": metadata_scientific_sha,
            }
        )
    if reintegration_contract is None:  # pragma: no cover - _read_manifest guarantees rows
        raise ValueError("2D manifest contains no reintegration contract")
    contract_solid_angle = bool(reintegration_contract["correctSolidAngle"])
    contract_polarization = reintegration_contract["polarization_factor"]
    if (
        config.correct_solid_angle is not None
        and bool(config.correct_solid_angle) is not contract_solid_angle
    ):
        raise ValueError(
            "configured correct_solid_angle conflicts with 2D reintegration contract: "
            f"{config.correct_solid_angle!r} vs {contract_solid_angle!r}"
        )
    if config.polarization_factor is not None:
        if isinstance(config.polarization_factor, bool) or not isinstance(
            config.polarization_factor, (int, float, np.integer, np.floating)
        ):
            raise ValueError("configured polarization_factor must be numeric or None")
        configured_pol = float(config.polarization_factor)
        if not np.isfinite(configured_pol) or configured_pol < -1.0 or configured_pol > 1.0:
            raise ValueError("configured polarization_factor must be finite and in [-1, 1]")
        if contract_polarization is None or not np.isclose(
            configured_pol, float(contract_polarization), rtol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "configured polarization_factor conflicts with 2D reintegration contract: "
                f"{configured_pol!r} vs {contract_polarization!r}"
            )
    effective_config = replace(
        config,
        correct_solid_angle=contract_solid_angle,
        polarization_factor=contract_polarization,
    )
    selection_doc = {
        "schema": "saxsabs.bl19b2_integrate1d.input_selection.v1",
        "frames": selection_rows,
    }
    selection_bytes = _json_bytes(selection_doc)
    signature_payload = {
        "schema": SCHEMA_VERSION,
        "input_selection_sha256": _sha256_bytes(selection_bytes),
        "poni_sha256": poni_sha256,
        "mask_file_sha256": _file_sha256(mask_path),
        "mask_array_sha256": mask_array_sha256,
        "npt": config.npt,
        "unit": config.unit,
        "method": "csr",
        "correctSolidAngle": effective_config.correct_solid_angle,
        "polarization_factor": effective_config.polarization_factor,
        "dark": None,
        "flat": None,
        "normalization_factor": 1.0,
        "do_not_repeat": sorted(DO_NOT_REPEAT),
        "pyFAI_version": _version("pyFAI"),
        **_fluorescence_config_payload(effective_config),
    }
    out = config.output_root()
    signature_file = out / "config" / "run_signature.json"
    incomplete = out / ".saxsabs-incomplete"
    manifest_snapshot = out / "manifests" / "input_2d_processing_manifest.csv"
    selection_snapshot = out / "manifests" / "input_2d_selection.json"
    bootstrap_temps = {
        signature_file.with_name(f".{signature_file.name}.tmp"),
        manifest_snapshot.with_name(f".{manifest_snapshot.name}.tmp"),
        selection_snapshot.with_name(f".{selection_snapshot.name}.tmp"),
    }
    existing_files = list(out.rglob("*")) if out.exists() else []
    existing_files = [
        path
        for path in existing_files
        if path.is_file() and path not in {incomplete, *bootstrap_temps}
    ]
    bootstrap_files = {signature_file, manifest_snapshot, selection_snapshot}
    only_bootstrap_files = bool(existing_files) and set(existing_files).issubset(bootstrap_files)
    interrupted_bootstrap = only_bootstrap_files and incomplete.is_file()
    if existing_files and not config.resume:
        raise FileExistsError(f"integration output exists and resume=False: {out}")
    if existing_files and not signature_file.is_file():
        raise ValueError("existing integration output has no run signature; refusing overwrite")
    if existing_files and not interrupted_bootstrap and not manifest_snapshot.is_file():
        raise ValueError("existing integration output has no raw manifest snapshot")
    if existing_files and not interrupted_bootstrap and not selection_snapshot.is_file():
        raise ValueError("existing integration output has no canonical selection snapshot")
    ai = _load_integrator(poni)
    if _file_sha256(poni) != poni_sha256:
        raise ValueError(f"PONI changed while loading the integrator: {poni}")
    # v1 initially stored zero for empty bins. The signed geometry and mask
    # are shared by every frame, and no per-frame dummy filter is applied.
    # Check that support once before resuming an old package unchanged.
    legacy_doc = {"schema": SCHEMA_VERSION, "run_signature": _canonical_hash(signature_payload),
                  "payload": signature_payload}
    existing_signature = signature_file.read_bytes() if signature_file.is_file() else None
    legacy = existing_signature == _json_bytes(legacy_doc)
    if legacy:
        _, probe, _ = _integrate_with_meta(
            ai, np.ones(mask.shape, dtype=np.float32), mask, effective_config,
            policy=compute_policy, require_support=True,
        )
        if np.isnan(probe).any():
            raise ValueError("legacy 1D output has unsupported bins; integrate in a fresh package")
    else:
        signature_payload["empty_bin_policy"] = "nan_from_pyfai_support_v1"
    run_signature = _canonical_hash(signature_payload)
    signature_doc = {"schema": SCHEMA_VERSION, "run_signature": run_signature, "payload": signature_payload}
    if existing_signature is not None and existing_signature != _json_bytes(signature_doc):
        raise ValueError(f"existing integration artifact differs; refusing overwrite: {signature_file}")
    incomplete.parent.mkdir(parents=True, exist_ok=True)
    incomplete.write_text("1D publication in progress; resume required\n", encoding="utf-8")
    _write_new_or_verify(signature_file, _json_bytes(signature_doc))
    _discard_interrupted_write(manifest_snapshot)
    if manifest_snapshot.exists():
        if not manifest_snapshot.is_file():
            raise ValueError(f"raw manifest snapshot is not a file: {manifest_snapshot}")
        manifest_snapshot_bytes = manifest_snapshot.read_bytes()
    else:
        _write_new_or_verify(manifest_snapshot, manifest_bytes)
        manifest_snapshot_bytes = manifest_bytes
    _write_new_or_verify(selection_snapshot, selection_bytes)
    config_doc = {
        "schema": SCHEMA_VERSION,
        "processing_manifest": manifest.relative_to(package).as_posix(),
        "input_manifest_snapshot_sha256": _sha256_bytes(manifest_snapshot_bytes),
        "poni": poni.relative_to(package).as_posix(),
        "mask": mask_path.relative_to(package).as_posix(),
        **signature_payload,
        "run_signature": run_signature,
    }
    _write_new_or_verify(out / "config" / "integration_config.json", _json_bytes(config_doc))

    readme = (
        "# BL19B2 absolute 1D integration\n\n"
        "The EDF inputs were already corrected for dark, background, monitor, transmission, "
        "thickness, and K. This step applies only the package mask and the 2D package's "
        f"solid-angle contract (correctSolidAngle={effective_config.correct_solid_angle}) "
        "during pyFAI CSR integration, with "
        f"polarization_factor={effective_config.polarization_factor!r}. "
        "Optional fluorescence subtraction, if configured, is applied to the absolute 1D curve.\n"
    ).encode("utf-8")
    _write_new_or_verify(out / "README.md", readme)

    eff_workers = resolve_workers(
        config.workers,
        n_items=len(items),
        gpu_active=compute_policy.gpu_active,
    )
    ai_lock = threading.Lock()

    def _process_item(
        item: _InputRow,
    ) -> tuple[
        _InputRow,
        np.ndarray,
        np.ndarray,
        dict[str, Any],
        dict[str, Any],
        bool,
        str,
        str | None,
        str | None,
    ]:
        metadata, metadata_scientific_sha, edf_sha, _item_contract = validated_inputs[
            item.relative_path
        ]
        frame_payload = {
            "run_signature": run_signature,
            "relative_path": item.relative_path.as_posix(),
            "edf_sha256": edf_sha,
            "metadata_scientific_sha256": metadata_scientific_sha,
            "source_processing_signature": item.processing_signature,
            "source_frame_signature": metadata["frame_signature"],
        }
        frame_signature = _canonical_hash(frame_payload)
        profile = (
            out
            / "profiles"
            / item.relative_path.parent
            / f"{item.relative_path.stem}_abs1d_cm-1.csv"
        )
        sidecar = (
            out
            / "metadata"
            / item.relative_path.parent
            / f"{item.relative_path.stem}_abs1d.json"
        )
        _discard_interrupted_write(profile)
        _discard_interrupted_write(sidecar)
        if sidecar.exists() and not profile.exists():
            raise ValueError(f"incomplete existing 1D output pair for {item.relative_path}")
        if sidecar.exists():
            try:
                side_doc = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"unreadable 1D resume sidecar: {sidecar}") from exc
            if not isinstance(side_doc, dict):
                raise ValueError(f"invalid 1D resume sidecar object: {sidecar}")
            if side_doc.get("frame_signature") != frame_signature:
                raise ValueError(f"1D resume frame signature mismatch for {item.relative_path}")
            if side_doc.get("profile_sha256") != _file_sha256(profile):
                raise ValueError(f"1D resume profile checksum mismatch for {item.relative_path}")
            side_policy = side_doc.get("integration_policy")
            if not isinstance(side_policy, dict) or (
                side_policy.get("correctSolidAngle")
                != effective_config.correct_solid_angle
                or side_policy.get("polarization_factor")
                != effective_config.polarization_factor
            ):
                raise ValueError(
                    f"1D resume reintegration contract mismatch for {item.relative_path}"
                )
            if not legacy and not isinstance(side_doc.get("empty_bins_0based"), list):
                raise ValueError(f"missing 1D support metadata for {item.relative_path}")
            q, intensity = _read_profile(
                profile, config.npt, None if legacy else side_doc["empty_bins_0based"],
            )
            was_skipped = True
            exec_backend = "skipped"
            exec_gpu_device: str | None = None
            exec_fallback: str | None = None
        else:
            image = _load_validate_edf(item, metadata, mask)
            with ai_lock:
                q, intensity, resolved = _integrate_with_meta(
                    ai, image, mask, effective_config, policy=compute_policy
                )
            exec_backend = resolved.backend if resolved.gpu_active else "cpu"
            exec_gpu_device = resolved.device_name if resolved.gpu_active else None
            exec_fallback = resolved.fallback_reason
            intensity, fluorescence_diag = _apply_optional_fluorescence(
                q, intensity, effective_config
            )
            profile_data = _profile_bytes(q, intensity)
            _write_new_or_verify(profile, profile_data)
            side_doc = {
                "schema": SCHEMA_VERSION,
                "frame_signature": frame_signature,
                "frame_signature_payload": frame_payload,
                "profile": profile.relative_to(out).as_posix(),
                "profile_sha256": _sha256_bytes(profile_data),
                "q_points": effective_config.npt,
                "q_min_A^-1": float(q[0]),
                "q_max_A^-1": float(q[-1]),
                "integration_policy": {
                    "unit": "q_A^-1",
                    "method": "csr",
                    "mask": mask_path.relative_to(package).as_posix(),
                    "correctSolidAngle": effective_config.correct_solid_angle,
                    "polarization_factor": effective_config.polarization_factor,
                    "dark": None,
                    "flat": None,
                    "normalization_factor": 1.0,
                    "do_not_repeat": sorted(
                        set(DO_NOT_REPEAT)
                        | ({"fluorescence"} if fluorescence_diag else set())
                    ),
                },
                "fluorescence": fluorescence_diag,
            }
            empty = np.flatnonzero(np.isnan(intensity)).tolist()
            if legacy and empty:
                raise ValueError("cannot add unsupported bins to legacy 1D output")
            if not legacy:
                side_doc["empty_bins_0based"] = empty
            _write_new_or_verify(sidecar, _json_bytes(side_doc))
            was_skipped = False
        manifest_row = {
            "relative_path": item.relative_path.as_posix(),
            "status": "complete",
            "input_edf": item.edf.relative_to(package).as_posix(),
            "input_edf_sha256": edf_sha,
            "input_metadata": item.metadata.relative_to(package).as_posix(),
            "input_metadata_scientific_sha256": metadata_scientific_sha,
            "source_processing_signature": item.processing_signature,
            "source_frame_signature": metadata["frame_signature"],
            "profile_csv": profile.relative_to(out).as_posix(),
            "profile_sha256": side_doc["profile_sha256"],
            "integration_frame_signature": frame_signature,
            "q_points": config.npt,
            "q_min_A^-1": f"{q[0]:.17g}",
            "q_max_A^-1": f"{q[-1]:.17g}",
        }
        return (
            item,
            q,
            intensity,
            side_doc,
            manifest_row,
            was_skipped,
            exec_backend,
            exec_gpu_device,
            exec_fallback,
        )

    if eff_workers == 1 or len(items) <= 1:
        item_results = [_process_item(item) for item in items]
    else:
        with blas_thread_guard(1), ThreadPoolExecutor(max_workers=eff_workers) as pool:
            item_results = list(pool.map(_process_item, items))

    processed = 0
    skipped = 0
    executed_backends: list[str] = []
    executed_gpu_devices: list[str | None] = []
    executed_fallbacks: list[str | None] = []
    profiles: dict[Path, list[tuple[_InputRow, np.ndarray, np.ndarray, dict[str, Any]]]] = {}
    manifest_rows: list[dict[str, Any]] = []
    for (
        item,
        q,
        intensity,
        side_doc,
        manifest_row,
        was_skipped,
        exec_backend,
        exec_gpu_device,
        exec_fallback,
    ) in item_results:
        if was_skipped:
            skipped += 1
        else:
            processed += 1
            executed_backends.append(exec_backend)
            executed_gpu_devices.append(exec_gpu_device)
            if exec_fallback:
                executed_fallbacks.append(exec_fallback)
        group = item.relative_path.parent
        profiles.setdefault(group, []).append((item, q, intensity, side_doc))
        manifest_rows.append(manifest_row)

    for group, values in profiles.items():
        q_ref = values[0][1]
        for item, q, _intensity, _sidecar in values[1:]:
            if not np.array_equal(q, q_ref):
                raise ValueError(f"q-axis mismatch within directory {group}: {item.relative_path}")
        intensities = [value[2] for value in values]
        matrix = out / "matrices" / group / "profiles_matrix.csv"
        mean = out / "matrices" / group / "mean_profile.csv"
        column_names = [value[0].relative_path.name for value in values]
        if len(set(column_names)) != len(column_names):
            raise ValueError(f"non-unique matrix column names in {group}")
        _write_new_or_verify(
            matrix,
            _table_bytes(["q_A^-1", *column_names], [q_ref, *intensities]),
        )
        mean_i, std_i, counts = _profile_statistics(np.vstack(intensities))
        _write_new_or_verify(
            mean,
            _table_bytes(
                ["q_A^-1", "I_abs_mean_cm^-1", "I_abs_std_cm^-1", "n_frames"],
                [q_ref, mean_i, std_i, counts],
            ),
        )

    manifest_buffer = io.StringIO(newline="")
    fieldnames = list(manifest_rows[0])
    writer = csv.DictWriter(manifest_buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(manifest_rows)
    integration_manifest = out / "manifests" / "integration_manifest.csv"
    _write_new_or_verify(integration_manifest, manifest_buffer.getvalue().encode("utf-8"))

    checksum_path = out / "manifests" / "checksums.sha256.csv"
    completion_path = out / "config" / "completion.json"
    _discard_interrupted_write(checksum_path)
    _discard_interrupted_write(completion_path)
    excluded = {checksum_path, completion_path, incomplete}
    artifacts = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path not in excluded
        and not (path.name.startswith(".") and path.name.endswith(".tmp"))
    )
    checksum_buffer = io.StringIO(newline="")
    checksum_writer = csv.writer(checksum_buffer, lineterminator="\n")
    checksum_writer.writerow(["relative_path", "sha256", "size_bytes"])
    for artifact in artifacts:
        checksum_writer.writerow(
            [artifact.relative_to(out).as_posix(), _file_sha256(artifact), artifact.stat().st_size]
        )
    checksum_data = checksum_buffer.getvalue().encode("utf-8")
    _write_new_or_verify(checksum_path, checksum_data)
    completion = {
        "schema": SCHEMA_VERSION,
        "run_signature": run_signature,
        "frames": len(items),
        "directories": len(profiles),
        "checksums_manifest": checksum_path.relative_to(out).as_posix(),
        "checksums_manifest_sha256": _sha256_bytes(checksum_data),
    }
    _write_new_or_verify(completion_path, _json_bytes(completion))
    incomplete.unlink()
    exec_summary = summarize_batch_compute(
        executed_backends,
        gpu_devices=executed_gpu_devices,
        skipped_count=skipped,
        policy=compute_policy,
        policy_backend=compute_policy.pyfai_backend,
        fallback_reasons=executed_fallbacks,
    )
    return {
        "status": "complete",
        "package_root": str(package),
        "output_root": str(out),
        "run_signature": run_signature,
        "frames": len(items),
        "directories": len(profiles),
        "processed": processed,
        "skipped": skipped,
        "workers_used": eff_workers,
        "compute_backend": exec_summary["compute_backend"],
        "gpu_device": exec_summary["gpu_device"],
        "policy_backend": exec_summary["policy_backend"],
        "gpu_frames": exec_summary["gpu_frames"],
        "cpu_frames": exec_summary["cpu_frames"],
        "fallback_reasons": list(exec_summary["fallback_reasons"]),
        "fallback_reason": exec_summary["fallback_reason"],
        "manifest": str(integration_manifest),
        "checksums": str(checksum_path),
    }
