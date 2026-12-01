"""Control-input loading, thickness-derivation physics validation, and config checks."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from saxsabs.core.compute import normalize_compute_backend, resolve_workers
from .common import (
    BL19B2Abs2DConfig,
    IncludeManifestInfo,
    RunControlInputs,
    ThicknessDerivationInfo,
    _PreMutationValidationError,
    _facade_attr,
    _file_sha256,
    _read_stable_control_file,
    _resolve_standard_reference_data,
    _resolve_standard_thickness_cm,
    _staged_frame_path,
)
from .geometry import is_sample_tiff


def _safe_manifest_relative_path(raw: Any, *, input_root: Path) -> Path:
    raw_text = "" if raw is None else str(raw)
    value = raw_text.strip()
    if not value:
        raise ValueError("include manifest relative_path must not be empty")
    if raw_text != value:
        raise ValueError(
            f"include manifest path has unsafe leading or trailing whitespace: {raw_text!r}"
        )
    normalized = value.replace("\\", "/")
    windows_path = PureWindowsPath(value)
    posix_path = PurePosixPath(normalized)
    if windows_path.drive or windows_path.root or posix_path.is_absolute():
        raise ValueError(f"include manifest path must be relative: {value!r}")
    segments = normalized.split("/")
    if any(segment in {"", ".", ".."} for segment in segments):
        raise ValueError(f"include manifest path is not a safe relative path: {value!r}")
    if any(":" in segment or segment.endswith((" ", ".")) for segment in segments):
        raise ValueError(
            f"include manifest path contains a Windows-unsafe segment: {value!r}"
        )
    relative = Path(*segments)
    root_resolved = input_root.resolve()
    candidate = (root_resolved / relative).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"include manifest path escapes input_root: {value!r}")
    if not candidate.is_file():
        raise FileNotFoundError(
            f"include manifest sample not found or not a regular file: {value!r}"
        )
    if candidate.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError(f"include manifest path is not a TIFF: {value!r}")
    if not is_sample_tiff(candidate, root_resolved):
        raise ValueError(f"include manifest path is not a discovered sample TIFF: {value!r}")
    return candidate.relative_to(root_resolved)


def _manifest_path_key(path: str | Path) -> str:
    return str(path).strip().replace("\\", "/").casefold()


def _load_include_manifest(config: BL19B2Abs2DConfig) -> IncludeManifestInfo | None:
    if config.include_manifest_path is None:
        return None
    source = Path(config.include_manifest_path)
    content, sha256 = _read_stable_control_file(source, label="include manifest")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("include manifest must be UTF-8 CSV") from exc
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None or reader.fieldnames.count("relative_path") != 1:
        raise ValueError("include manifest must contain a relative_path column")
    raw_rows: list[tuple[int, Any]] = []
    seen: set[str] = set()
    for row_number, row in enumerate(reader, start=2):
        if None in row:
            raise ValueError(
                f"include manifest row {row_number} contains unnamed extra columns"
            )
        raw_relative = row.get("relative_path")
        key = _manifest_path_key("" if raw_relative is None else raw_relative)
        if key in seen:
            raise ValueError(
                "include manifest contains a duplicate relative_path "
                f"at row {row_number}: {raw_relative!r}"
            )
        seen.add(key)
        raw_rows.append((row_number, raw_relative))
    relative_paths: list[Path] = []
    for _row_number, raw_relative in raw_rows:
        relative = _safe_manifest_relative_path(
            raw_relative, input_root=Path(config.input_root)
        )
        relative_paths.append(relative)
    if not relative_paths:
        raise ValueError("include manifest must contain at least one sample row")
    return IncludeManifestInfo(
        source_path=source,
        sha256=sha256,
        relative_paths=tuple(relative_paths),
        content=content,
    )


def _load_thickness_derivation(
    config: BL19B2Abs2DConfig,
) -> ThicknessDerivationInfo | None:
    if config.thickness_derivation_path is None:
        return None
    if config.sample_thickness_cm is None:
        raise ValueError(
            "thickness_derivation_path requires fixed sample_thickness_cm mode"
        )
    source = Path(config.thickness_derivation_path)
    content, sha256 = _read_stable_control_file(
        source, label="thickness derivation JSON"
    )
    try:
        payload = json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("thickness derivation must be a UTF-8 JSON object") from exc
    if not isinstance(payload, dict):
        raise ValueError("thickness derivation must be a JSON object")
    value = payload.get("fixed_thickness_cm")
    if isinstance(value, bool):
        raise ValueError(
            "thickness derivation fixed_thickness_cm must be finite and > 0"
        )
    try:
        fixed_thickness_cm = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "thickness derivation fixed_thickness_cm must be finite and > 0"
        ) from exc
    if not math.isfinite(fixed_thickness_cm) or fixed_thickness_cm <= 0:
        raise ValueError(
            "thickness derivation fixed_thickness_cm must be finite and > 0"
        )
    configured = float(config.sample_thickness_cm)
    if not math.isclose(
        fixed_thickness_cm, configured, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError(
            "thickness derivation fixed_thickness_cm does not match "
            f"sample_thickness_cm: {fixed_thickness_cm:.12g} vs {configured:.12g}"
        )
    return ThicknessDerivationInfo(
        source_path=source,
        sha256=sha256,
        fixed_thickness_cm=fixed_thickness_cm,
        payload=payload,
        content=content,
    )


def _required_derivation_number(
    mapping: dict[str, Any],
    field_name: str,
    *,
    context: str = "thickness derivation",
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    value = mapping.get(field_name)
    if isinstance(value, bool):
        raise ValueError(f"{context} {field_name} must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} {field_name} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{context} {field_name} must be a finite number")
    if positive and numeric <= 0:
        raise ValueError(f"{context} {field_name} must be finite and > 0")
    if nonnegative and numeric < 0:
        raise ValueError(f"{context} {field_name} must be finite and >= 0")
    return numeric


def _required_positive_derivation_mapping(
    payload: dict[str, Any], field_name: str
) -> dict[str, float]:
    raw = payload.get(field_name)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"thickness derivation {field_name} must be a non-empty object")
    values: dict[str, float] = {}
    for element, value in raw.items():
        if not isinstance(element, str) or not element.strip():
            raise ValueError(
                f"thickness derivation {field_name} contains an invalid element key"
            )
        values[element] = _required_derivation_number(
            raw,
            element,
            context=f"thickness derivation {field_name}",
            positive=True,
        )
    return values


def _validate_thickness_derivation_physics(payload: dict[str, Any]) -> None:
    required_strings = (
        "schema",
        "method",
        "parameter_source",
        "uncertainty_status",
        "mass_attenuation_model",
        "mass_attenuation_model_formula",
        "density_model",
        "density_model_formula",
        "mu_model",
        "mu_model_formula",
    )
    for field_name in required_strings:
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"thickness derivation {field_name} must be a non-empty string"
            )
    if payload["parameter_source"] != "composition_model_derived":
        raise ValueError(
            "thickness derivation parameter_source must be 'composition_model_derived'"
        )
    if payload["uncertainty_status"] not in {"partial", "complete"}:
        raise ValueError(
            "thickness derivation uncertainty_status must be 'partial' or 'complete'"
        )
    material = payload.get("material")
    if not isinstance(material, str) or not material.strip():
        raise ValueError("thickness derivation material must be a non-empty string")

    energy = _required_derivation_number(payload, "energy_kev", positive=True)
    table_energy = _required_derivation_number(
        payload, "nist_table_energy_kev", positive=True
    )
    if not math.isclose(table_energy, 30.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("thickness derivation NIST table energy must equal 30 keV")
    if not math.isclose(energy, table_energy, rel_tol=0.0, abs_tol=0.001):
        raise ValueError(
            "thickness derivation experimental energy is not within 0.001 keV "
            "of the nearest NIST table point"
        )

    composition = _required_positive_derivation_mapping(
        payload, "composition_wt_percent"
    )
    if not math.isclose(
        math.fsum(composition.values()), 100.0, rel_tol=0.0, abs_tol=1e-8
    ):
        raise ValueError("thickness derivation composition wt% must sum to 100")
    element_mu_rho = _required_positive_derivation_mapping(
        payload, "nist_element_mass_attenuation_cm2_g_at_30kev"
    )
    element_density = _required_positive_derivation_mapping(
        payload, "nist_element_density_g_cm3"
    )
    element_keys = set(composition)
    if set(element_mu_rho) != element_keys or set(element_density) != element_keys:
        raise ValueError(
            "thickness derivation composition and NIST element tables must have identical keys"
        )

    fractions = {element: wt_percent / 100.0 for element, wt_percent in composition.items()}
    expected_mu_rho = math.fsum(
        fractions[element] * element_mu_rho[element] for element in element_keys
    )
    expected_density = 1.0 / math.fsum(
        fractions[element] / element_density[element] for element in element_keys
    )
    recorded_mu_rho = _required_derivation_number(
        payload, "mixture_mass_attenuation_cm2_g", positive=True
    )
    alias_mu_rho = _required_derivation_number(
        payload, "mass_attenuation_cm2_g", positive=True
    )
    recorded_density = _required_derivation_number(
        payload, "ideal_mixture_density_g_cm3", positive=True
    )
    if not math.isclose(
        recorded_mu_rho, expected_mu_rho, rel_tol=1e-8, abs_tol=5e-7
    ):
        raise ValueError("thickness derivation mixture mass attenuation is inconsistent")
    if not math.isclose(
        alias_mu_rho, recorded_mu_rho, rel_tol=1e-12, abs_tol=1e-12
    ):
        raise ValueError("thickness derivation mass attenuation alias is inconsistent")
    if not math.isclose(
        recorded_density, expected_density, rel_tol=1e-8, abs_tol=5e-7
    ):
        raise ValueError("thickness derivation ideal mixture density is inconsistent")

    recorded_mu = _required_derivation_number(payload, "mu_cm_inv", positive=True)
    expected_mu = expected_mu_rho * expected_density
    if not math.isclose(recorded_mu, expected_mu, rel_tol=1e-8, abs_tol=5e-7):
        raise ValueError("thickness derivation linear mu is inconsistent")
    representative = _required_derivation_number(
        payload, "representative_transmission", positive=True
    )
    if representative >= 1:
        raise ValueError(
            "thickness derivation representative_transmission must be < 1"
        )
    fixed_thickness = _required_derivation_number(
        payload, "fixed_thickness_cm", positive=True
    )
    expected_thickness = -math.log(representative) / recorded_mu
    if not math.isclose(
        fixed_thickness, expected_thickness, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError("thickness derivation fixed thickness is inconsistent")

    statistics = payload.get("transmission_statistics")
    if not isinstance(statistics, dict):
        raise ValueError("thickness derivation transmission_statistics must be an object")
    count = statistics.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError(
            "thickness derivation transmission_statistics.count must be an integer > 0"
        )
    median = _required_derivation_number(
        statistics,
        "median",
        context="thickness derivation transmission_statistics",
        positive=True,
    )
    mad = _required_derivation_number(
        statistics,
        "mad",
        context="thickness derivation transmission_statistics",
        nonnegative=True,
    )
    p5 = _required_derivation_number(
        statistics,
        "p5",
        context="thickness derivation transmission_statistics",
        positive=True,
    )
    p95 = _required_derivation_number(
        statistics,
        "p95",
        context="thickness derivation transmission_statistics",
        positive=True,
    )
    if max(median, p5, p95) > 1 or not p5 <= median <= p95:
        raise ValueError("thickness derivation transmission quantiles are inconsistent")
    if not math.isclose(representative, median, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(
            "thickness derivation representative transmission does not equal median"
        )
    relative_span = statistics.get("relative_p5_p95_span")
    if relative_span is not None:
        recorded_span = _required_derivation_number(
            statistics,
            "relative_p5_p95_span",
            context="thickness derivation transmission_statistics",
            nonnegative=True,
        )
        expected_span = (p95 - p5) / median
        if not math.isclose(
            recorded_span, expected_span, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                "thickness derivation transmission relative span is inconsistent"
            )
    if mad > 1:
        raise ValueError("thickness derivation transmission MAD is inconsistent")

    warnings = payload.get("warnings")
    if not isinstance(warnings, list) or not all(
        isinstance(item, str) for item in warnings
    ):
        raise ValueError("thickness derivation warnings must be a list of strings")


def _load_run_control_inputs(config: BL19B2Abs2DConfig) -> RunControlInputs:
    inputs = RunControlInputs(
        include_manifest=_load_include_manifest(config),
        thickness_derivation=_load_thickness_derivation(config),
    )
    derivation = inputs.thickness_derivation
    if derivation is None:
        return inputs
    manifest = inputs.include_manifest
    if manifest is None:
        raise ValueError(
            "thickness derivation requires an include manifest for one sample folder"
        )
    folder = derivation.payload.get("folder")
    if not isinstance(folder, str) or not folder.strip():
        raise ValueError("thickness derivation must contain a non-empty folder field")
    normalized = folder.strip().replace("\\", "/")
    if "/" in normalized or normalized in {".", ".."}:
        raise ValueError("thickness derivation folder must be one relative directory name")
    input_folder = Path(config.input_root).resolve().name
    if normalized.casefold() != input_folder.casefold():
        raise ValueError(
            "thickness derivation folder does not match input_root: "
            f"{folder!r} vs {input_folder!r}"
        )
    _validate_thickness_derivation_physics(derivation.payload)
    return inputs


def _copy_control_input(
    *, content: bytes, sha256: str, target: Path, overwrite: bool
) -> Path:
    if target.exists():
        if not target.is_file() or _file_sha256(target) != sha256:
            if not overwrite:
                raise _PreMutationValidationError(
                    f"existing provenance input differs from current source: {target}"
                )
        else:
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = _staged_frame_path(target)
    staged.write_bytes(content)
    staged.replace(target)
    return target


def _copy_run_control_inputs(
    config: BL19B2Abs2DConfig,
    inputs: RunControlInputs,
) -> tuple[BL19B2Abs2DConfig, RunControlInputs]:
    target_dir = config.resolved_output_root() / "config" / "inputs"
    include = inputs.include_manifest
    derivation = inputs.thickness_derivation
    if include is not None:
        copied = _copy_control_input(
            content=include.content,
            sha256=include.sha256,
            target=target_dir / "include_manifest.csv",
            overwrite=config.overwrite,
        )
        include = replace(include, copied_path=copied)
    if derivation is not None:
        copied = _copy_control_input(
            content=derivation.content,
            sha256=derivation.sha256,
            target=target_dir / "thickness_derivation.json",
            overwrite=config.overwrite,
        )
        derivation = replace(derivation, copied_path=copied)
    copied_inputs = RunControlInputs(
        include_manifest=include, thickness_derivation=derivation
    )
    return (
        replace(
            config,
            include_manifest_path=(include.copied_path if include is not None else None),
            thickness_derivation_path=(
                derivation.copied_path if derivation is not None else None
            ),
        ),
        copied_inputs,
    )


def _control_inputs_signature_payload(inputs: RunControlInputs) -> dict[str, Any]:
    include = inputs.include_manifest
    derivation = inputs.thickness_derivation
    return {
        "include_manifest": (
            {"sha256": include.sha256, "row_count": len(include.relative_paths)}
            if include is not None
            else None
        ),
        "thickness_derivation": (
            {
                "sha256": derivation.sha256,
                "fixed_thickness_cm": derivation.fixed_thickness_cm,
                "payload": derivation.payload,
            }
            if derivation is not None
            else None
        ),
    }


def _control_inputs_provenance_payload(inputs: RunControlInputs) -> dict[str, Any]:
    payload = _control_inputs_signature_payload(inputs)
    include = inputs.include_manifest
    derivation = inputs.thickness_derivation
    if include is not None:
        payload["include_manifest"].update(
            {
                "source_path": str(include.source_path),
                "copied_path": str(include.copied_path or ""),
            }
        )
    if derivation is not None:
        payload["thickness_derivation"].update(
            {
                "source_path": str(derivation.source_path),
                "copied_path": str(derivation.copied_path or ""),
            }
        )
    return payload


def validate_config(config: BL19B2Abs2DConfig) -> RunControlInputs:
    """Validate BL19B2 configuration and return validated control inputs."""
    if (config.poni_path is None) == (config.pydidas_cali_yaml is None):
        raise ValueError("provide exactly one of poni_path or pydidas_cali_yaml")
    if not math.isfinite(float(config.alpha)) or float(config.alpha) <= 0:
        raise ValueError("alpha must be finite and > 0")
    if config.standard_thickness_cm is not None:
        thickness = float(config.standard_thickness_cm)
        if not math.isfinite(thickness) or thickness <= 0:
            raise ValueError("standard_thickness_cm must be finite and > 0")
    _resolve_standard_thickness_cm(config)
    _resolve_standard_reference_data(config.standard_key)
    has_mu = config.mu_cm_inv is not None
    has_fixed_thickness = config.sample_thickness_cm is not None
    if has_mu == has_fixed_thickness:
        raise ValueError("provide exactly one of mu_cm_inv or sample_thickness_cm")
    if has_mu and (
        not math.isfinite(float(config.mu_cm_inv)) or float(config.mu_cm_inv) <= 0
    ):
        raise ValueError("mu_cm_inv must be finite and > 0")
    if has_fixed_thickness and (
        not math.isfinite(float(config.sample_thickness_cm))
        or float(config.sample_thickness_cm) <= 0
    ):
        raise ValueError("sample_thickness_cm must be finite and > 0")
    if str(config.monitor_mode).strip().lower() not in {"rate", "integrated"}:
        raise ValueError("monitor_mode must be 'rate' or 'integrated'")
    polarization_factor = config.polarization_factor
    if polarization_factor is not None:
        if isinstance(polarization_factor, bool) or not isinstance(
            polarization_factor, (int, float, np.integer, np.floating)
        ):
            raise ValueError("polarization_factor must be finite and in [-1, 1]")
        polarization_factor = float(polarization_factor)
        if not math.isfinite(polarization_factor) or not -1.0 <= polarization_factor <= 1.0:
            raise ValueError("polarization_factor must be finite and in [-1, 1]")
    uncertainty_fields = (
        "transmission_abs_uncertainty",
        "monitor_relative_standard_uncertainty",
        "sample_thickness_relative_standard_uncertainty",
        "standard_thickness_relative_standard_uncertainty",
        "standard_transmission_abs_uncertainty",
        "standard_monitor_relative_standard_uncertainty",
        "calibration_background_monitor_relative_standard_uncertainty",
        "mu_relative_standard_uncertainty",
        "alpha_standard_uncertainty",
    )
    for field_name in uncertainty_fields:
        value = getattr(config, field_name)
        if value is not None and (not math.isfinite(float(value)) or float(value) < 0):
            raise ValueError(f"{field_name} must be finite and >= 0")
    if config.system_coverage_factor is not None and (
        not math.isfinite(float(config.system_coverage_factor))
        or float(config.system_coverage_factor) <= 0
    ):
        raise ValueError("system_coverage_factor must be finite and > 0")
    if has_mu and config.sample_thickness_relative_standard_uncertainty is not None:
        raise ValueError(
            "sample_thickness_relative_standard_uncertainty requires sample_thickness_cm"
        )
    if has_fixed_thickness and config.mu_relative_standard_uncertainty is not None:
        raise ValueError("mu_relative_standard_uncertainty requires mu_cm_inv")
    load_controls = _facade_attr("_load_run_control_inputs", _load_run_control_inputs)
    control_inputs = load_controls(config)
    q_lo, q_hi = config.q_window
    if not (math.isfinite(float(q_lo)) and math.isfinite(float(q_hi)) and q_lo < q_hi):
        raise ValueError("q_window must contain finite increasing values")
    if int(config.npt) <= 0:
        raise ValueError("npt must be > 0")
    if str(config.dtype).strip().lower() not in {"float32", "float64"}:
        raise ValueError("dtype must be 'float32' or 'float64'")
    if config.max_frames is not None:
        if isinstance(config.max_frames, (bool, np.bool_)) or int(config.max_frames) < 0:
            raise ValueError("max_frames must be a non-negative integer")
    if (
        not math.isfinite(float(config.dark_hot_pixel_threshold))
        or config.dark_hot_pixel_threshold < 0
    ):
        raise ValueError("dark_hot_pixel_threshold must be finite and >= 0")
    normalize_compute_backend(config.compute)
    resolve_workers(config.workers, n_items=1, gpu_active=False)
    return control_inputs
