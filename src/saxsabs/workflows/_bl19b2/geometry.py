"""BL19B2 TIFF/pydidas geometry, header parsing, mask, and PONI helpers."""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from saxsabs.constants import HC_KEV_A
from saxsabs.core.calibration_profile import CalibrationAssetCache
from saxsabs.core.detector_reduction import normalize_detector_frame, validate_blank_transmission
from saxsabs.core.normalization import compute_norm_factor as _core_compute_norm_factor
from saxsabs.io.detector_images import load_detector_pixels
from .common import (
    BACKGROUND_TRANSMISSION_TOLERANCE,
    BEAM_CENTER_TOLERANCE_PX,
    BL19B2Abs2DConfig,
    BL19B2Header,
    DEFAULT_MAX_BEER_LAMBERT_TRANSMISSION,
    DEFAULT_MIN_BEER_LAMBERT_TRANSMISSION,
    DetectorSourceSnapshot,
    EXCLUDED_PREFIXES,
    EXCLUDED_SAMPLE_PARTS,
    FrameClassification,
    INSTRUMENT_RELATIVE_TOLERANCE,
    MaskInfo,
    OutputPaths,
    PydidasCalibration,
    ReferencePaths,
    SCHEMA_VERSION,
    SourceChangedDuringReadError,
    _PreMutationValidationError,
    _facade_attr,
    _file_sha256,
    _header_identity,
    _is_finite_positive,
    _mask_checksum,
    _stable_file_fingerprint,
    _staged_frame_path,
    _write_edf_array,
)


_FIELD_RE = re.compile(
    r"#\s*([^=#:\r\n]+?)\s*(?:=|:)\s*([^#\r\n]+)"
    r"|#\s*(Exposure_time|Exposure_period|Pixel_size)\s+([^#\r\n]+)",
    re.IGNORECASE,
)

_STRICT_FLOAT_PATTERN = re.compile(
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)


def _parse_float(raw: Any) -> float | None:
    if raw is None:
        return None
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(raw))
    if match is None:
        return None
    try:
        value = float(match.group(0))
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def _parse_strict_float(raw: Any) -> float | None:
    """Parse one complete finite numeric token without accepting unit text."""

    if raw is None:
        return None
    text = str(raw).strip()
    if not text or _STRICT_FLOAT_PATTERN.fullmatch(text) is None:
        return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _parse_required_float(fields: dict[str, str], key: str, path: Path) -> float:
    value = _parse_strict_float(fields.get(key))
    if value is None:
        raise ValueError(f"{path} missing numeric {key}")
    return value


def _parse_required_positive_float(fields: dict[str, str], key: str, path: Path) -> float:
    value = _parse_required_float(fields, key, path)
    if value <= 0:
        raise ValueError(f"{path} {key} must be finite and > 0")
    return value


def _parse_optional_strict_float(
    fields: dict[str, str], key: str, path: Path
) -> float | None:
    raw = fields.get(key)
    if raw is None or not str(raw).strip():
        return None
    value = _parse_strict_float(raw)
    if value is None:
        raise ValueError(f"{path} invalid numeric {key}")
    return value


def _norm_key(key: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", str(key).upper())


def _strip_yaml_inline_comment(value: str) -> str:
    """Strip an unquoted YAML comment while preserving ``#`` in quotes."""

    quote: str | None = None
    index = 0
    while index < len(value):
        char = value[index]
        if quote is None:
            if char in {"'", '"'}:
                quote = char
            elif char == "#" and (index == 0 or value[index - 1].isspace()):
                return value[:index].rstrip()
        elif quote == "'":
            if char == "'":
                if index + 1 < len(value) and value[index + 1] == "'":
                    index += 2
                    continue
                quote = None
        else:
            if char == "\\":
                index += 2
                continue
            if char == '"':
                quote = None
        index += 1
    return value.strip()


def _read_flat_yaml(path: str | Path) -> dict[str, str]:
    yaml_path = Path(path)
    fields: dict[str, str] = {}
    for raw_line in yaml_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        clean_value = _strip_yaml_inline_comment(value.strip())
        fields[key.strip()] = clean_value.strip().strip("'\"")
    return fields


def _resolve_yaml_path(raw: str | None, yaml_path: Path) -> Path | None:
    if raw is None:
        return None
    raw_text = str(raw).strip().strip("'\"")
    if not raw_text or raw_text == "." or raw_text.lower() in {"none", "null"}:
        return None
    path = Path(raw_text)
    if path.is_absolute():
        return path
    return yaml_path.parent / path


def parse_pydidas_cali_yaml(path: str | Path) -> PydidasCalibration:
    """Parse a flat pydidas calibration YAML file and convert units for pyFAI PONI."""
    yaml_path = Path(path)
    fields = _read_flat_yaml(yaml_path)
    distance_m = _parse_required_positive_float(fields, "detector_dist", yaml_path)
    pixel_x_um = _parse_required_positive_float(fields, "detector_pxsizex", yaml_path)
    pixel_y_um = _parse_required_positive_float(fields, "detector_pxsizey", yaml_path)
    wavelength_angstrom = _parse_required_positive_float(fields, "xray_wavelength", yaml_path)
    rot1 = _parse_optional_strict_float(fields, "detector_rot1", yaml_path)
    rot2 = _parse_optional_strict_float(fields, "detector_rot2", yaml_path)
    rot3 = _parse_optional_strict_float(fields, "detector_rot3", yaml_path)
    return PydidasCalibration(
        source_path=yaml_path,
        detector_name=fields.get("detector_name", "Pilatus 2M"),
        distance_m=distance_m,
        poni1_m=_parse_required_float(fields, "detector_poni1", yaml_path),
        poni2_m=_parse_required_float(fields, "detector_poni2", yaml_path),
        pixel1_m=round(pixel_y_um * 1e-6, 12),
        pixel2_m=round(pixel_x_um * 1e-6, 12),
        rot1=0.0 if rot1 is None else rot1,
        rot2=0.0 if rot2 is None else rot2,
        rot3=0.0 if rot3 is None else rot3,
        wavelength_m=round(wavelength_angstrom * 1e-10, 23),
        mask_path=_resolve_yaml_path(fields.get("detector_mask_file"), yaml_path),
    )


def _poni_detector_name(detector_name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "", detector_name)
    if normalized.lower() == "pilatus2m":
        return "Pilatus2M"
    return normalized or "Pilatus2M"


def _render_pydidas_poni(cali_yaml: str | Path) -> str:
    geometry = parse_pydidas_cali_yaml(cali_yaml)
    detector_config = {"pixel1": geometry.pixel1_m, "pixel2": geometry.pixel2_m}
    return "\n".join(
        [
            "# Nota: C-Order, 1 refers to the Y axis, 2 to the X axis",
            f"# Calibration imported from {geometry.source_path}",
            "poni_version: 2",
            f"Detector: {_poni_detector_name(geometry.detector_name)}",
            f"Detector_config: {json.dumps(detector_config)}",
            f"Distance: {geometry.distance_m:.17g}",
            f"Poni1: {geometry.poni1_m:.17g}",
            f"Poni2: {geometry.poni2_m:.17g}",
            f"Rot1: {geometry.rot1:.17g}",
            f"Rot2: {geometry.rot2:.17g}",
            f"Rot3: {geometry.rot3:.17g}",
            f"Wavelength: {geometry.wavelength_m:.12g}",
            "",
            "# This file was generated by SAXSAbs from pydidas Cali.yaml.",
            "",
        ]
    )


def write_pydidas_poni(cali_yaml: str | Path, poni_path: str | Path) -> Path:
    """Write a pyFAI PONI file from pydidas calibration YAML."""
    rendered = _render_pydidas_poni(cali_yaml)
    target = Path(poni_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    return target


def parse_bl19b2_description(description: str) -> BL19B2Header:
    """Parse BL19B2 Pilatus TIFF ImageDescription text."""
    text = str(description or "").replace("\x00", "\n").replace("\r", "\n")
    fields: dict[str, str] = {}
    for match in _FIELD_RE.finditer(text):
        if match.group(1):
            key = match.group(1).strip()
            value = match.group(2).strip()
        else:
            key = match.group(3).strip()
            value = match.group(4).strip()
        fields[_norm_key(key)] = value

    return BL19B2Header(
        exposure_s=_parse_float(fields.get("EXPOSURETIME")),
        monitor=_parse_float(fields.get("MON")),
        transmission=_parse_float(fields.get("ABS")),
        energy_kev=_parse_float(fields.get("E0")),
        distance_mm=_parse_float(fields.get("CAML")),
        beam_x_px=_parse_float(fields.get("DRTX")),
        beam_y_px=_parse_float(fields.get("DRTY")),
        pixel_size_m=_parse_float(fields.get("PIXELSIZE")),
        raw_fields=fields,
    )


def read_tiff_header(path: str | Path) -> BL19B2Header:
    """Read BL19B2 header fields from a TIFF file without loading all pixels."""
    try:
        import tifffile
    except ImportError as exc:  # pragma: no cover
        raise ImportError("tifffile is required for BL19B2 TIFF header scanning") from exc

    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        tag = page.tags.get("ImageDescription")
        if tag is None:
            description = ""
        elif isinstance(tag.value, (bytes, bytearray)):
            description = bytes(tag.value).decode("utf-8", errors="replace")
        else:
            description = str(tag.value)
    return parse_bl19b2_description(description)


def read_detector_image(path: str | Path) -> np.ndarray:
    """Read a detector image using the shared copy-and-close loader."""
    try:
        return load_detector_pixels(path)
    except ImportError as exc:  # pragma: no cover
        raise ImportError("fabio is required for BL19B2 detector image reading") from exc


def _source_identity(path: str | Path, header: BL19B2Header | None = None) -> dict[str, Any]:
    """Capture a stable source identity without loading detector pixels."""
    source = Path(path)
    fingerprint_fn = _facade_attr("_stable_file_fingerprint", _stable_file_fingerprint)
    read_header_fn = _facade_attr("read_tiff_header", read_tiff_header)
    if header is None:
        before = fingerprint_fn(source)
        parsed_header = read_header_fn(source)
        after = fingerprint_fn(source)
        if before != after:
            raise SourceChangedDuringReadError(
                f"detector source changed while its header was being read: {source}"
            )
        fingerprint = after
    else:
        parsed_header = header
        fingerprint = fingerprint_fn(source)
    return {
        "sha256": fingerprint["sha256"],
        "size_bytes": fingerprint["size_bytes"],
        "header": _header_identity(parsed_header),
    }


def capture_detector_source(path: str | Path) -> DetectorSourceSnapshot:
    """Read pixels/header and bind them to one stable, content-hashed source state."""
    source = Path(path)
    fingerprint_fn = _facade_attr("_stable_file_fingerprint", _stable_file_fingerprint)
    read_header_fn = _facade_attr("read_tiff_header", read_tiff_header)
    read_image_fn = _facade_attr("read_detector_image", read_detector_image)
    before = fingerprint_fn(source)
    header = read_header_fn(source)
    image = np.array(read_image_fn(source), dtype=np.float64, copy=True, order="C")
    after = fingerprint_fn(source)
    if before != after:
        raise SourceChangedDuringReadError(
            f"detector source changed while pixels/header were being read: {source}"
        )
    identity = {
        "sha256": after["sha256"],
        "size_bytes": after["size_bytes"],
        "header": _header_identity(header),
    }
    return DetectorSourceSnapshot(
        path=source,
        image=image,
        header=header,
        identity=identity,
    )


def classify_sample_frame(
    header: BL19B2Header,
    *,
    beer_lambert_thickness: bool = True,
    transmission_abs_uncertainty: float | None = None,
) -> FrameClassification:
    """Return whether a sample frame has enough metadata for cm^-1 output."""
    missing: list[str] = []
    if not _is_finite_positive(header.exposure_s):
        missing.append("Exposure_time")
    if not _is_finite_positive(header.monitor):
        missing.append("MON")
    if not _is_finite_positive(header.transmission):
        missing.append("ABS/transmission")
    if missing:
        return FrameClassification("rejected", "missing or invalid " + ", ".join(missing))

    assert header.transmission is not None
    if header.transmission > 1.0:
        return FrameClassification(
            "rejected",
            f"transmission ABS must be <= 1 for sample frames, got {header.transmission:.6g}",
        )
    if beer_lambert_thickness:
        try:
            estimate_thickness_cm(
                header.transmission,
                1.0,
                transmission_abs_uncertainty=transmission_abs_uncertainty,
            )
        except ValueError as exc:
            return FrameClassification("rejected", str(exc))
    return FrameClassification("ok")


def estimate_thickness_cm(
    transmission: float,
    mu_cm_inv: float,
    *,
    transmission_abs_uncertainty: float | None = None,
) -> np.float64:
    """Estimate thickness from Beer-Lambert law: d = -ln(T) / mu."""
    t = float(transmission)
    mu = float(mu_cm_inv)
    if not math.isfinite(t) or t <= 0 or t >= 1:
        raise ValueError(f"transmission must satisfy 0 < T < 1, got {transmission!r}")
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError(f"mu_cm_inv must be finite and > 0, got {mu_cm_inv!r}")
    if transmission_abs_uncertainty is None:
        if not (
            DEFAULT_MIN_BEER_LAMBERT_TRANSMISSION
            < t
            < DEFAULT_MAX_BEER_LAMBERT_TRANSMISSION
        ):
            raise ValueError(
                "Beer-Lambert thickness is ill-conditioned for transmission "
                f"T={t:.10g}; provide a fixed sample thickness or a measured transmission "
                "uncertainty"
            )
    else:
        u_t = float(transmission_abs_uncertainty)
        if not math.isfinite(u_t) or u_t < 0:
            raise ValueError("transmission_abs_uncertainty must be finite and >= 0")
        if t <= 3.0 * u_t or 1.0 - t <= 3.0 * u_t:
            raise ValueError(
                "Beer-Lambert thickness is ill-conditioned: both T and attenuation (1-T) "
                "must exceed three times transmission_abs_uncertainty"
            )
    return np.float64(-math.log(t) / mu)


def compute_norm_factor(
    exposure_s: float,
    monitor: float,
    transmission: float,
    monitor_mode: str = "rate",
) -> float:
    """Compute normalization for a rate or exposure-integrated monitor."""
    exp_v = float(exposure_s)
    mon_v = float(monitor)
    trans_v = float(transmission)
    if not all(math.isfinite(v) and v > 0 for v in (exp_v, mon_v, trans_v)):
        raise ValueError("exposure_s, monitor, and transmission must be finite and > 0")
    norm = _core_compute_norm_factor(exp_v, mon_v, trans_v, monitor_mode)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError(
            "exposure_s, monitor, and transmission must define a positive normalization"
        )
    return float(norm)


def subtract_dark_for_exposure(
    image: np.ndarray,
    dark: np.ndarray,
    *,
    image_exposure_s: float,
    dark_exposure_s: float,
) -> np.ndarray:
    """Subtract a dark image after scaling it to the image exposure time."""
    img = np.asarray(image, dtype=np.float64)
    dark_arr = np.asarray(dark, dtype=np.float64)
    if img.shape != dark_arr.shape:
        raise ValueError(f"dark shape mismatch: {dark_arr.shape} vs {img.shape}")
    exp_v = float(image_exposure_s)
    dark_exp_v = float(dark_exposure_s)
    if not (math.isfinite(exp_v) and exp_v > 0):
        raise ValueError("image_exposure_s must be finite and > 0")
    if not (math.isfinite(dark_exp_v) and dark_exp_v > 0):
        raise ValueError("dark_exposure_s must be finite and > 0")
    return img - dark_arr * (exp_v / dark_exp_v)


def normalize_dark_corrected_image(
    image: np.ndarray,
    dark: np.ndarray,
    *,
    image_exposure_s: float,
    dark_exposure_s: float,
    monitor: float,
    transmission: float,
    monitor_mode: str = "rate",
    policy: Any | None = None,
) -> tuple[np.ndarray, float]:
    result = normalize_detector_frame(
        image,
        dark,
        image_exposure_s=image_exposure_s,
        dark_exposure_s=dark_exposure_s,
        monitor=monitor,
        transmission=transmission,
        monitor_mode=monitor_mode,
        policy=policy,
    )
    return result.image, result.normalization_factor


def _background_transmission(header: BL19B2Header) -> tuple[float, list[str]]:
    warnings: list[str] = []
    trans = header.transmission
    try:
        measured = validate_blank_transmission(
            trans,
            tolerance=BACKGROUND_TRANSMISSION_TOLERANCE,
        )
    except ValueError as exc:
        raise ValueError(
            f"check the background definition before absolute calibration: {exc}"
        ) from exc
    deviation = abs(measured - 1.0)
    if deviation > 0:
        warnings.append(
            f"BG ABS={measured:.6g} recorded for QC only; background transmission is not applied"
        )
    return 1.0, warnings


def _require_close(
    *,
    label: str,
    measured: float,
    expected: float,
    relative_tolerance: float | None = None,
    absolute_tolerance: float | None = None,
) -> None:
    if relative_tolerance is not None:
        tolerance = relative_tolerance * max(abs(expected), np.finfo(float).tiny)
    elif absolute_tolerance is not None:
        tolerance = absolute_tolerance
    else:  # pragma: no cover - internal contract
        raise ValueError("an instrument consistency tolerance is required")
    if abs(measured - expected) > tolerance:
        raise ValueError(
            f"{label} mismatch: measured {measured:.10g}, expected {expected:.10g}, "
            f"tolerance {tolerance:.6g}"
        )


def validate_instrument_consistency(
    header: BL19B2Header,
    *,
    image_shape: tuple[int, ...],
    integrator: Any,
    label: str,
    reference_header: BL19B2Header | None = None,
    relative_tolerance: float = INSTRUMENT_RELATIVE_TOLERANCE,
    beam_center_tolerance_px: float = BEAM_CENTER_TOLERANCE_PX,
) -> tuple[str, ...]:
    """Validate a BL19B2 frame against its PONI geometry and optional standard header.

    Image/PONI shape and all scientific header fields are mandatory for formal
    absolute-intensity output.
    """
    shape = tuple(int(v) for v in image_shape)
    if len(shape) != 2 or any(v <= 0 for v in shape):
        raise ValueError(f"{label} detector image must have a positive 2D shape")
    detector = getattr(integrator, "detector", None)
    poni_shape = getattr(detector, "shape", None)
    if poni_shape is None:
        poni_shape = getattr(detector, "max_shape", None)
    if poni_shape is None:
        raise ValueError(
            "PONI detector shape is missing; instrument consistency cannot be verified"
        )
    poni_shape_tuple = tuple(int(v) for v in poni_shape)
    if shape != poni_shape_tuple:
        raise ValueError(
            f"{label} shape mismatch: image {shape}, PONI detector {poni_shape_tuple}"
        )

    rel_tol = float(relative_tolerance)
    beam_tol = float(beam_center_tolerance_px)
    if not math.isfinite(rel_tol) or rel_tol <= 0:
        raise ValueError("relative_tolerance must be finite and > 0")
    if not math.isfinite(beam_tol) or beam_tol <= 0:
        raise ValueError("beam_center_tolerance_px must be finite and > 0")

    distance_m = float(getattr(integrator, "dist", math.nan))
    wavelength_m = float(getattr(integrator, "wavelength", math.nan))
    pixel_y_m = float(getattr(detector, "pixel1", math.nan))
    pixel_x_m = float(getattr(detector, "pixel2", math.nan))
    try:
        fit2d = integrator.getFit2D()
        poni_beam_x = float(fit2d["centerX"])
        poni_beam_y = float(fit2d["centerY"])
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "PONI beam center is missing; instrument consistency cannot be verified"
        ) from exc
    positive_poni_values = (distance_m, wavelength_m, pixel_y_m, pixel_x_m)
    if not all(
        math.isfinite(value) and value > 0 for value in positive_poni_values
    ) or not all(
        math.isfinite(value) and value >= 0 for value in (poni_beam_x, poni_beam_y)
    ):
        raise ValueError("PONI geometry contains missing or non-positive instrument values")
    poni_energy_kev = HC_KEV_A / (wavelength_m * 1.0e10)

    warnings: list[str] = []
    fields = (
        ("energy_kev", header.energy_kev, poni_energy_kev, rel_tol, None),
        ("distance_mm", header.distance_mm, distance_m * 1000.0, rel_tol, None),
        ("pixel_size_m/y", header.pixel_size_m, pixel_y_m, rel_tol, None),
        ("pixel_size_m/x", header.pixel_size_m, pixel_x_m, rel_tol, None),
        ("beam_x_px", header.beam_x_px, poni_beam_x, None, beam_tol),
        ("beam_y_px", header.beam_y_px, poni_beam_y, None, beam_tol),
    )
    for field_name, measured, expected, relative, absolute in fields:
        if measured is None:
            raise ValueError(
                f"{label} {field_name} is missing; instrument consistency cannot be verified"
            )
        _require_close(
            label=f"{label} {field_name} vs PONI",
            measured=float(measured),
            expected=float(expected),
            relative_tolerance=relative,
            absolute_tolerance=absolute,
        )

    if reference_header is not None:
        reference_fields = (
            ("energy_kev", header.energy_kev, reference_header.energy_kev, rel_tol, None),
            ("distance_mm", header.distance_mm, reference_header.distance_mm, rel_tol, None),
            ("pixel_size_m", header.pixel_size_m, reference_header.pixel_size_m, rel_tol, None),
            ("beam_x_px", header.beam_x_px, reference_header.beam_x_px, None, beam_tol),
            ("beam_y_px", header.beam_y_px, reference_header.beam_y_px, None, beam_tol),
        )
        for field_name, measured, expected, relative, absolute in reference_fields:
            if measured is None or expected is None:
                raise ValueError(
                    f"{label} {field_name} vs standard is missing; instrument consistency "
                    "cannot be verified"
                )
            _require_close(
                label=f"{label} {field_name} vs standard",
                measured=float(measured),
                expected=float(expected),
                relative_tolerance=relative,
                absolute_tolerance=absolute,
            )
    return tuple(warnings)


def is_sample_tiff(path: str | Path, input_root: str | Path) -> bool:
    p = Path(path)
    if p.suffix.lower() not in (".tif", ".tiff"):
        return False
    try:
        rel = p.relative_to(Path(input_root))
    except ValueError:
        rel = p
    parts = [part.lower() for part in rel.parts[:-1]]
    if any(part in EXCLUDED_SAMPLE_PARTS for part in parts):
        return False
    return not any(part.startswith(EXCLUDED_PREFIXES) for part in parts)


def build_output_paths(
    source: str | Path, *, input_root: str | Path, output_root: str | Path
) -> OutputPaths:
    source_path = Path(source)
    root = Path(input_root)
    out = Path(output_root)
    rel_parent = source_path.parent.relative_to(root)
    stem = source_path.stem
    return OutputPaths(
        h5=out / "images_h5" / rel_parent / f"{stem}_abs2d_cm-1.h5",
        edf=out / "images_edf" / rel_parent / f"{stem}_abs2d_cm-1.edf",
        metadata=out / "metadata" / rel_parent / f"{stem}_abs2d.json",
        preview=out / "previews" / rel_parent / f"{stem}_preview.png",
    )


def validate_output_collisions(
    sample_paths: list[Path],
    *,
    input_root: str | Path,
    output_root: str | Path,
) -> None:
    """Reject distinct inputs which would overwrite one generated output set.

    TIFF and TIFF-with-extra-suffix are both accepted by the BL19B2 scanner, but
    ``Path.stem`` maps ``frame.tif`` and ``frame.tiff`` to the same generated
    names.  This check is intentionally performed before any output directory or
    provenance artifact is created.
    """
    collisions: dict[Path, list[Path]] = {}
    for source in sample_paths:
        paths = build_output_paths(
            source,
            input_root=input_root,
            output_root=output_root,
        )
        for target in (paths.h5, paths.edf, paths.metadata, paths.preview):
            collisions.setdefault(target.resolve(), []).append(Path(source))
    duplicate_targets = {
        target: sources
        for target, sources in collisions.items()
        if len({source.resolve() for source in sources}) > 1
    }
    if not duplicate_targets:
        return
    details = []
    for target, sources in sorted(duplicate_targets.items(), key=lambda item: str(item[0])):
        names = ", ".join(str(source) for source in sources)
        details.append(f"{target}: {names}")
    raise ValueError(
        "generated output collision: different input names map to the same output "
        "stem; rename one input or choose a different input layout before writing. "
        + " | ".join(details)
    )


def _resolve_mask_path(
    ref: Path,
    *,
    mask_path: str | Path | None = None,
    pydidas_cali_yaml: str | Path | None = None,
) -> Path | None:
    if mask_path is not None:
        explicit = Path(mask_path)
        if not explicit.is_file():
            raise FileNotFoundError(f"explicit BL19B2 mask must be a file: {explicit}")
        return explicit
    if pydidas_cali_yaml is not None:
        yaml_path = Path(pydidas_cali_yaml)
        fields = _read_flat_yaml(yaml_path)
        yaml_mask = _resolve_yaml_path(fields.get("detector_mask_file"), yaml_path)
        if yaml_mask is not None and yaml_mask.is_file():
            return yaml_mask
    for name in ("MASK_file.edf", "Mask.edf", "mask.edf"):
        candidate = ref / name
        if candidate.is_file():
            return candidate
    return None


def _resolve_reference_file(
    input_root: Path,
    default_path: Path,
    explicit_path: str | Path | None,
    label: str,
    *,
    required: bool,
) -> Path | None:
    if explicit_path is None:
        path = default_path
    else:
        path = Path(explicit_path)
        if not path.is_absolute():
            path = input_root / path

    if path.is_file():
        return path
    if required or explicit_path is not None:
        raise FileNotFoundError(f"Missing BL19B2 {label} reference file: {path}")
    return None


def find_reference_paths(
    input_root: str | Path,
    *,
    mask_path: str | Path | None = None,
    pydidas_cali_yaml: str | Path | None = None,
    dark_path: str | Path | None = None,
    background_path: str | Path | None = None,
    standard_path: str | Path | None = None,
    direct_path: str | Path | None = None,
) -> ReferencePaths:
    root = Path(input_root)
    ref = root / "reference_saxs"
    paths = ReferencePaths(
        dark=_resolve_reference_file(
            root, ref / "dark001.tif", dark_path, "dark", required=True
        ),
        background=_resolve_reference_file(
            root,
            ref / "BG001.tif",
            background_path,
            "background",
            required=True,
        ),
        standard=_resolve_reference_file(
            root, ref / "GC001.tif", standard_path, "standard", required=True
        ),
        direct=_resolve_reference_file(
            root, ref / "drt001.tif", direct_path, "direct-beam", required=False
        ),
        mask=_resolve_mask_path(
            ref, mask_path=mask_path, pydidas_cali_yaml=pydidas_cali_yaml
        ),
    )
    missing = [
        str(path)
        for path in (paths.dark, paths.background, paths.standard)
        if not Path(path).exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required BL19B2 reference file(s): " + "; ".join(missing)
        )
    return paths


def build_combined_mask(
    detector_mask: np.ndarray | None,
    user_mask: np.ndarray | None,
    dark: np.ndarray,
    *,
    dark_hot_pixel_threshold: float = 10.0,
) -> tuple[np.ndarray, dict[str, int]]:
    dark_arr = np.asarray(dark, dtype=np.float64)
    if detector_mask is None:
        det_mask = np.zeros(dark_arr.shape, dtype=bool)
    else:
        det_mask = np.asarray(detector_mask) != 0
        if det_mask.shape != dark_arr.shape:
            raise ValueError(
                f"detector mask shape mismatch: {det_mask.shape} vs {dark_arr.shape}"
            )
    if user_mask is None:
        usr_mask = np.zeros(dark_arr.shape, dtype=bool)
    else:
        usr_mask = np.asarray(user_mask) != 0
        if usr_mask.shape != dark_arr.shape:
            raise ValueError(f"user mask shape mismatch: {usr_mask.shape} vs {dark_arr.shape}")
    hot_threshold = float(dark_hot_pixel_threshold)
    if not math.isfinite(hot_threshold) or hot_threshold < 0:
        raise ValueError("dark_hot_pixel_threshold must be finite and >= 0")
    dark_hot = np.abs(dark_arr) > hot_threshold
    combined = (usr_mask | det_mask | dark_hot).astype(np.uint8)
    return combined, {
        "user_mask_pixels": int(np.count_nonzero(usr_mask)),
        "detector_mask_pixels": int(np.count_nonzero(det_mask)),
        "dark_hot_pixels": int(np.count_nonzero(dark_hot)),
        "combined_mask_pixels": int(np.count_nonzero(combined)),
    }


def load_and_write_mask(
    *,
    safe_poni_path: Path,
    dark: np.ndarray,
    reference_paths: ReferencePaths,
    config: BL19B2Abs2DConfig,
    asset_cache: CalibrationAssetCache | None = None,
) -> MaskInfo:
    if asset_cache is not None:
        ai = asset_cache.get_integrator(safe_poni_path)
    else:
        try:
            import pyFAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pyFAI is required for BL19B2 mask export") from exc
        ai = pyFAI.load(str(safe_poni_path))
    detector_mask = getattr(ai.detector, "mask", None)
    user_mask: np.ndarray | None = None
    user_mask_path: Path | None = None
    read_image_fn = _facade_attr("read_detector_image", read_detector_image)
    if reference_paths.mask is not None and reference_paths.mask.is_file():
        user_mask_path = reference_paths.mask
        user_mask = read_image_fn(user_mask_path)
    mask, counts = build_combined_mask(
        detector_mask,
        user_mask,
        dark,
        dark_hot_pixel_threshold=config.dark_hot_pixel_threshold,
    )
    out_root = config.resolved_output_root()
    npy_path = out_root / "masks" / "bl19b2_mask.npy"
    edf_path = out_root / "masks" / "bl19b2_mask.edf"
    checksum = _mask_checksum(mask)
    if not config.overwrite and (npy_path.exists() or edf_path.exists()):
        if not npy_path.is_file() or not edf_path.is_file():
            raise _PreMutationValidationError(
                "incomplete existing BL19B2 mask files with overwrite=False; "
                "use a new output root or explicitly enable overwrite"
            )
        try:
            existing_npy = np.load(npy_path, allow_pickle=False)
            existing_edf = load_detector_pixels(edf_path, dtype=None)
        except Exception as exc:
            raise _PreMutationValidationError(
                f"existing BL19B2 mask is unreadable with overwrite=False: {exc}"
            ) from exc
        if _mask_checksum(existing_npy) != checksum or _mask_checksum(existing_edf) != checksum:
            raise _PreMutationValidationError(
                "existing BL19B2 mask differs from the current run configuration; "
                "use a new output root or explicitly enable overwrite"
            )
    else:
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        staged_npy = _staged_frame_path(npy_path)
        staged_edf = _staged_frame_path(edf_path)
        try:
            np.save(staged_npy, mask)
            _write_edf_array(
                staged_edf,
                mask,
                header={
                    "SAXSAbsSchema": SCHEMA_VERSION,
                    "MaskConvention": "pyFAI: 0=valid, 1=masked",
                    "MaskSources": "user mask + pyFAI detector mask + abs(dark) > threshold",
                    "DarkHotPixelThreshold": f"{float(config.dark_hot_pixel_threshold):.10g}",
                },
            )
            staged_npy.replace(npy_path)
            staged_edf.replace(edf_path)
        finally:
            staged_npy.unlink(missing_ok=True)
            staged_edf.unlink(missing_ok=True)
    return MaskInfo(
        mask=mask,
        npy_path=npy_path,
        edf_path=edf_path,
        checksum_sha256=checksum,
        user_mask_path=user_mask_path,
        user_mask_pixels=counts["user_mask_pixels"],
        detector_mask_pixels=counts["detector_mask_pixels"],
        dark_hot_pixels=counts["dark_hot_pixels"],
        combined_mask_pixels=counts["combined_mask_pixels"],
        dark_hot_pixel_threshold=float(config.dark_hot_pixel_threshold),
    )


def _copy_poni_to_safe_path(config: BL19B2Abs2DConfig) -> Path:
    out_root = config.resolved_output_root()
    target_dir = out_root / "config" / "geometry"
    target = target_dir / "BL19B2_SAXS_Califile.poni"

    if config.pydidas_cali_yaml is not None:
        desired_text = _render_pydidas_poni(config.pydidas_cali_yaml)
        if target.exists() and not config.overwrite:
            if target.read_text(encoding="utf-8") != desired_text:
                raise _PreMutationValidationError(
                    "existing safe PONI differs from the current pydidas calibration; "
                    "use a new output root or explicitly enable overwrite"
                )
            return target
        target_dir.mkdir(parents=True, exist_ok=True)
        staged = _staged_frame_path(target)
        try:
            staged.write_text(desired_text, encoding="utf-8")
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
        return target

    assert config.poni_path is not None
    source = Path(config.poni_path)
    if not source.is_file():
        raise FileNotFoundError(f"PONI file not found or not a regular file: {source}")
    if target.exists() and not config.overwrite:
        if _file_sha256(source) != _file_sha256(target):
            raise _PreMutationValidationError(
                "existing safe PONI differs from the current source PONI; "
                "use a new output root or explicitly enable overwrite"
            )
        return target
    target_dir.mkdir(parents=True, exist_ok=True)
    staged = _staged_frame_path(target)
    try:
        shutil.copy2(source, staged)
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    return target
