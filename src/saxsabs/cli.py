"""Command-line interface for headless SAXS calibration operations.

Provides thirteen subcommands: six small utilities, four reusable intelligent
calibration-system commands (discover, profile-inspect, calibrate-1d-batch,
calibrate-2d-batch), the ``hardware`` compute/GPU diagnostic & benchmark
command, plus the safe BL19B2 workflow and its explicit v1 migration entry.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

from . import __version__
from .core.buffer_subtraction import subtract_buffer
from .core.compute import (
    ENV_WORKERS,
    VALID_COMPUTE_BACKENDS,
    detect_compute_capabilities,
    parse_workers_arg,
    resolve_compute_policy,
    resolve_workers,
    run_hardware_benchmark,
)
from .core.fluorescence_subtraction import subtract_fluorescence
from .core.calibration import estimate_k_factor_robust
from .core.intensity_state import (
    IntensityState,
    assess_intensity_state,
    is_cm_inv_intensity_unit,
    require_relative_input_for_absolute_scaling,
)
from .core.normalization import compute_norm_factor
from .io.parsers import (
    _attach_intensity_arrays,
    _clean_column_name,
    _intensity_column_score,
    _q_column_score,
    _read_profile_with_table,
    _unit_delimiters_are_balanced,
    has_explicit_q_unit_hint as _has_explicit_q_unit_hint,
    is_bare_q_length_header as _is_bare_q_length_header,
    parse_header_values,
    profile_intensity,
    profile_uncertainty,
    read_external_1d_profile,
    canonicalize_q_unit,
    infer_q_unit_from_column,
    q_column_unit_hint,
    q_axis_kind,
)


def _die(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


_EXPECTED_INPUT_ERRORS = (OSError, UnicodeError, ValueError, TypeError, ImportError)


def _available_columns_message(columns: list[object]) -> str:
    return "Available columns: " + ", ".join(str(col) for col in columns)


def _resolve_column(
    columns: list[object],
    requested: str | None,
    role: str,
    profile_label: str,
) -> object:
    if requested:
        if requested in columns:
            return requested
        requested_clean = _clean_column_name(requested)
        matches = [col for col in columns if _clean_column_name(col) == requested_clean]
        if role == "intensity" and requested_clean == "i":
            matches.extend(
                col
                for col in columns
                if re.fullmatch(
                    r"i\s*(?:[([{][^()\[\]{}]*[)\]}])?", str(col).strip(), re.IGNORECASE
                )
                and col not in matches
            )
        if len(matches) == 1:
            return matches[0]
        raise ValueError(
            f"{profile_label} {role} column '{requested}' not found. "
            f"{_available_columns_message(columns)}"
        )

    scorer = _q_column_score if role == "q" else _intensity_column_score
    best_col = None
    best_score = 0
    for col in columns:
        score = scorer(col)
        if score > best_score:
            best_col = col
            best_score = score
    if best_col is not None:
        return best_col

    raise ValueError(
        f"Cannot identify {profile_label} {role} column. {_available_columns_message(columns)}"
    )


def _unitless_column_prefix(name: object) -> str:
    text = str(name or "").strip()
    prefix = re.split(r"[\s(\[{_:]", text, maxsplit=1)[0]
    return _clean_column_name(prefix)


def _q_selector_matches_unitful_profile(requested: object, resolved: object) -> bool:
    prefix_match = (
        _clean_column_name(requested) == _unitless_column_prefix(resolved)
        and _clean_column_name(requested) != _clean_column_name(resolved)
    )
    if not prefix_match:
        return False
    if q_axis_kind(resolved) == "q":
        return True
    unit, raw_hint = _explicit_q_unit_from_header(resolved)
    return unit is not None or raw_hint is not None


def _explicit_q_unit_from_header(name: object) -> tuple[str | None, str | None]:
    """Extract a complete explicit reciprocal-unit suffix from any header."""

    inferred = infer_q_unit_from_column(name)
    if inferred is not None:
        return inferred, None

    text = unicodedata.normalize("NFKC", str(name or "").strip().lower())
    matching = {"(": ")", "[": "]", "{": "}"}
    delimiter_chars = set(matching) | set(matching.values())
    if any(char in text for char in delimiter_chars):
        bracketed = re.fullmatch(
            r"([a-z][a-z0-9_]*)\s*([([{])(.*)([)\]}])",
            text,
        )
        if bracketed is None:
            return None, text
        opener = bracketed.group(2)
        if (
            matching[opener] != bracketed.group(4)
            or not _unit_delimiters_are_balanced(text)
        ):
            return None, text
        candidate = bracketed.group(3).strip()
        if not candidate or any(char in candidate for char in delimiter_chars):
            return None, text
        return canonicalize_q_unit(candidate), candidate

    candidates: list[str] = []
    for separator in ("_", ":", "-", " "):
        marker = text.find(separator)
        if marker > 0:
            candidates.append(text[marker + 1 :].strip())
    for candidate in candidates:
        if not candidate:
            continue
        canonical = canonicalize_q_unit(candidate)
        if canonical is not None or _has_explicit_q_unit_hint(candidate, text):
            return canonical, candidate
    return None, None


def _q_column_matches_profile_values(
    dataframe: pd.DataFrame,
    column: object,
    profile: dict[str, object],
) -> bool:
    try:
        source = pd.to_numeric(dataframe[column], errors="coerce").to_numpy(dtype=float)
        parsed = np.asarray(profile["x"], dtype=float)
    except (KeyError, TypeError, ValueError):
        return False
    source = np.sort(source[np.isfinite(source)])
    parsed = np.sort(parsed[np.isfinite(parsed)])
    return source.shape == parsed.shape and np.allclose(source, parsed, rtol=0.0, atol=1e-12)


def _read_profile_for_estimate(
    path: Path,
    *,
    q_col: str | None,
    i_col: str | None,
    profile_label: str,
) -> dict[str, object]:
    if q_col is None and i_col is None:
        return read_external_1d_profile(path)

    parsed_profile, df = _read_profile_with_table(
        path,
        allow_unidentified_intensity=i_col is not None,
    )
    requested_q_matches = q_col is None or (
        _clean_column_name(q_col) == _clean_column_name(parsed_profile.get("x_col", ""))
    )
    requested_i_matches = i_col is None or (
        _clean_column_name(i_col) == _clean_column_name(parsed_profile.get("i_col", ""))
    )
    if requested_q_matches and requested_i_matches:
        reused = dict(parsed_profile)
        reused["x_axis_override"] = q_col is not None
        if q_col is not None and not reused.get("x_unit"):
            resolved_name = str(reused.get("x_col", ""))
            selected_unit, selected_raw_hint = _explicit_q_unit_from_header(resolved_name)
            reused["x_unit"] = selected_unit or infer_q_unit_from_column(resolved_name)
            raw_q_hint = q_column_unit_hint(resolved_name)
            reused["x_unit_raw"] = (
                raw_q_hint
                if reused["x_unit"] is None
                and raw_q_hint
                and _has_explicit_q_unit_hint(raw_q_hint, resolved_name)
                else (selected_raw_hint or "") if reused["x_unit"] is None else ""
            )
        return reused

    if df is None:
        raise ValueError(f"Column overrides require a text table: {path.name}")
    columns = list(df.columns)
    preserve_parsed_q_metadata = False
    if q_col is not None and _q_selector_matches_unitful_profile(
        q_col, parsed_profile.get("x_col", "")
    ):
        try:
            raw_q_col = _resolve_column(columns, q_col, "q", profile_label)
        except ValueError:
            # Whitespace-delimited headers are normalized to the complete
            # parenthesized Q name.  A semantic ``Q`` selector may therefore
            # resolve through the parser-selected unit-bearing column.
            parsed_q_name = str(parsed_profile.get("x_col", ""))
            raw_q_col = next(
                (
                    column
                    for column in columns
                    if _clean_column_name(column) == _clean_column_name(parsed_q_name)
                ),
                None,
            )
            if raw_q_col is None:
                raise ValueError(
                    f"{profile_label} q selector {q_col!r} is ambiguous; "
                    "select the complete unit-bearing Q column"
                ) from None
        if not _q_column_matches_profile_values(df, raw_q_col, parsed_profile):
            raise ValueError(
                f"{profile_label} q selector {q_col!r} does not match the parsed Q column; "
                "refusing to discard its unit metadata"
            )
        resolved_q_col = raw_q_col
        preserve_parsed_q_metadata = True
    else:
        resolved_q_col = _resolve_column(columns, q_col, "q", profile_label)
        if _clean_column_name(resolved_q_col) == _clean_column_name(
            parsed_profile.get("x_col", "")
        ):
            preserve_parsed_q_metadata = True
    resolved_i_col = _resolve_column(columns, i_col, "intensity", profile_label)

    q = pd.to_numeric(df[resolved_q_col], errors="coerce").to_numpy(dtype=float)
    intensity = pd.to_numeric(df[resolved_i_col], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(q) & np.isfinite(intensity)
    if int(mask.sum()) < 3:
        raise ValueError(
            f"{profile_label}: selected Q/intensity columns contain fewer than 3 finite rows"
        )
    order = np.argsort(q[mask])
    q = q[mask][order]
    intensity = intensity[mask][order]
    profile = dict(parsed_profile)
    profile["x"] = q
    profile["intensity"] = intensity
    profile["i_col"] = str(resolved_i_col)
    if preserve_parsed_q_metadata:
        parsed_x_col = str(parsed_profile.get("x_col", resolved_q_col))
        profile["x_col"] = parsed_x_col
        selected_unit, selected_raw_hint = _explicit_q_unit_from_header(parsed_x_col)
        parsed_unit = parsed_profile.get("x_unit") or selected_unit
        profile["x_unit"] = parsed_unit
        profile["x_unit_raw"] = (
            ""
            if parsed_unit is not None
            else str(parsed_profile.get("x_unit_raw") or selected_raw_hint or "")
        )
    else:
        profile["x_col"] = str(resolved_q_col)
        selected_unit, selected_raw_hint = _explicit_q_unit_from_header(resolved_q_col)
        profile["x_unit"] = selected_unit or infer_q_unit_from_column(resolved_q_col)
        raw_q_hint = q_column_unit_hint(resolved_q_col)
        profile["x_unit_raw"] = (
            raw_q_hint
            if profile["x_unit"] is None
            and raw_q_hint
            and _has_explicit_q_unit_hint(raw_q_hint, resolved_q_col)
            else (selected_raw_hint or "") if profile["x_unit"] is None else ""
        )
    parsed_error_col = str(parsed_profile.get("err_col", "") or "").strip()
    error_source_col = next(
        (
            column
            for column in columns
            if parsed_error_col
            and _clean_column_name(column) == _clean_column_name(parsed_error_col)
        ),
        None,
    )
    if error_source_col is None:
        uncertainty = np.full(q.shape, np.nan, dtype=float)
    else:
        raw_uncertainty = pd.to_numeric(
            df[error_source_col], errors="coerce"
        ).to_numpy(dtype=float)
        if raw_uncertainty.shape == mask.shape:
            uncertainty = raw_uncertainty[mask][order]
            uncertainty = np.where(np.isfinite(uncertainty), uncertainty, np.nan)
        else:
            uncertainty = np.full(q.shape, np.nan, dtype=float)
    profile["uncertainty"] = uncertainty
    profile.pop("i_abs", None)
    profile.pop("i_rel", None)
    profile.pop("err_abs", None)
    profile.pop("err_rel", None)
    profile.pop("intensity_state", None)
    profile = _attach_intensity_arrays(profile, intensity, uncertainty)
    profile["x_axis_override"] = q_col is not None
    return profile


def _apply_declared_intensity_state(
    profile: dict[str, object],
    declared_state: str | None,
) -> dict[str, object]:
    if not declared_state:
        return profile
    declared_text = str(declared_state).strip()
    if not declared_text:
        return profile
    declared_assessment = assess_intensity_state({"intensity_state": declared_text})
    if declared_assessment.state is IntensityState.AMBIGUOUS and (
        "invalid_metadata:intensity_state" in declared_assessment.evidence
    ):
        raise ValueError(f"invalid --intensity-state value: {declared_state!r}")

    # Inspect source evidence without the parser's derived top-level summary
    # so we distinguish an unlabeled file from one with explicit provenance.
    source_evidence = dict(profile)
    source_evidence.pop("intensity_state", None)
    existing = assess_intensity_state(source_evidence)
    if (
        existing.state is IntensityState.AMBIGUOUS
        and "no_machine_readable_intensity_state" in existing.evidence
        and "conflict_or_explicit_ambiguity" not in existing.evidence
        and not any(item.startswith("invalid_") for item in existing.evidence)
    ):
        provenance = dict(profile.get("operator_provenance") or {})
        provenance["intensity_state"] = declared_text
        updated = dict(profile)
        updated["operator_provenance"] = provenance
        updated["intensity_state"] = declared_text
        return updated
    if existing.state is declared_assessment.state and existing.state is not IntensityState.AMBIGUOUS:
        return profile
    raise ValueError(
        f"declared --intensity-state {declared_text!r} conflicts with file intensity "
        f"provenance (assessed state: {existing.state.value})"
    )


def _validate_custom_reference_intensity(profile: dict[str, object]) -> None:
    """Reject custom reference curves with explicit non-absolute evidence.

    ``read_external_1d_profile`` adds a top-level ``intensity_state`` as a
    classification result. Remove that derived field here so an unlabeled
    reference remains distinguishable from a source that explicitly declares
    an ambiguous state. The ``--ref`` option itself supplies the absolute-unit
    assertion for otherwise unlabeled intensity columns.
    """
    provenance = profile.get("operator_provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    declared_units = [
        str(metadata["intensity_unit"]).strip()
        for metadata in (profile, provenance)
        if metadata.get("intensity_unit") is not None
        and str(metadata.get("intensity_unit")).strip()
    ]
    incompatible_units = [
        unit for unit in declared_units if not is_cm_inv_intensity_unit(unit)
    ]
    if incompatible_units:
        units_text = ", ".join(repr(unit) for unit in incompatible_units)
        raise ValueError(
            "custom reference profile declares intensity unit(s) incompatible with "
            f"the required cm^-1 scale: {units_text}"
        )

    source_evidence = dict(profile)
    source_evidence.pop("intensity_state", None)
    assessment = assess_intensity_state(source_evidence)
    if assessment.state is IntensityState.ABSOLUTE_CM_INV:
        return
    if (
        assessment.state is IntensityState.AMBIGUOUS
        and assessment.evidence == ("no_machine_readable_intensity_state",)
    ):
        return
    if assessment.state is IntensityState.RELATIVE:
        reason = "declares relative intensity"
    elif assessment.state is IntensityState.RAW_COUNTS:
        reason = "declares raw detector counts"
    else:
        reason = "has conflicting or invalid intensity metadata"
    raise ValueError(
        "custom reference profile "
        f"{reason}; --ref requires an absolute reference curve. "
        "For an unlabeled reference, --ref asserts q in A^-1 and intensity in cm^-1."
    )


def _normalize_q_profile(
    profile: dict[str, object],
    *,
    profile_label: str = "profile",
) -> dict[str, object]:
    """Return a shallow profile copy whose Q values are in Å⁻¹.

    Parsers preserve source values and report ``x_unit``.  The numerical
    kernels used by these CLI commands have a single Å⁻¹ contract, so this is
    the only conversion boundary.  Calling it repeatedly is harmless because
    the returned profile is explicitly marked ``A^-1``.
    """

    x_col = str(profile.get("x_col", "")).strip()
    axis_kind = q_axis_kind(x_col)
    if axis_kind == "chi":
        raise ValueError(f"{profile_label}: chi is an angle axis, not Q")
    if axis_kind == "two_theta":
        raise ValueError(f"{profile_label}: 2theta requires an explicit wavelength conversion")
    if axis_kind == "unknown" and profile.get("x_axis_override"):
        axis_kind = "q"
    if axis_kind != "q":
        raise ValueError(
            f"{profile_label}: unsupported or non-Q axis {x_col!r}; expected a Q column"
        )
    if _is_bare_q_length_header(x_col):
        raise ValueError(
            f"{profile_label}: Q unit must explicitly state a reciprocal length "
            "(for example nm^-1 or 1/angstrom)"
        )

    raw_unit = profile.get("x_unit")
    declared_unit = canonicalize_q_unit(raw_unit) if raw_unit not in (None, "") else None
    if raw_unit not in (None, "") and declared_unit is None:
        raise ValueError(f"{profile_label}: unsupported Q unit {raw_unit!r}")
    raw_unit_hint = str(profile.get("x_unit_raw", "") or "").strip()
    if raw_unit_hint and declared_unit is None:
        if _has_explicit_q_unit_hint(raw_unit_hint, x_col):
            raise ValueError(f"{profile_label}: unsupported Q unit {raw_unit_hint!r}")
        # Semantic suffixes such as ``q_ref`` are historical aliases for a
        # bare q column, not unit declarations.  Keep rejecting unit-like
        # unknown hints while preserving that CLI compatibility policy.
        raw_unit_hint = ""
    inferred_unit = infer_q_unit_from_column(x_col)
    if declared_unit is not None and inferred_unit is not None and declared_unit != inferred_unit:
        raise ValueError(
            f"{profile_label}: Q unit metadata conflicts with column {x_col!r}"
        )
    source_unit = declared_unit or inferred_unit
    if source_unit is None:
        # A bare q column is the historical CLI contract and is interpreted
        # as Å⁻¹; no conversion is applied.
        source_unit = "A^-1"

    try:
        x = np.asarray(profile["x"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{profile_label}: Q values must be numeric") from exc
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError(f"{profile_label}: Q values must be a finite 1-D array")

    conversion = "none"
    if source_unit == "nm^-1":
        x = x / 10.0
        conversion = "nm^-1_to_A^-1"
    elif source_unit == "m^-1":
        x = x * 1.0e-10
        conversion = "m^-1_to_A^-1"

    updated = dict(profile)
    updated["x"] = x.copy()
    updated["x_unit"] = "A^-1"
    updated["x_col"] = "Q_A^-1"
    provenance = dict(profile.get("operator_provenance") or {})
    normalized_input = x_col == "Q_A^-1" and source_unit == "A^-1"
    if normalized_input:
        provenance.setdefault("q_unit_original", str(profile.get("x_unit") or source_unit))
        provenance.setdefault("q_unit_conversion", conversion)
    else:
        provenance["q_unit_original"] = str(profile.get("x_unit") or source_unit)
        provenance["q_unit_conversion"] = conversion
    updated["operator_provenance"] = provenance
    return updated


def _parse_cli_workers(value: str) -> int | str:
    try:
        return parse_workers_arg(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


class _WorkersAction(argparse.Action):
    """Track explicit ``--workers`` overrides so unset CLI runs honor ``SAXS_WORKERS``."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        namespace._workers_explicit = True


def _effective_cli_workers(args: argparse.Namespace) -> int | str:
    if getattr(args, "_workers_explicit", False):
        return args.workers
    env_workers = os.environ.get(ENV_WORKERS)
    if env_workers is not None and env_workers.strip():
        return parse_workers_arg(env_workers)
    return args.workers


def _add_compute_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_workers: bool = True,
) -> None:
    parser.add_argument(
        "--compute",
        choices=list(VALID_COMPUTE_BACKENDS),
        default=None,
        help="Compute backend: auto, gpu, opencl, cuda, or cpu (default: SAXS_COMPUTE_BACKEND or auto)",
    )
    parser.add_argument(
        "--gpu-device",
        default=None,
        help="GPU selector: auto, <platform>:<device>, <cuda_idx>, or name substring (default: SAXS_GPU_DEVICE or auto)",
    )
    if include_workers:
        parser.add_argument(
            "--workers",
            type=_parse_cli_workers,
            default="auto",
            action=_WorkersAction,
            help="Worker threads: 'auto'/0 (physical CPU cores) or integer >= 1 (default: auto)",
        )


def _add_bl19b2_arguments(
    parser: argparse.ArgumentParser,
    *,
    legacy_v1: bool = False,
) -> None:
    parser.add_argument("--input-root", required=True, type=Path)
    geometry = parser.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--poni", type=Path)
    geometry.add_argument("--pydidas-cali-yaml", type=Path)
    parser.add_argument("--mask", type=Path, default=None)
    parser.add_argument("--dark", type=Path, default=None, help="Explicit BL19B2 dark reference TIFF")
    parser.add_argument(
        "--background",
        type=Path,
        default=None,
        help="Explicit BL19B2 background TIFF",
    )
    parser.add_argument(
        "--standard",
        type=Path,
        default=None,
        help="Explicit BL19B2 standard TIFF",
    )
    parser.add_argument(
        "--direct-beam",
        type=Path,
        default=None,
        help="Optional direct-beam provenance TIFF (no transmission QC is applied)",
    )
    parser.add_argument("--output-root", type=Path, default=None)

    parser.add_argument(
        '--include-manifest',
        type=Path,
        default=None,
        help='UTF-8 CSV allowlist with a required relative_path column',
    )
    parser.add_argument(
        '--thickness-derivation-json',
        type=Path,
        default=None,
        help='JSON provenance for a configured fixed sample thickness',
    )

    thickness_mode = parser.add_mutually_exclusive_group(required=not legacy_v1)
    thickness_mode.add_argument(
        "--mu",
        type=float,
        default=None,
        help=(
            "mu in cm^-1 for Beer-Lambert thickness d=-ln(ABS)/mu; "
            "must match material and X-ray energy"
        ),
    )
    thickness_mode.add_argument(
        "--sample-thickness-cm",
        type=float,
        default=None,
        help="Fixed sample thickness in cm; mutually exclusive with --mu",
    )
    if legacy_v1:
        thickness_mode.add_argument(
            "--legacy-assume-mu-20-2",
            action="store_const",
            const=20.2,
            dest="mu",
            help=(
                "Explicitly reproduce the historical v1 implicit mu=20.2 cm^-1; "
                "use only when material and X-ray energy match that assumption"
            ),
        )

    if legacy_v1:
        monitor_mode = parser.add_mutually_exclusive_group()
        monitor_mode.add_argument("--monitor-mode", choices=["rate", "integrated"])
        monitor_mode.add_argument(
            "--legacy-assume-monitor-rate",
            action="store_const",
            const="rate",
            dest="monitor_mode",
            help="Explicitly reproduce the historical v1 rate-monitor assumption",
        )
    else:
        parser.add_argument(
            "--monitor-mode",
            choices=["rate", "integrated"],
            required=True,
            help="Whether MON is a rate (normalization exp*MON*T) or integrated counts (MON*T)",
        )

    parser.add_argument("--transmission-abs-uncertainty", type=float, default=None)
    parser.add_argument("--monitor-relative-standard-uncertainty", type=float, default=None)
    parser.add_argument(
        "--sample-thickness-relative-standard-uncertainty",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--standard-thickness-relative-standard-uncertainty",
        type=float,
        default=None,
        help="Relative standard uncertainty of the calibration-standard thickness",
    )
    parser.add_argument(
        "--standard-transmission-abs-uncertainty",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--standard-monitor-relative-standard-uncertainty",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--calibration-background-monitor-relative-standard-uncertainty",
        type=float,
        default=None,
    )
    parser.add_argument("--system-coverage-factor", type=float, default=None)
    parser.add_argument("--mu-relative-standard-uncertainty", type=float, default=None)
    parser.add_argument("--alpha-standard-uncertainty", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=1.0, help="background scaling factor")
    parser.add_argument("--qmin", type=float, default=0.01)
    parser.add_argument("--qmax", type=float, default=0.2)
    parser.add_argument("--npt", type=int, default=1000)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--standard-thickness-cm", type=float, default=None)
    parser.add_argument(
        "--standard-key",
        default="SRM3600",
        help="Reference-curve key used for standard calibration (default: SRM3600)",
    )
    solid_angle = parser.add_mutually_exclusive_group()
    solid_angle.add_argument(
        "--correct-solid-angle-for-k",
        action="store_true",
        dest="correct_solid_angle_for_k",
        help="Apply solid-angle correction during 1D integration used to estimate K",
    )
    solid_angle.add_argument(
        "--no-correct-solid-angle-for-k",
        action="store_false",
        dest="correct_solid_angle_for_k",
        help="Do not apply solid-angle correction during K estimation",
    )
    polarization = parser.add_mutually_exclusive_group()
    polarization.add_argument(
        "--polarization-factor",
        type=float,
        default=None,
        help="Polarization factor applied during 1D integration used to estimate K",
    )
    polarization.add_argument(
        "--no-polarization-correction",
        action="store_const",
        const=None,
        dest="polarization_factor",
        help="Explicitly disable polarization correction during K estimation",
    )
    parser.set_defaults(correct_solid_angle_for_k=True, polarization_factor=None)
    parser.add_argument(
        "--dark-hot-pixel-threshold",
        type=float,
        default=10.0,
        help="Dark pixels with abs(dark) greater than this detector count value are added to the mask",
    )
    _add_compute_arguments(parser, include_workers=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="saxsabs", description="SAXS absolute intensity utilities")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    p_norm = sub.add_parser("norm-factor", help="Compute normalization factor")
    p_norm.add_argument("--exp", type=float, default=None)
    p_norm.add_argument("--mon", type=float, required=True)
    p_norm.add_argument("--trans", type=float, required=True)
    p_norm.add_argument("--mode", choices=["rate", "integrated"], required=True)

    p_head = sub.add_parser("parse-header", help="Parse header JSON file and extract exp/mon/trans")
    p_head.add_argument("--header-json", required=True, type=Path)

    p_profile = sub.add_parser("parse-external1d", help="Parse external 1D profile file")
    p_profile.add_argument("--input", required=True, type=Path)

    p_k = sub.add_parser("estimate-k", help="Estimate robust K-factor from measured and reference CSV")
    p_k.add_argument(
        "--meas",
        required=True,
        type=Path,
        help=(
            "Reduced relative measured profile; it must not already be absolute or raw counts. "
            "For a standard specimen, optionally divide by its thickness with "
            "--thickness-cm before K estimation."
        ),
    )
    p_k.add_argument(
        "--ref",
        default=None,
        type=Path,
        help=(
            "Reference profile CSV. --ref asserts absolute reference intensity in cm^-1 "
            "and q in A^-1 when q units are unlabeled; explicit q units are converted. "
            "Unlabeled intensity columns are accepted, but relative, raw-count, or "
            "conflicting intensity metadata are rejected. Omit to use the built-in "
            "NIST SRM 3600 curve."
        ),
    )
    p_k.add_argument("--q-col", default=None, help="Measured q column override")
    p_k.add_argument("--i-col", default=None, help="Measured intensity column override")
    p_k.add_argument("--ref-q-col", default=None, help="Reference q column override")
    p_k.add_argument("--ref-i-col", default=None, help="Reference intensity column override")
    p_k.add_argument("--qmin", type=float, default=0.01)
    p_k.add_argument("--qmax", type=float, default=0.2)
    p_k.add_argument(
        "--intensity-state",
        default=None,
        help="Declare measured intensity_state when the file has no provenance "
        "(relative required for K estimation)",
    )
    p_k.add_argument(
        "--thickness-cm",
        type=float,
        default=None,
        help=(
            "Standard-specimen thickness in cm; divide the measured relative intensity "
            "by this thickness before K estimation. Workbench Tab 1 enters millimetres "
            "(1.055 mm = 0.1055 cm)."
        ),
    )

    p_sub = sub.add_parser(
        "subtract-buffer",
        help="Subtract an absolute buffer from an absolute sample profile",
    )
    p_sub.add_argument("--sample", required=True, type=Path)
    p_sub.add_argument("--buffer", required=True, type=Path)
    p_sub.add_argument("--alpha", type=float, default=1.0)
    p_sub.add_argument("--alpha-uncertainty", type=float, default=None)

    p_fluo = sub.add_parser(
        "subtract-fluorescence",
        help="Subtract additive fluorescence from an absolute sample profile",
    )
    p_fluo.add_argument("--sample", required=True, type=Path)
    p_fluo.add_argument(
        "--method",
        required=True,
        choices=["constant", "high_q_mean", "high_q_median", "measured", "measured_profile"],
        help="How F(q) is obtained",
    )
    p_fluo.add_argument("--f0", type=float, default=None, help="Constant F0 in cm^-1")
    p_fluo.add_argument("--f0-uncertainty", type=float, default=None)
    p_fluo.add_argument("--beta", type=float, default=1.0)
    p_fluo.add_argument("--beta-uncertainty", type=float, default=None)
    p_fluo.add_argument("--qmin", type=float, default=None, help="High-q window minimum")
    p_fluo.add_argument("--qmax", type=float, default=None, help="High-q window maximum")
    p_fluo.add_argument(
        "--fluorescence",
        type=Path,
        default=None,
        help="Measured additive fluorescence profile",
    )

    p_bl = sub.add_parser(
        "bl19b2-abs2d",
        help="Process BL19B2 data with explicit monitor and thickness semantics",
        epilog=(
            "Historical v1 commands must use bl19b2-abs2d-v1-legacy and explicitly "
            "select the former monitor and attenuation assumptions."
        ),
    )
    _add_bl19b2_arguments(p_bl)

    p_bl_legacy = sub.add_parser(
        "bl19b2-abs2d-v1-legacy",
        help="Migrate historical BL19B2 v1 commands without silently restoring old defaults",
        description=(
            "Legacy migration entry. Monitor semantics and thickness must still be explicit; "
            "the legacy-assume flags document the historical v1 assumptions in provenance."
        ),
    )
    _add_bl19b2_arguments(p_bl_legacy, legacy_v1=True)

    p_disc = sub.add_parser(
        "discover",
        help="Smart discovery of SAXS samples, references, geometry, masks, and sessions",
    )
    p_disc.add_argument("--root", required=True, type=Path, help="Dataset directory to scan")
    p_disc.add_argument(
        "--no-recursive",
        action="store_true",
        help="Scan only immediate files under --root",
    )
    p_disc.add_argument(
        "--no-headers",
        action="store_true",
        help="Skip detector header scanning and classify by path/filename only",
    )
    p_disc.add_argument(
        "--session-gap-minutes",
        type=float,
        default=90.0,
        help="Max gap in minutes within one acquisition session cluster (default: 90)",
    )
    p_disc.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to save the JSON discovery summary",
    )

    p_prof = sub.add_parser(
        "profile-inspect",
        help="Inspect and verify a saved CalibrationProfile or workbench calibration record",
    )
    prof_src = p_prof.add_mutually_exclusive_group(required=True)
    prof_src.add_argument("--profile", type=Path, default=None, help="CalibrationProfile JSON")
    prof_src.add_argument(
        "--from-record",
        type=Path,
        default=None,
        help="Workbench v1/v2 calibration record JSON to validate and inspect",
    )
    p_prof.add_argument(
        "--verify-files",
        action="store_true",
        help="Verify recorded PONI/mask/flat file SHA-256 digests on disk",
    )

    p_b1d = sub.add_parser(
        "calibrate-1d-batch",
        help="Batch-calibrate relative 1D SAXS profiles using a reusable CalibrationProfile",
    )
    b1d_cal = p_b1d.add_mutually_exclusive_group(required=True)
    b1d_cal.add_argument("--profile", type=Path, default=None, help="Saved CalibrationProfile JSON")
    b1d_cal.add_argument(
        "--k-factor",
        type=float,
        default=None,
        help="Explicit calibrated K factor for an ad-hoc 1D batch profile",
    )
    p_b1d.add_argument("--inputs", required=True, nargs="+", type=Path, help="Input 1D profile files")
    p_b1d.add_argument("--output-dir", required=True, type=Path, help="Destination output directory")
    b1d_thk = p_b1d.add_mutually_exclusive_group()
    b1d_thk.add_argument("--thickness-cm", type=float, default=None, help="Fixed sample thickness (cm)")
    b1d_thk.add_argument(
        "--thickness-already-applied",
        action="store_true",
        help="Input profiles already divide by thickness (requires thickness provenance)",
    )
    p_b1d.add_argument(
        "--intensity-state",
        default=None,
        help="Declare relative intensity_state when inputs lack header provenance",
    )
    p_b1d.add_argument("--buffer", type=Path, default=None, help="Optional absolute buffer 1D file")
    p_b1d.add_argument("--buffer-alpha", type=float, default=1.0)
    p_b1d.add_argument("--buffer-alpha-uncertainty", type=float, default=None)
    p_b1d.add_argument(
        "--fluorescence-method",
        choices=["constant", "high_q_mean", "high_q_median", "measured", "measured_profile"],
        default=None,
    )
    p_b1d.add_argument("--fluorescence-f0", type=float, default=None)
    p_b1d.add_argument("--fluorescence-f0-uncertainty", type=float, default=None)
    p_b1d.add_argument("--fluorescence-beta", type=float, default=None)
    p_b1d.add_argument("--fluorescence-beta-uncertainty", type=float, default=None)
    p_b1d.add_argument("--fluorescence-qmin", type=float, default=None)
    p_b1d.add_argument("--fluorescence-qmax", type=float, default=None)
    p_b1d.add_argument("--fluorescence", type=Path, default=None)
    p_b1d.add_argument(
        "--formats",
        default="csv",
        help="Comma-separated output formats (csv,tsv,cansas_xml,nxcansas_h5)",
    )
    _add_compute_arguments(p_b1d, include_workers=True)
    b1d_pol = p_b1d.add_mutually_exclusive_group()
    b1d_pol.add_argument("--resume", action="store_true", help="Skip existing outputs (default)")
    b1d_pol.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")

    p_b2d = sub.add_parser(
        "calibrate-2d-batch",
        help="Batch-calibrate 2D detector frames using a reusable CalibrationProfile",
    )
    p_b2d.add_argument("--profile", required=True, type=Path, help="Saved CalibrationProfile JSON")
    p_b2d.add_argument("--inputs", required=True, nargs="+", type=Path, help="Input 2D sample files")
    p_b2d.add_argument("--output-dir", required=True, type=Path, help="Destination output directory")
    p_b2d.add_argument("--background", nargs="+", type=Path, default=None, help="BG reference file(s)")
    p_b2d.add_argument("--dark", nargs="+", type=Path, default=None, help="Dark reference file(s)")
    p_b2d.add_argument("--poni", type=Path, default=None, help="Override PONI geometry path")
    p_b2d.add_argument("--mask", type=Path, default=None, help="Override mask file path")
    p_b2d.add_argument("--flat", type=Path, default=None, help="Override flat-field file path")
    b2d_thk = p_b2d.add_mutually_exclusive_group()
    b2d_thk.add_argument("--thickness-cm", type=float, default=None, help="Fixed sample thickness (cm)")
    b2d_thk.add_argument("--mu", type=float, default=None, help="Linear attenuation mu (cm^-1)")
    p_b2d.add_argument(
        "--no-prefer-same-session",
        action="store_true",
        help="Disable same-session preference during multi-reference auto-pairing",
    )
    p_b2d.add_argument(
        "--export-2d",
        action="store_true",
        help="Export calibrated 2D EDF/mask/PONI/metadata packages",
    )
    p_b2d.add_argument(
        "--no-export-1d",
        action="store_true",
        help="Disable 1D azimuthal integration output (requires --export-2d)",
    )
    p_b2d.add_argument(
        "--formats",
        default="csv",
        help="Comma-separated 1D output formats (csv,tsv,cansas_xml,nxcansas_h5)",
    )
    p_b2d.add_argument("--cal2d-dtype", choices=["float32", "float64"], default="float32")
    p_b2d.add_argument("--cal2d-apply-flat", action="store_true")
    p_b2d.add_argument(
        "--fluorescence-method",
        choices=["constant", "high_q_mean", "high_q_median"],
        default=None,
    )
    p_b2d.add_argument("--fluorescence-f0", type=float, default=None)
    p_b2d.add_argument("--fluorescence-beta", type=float, default=None)
    p_b2d.add_argument("--fluorescence-qmin", type=float, default=None)
    p_b2d.add_argument("--fluorescence-qmax", type=float, default=None)
    _add_compute_arguments(p_b2d, include_workers=True)
    b2d_pol = p_b2d.add_mutually_exclusive_group()
    b2d_pol.add_argument("--resume", action="store_true", help="Skip existing outputs (default)")
    b2d_pol.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")

    p_hw = sub.add_parser(
        "hardware",
        help="Inspect detected CPU cores, discrete GPUs, RTX 5060 Ti readiness, and run GPU benchmarks",
    )
    p_hw.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a live synthetic Pilatus-2M GPU vs CPU speedup benchmark (2D reduction & pyFAI 1D)",
    )
    p_hw.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of timed iterations for --benchmark (default: 5)",
    )
    p_hw.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of formatted text",
    )
    _add_compute_arguments(p_hw, include_workers=False)
    return p


def _parse_q_window(
    qmin: float | None,
    qmax: float | None,
    *,
    min_flag: str,
    max_flag: str,
) -> tuple[float, float] | None:
    if qmin is None and qmax is None:
        return None
    if qmin is None or qmax is None:
        raise ValueError(f"{min_flag} and {max_flag} must be provided together")
    return (qmin, qmax)


def _parse_output_formats(raw_formats: object) -> list[str]:
    return [tok.strip() for tok in str(raw_formats).split(",") if tok.strip()]


def _cmd_norm_factor(args: argparse.Namespace) -> None:
    out = compute_norm_factor(args.exp, args.mon, args.trans, args.mode)
    if not math.isfinite(out):
        _die(
            "Invalid normalization factor: non-finite result. "
            "Check that mon > 0, trans must be 0 < T <= 1, "
            "and exp > 0 for rate mode."
        )
    print(out)


def _cmd_parse_header(args: argparse.Namespace) -> None:
    header = json.loads(args.header_json.read_text(encoding="utf-8-sig"))
    if not isinstance(header, dict):
        raise ValueError("header JSON top level must be an object")
    exp, mon, trans = parse_header_values(header)
    print(json.dumps({"exp_s": exp, "i0": mon, "trans": trans}, ensure_ascii=False))


def _cmd_parse_external1d(args: argparse.Namespace) -> None:
    result = read_external_1d_profile(args.input)
    print(
        json.dumps(
            {
                "points": int(result["x"].size),
                "x_col": result["x_col"],
                "x_unit": result.get("x_unit"),
                "i_col": result["i_col"],
                "err_col": result["err_col"],
                "intensity_state": result.get("intensity_state"),
            },
            ensure_ascii=False,
        )
    )


def _cmd_estimate_k(args: argparse.Namespace) -> None:
    measured = _apply_declared_intensity_state(
        _read_profile_for_estimate(
            args.meas,
            q_col=args.q_col,
            i_col=args.i_col,
            profile_label="measured",
        ),
        args.intensity_state,
    )
    measured = _normalize_q_profile(measured, profile_label="measured")
    requested_corrections = (
        ("k", "thickness") if args.thickness_cm is not None else ("k",)
    )
    require_relative_input_for_absolute_scaling(
        measured,
        profile_name=str(args.meas),
        corrections_to_apply=requested_corrections,
    )
    i_meas = profile_intensity(measured)
    thickness_cm: float | None = None
    if args.thickness_cm is not None:
        thickness_cm = float(args.thickness_cm)
        if not math.isfinite(thickness_cm) or thickness_cm <= 0:
            raise ValueError("--thickness-cm must be finite and > 0")
        i_meas = i_meas / thickness_cm
    if args.ref is None:
        if args.ref_q_col is not None or args.ref_i_col is not None:
            raise ValueError("--ref-q-col and --ref-i-col require --ref")
        out = estimate_k_factor_robust(
            q_meas=measured["x"],
            i_meas_per_cm=i_meas,
            q_window=(args.qmin, args.qmax),
            standard_thickness_cm=thickness_cm,
        )
    else:
        reference = _read_profile_for_estimate(
            args.ref,
            q_col=args.ref_q_col,
            i_col=args.ref_i_col,
            profile_label="reference",
        )
        _validate_custom_reference_intensity(reference)
        reference = _normalize_q_profile(reference, profile_label="reference")
        out = estimate_k_factor_robust(
            q_meas=measured["x"],
            i_meas_per_cm=i_meas,
            q_ref=reference["x"],
            i_ref=profile_intensity(reference),
            q_window=(args.qmin, args.qmax),
            standard_thickness_cm=thickness_cm,
        )
    print(
        json.dumps(
            {
                "k_factor": out.k_factor,
                "k_std": out.k_std,
                "k_std_semantics": "inlier ratio scatter; not combined K uncertainty",
                "k_statistical_standard_uncertainty": (
                    out.k_statistical_standard_uncertainty
                ),
                "k_standard_uncertainty": out.k_standard_uncertainty,
                "k_expanded_uncertainty": out.k_expanded_uncertainty,
                "coverage_factor": out.coverage_factor,
                "parallelism_qc_method": out.parallelism_qc_method,
                "parallelism_tolerance_source": out.parallelism_tolerance_source,
                "k_statistical_standard_uncertainty_method": (
                    out.k_statistical_standard_uncertainty_method
                ),
                "k_statistical_standard_uncertainty_assumptions": (
                    out.k_statistical_standard_uncertainty_assumptions
                ),
                "k_standard_uncertainty_scope": out.k_standard_uncertainty_scope,
                "k_standard_uncertainty_assumes_independent_components": (
                    out.k_standard_uncertainty_assumes_independent_components
                ),
                "q_min_overlap": out.q_min_overlap,
                "q_max_overlap": out.q_max_overlap,
                "points_used": out.points_used,
                "points_total": out.points_total,
            },
            ensure_ascii=False,
        )
    )


def _cmd_subtract_buffer(args: argparse.Namespace) -> None:
    sample = _normalize_q_profile(
        read_external_1d_profile(args.sample), profile_label="sample"
    )
    buffer_profile = _normalize_q_profile(
        read_external_1d_profile(args.buffer), profile_label="buffer"
    )
    result = subtract_buffer(
        sample["x"],
        profile_intensity(sample),
        profile_uncertainty(sample),
        buffer_profile["x"],
        profile_intensity(buffer_profile),
        profile_uncertainty(buffer_profile),
        alpha=args.alpha,
        alpha_uncertainty=args.alpha_uncertainty,
        sample_profile=sample,
        buffer_profile=buffer_profile,
    )
    print(
        json.dumps(
            {
                "points": int(result.q.size),
                "alpha": result.alpha,
                "alpha_uncertainty": result.alpha_uncertainty,
                "high_q_residual_mean": result.high_q_residual_mean,
                "high_q_check_passed": result.high_q_check_passed,
            },
            ensure_ascii=False,
        )
    )


def _cmd_subtract_fluorescence(args: argparse.Namespace) -> None:
    sample = _normalize_q_profile(
        read_external_1d_profile(args.sample), profile_label="sample"
    )
    high_q_window = _parse_q_window(
        args.qmin, args.qmax, min_flag="--qmin", max_flag="--qmax"
    )
    q_fluo = i_fluo = err_fluo = None
    fluo_profile = None
    if args.fluorescence is not None:
        fluo_profile = _normalize_q_profile(
            read_external_1d_profile(args.fluorescence),
            profile_label="fluorescence",
        )
        q_fluo = fluo_profile["x"]
        i_fluo = profile_intensity(fluo_profile)
        err_fluo = profile_uncertainty(fluo_profile)
    result = subtract_fluorescence(
        sample["x"],
        profile_intensity(sample),
        profile_uncertainty(sample),
        sample_profile=sample,
        method=args.method,
        f0=args.f0,
        f0_uncertainty=args.f0_uncertainty,
        beta=args.beta,
        beta_uncertainty=args.beta_uncertainty,
        high_q_window=high_q_window,
        q_fluorescence=q_fluo,
        i_fluorescence=i_fluo,
        err_fluorescence=err_fluo,
        fluorescence_profile=fluo_profile,
    )
    print(
        json.dumps(
            {
                "points": int(result.q.size),
                "method": result.method,
                "beta": result.beta,
                "beta_uncertainty": result.beta_uncertainty,
                "f0": result.f0,
                "f0_uncertainty": result.f0_uncertainty,
                "high_q_residual_mean": result.high_q_residual_mean,
                "high_q_check_passed": result.high_q_check_passed,
                "high_q_points": result.high_q_points,
                "negative_fraction": result.negative_fraction,
            },
            ensure_ascii=False,
        )
    )


def _cmd_bl19b2_abs2d(args: argparse.Namespace) -> None:
    from .workflows.bl19b2_abs2d import BL19B2Abs2DConfig, run_bl19b2_abs2d

    if args.command == "bl19b2-abs2d-v1-legacy" and (
        args.monitor_mode is None
        or (args.mu is None and args.sample_thickness_cm is None)
    ):
        print(
            "Legacy v1 migration requires explicit monitor and thickness semantics. "
            "Provide --monitor-mode/--mu/--sample-thickness-cm, or explicitly select "
            "--legacy-assume-monitor-rate and --legacy-assume-mu-20-2.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    out = run_bl19b2_abs2d(
        BL19B2Abs2DConfig(
            input_root=args.input_root,
            poni_path=args.poni,
            pydidas_cali_yaml=args.pydidas_cali_yaml,
            mask_path=args.mask,
            dark_path=args.dark,
            background_path=args.background,
            standard_path=args.standard,
            direct_path=args.direct_beam,
            output_root=args.output_root,
            include_manifest_path=args.include_manifest,
            thickness_derivation_path=args.thickness_derivation_json,
            mu_cm_inv=args.mu,
            sample_thickness_cm=args.sample_thickness_cm,
            monitor_mode=args.monitor_mode,
            transmission_abs_uncertainty=args.transmission_abs_uncertainty,
            monitor_relative_standard_uncertainty=(
                args.monitor_relative_standard_uncertainty
            ),
            sample_thickness_relative_standard_uncertainty=(
                args.sample_thickness_relative_standard_uncertainty
            ),
            standard_thickness_relative_standard_uncertainty=(
                args.standard_thickness_relative_standard_uncertainty
            ),
            standard_transmission_abs_uncertainty=(
                args.standard_transmission_abs_uncertainty
            ),
            standard_monitor_relative_standard_uncertainty=(
                args.standard_monitor_relative_standard_uncertainty
            ),
            calibration_background_monitor_relative_standard_uncertainty=(
                args.calibration_background_monitor_relative_standard_uncertainty
            ),
            system_coverage_factor=args.system_coverage_factor,
            mu_relative_standard_uncertainty=args.mu_relative_standard_uncertainty,
            alpha_standard_uncertainty=args.alpha_standard_uncertainty,
            alpha=args.alpha,
            q_window=(args.qmin, args.qmax),
            npt=args.npt,
            dtype=args.dtype,
            dry_run=args.dry_run,
            max_frames=args.max_frames,
            overwrite=args.overwrite,
            write_preview=not args.no_preview,
            standard_thickness_cm=args.standard_thickness_cm,
            standard_key=args.standard_key,
            correct_solid_angle_for_k=args.correct_solid_angle_for_k,
            polarization_factor=args.polarization_factor,
            dark_hot_pixel_threshold=args.dark_hot_pixel_threshold,
            compute=(
                args.compute
                if args.compute is not None
                else os.environ.get("SAXS_COMPUTE_BACKEND", "auto")
            ),
            gpu_device=(
                args.gpu_device
                if args.gpu_device is not None
                else os.environ.get("SAXS_GPU_DEVICE", "auto")
            ),
            workers=_effective_cli_workers(args),
        )
    )
    print(json.dumps(out, ensure_ascii=False))
    if out.get("status") in {"partial", "failed"}:
        raise SystemExit(1)


def _cmd_discover(args: argparse.Namespace) -> None:
    from .core.discovery import discover_dataset

    summary = discover_dataset(
        args.root,
        recursive=not args.no_recursive,
        read_headers=not args.no_headers,
        session_gap_minutes=args.session_gap_minutes,
    )
    payload = summary.to_dict()
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)


def _cmd_profile_inspect(args: argparse.Namespace) -> None:
    from .core.calibration_profile import CalibrationProfile

    if args.profile is not None:
        profile = CalibrationProfile.load(args.profile, verify_files=args.verify_files)
    else:
        profile = CalibrationProfile.from_calibration_record(args.from_record)
    print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))


def _cmd_calibrate_1d_batch(args: argparse.Namespace) -> None:
    from .core.calibration_engine import CalibrationSession
    from .core.calibration_profile import CalibrationProfile
    from .core.execution_policy import RunPolicy

    if args.profile is not None:
        session = CalibrationSession.from_profile_file(args.profile)
    else:
        session = CalibrationSession(
            CalibrationProfile(name="cli_adhoc_1d", k_factor=args.k_factor)
        )
    fluo_window = _parse_q_window(
        args.fluorescence_qmin,
        args.fluorescence_qmax,
        min_flag="--fluorescence-qmin",
        max_flag="--fluorescence-qmax",
    )
    policy = RunPolicy(
        resume_enabled=not args.overwrite,
        overwrite_existing=bool(args.overwrite),
    )
    summary = session.calibrate_1d_batch(
        args.inputs,
        args.output_dir,
        sample_thickness_cm=args.thickness_cm,
        apply_thickness=not args.thickness_already_applied,
        declared_intensity_state=args.intensity_state,
        buffer_path=args.buffer,
        buffer_alpha=args.buffer_alpha,
        buffer_alpha_uncertainty=args.buffer_alpha_uncertainty,
        fluorescence_method=args.fluorescence_method,
        fluorescence_f0=args.fluorescence_f0,
        fluorescence_f0_uncertainty=args.fluorescence_f0_uncertainty,
        fluorescence_beta=args.fluorescence_beta,
        fluorescence_beta_uncertainty=args.fluorescence_beta_uncertainty,
        fluorescence_high_q_window=fluo_window,
        fluorescence_path=args.fluorescence,
        output_formats=_parse_output_formats(args.formats),
        policy=policy,
        workers=_effective_cli_workers(args),
        compute=args.compute,
        gpu_device=args.gpu_device,
    )
    print(json.dumps(summary.to_dict(), ensure_ascii=False))
    if summary.failed > 0 or summary.rejected > 0:
        raise SystemExit(1)


def _cmd_calibrate_2d_batch(args: argparse.Namespace) -> None:
    from .core.calibration_engine import CalibrationSession
    from .core.execution_policy import RunPolicy

    session = CalibrationSession.from_profile_file(args.profile)
    fluo_window = _parse_q_window(
        args.fluorescence_qmin,
        args.fluorescence_qmax,
        min_flag="--fluorescence-qmin",
        max_flag="--fluorescence-qmax",
    )
    policy = RunPolicy(
        resume_enabled=not args.overwrite,
        overwrite_existing=bool(args.overwrite),
    )
    summary = session.calibrate_2d_batch(
        args.inputs,
        args.output_dir,
        backgrounds=args.background,
        darks=args.dark,
        poni_path=args.poni,
        mask_path=args.mask,
        flat_path=args.flat,
        sample_thickness_cm=args.thickness_cm,
        mu_cm_inv=args.mu,
        prefer_same_session=not args.no_prefer_same_session,
        export_1d=not args.no_export_1d,
        export_2d=bool(args.export_2d),
        output_formats=_parse_output_formats(args.formats),
        cal2d_dtype=args.cal2d_dtype,
        cal2d_apply_flat=bool(args.cal2d_apply_flat),
        fluorescence_method=args.fluorescence_method,
        fluorescence_f0=args.fluorescence_f0,
        fluorescence_beta=args.fluorescence_beta,
        fluorescence_high_q_window=fluo_window,
        policy=policy,
        workers=_effective_cli_workers(args),
        compute=args.compute,
        gpu_device=args.gpu_device,
    )
    print(json.dumps(summary.to_dict(), ensure_ascii=False))
    if summary.failed > 0 or summary.rejected > 0:
        raise SystemExit(1)


def _format_hardware_report(payload: dict[str, object]) -> str:
    caps = payload["capabilities"]
    policy = payload["policy"]
    workers = payload["workers"]
    assert isinstance(caps, dict) and isinstance(policy, dict) and isinstance(workers, dict)
    cpu = caps["cpu"]
    backends = caps["backends"]
    blackwell = caps["blackwell_sm120_status"]
    host_ram_mb = cpu.get("memory_mb")
    ram_text = f", {host_ram_mb / 1024.0:.1f} GiB RAM" if host_ram_mb else ""
    lines = [
        "AbsSAXS Hardware & Compute Diagnostics",
        "======================================",
        f"CPU: {cpu['model']} ({cpu['physical_cores']} physical cores / {cpu['logical_cores']} logical threads{ram_text}) [{cpu['os']}]",
        f"Default Auto Workers: cpu={workers['auto_cpu']}, gpu={workers['auto_gpu']}",
        f"Active Policy: backend={policy['effective_backend']} (pyFAI={policy['pyfai_backend']}, 2D={policy['array_backend']})",
        f"Verified Host GPU: {policy['gpu_device_name'] or 'none'} ({policy['gpu_device_id'] or 'CPU'})",
    ]
    if policy.get("fallback_reason"):
        lines.append(f"Fallback Note: {policy['fallback_reason']}")
    lines.append("")
    lines.append("Detected GPU Devices (priority-ranked):")
    all_devs = [
        *backends["cupy"]["devices"],
        *backends["torch_cuda"]["devices"],
        *backends["opencl"]["devices"],
    ]
    if not all_devs:
        lines.append("  (none detected)")
    else:
        for idx, dev in enumerate(all_devs, start=1):
            kind = "DISCRETE" if dev["is_discrete"] and not dev["is_integrated"] else "iGPU"
            fp64 = "FP64" if dev["fp64_supported"] else "FP32"
            lines.append(
                f"  {idx}. [{kind}] {dev['name']} ({dev['backend']} {dev['device_id']}, "
                f"{dev['compute_units']} CU, {dev['memory_mb']} MiB, {fp64}, "
                f"score={dev['rank_score']}, driver={dev['driver_version'] or 'n/a'})"
            )
    lines.append("")
    verified_gpus = blackwell.get("verified_host_gpus") or []
    host_blackwell = bool(blackwell.get("host_blackwell_gpu_present"))
    lines.append(
        "Forward-Compatibility Readiness (Blackwell sm_120, e.g. RTX 5060 Ti): "
        + ("READY" if blackwell.get("ready") else "NEEDS GPU EXTRA")
    )
    lines.append(
        f"  Blackwell GPU installed on host: {'yes' if host_blackwell else 'no'} | "
        f"Verified host discrete GPU(s): {', '.join(verified_gpus) if verified_gpus else 'none'}"
    )
    lines.append(
        f"  OpenCL JIT: {'ready' if blackwell.get('opencl_jit_ready') else 'unavailable'} | "
        f"CuPy sm_120: {'ready' if blackwell.get('cupy_sm120_ready') else 'not installed'} | "
        f"PyTorch sm_120: {'ready' if blackwell.get('torch_sm120_ready') else 'not installed'}"
    )
    for rec in blackwell.get("recommendations", []):
        lines.append(f"  - {rec}")

    bench = payload.get("benchmark")
    if isinstance(bench, dict):
        lines.append("")
        lines.append("Live Benchmark (Synthetic Pilatus 2M, 1679x1475):")
        red = bench["detector_2d_reduction"]
        if red.get("gpu_ms_per_frame") is not None:
            lines.append(
                f"  2D Detector Reduction ({red['gpu_backend']}): "
                f"GPU {red['gpu_ms_per_frame']:.2f} ms vs CPU {red['cpu_ms_per_frame']:.2f} ms "
                f"-> {red['speedup']:.2f}x speedup (max_abs_diff={red['max_abs_diff']:.2e})"
            )
            for b_name, b_info in (red.get("backends") or {}).items():
                if b_name != red["gpu_backend"] and b_info.get("gpu_ms_per_frame") is not None:
                    lines.append(
                        f"    [{b_name}] GPU {b_info['gpu_ms_per_frame']:.2f} ms "
                        f"-> {b_info['speedup']:.2f}x (max_abs_diff={b_info['max_abs_diff']:.2e})"
                    )
        else:
            lines.append(
                f"  2D Detector Reduction: CPU {red['cpu_ms_per_frame']:.2f} ms/frame (GPU inactive)"
            )
        batch_red = bench.get("detector_2d_batch_reduction")
        if isinstance(batch_red, dict):
            if batch_red.get("gpu_ms_per_batch") is not None:
                lines.append(
                    f"  2D Batch Reduction ({batch_red['batch_size']} frames, {batch_red['gpu_backend']}): "
                    f"GPU {batch_red['gpu_ms_per_batch']:.2f} ms ({batch_red['gpu_ms_per_frame']:.2f} ms/frame) "
                    f"vs CPU {batch_red['cpu_ms_per_batch']:.2f} ms -> {batch_red['speedup']:.2f}x speedup "
                    f"(max_abs_diff={batch_red['max_abs_diff']:.2e})"
                )
            else:
                lines.append(
                    f"  2D Batch Reduction ({batch_red['batch_size']} frames): "
                    f"CPU {batch_red['cpu_ms_per_batch']:.2f} ms/batch (GPU inactive)"
                )
        pf = bench["pyfai_integrate1d"]
        if pf.get("available") and pf.get("gpu_ms_per_frame") is not None:
            lines.append(
                f"  pyFAI 1D CSR ({pf['npt']} pts): "
                f"GPU {pf['gpu_ms_per_frame']:.2f} ms vs CPU {pf['cpu_ms_per_frame']:.2f} ms "
                f"-> {pf['speedup']:.2f}x speedup "
                f"(I_max_diff={pf['intensity_max_abs_diff']:.2e}, q_max_diff={pf['q_max_abs_diff']:.2e})"
            )
        elif pf.get("available") and pf.get("cpu_ms_per_frame") is not None:
            lines.append(
                f"  pyFAI 1D CSR ({pf['npt']} pts): CPU {pf['cpu_ms_per_frame']:.2f} ms/frame (GPU inactive)"
            )
        else:
            lines.append("  pyFAI 1D CSR: pyFAI not installed")
        porod = bench.get("porod_invariant_batch")
        if isinstance(porod, dict):
            if porod.get("gpu_ms_per_batch") is not None:
                lines.append(
                    f"  Porod Invariant Batch ({porod['n_curves']}x{porod['npt']}, {porod['gpu_backend']}): "
                    f"GPU {porod['gpu_ms_per_batch']:.2f} ms vs CPU {porod['cpu_ms_per_batch']:.2f} ms "
                    f"-> {porod['speedup']:.2f}x speedup "
                    f"(integral_rel_diff={porod['integral_max_rel_diff']:.2e}, "
                    f"kp_rel_diff={porod['porod_constant_max_rel_diff']:.2e})"
                )
            else:
                lines.append(
                    f"  Porod Invariant Batch ({porod['n_curves']}x{porod['npt']}): "
                    f"CPU {porod['cpu_ms_per_batch']:.2f} ms/batch (GPU inactive)"
                )
    return "\n".join(lines)


def _cmd_hardware(args: argparse.Namespace) -> None:
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")
    caps = detect_compute_capabilities(force_refresh=True)
    policy = resolve_compute_policy(
        args.compute,
        gpu_device=args.gpu_device,
        capabilities=caps,
    )
    payload: dict[str, object] = {
        "capabilities": caps.to_dict(),
        "policy": policy.to_dict(),
        "workers": {
            "auto_cpu": resolve_workers("auto", None, gpu_active=False, capabilities=caps),
            "auto_gpu": resolve_workers("auto", None, gpu_active=True, capabilities=caps),
        },
    }
    if args.benchmark:
        payload["benchmark"] = run_hardware_benchmark(
            repeats=args.repeats,
            compute=args.compute,
            gpu_device=args.gpu_device,
        )
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(_format_hardware_report(payload))


_COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace], None]] = {
    "norm-factor": _cmd_norm_factor,
    "parse-header": _cmd_parse_header,
    "parse-external1d": _cmd_parse_external1d,
    "estimate-k": _cmd_estimate_k,
    "subtract-buffer": _cmd_subtract_buffer,
    "subtract-fluorescence": _cmd_subtract_fluorescence,
    "bl19b2-abs2d": _cmd_bl19b2_abs2d,
    "bl19b2-abs2d-v1-legacy": _cmd_bl19b2_abs2d,
    "discover": _cmd_discover,
    "profile-inspect": _cmd_profile_inspect,
    "calibrate-1d-batch": _cmd_calibrate_1d_batch,
    "calibrate-2d-batch": _cmd_calibrate_2d_batch,
    "hardware": _cmd_hardware,
}


def main() -> None:
    args = build_parser().parse_args()
    handler = _COMMAND_HANDLERS[args.command]
    try:
        handler(args)
    except _EXPECTED_INPUT_ERRORS as exc:
        _die(f"{args.command} failed: {exc}")


if __name__ == "__main__":
    main()
