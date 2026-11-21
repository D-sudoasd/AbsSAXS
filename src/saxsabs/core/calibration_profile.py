"""Reusable, tamper-evident SAXS calibration profiles and thread-safe asset caching.

A :class:`CalibrationProfile` captures the complete physical setup, operator
settings, optional calibrated K factor, uncertainty summary, and provenance
required to reuse one calibration cleanly across Python API scripts, CLI batch
commands, and desktop workbench sessions.

:class:`CalibrationAssetCache` provides thread-safe, stat-validated caching of
shared detector assets (dark/background/mask/flat arrays, pre-normalized blank
frames, pyFAI azimuthal integrators, and SHA-256 digests) so batch runs avoid
redundant disk I/O and geometry initialization while automatically invalidating
whenever an underlying file changes on disk.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
import datetime as _dt
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import threading
from typing import Any
import uuid

import numpy as np

from saxsabs.core.calibration import SRM3600_CERTIFIED_THICKNESS_CM
from saxsabs.core.calibration_context import (
    CalibrationContext,
    normalize_standard_key,
    sha256_file,
)
from saxsabs.core.calibration_record import read_calibration_record
from saxsabs.core.detector_reduction import NormalizedDetectorFrame, normalize_detector_frame
from saxsabs.io.detector_images import DetectorImageLoad, load_detector_image


CALIBRATION_PROFILE_SCHEMA = "saxsabs.calibration_profile.v1"
DEFAULT_FORMULA_VERSION = "v3_nist_blank_exposure_matched"


def _check_optional_positive(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite positive real number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and > 0")
    return number


def _check_optional_nonnegative(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite non-negative real number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and >= 0")
    return number


def _check_optional_sha256(name: str, value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError(f"{name} must be a 64-character lowercase SHA-256 hex digest")
    return text


def _check_optional_window(name: str, value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain two finite increasing values")
    if any(isinstance(v, (bool, np.bool_)) for v in value):
        raise ValueError(f"{name} must contain two finite increasing values")
    lo, hi = float(value[0]), float(value[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0 or lo >= hi:
        raise ValueError(f"{name} must contain finite non-negative increasing values")
    return (lo, hi)


def _canonical_json_text(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _profile_payload_fingerprint(payload: Mapping[str, Any]) -> str:
    body = dict(payload)
    body.pop("profile_fingerprint", None)
    return hashlib.sha256(_canonical_json_text(body).encode("utf-8")).hexdigest()


def _atomic_write_text(target: Path, text: str, *, overwrite: bool) -> None:
    if target.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing calibration profile: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            try:
                os.link(temporary, target)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"refusing to overwrite existing calibration profile: {target}"
                ) from exc
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class CalibrationProfile:
    """Reusable, portable SAXS calibration profile / recipe.

    May represent either an uncalibrated recipe template (``k_factor=None``)
    or a calibrated, verifiable session profile (``k_factor > 0``).
    """

    name: str
    description: str = ""
    k_factor: float | None = None
    k_std: float | None = None
    k_statistical_standard_uncertainty: float | None = None
    k_standard_uncertainty: float | None = None
    k_expanded_uncertainty: float | None = None
    coverage_factor: float | None = None
    standard_key: str = "SRM3600"
    standard_thickness_cm: float | None = SRM3600_CERTIFIED_THICKNESS_CM
    water_temperature_C: float | None = None
    monitor_mode: str = "rate"
    formula_version: str = DEFAULT_FORMULA_VERSION
    alpha: float = 1.0
    q_window: tuple[float, float] = (0.01, 0.2)
    npt: int = 1000
    correct_solid_angle: bool = True
    polarization_factor: float | None = None
    thickness_mode: str = "fixed"
    sample_thickness_cm: float | None = None
    mu_cm_inv: float | None = None
    poni_path: str | None = None
    poni_sha256: str | None = None
    mask_path: str | None = None
    mask_sha256: str | None = None
    flat_path: str | None = None
    flat_sha256: str | None = None
    standard_path: str | None = None
    background_path: str | None = None
    dark_path: str | None = None
    fluorescence_method: str | None = None
    fluorescence_f0: float | None = None
    fluorescence_beta: float = 1.0
    fluorescence_high_q_window: tuple[float, float] | None = None
    calibration_context: CalibrationContext | None = None
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        name_text = str(self.name or "").strip()
        if not name_text:
            raise ValueError("CalibrationProfile name must be non-empty")
        object.__setattr__(self, "name", name_text)
        object.__setattr__(self, "description", str(self.description or ""))

        mode = str(self.monitor_mode or "").strip().lower()
        if mode not in {"rate", "integrated"}:
            raise ValueError("monitor_mode must be 'rate' or 'integrated'")
        object.__setattr__(self, "monitor_mode", mode)

        formula = str(self.formula_version or "").strip()
        if not formula:
            raise ValueError("formula_version must be non-empty")
        object.__setattr__(self, "formula_version", formula)

        std_key = normalize_standard_key(self.standard_key)
        object.__setattr__(self, "standard_key", std_key)

        std_thk = _check_optional_positive("standard_thickness_cm", self.standard_thickness_cm)
        if std_key == "SRM3600" and std_thk is not None:
            if not math.isclose(
                std_thk,
                SRM3600_CERTIFIED_THICKNESS_CM,
                rel_tol=0.0,
                abs_tol=math.ulp(SRM3600_CERTIFIED_THICKNESS_CM),
            ):
                raise ValueError(
                    "SRM 3600 standard_thickness_cm must equal the certified 0.1055 cm"
                )
        object.__setattr__(self, "standard_thickness_cm", std_thk)

        if self.water_temperature_C is not None:
            if isinstance(self.water_temperature_C, (bool, np.bool_)):
                raise ValueError("water_temperature_C must be finite and in [4, 40]")
            temp = float(self.water_temperature_C)
            if not math.isfinite(temp) or temp < 4.0 or temp > 40.0:
                raise ValueError("water_temperature_C must be finite and in [4, 40]")
            object.__setattr__(self, "water_temperature_C", temp)

        object.__setattr__(self, "k_factor", _check_optional_positive("k_factor", self.k_factor))
        object.__setattr__(self, "k_std", _check_optional_nonnegative("k_std", self.k_std))
        object.__setattr__(
            self,
            "k_statistical_standard_uncertainty",
            _check_optional_nonnegative(
                "k_statistical_standard_uncertainty",
                self.k_statistical_standard_uncertainty,
            ),
        )
        object.__setattr__(
            self,
            "k_standard_uncertainty",
            _check_optional_nonnegative("k_standard_uncertainty", self.k_standard_uncertainty),
        )
        object.__setattr__(
            self,
            "k_expanded_uncertainty",
            _check_optional_nonnegative("k_expanded_uncertainty", self.k_expanded_uncertainty),
        )
        object.__setattr__(
            self,
            "coverage_factor",
            _check_optional_positive("coverage_factor", self.coverage_factor),
        )

        alpha_v = _check_optional_positive("alpha", self.alpha)
        assert alpha_v is not None
        object.__setattr__(self, "alpha", alpha_v)

        q_win = _check_optional_window("q_window", self.q_window)
        assert q_win is not None
        object.__setattr__(self, "q_window", q_win)

        if isinstance(self.npt, (bool, np.bool_)) or int(self.npt) < 3:
            raise ValueError("npt must be an integer >= 3")
        object.__setattr__(self, "npt", int(self.npt))

        object.__setattr__(self, "correct_solid_angle", bool(self.correct_solid_angle))
        if self.polarization_factor is not None:
            if isinstance(self.polarization_factor, (bool, np.bool_)):
                raise ValueError("polarization_factor must be finite and in [-1, 1]")
            pol = float(self.polarization_factor)
            if not math.isfinite(pol) or pol < -1.0 or pol > 1.0:
                raise ValueError("polarization_factor must be finite and in [-1, 1]")
            object.__setattr__(self, "polarization_factor", pol)

        t_mode = str(self.thickness_mode or "fixed").strip().lower()
        if t_mode not in {"fixed", "beer_lambert"}:
            raise ValueError("thickness_mode must be 'fixed' or 'beer_lambert'")
        object.__setattr__(self, "thickness_mode", t_mode)

        object.__setattr__(
            self,
            "sample_thickness_cm",
            _check_optional_positive("sample_thickness_cm", self.sample_thickness_cm),
        )
        object.__setattr__(self, "mu_cm_inv", _check_optional_positive("mu_cm_inv", self.mu_cm_inv))

        for path_field in (
            "poni_path",
            "mask_path",
            "flat_path",
            "standard_path",
            "background_path",
            "dark_path",
        ):
            raw = getattr(self, path_field)
            text = str(raw).strip() if raw is not None else ""
            object.__setattr__(self, path_field, text or None)

        for sha_field in ("poni_sha256", "mask_sha256", "flat_sha256"):
            object.__setattr__(
                self,
                sha_field,
                _check_optional_sha256(sha_field, getattr(self, sha_field)),
            )

        fluo_f0 = _check_optional_nonnegative("fluorescence_f0", self.fluorescence_f0)
        fluo_beta = _check_optional_positive("fluorescence_beta", self.fluorescence_beta)
        assert fluo_beta is not None
        object.__setattr__(self, "fluorescence_f0", fluo_f0)
        object.__setattr__(self, "fluorescence_beta", fluo_beta)
        object.__setattr__(
            self,
            "fluorescence_high_q_window",
            _check_optional_window(
                "fluorescence_high_q_window", self.fluorescence_high_q_window
            ),
        )
        if self.fluorescence_method is not None:
            method_text = str(self.fluorescence_method).strip()
            object.__setattr__(self, "fluorescence_method", method_text or None)

        if self.calibration_context is not None and not isinstance(
            self.calibration_context, CalibrationContext
        ):
            raise ValueError("calibration_context must be a CalibrationContext or None")
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def is_calibrated(self) -> bool:
        return self.k_factor is not None

    def scientific_payload(self) -> dict[str, Any]:
        """Return canonical scientific parameters for fingerprinting and comparison."""
        return {
            "k_factor": self.k_factor,
            "k_std": self.k_std,
            "k_statistical_standard_uncertainty": self.k_statistical_standard_uncertainty,
            "k_standard_uncertainty": self.k_standard_uncertainty,
            "k_expanded_uncertainty": self.k_expanded_uncertainty,
            "coverage_factor": self.coverage_factor,
            "standard_key": self.standard_key,
            "standard_thickness_cm": self.standard_thickness_cm,
            "water_temperature_C": self.water_temperature_C,
            "monitor_mode": self.monitor_mode,
            "formula_version": self.formula_version,
            "alpha": self.alpha,
            "q_window": list(self.q_window),
            "npt": self.npt,
            "correct_solid_angle": self.correct_solid_angle,
            "polarization_factor": self.polarization_factor,
            "thickness_mode": self.thickness_mode,
            "sample_thickness_cm": self.sample_thickness_cm,
            "mu_cm_inv": self.mu_cm_inv,
            "poni_sha256": self.poni_sha256,
            "mask_sha256": self.mask_sha256,
            "flat_sha256": self.flat_sha256,
            "fluorescence_method": self.fluorescence_method,
            "fluorescence_f0": self.fluorescence_f0,
            "fluorescence_beta": self.fluorescence_beta,
            "fluorescence_high_q_window": (
                list(self.fluorescence_high_q_window)
                if self.fluorescence_high_q_window is not None
                else None
            ),
            "calibration_context": (
                self.calibration_context.to_dict()
                if self.calibration_context is not None
                else None
            ),
        }

    def fingerprint(self) -> str:
        """Return a deterministic SHA-256 fingerprint of this profile's scientific state."""
        return hashlib.sha256(
            _canonical_json_text(self.scientific_payload()).encode("utf-8")
        ).hexdigest()

    def compatibility_issues(self, other: "CalibrationProfile") -> list[str]:
        """Return operator settings that differ between two calibration profiles."""
        fields_to_check = (
            "formula_version",
            "monitor_mode",
            "poni_sha256",
            "mask_sha256",
            "flat_sha256",
            "correct_solid_angle",
            "polarization_factor",
        )
        return [
            field_name
            for field_name in fields_to_check
            if getattr(self, field_name) != getattr(other, field_name)
        ]

    def with_calibration(
        self,
        *,
        k_factor: float,
        k_std: float | None = None,
        k_statistical_standard_uncertainty: float | None = None,
        k_standard_uncertainty: float | None = None,
        k_expanded_uncertainty: float | None = None,
        coverage_factor: float | None = None,
        calibration_context: CalibrationContext | None = None,
        poni_path: str | Path | None = None,
        poni_sha256: str | None = None,
        mask_path: str | Path | None = None,
        mask_sha256: str | None = None,
        flat_path: str | Path | None = None,
        flat_sha256: str | None = None,
        standard_path: str | Path | None = None,
        background_path: str | Path | None = None,
        dark_path: str | Path | None = None,
    ) -> "CalibrationProfile":
        """Return a copy updated with calibrated K values, hashes, and timestamp."""
        return replace(
            self,
            k_factor=float(k_factor),
            k_std=k_std,
            k_statistical_standard_uncertainty=k_statistical_standard_uncertainty,
            k_standard_uncertainty=k_standard_uncertainty,
            k_expanded_uncertainty=k_expanded_uncertainty,
            coverage_factor=coverage_factor,
            calibration_context=(
                calibration_context
                if calibration_context is not None
                else self.calibration_context
            ),
            poni_path=str(poni_path) if poni_path is not None else self.poni_path,
            poni_sha256=poni_sha256 if poni_sha256 is not None else self.poni_sha256,
            mask_path=str(mask_path) if mask_path is not None else self.mask_path,
            mask_sha256=mask_sha256 if mask_sha256 is not None else self.mask_sha256,
            flat_path=str(flat_path) if flat_path is not None else self.flat_path,
            flat_sha256=flat_sha256 if flat_sha256 is not None else self.flat_sha256,
            standard_path=str(standard_path) if standard_path is not None else self.standard_path,
            background_path=(
                str(background_path) if background_path is not None else self.background_path
            ),
            dark_path=str(dark_path) if dark_path is not None else self.dark_path,
            created_at=_dt.datetime.now().isoformat(timespec="seconds"),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": CALIBRATION_PROFILE_SCHEMA,
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at,
            "scientific_fingerprint": self.fingerprint(),
            "k_factor": self.k_factor,
            "k_std": self.k_std,
            "k_statistical_standard_uncertainty": self.k_statistical_standard_uncertainty,
            "k_standard_uncertainty": self.k_standard_uncertainty,
            "k_expanded_uncertainty": self.k_expanded_uncertainty,
            "coverage_factor": self.coverage_factor,
            "standard_key": self.standard_key,
            "standard_thickness_cm": self.standard_thickness_cm,
            "water_temperature_C": self.water_temperature_C,
            "monitor_mode": self.monitor_mode,
            "formula_version": self.formula_version,
            "alpha": self.alpha,
            "q_window": list(self.q_window),
            "npt": self.npt,
            "correct_solid_angle": self.correct_solid_angle,
            "polarization_factor": self.polarization_factor,
            "thickness_mode": self.thickness_mode,
            "sample_thickness_cm": self.sample_thickness_cm,
            "mu_cm_inv": self.mu_cm_inv,
            "paths": {
                "poni": self.poni_path,
                "mask": self.mask_path,
                "flat": self.flat_path,
                "standard": self.standard_path,
                "background": self.background_path,
                "dark": self.dark_path,
            },
            "hashes": {
                "poni_sha256": self.poni_sha256,
                "mask_sha256": self.mask_sha256,
                "flat_sha256": self.flat_sha256,
            },
            "fluorescence": {
                "method": self.fluorescence_method,
                "f0": self.fluorescence_f0,
                "beta": self.fluorescence_beta,
                "high_q_window": (
                    list(self.fluorescence_high_q_window)
                    if self.fluorescence_high_q_window is not None
                    else None
                ),
            },
            "calibration_context": (
                self.calibration_context.to_dict()
                if self.calibration_context is not None
                else None
            ),
            "metadata": dict(self.metadata),
        }
        payload["profile_fingerprint"] = _profile_payload_fingerprint(payload)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CalibrationProfile":
        if not isinstance(payload, Mapping):
            raise ValueError("calibration profile payload must be a JSON object")
        schema = payload.get("schema")
        if schema != CALIBRATION_PROFILE_SCHEMA:
            raise ValueError(
                f"unsupported calibration profile schema: {schema!r} "
                f"(expected {CALIBRATION_PROFILE_SCHEMA!r})"
            )
        recorded_fp = payload.get("profile_fingerprint")
        if recorded_fp is not None:
            if not isinstance(recorded_fp, str) or not hmac.compare_digest(
                recorded_fp, _profile_payload_fingerprint(payload)
            ):
                raise ValueError("calibration profile fingerprint integrity check failed")

        paths = payload.get("paths") or {}
        hashes = payload.get("hashes") or {}
        fluo = payload.get("fluorescence") or {}
        if not isinstance(paths, Mapping) or not isinstance(hashes, Mapping) or not isinstance(fluo, Mapping):
            raise ValueError("calibration profile nested paths/hashes/fluorescence must be objects")

        raw_ctx = payload.get("calibration_context")
        ctx = CalibrationContext.from_dict(dict(raw_ctx)) if isinstance(raw_ctx, Mapping) else None

        profile = cls(
            name=str(payload.get("name", "")),
            description=str(payload.get("description", "")),
            k_factor=payload.get("k_factor"),
            k_std=payload.get("k_std"),
            k_statistical_standard_uncertainty=payload.get("k_statistical_standard_uncertainty"),
            k_standard_uncertainty=payload.get("k_standard_uncertainty"),
            k_expanded_uncertainty=payload.get("k_expanded_uncertainty"),
            coverage_factor=payload.get("coverage_factor"),
            standard_key=str(payload.get("standard_key", "SRM3600")),
            standard_thickness_cm=payload.get("standard_thickness_cm"),
            water_temperature_C=payload.get("water_temperature_C"),
            monitor_mode=str(payload.get("monitor_mode", "rate")),
            formula_version=str(payload.get("formula_version", DEFAULT_FORMULA_VERSION)),
            alpha=payload.get("alpha", 1.0),
            q_window=tuple(payload.get("q_window", (0.01, 0.2))),
            npt=payload.get("npt", 1000),
            correct_solid_angle=bool(payload.get("correct_solid_angle", True)),
            polarization_factor=payload.get("polarization_factor"),
            thickness_mode=str(payload.get("thickness_mode", "fixed")),
            sample_thickness_cm=payload.get("sample_thickness_cm"),
            mu_cm_inv=payload.get("mu_cm_inv"),
            poni_path=paths.get("poni"),
            poni_sha256=hashes.get("poni_sha256"),
            mask_path=paths.get("mask"),
            mask_sha256=hashes.get("mask_sha256"),
            flat_path=paths.get("flat"),
            flat_sha256=hashes.get("flat_sha256"),
            standard_path=paths.get("standard"),
            background_path=paths.get("background"),
            dark_path=paths.get("dark"),
            fluorescence_method=fluo.get("method"),
            fluorescence_f0=fluo.get("f0"),
            fluorescence_beta=fluo.get("beta", 1.0),
            fluorescence_high_q_window=(
                tuple(fluo["high_q_window"])
                if fluo.get("high_q_window") is not None
                else None
            ),
            calibration_context=ctx,
            created_at=str(payload.get("created_at", "")),
            metadata=dict(payload.get("metadata") or {}),
        )
        recorded_sci = payload.get("scientific_fingerprint")
        if recorded_sci is not None and recorded_sci != profile.fingerprint():
            raise ValueError("calibration profile scientific_fingerprint mismatch")
        return profile

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Persist this profile atomically with integrity fingerprinting."""
        target = Path(path).expanduser().resolve()
        profile_to_save = (
            self
            if self.created_at
            else replace(self, created_at=_dt.datetime.now().isoformat(timespec="seconds"))
        )
        text = json.dumps(profile_to_save.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        _atomic_write_text(target, text, overwrite=overwrite)
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        verify_files: bool = False,
    ) -> "CalibrationProfile":
        """Load and verify a saved :class:`CalibrationProfile` JSON file."""
        profile_path = Path(path).expanduser().resolve()
        try:
            payload = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"calibration profile is unreadable: {profile_path}") from exc
        profile = cls.from_dict(payload)
        if verify_files:
            for path_attr, hash_attr, label in (
                ("poni_path", "poni_sha256", "PONI"),
                ("mask_path", "mask_sha256", "mask"),
                ("flat_path", "flat_sha256", "flat"),
            ):
                raw_path = getattr(profile, path_attr)
                expected_hash = getattr(profile, hash_attr)
                if raw_path is None:
                    continue
                resolved = Path(raw_path).expanduser()
                if not resolved.is_absolute():
                    resolved = (profile_path.parent / resolved).resolve()
                if not resolved.is_file():
                    raise FileNotFoundError(f"profile {label} file not found: {resolved}")
                if expected_hash is not None and sha256_file(resolved) != expected_hash:
                    raise ValueError(f"profile {label} SHA-256 mismatch: {resolved}")
        return profile

    @classmethod
    def from_calibration_record(
        cls,
        record_path: str | Path,
        *,
        name: str | None = None,
    ) -> "CalibrationProfile":
        """Import a validated workbench v1/v2 calibration record into a CalibrationProfile."""
        loaded = read_calibration_record(record_path)
        ctx = loaded.calibration_context
        unc = loaded.calibration_uncertainty or {}
        profile_name = name or loaded.record_path.stem
        return cls(
            name=profile_name,
            description=f"Imported from {loaded.record_path.name} ({loaded.schema})",
            k_factor=loaded.k_factor,
            k_statistical_standard_uncertainty=unc.get("k_statistical_standard_uncertainty"),
            k_standard_uncertainty=unc.get("k_standard_uncertainty"),
            k_expanded_uncertainty=unc.get("k_expanded_uncertainty"),
            coverage_factor=unc.get("coverage_factor"),
            standard_key=ctx.standard_key,
            standard_thickness_cm=ctx.standard_thickness_cm,
            water_temperature_C=ctx.water_temperature_C,
            monitor_mode=ctx.monitor_mode,
            formula_version=ctx.formula_version,
            alpha=ctx.background_scale_alpha if ctx.background_scale_alpha is not None else 1.0,
            q_window=ctx.q_window if ctx.q_window is not None else (0.01, 0.2),
            npt=ctx.integration_npt if ctx.integration_npt is not None else 1000,
            correct_solid_angle=ctx.correct_solid_angle,
            polarization_factor=ctx.polarization_factor,
            poni_path=str(loaded.poni_path),
            poni_sha256=ctx.poni_sha256,
            mask_path=str(loaded.mask_path) if loaded.mask_path is not None else None,
            mask_sha256=ctx.mask_sha256,
            flat_path=str(loaded.flat_path) if loaded.flat_path is not None else None,
            flat_sha256=ctx.flat_sha256,
            standard_path=(
                str(loaded.standard_data_path) if loaded.standard_data_path is not None else None
            ),
            background_path=(
                str(loaded.background_data_paths[0]) if loaded.background_data_paths else None
            ),
            dark_path=str(loaded.dark_data_paths[0]) if loaded.dark_data_paths else None,
            calibration_context=ctx,
            metadata={
                "source_record_path": str(loaded.record_path),
                "source_record_schema": loaded.schema,
                "provenance_complete": loaded.provenance_complete,
                "provenance_missing": list(loaded.provenance_missing),
            },
        )


class CalibrationAssetCache:
    """Thread-safe, stat-keyed LRU cache for shared detector and geometry assets."""

    def __init__(self, *, max_entries: int = 64) -> None:
        if isinstance(max_entries, (bool, np.bool_)) or int(max_entries) < 1:
            raise ValueError("max_entries must be an integer >= 1")
        self._max_entries = int(max_entries)
        self._lock = threading.RLock()
        self._store: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _file_key(path: str | Path) -> tuple[str, int, int]:
        resolved = Path(path).expanduser().resolve()
        try:
            st = resolved.stat()
            return (str(resolved), int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            return (str(resolved), -1, -1)

    def _get_or_compute(self, key: tuple[Any, ...], builder: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._store:
                self._hits += 1
                self._store.move_to_end(key)
                return self._store[key]
        value = builder()
        with self._lock:
            if key in self._store:
                self._hits += 1
                self._store.move_to_end(key)
                return self._store[key]
            self._misses += 1
            self._store[key] = value
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)
            return value

    def get_file_sha256(self, path: str | Path) -> str:
        """Return cached SHA-256 digest invalidated automatically if file stat changes."""
        resolved = Path(path).expanduser().resolve()
        key = ("sha256", self._file_key(resolved))
        return str(self._get_or_compute(key, lambda: sha256_file(resolved)))

    def get_detector_image(
        self,
        path: str | Path,
        *,
        dtype: np.dtype | type[np.generic] | None = np.float64,
        open_image_fn: Callable[[str | Path], Any] | None = None,
    ) -> DetectorImageLoad:
        """Load and cache a detector image with read-only pixel buffer protection."""
        resolved = Path(path).expanduser().resolve()
        dtype_tag = None if dtype is None else np.dtype(dtype).name
        opener_tag = id(open_image_fn) if open_image_fn is not None else 0
        key = ("detector_image", self._file_key(resolved), dtype_tag, opener_tag)

        def _load() -> DetectorImageLoad:
            loaded = load_detector_image(resolved, dtype=dtype, open_image_fn=open_image_fn)
            data = np.array(loaded.data, copy=True)
            data.setflags(write=False)
            return DetectorImageLoad(data=data, header=dict(loaded.header))

        return self._get_or_compute(key, _load)

    def get_normalized_background(
        self,
        background_path: str | Path,
        dark_path: str | Path,
        *,
        background_exposure_s: float,
        dark_exposure_s: float,
        background_monitor: float,
        monitor_mode: str,
        open_image_fn: Callable[[str | Path], Any] | None = None,
    ) -> NormalizedDetectorFrame:
        """Cache the exposure-matched, monitor-normalized NIST blank detector frame."""
        bg_key = self._file_key(background_path)
        dark_key = self._file_key(dark_path)
        opener_tag = id(open_image_fn) if open_image_fn is not None else 0
        key = (
            "norm_bg",
            bg_key,
            dark_key,
            float(background_exposure_s),
            float(dark_exposure_s),
            float(background_monitor),
            str(monitor_mode).strip().lower(),
            opener_tag,
        )

        def _build() -> NormalizedDetectorFrame:
            bg_loaded = self.get_detector_image(
                background_path, dtype=np.float64, open_image_fn=open_image_fn
            )
            dark_loaded = self.get_detector_image(
                dark_path, dtype=np.float64, open_image_fn=open_image_fn
            )
            frame = normalize_detector_frame(
                bg_loaded.data,
                dark_loaded.data,
                image_exposure_s=background_exposure_s,
                dark_exposure_s=dark_exposure_s,
                monitor=background_monitor,
                transmission=1.0,
                monitor_mode=monitor_mode,
            )
            img = np.array(frame.image, copy=True)
            img.setflags(write=False)
            return NormalizedDetectorFrame(
                image=img,
                normalization_factor=frame.normalization_factor,
                dark_scale=frame.dark_scale,
            )

        return self._get_or_compute(key, _build)

    def get_integrator(self, poni_path: str | Path) -> Any:
        """Load and cache a pyFAI AzimuthalIntegrator bound to the PONI stat key."""
        resolved = Path(poni_path).expanduser().resolve()
        key = ("integrator", self._file_key(resolved))

        def _load_ai() -> Any:
            try:
                import pyFAI
            except ImportError as exc:
                raise ImportError("pyFAI is required for 2D azimuthal integration") from exc
            return pyFAI.load(str(resolved))

        return self._get_or_compute(key, _load_ai)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._store),
                "max_entries": self._max_entries,
            }

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0


__all__ = [
    "CALIBRATION_PROFILE_SCHEMA",
    "CalibrationAssetCache",
    "CalibrationProfile",
]
