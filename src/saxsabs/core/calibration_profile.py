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
import inspect
import json
import math
from pathlib import Path
import threading
import types
from typing import Any
import weakref

import numpy as np

from saxsabs.core._atomic import atomic_write_json
from saxsabs.core._validation import coerce_strict_int
from saxsabs.core.calibration import SRM3600_CERTIFIED_THICKNESS_CM
from saxsabs.core.calibration_context import (
    CalibrationContext,
    normalize_standard_key,
    sha256_file,
)
from saxsabs.core.calibration_record import (
    _validate_uncertainty_invariants,
    read_calibration_record,
)
from saxsabs.core.detector_reduction import NormalizedDetectorFrame, normalize_detector_frame
from saxsabs.core.fluorescence_subtraction import parse_fluorescence_method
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


def _evict_opener_token_from_weak_cache(
    cache_ref: weakref.ReferenceType[CalibrationAssetCache],
    token: int,
) -> None:
    cache = cache_ref()
    if cache is not None:
        cache._evict_opener_token(token)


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
        if any(ch in name_text for ch in ("\r", "\n")):
            raise ValueError("CalibrationProfile name must not contain newline characters")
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
        k_stat_u = _check_optional_nonnegative(
            "k_statistical_standard_uncertainty",
            self.k_statistical_standard_uncertainty,
        )
        k_std_u = _check_optional_nonnegative(
            "k_standard_uncertainty", self.k_standard_uncertainty
        )
        k_exp_u = _check_optional_nonnegative(
            "k_expanded_uncertainty", self.k_expanded_uncertainty
        )
        cov_f = _check_optional_positive("coverage_factor", self.coverage_factor)
        _validate_uncertainty_invariants(k_stat_u, k_std_u, k_exp_u, cov_f)
        object.__setattr__(self, "k_statistical_standard_uncertainty", k_stat_u)
        object.__setattr__(self, "k_standard_uncertainty", k_std_u)
        object.__setattr__(self, "k_expanded_uncertainty", k_exp_u)
        object.__setattr__(self, "coverage_factor", cov_f)

        alpha_v = _check_optional_positive("alpha", self.alpha)
        if alpha_v is None:
            raise ValueError("alpha must be finite and > 0")
        object.__setattr__(self, "alpha", alpha_v)

        q_win = _check_optional_window("q_window", self.q_window)
        if q_win is None:
            raise ValueError("q_window must contain two finite increasing values")
        object.__setattr__(self, "q_window", q_win)

        object.__setattr__(self, "npt", coerce_strict_int("npt", self.npt, minimum=3))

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
        if fluo_beta is None:
            raise ValueError("fluorescence_beta must be finite and > 0")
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
            object.__setattr__(
                self,
                "fluorescence_method",
                parse_fluorescence_method(method_text).value if method_text else None,
            )

        if self.calibration_context is not None and not isinstance(
            self.calibration_context, CalibrationContext
        ):
            raise ValueError("calibration_context must be a CalibrationContext or None")
        if self.metadata is not None and not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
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
        standard_thickness_cm: float | None = None,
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
        validated_k = _check_optional_positive("k_factor", k_factor)
        if validated_k is None:
            raise ValueError("k_factor must be finite and > 0")

        def _sync_path_and_hash(
            new_path: str | Path | None,
            new_sha: str | None,
            old_path: str | None,
            old_sha: str | None,
        ) -> tuple[str | None, str | None]:
            if new_path is None:
                return old_path, (new_sha if new_sha is not None else old_sha)
            new_path_str = str(new_path).strip() or None
            if new_sha is not None:
                return new_path_str, new_sha
            if new_path_str == old_path:
                return new_path_str, old_sha
            return new_path_str, None

        next_poni_path, next_poni_sha = _sync_path_and_hash(
            poni_path, poni_sha256, self.poni_path, self.poni_sha256
        )
        next_mask_path, next_mask_sha = _sync_path_and_hash(
            mask_path, mask_sha256, self.mask_path, self.mask_sha256
        )
        next_flat_path, next_flat_sha = _sync_path_and_hash(
            flat_path, flat_sha256, self.flat_path, self.flat_sha256
        )
        next_context = (
            calibration_context
            if calibration_context is not None
            else (self.calibration_context if self.k_factor == validated_k else None)
        )
        return replace(
            self,
            k_factor=validated_k,
            k_std=k_std,
            k_statistical_standard_uncertainty=k_statistical_standard_uncertainty,
            k_standard_uncertainty=k_standard_uncertainty,
            k_expanded_uncertainty=k_expanded_uncertainty,
            coverage_factor=coverage_factor,
            standard_thickness_cm=(
                standard_thickness_cm
                if standard_thickness_cm is not None
                else self.standard_thickness_cm
            ),
            calibration_context=next_context,
            poni_path=next_poni_path,
            poni_sha256=next_poni_sha,
            mask_path=next_mask_path,
            mask_sha256=next_mask_sha,
            flat_path=next_flat_path,
            flat_sha256=next_flat_sha,
            standard_path=str(standard_path) if standard_path is not None else self.standard_path,
            background_path=(
                str(background_path) if background_path is not None else self.background_path
            ),
            dark_path=str(dark_path) if dark_path is not None else self.dark_path,
            created_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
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
        if not isinstance(recorded_fp, str) or not recorded_fp or not hmac.compare_digest(
            recorded_fp, _profile_payload_fingerprint(payload)
        ):
            raise ValueError("calibration profile fingerprint integrity check failed")

        paths = payload.get("paths") or {}
        hashes = payload.get("hashes") or {}
        fluo = payload.get("fluorescence") or {}
        if not isinstance(paths, Mapping) or not isinstance(hashes, Mapping) or not isinstance(fluo, Mapping):
            raise ValueError("calibration profile nested paths/hashes/fluorescence must be objects")

        raw_ctx = payload.get("calibration_context")
        if raw_ctx is None:
            ctx = None
        elif isinstance(raw_ctx, Mapping):
            ctx = CalibrationContext.from_dict(dict(raw_ctx))
        else:
            raise ValueError("calibration_context must be a JSON object or null")

        raw_metadata = payload.get("metadata")
        if raw_metadata is None:
            meta_dict: dict[str, Any] = {}
        elif isinstance(raw_metadata, Mapping):
            meta_dict = dict(raw_metadata)
        else:
            raise ValueError("calibration profile metadata must be a JSON object or null")

        raw_q_win = payload.get("q_window", (0.01, 0.2))
        if not isinstance(raw_q_win, (list, tuple)):
            raise ValueError("q_window must contain two finite increasing values")
        raw_fluo_win = fluo.get("high_q_window")
        if raw_fluo_win is not None and not isinstance(raw_fluo_win, (list, tuple)):
            raise ValueError("fluorescence_high_q_window must contain two finite increasing values")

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
            q_window=tuple(raw_q_win),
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
                tuple(raw_fluo_win) if raw_fluo_win is not None else None
            ),
            calibration_context=ctx,
            created_at=str(payload.get("created_at", "")),
            metadata=meta_dict,
        )
        recorded_sci = payload.get("scientific_fingerprint")
        if not isinstance(recorded_sci, str) or not recorded_sci or not hmac.compare_digest(
            recorded_sci, profile.fingerprint()
        ):
            raise ValueError("calibration profile scientific_fingerprint mismatch")
        return profile

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Persist this profile atomically with integrity fingerprinting."""
        target = Path(path).expanduser().resolve()
        profile_to_save = (
            self
            if self.created_at
            else replace(
                self, created_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
            )
        )
        atomic_write_json(
            target,
            profile_to_save.to_dict(),
            overwrite=overwrite,
            allow_nan=False,
            exist_error_message=f"refusing to overwrite existing calibration profile: {target}",
        )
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
                    if expected_hash is not None:
                        raise ValueError(
                            f"profile declares {hash_attr} without a corresponding {path_attr}"
                        )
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
        self._max_entries = coerce_strict_int("max_entries", max_entries, minimum=1)
        self._lock = threading.RLock()
        self._store: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._inflight: dict[tuple[Any, ...], threading.Event] = {}
        self._generation = 0
        self._opener_tokens: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
        self._next_opener_token = 1
        self._integrator_locks: weakref.WeakKeyDictionary[Any, threading.Lock] = (
            weakref.WeakKeyDictionary()
        )
        self._hits = 0
        self._misses = 0

    def _evict_opener_token(self, token: int) -> None:
        with self._lock:
            stale = [
                key
                for key in self._store
                if key
                and key[0] in {"detector_image", "norm_bg"}
                and isinstance(key[-1], tuple)
                and (
                    key[-1] == ("opener", token)
                    or (len(key[-1]) >= 2 and key[-1][0] == "method" and key[-1][1] == token)
                )
            ]
            for key in stale:
                self._store.pop(key, None)

    def _opener_cache_key(self, open_image_fn: Callable[[str | Path], Any] | None) -> tuple[Any, ...] | None:
        """Return a collision-free cache key for ``open_image_fn``, or ``None`` to skip caching."""
        if open_image_fn is None:
            return ("default",)
        if isinstance(open_image_fn, types.BuiltinFunctionType):
            return ("builtin", open_image_fn)
        if inspect.ismethod(open_image_fn):
            owner = open_image_fn.__self__
            func = open_image_fn.__func__
            owner_key = self._weak_token(owner)
            if owner_key is None:
                return None
            return ("method", owner_key, func)
        token = self._weak_token(open_image_fn)
        if token is None:
            return None
        return ("opener", token)

    def _weak_token(self, obj: Any) -> int | None:
        with self._lock:
            try:
                existing = self._opener_tokens.get(obj)
            except TypeError:
                return None
            if existing is not None:
                return existing
            token = self._next_opener_token
            self._next_opener_token += 1
            try:
                self._opener_tokens[obj] = token
                weakref.finalize(
                    obj,
                    _evict_opener_token_from_weak_cache,
                    weakref.ref(self),
                    token,
                )
            except TypeError:
                return None
            return token

    @staticmethod
    def _file_key(path: str | Path) -> tuple[str, int, int]:
        resolved = Path(path).expanduser().resolve()
        try:
            st = resolved.stat()
            return (str(resolved), int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            return (str(resolved), -1, -1)

    def _get_or_compute(self, key: tuple[Any, ...], builder: Callable[[], Any]) -> Any:
        while True:
            with self._lock:
                if key in self._store:
                    self._hits += 1
                    self._store.move_to_end(key)
                    return self._store[key]
                wait_event = self._inflight.get(key)
                if wait_event is None:
                    owner_event = threading.Event()
                    self._inflight[key] = owner_event
                    generation = self._generation
                    break
            wait_event.wait()

        try:
            value = builder()
        except BaseException:
            with self._lock:
                if self._inflight.get(key) is owner_event:
                    self._inflight.pop(key, None)
                owner_event.set()
            raise

        with self._lock:
            if self._inflight.get(key) is owner_event:
                self._inflight.pop(key, None)
            try:
                if self._generation == generation:
                    self._misses += 1
                    self._store[key] = value
                    while len(self._store) > self._max_entries:
                        self._store.popitem(last=False)
                return value
            finally:
                owner_event.set()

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
        """Load and cache a detector image with read-only pixel buffer & header-copy protection."""
        resolved = Path(path).expanduser().resolve()
        dtype_tag = None if dtype is None else np.dtype(dtype).name
        opener_tag = self._opener_cache_key(open_image_fn)

        def _load() -> DetectorImageLoad:
            loaded = load_detector_image(resolved, dtype=dtype, open_image_fn=open_image_fn)
            data = np.array(loaded.data, copy=True)
            data.setflags(write=False)
            return DetectorImageLoad(data=data, header=dict(loaded.header))

        if opener_tag is None:
            entry = _load()
        else:
            key = ("detector_image", self._file_key(resolved), dtype_tag, opener_tag)
            entry = self._get_or_compute(key, _load)
        return DetectorImageLoad(data=entry.data, header=dict(entry.header))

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
        opener_tag = self._opener_cache_key(open_image_fn)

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

        if opener_tag is None:
            return _build()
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

        ai = self._get_or_compute(key, _load_ai)
        self.get_integrator_lock(ai)
        return ai

    def get_integrator_lock(self, integrator: Any) -> threading.Lock | None:
        """Return a shared lock bound to a cached integrator instance."""
        with self._lock:
            try:
                lock = self._integrator_locks.get(integrator)
                if lock is None:
                    lock = threading.Lock()
                    self._integrator_locks[integrator] = lock
                return lock
            except TypeError:
                return None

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
            self._generation += 1
            self._store.clear()
            self._hits = 0
            self._misses = 0


__all__ = [
    "CALIBRATION_PROFILE_SCHEMA",
    "CalibrationAssetCache",
    "CalibrationProfile",
]
