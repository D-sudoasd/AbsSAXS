"""Instrument header parsing, operator provenance, and acquisition timestamps."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from saxsabs.core.intensity_state import IntensityState, assess_intensity_state


FLOAT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
COMMA_THOUSANDS_PATTERN = re.compile(
    r"(?<!\d)[-+]?[1-9]\d{0,2}(?:,\d{3})+(?:[eE][-+]?\d+)?(?!\d)"
)
_NONFINITE_NUMERIC_MARKERS = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
    }
)


def _is_numeric_syntax_token(value: object) -> bool:
    """Return whether a text token is numeric syntax for header detection.

    Explicit non-finite spellings are accepted here only to distinguish a
    headerless numeric first row from a textual header.  Downstream numeric
    parsing still applies its finite-value and uncertainty rules.
    """

    token = str(value).strip().lower()
    return FLOAT_PATTERN.fullmatch(token) is not None or token in _NONFINITE_NUMERIC_MARKERS


_OPERATOR_PROVENANCE_ALIASES = {
    "calibrationcontextfingerprint": "calibration_context_fingerprint",
    "contextfingerprint": "calibration_context_fingerprint",
    "kfactor": "k_factor",
    "calibrationk": "k_factor",
    "formulaversion": "formula_version",
    "monitormode": "monitor_mode",
    "correctsolidangle": "correct_solid_angle",
    "polarizationfactor": "polarization_factor",
    "ponisha256": "poni_sha256",
    "geometrysha256": "poni_sha256",
    "masksha256": "mask_sha256",
    "flatsha256": "flat_sha256",
    "intensitystate": "intensity_state",
    "correctionsapplied": "corrections_applied",
    "donotrepeat": "do_not_repeat",
    "intensityunit": "intensity_unit",
    "qunit": "q_unit",
    "thicknesscm": "thickness_cm",
    "inheritedthicknesscm": "thickness_cm",
    "thicknesssource": "thickness_source",
    "inheritedthicknesssource": "thickness_source",
    "buffersourcename": "buffer_source_name",
    "buffersourcesha256": "buffer_source_sha256",
    "bufferalpha": "buffer_alpha",
    "bufferalphauncertainty": "buffer_alpha_uncertainty",
    "fluorescencemethod": "fluorescence_method",
    "fluorescencef0": "fluorescence_f0",
    "fluorescencef0uncertainty": "fluorescence_f0_uncertainty",
    "fluorescencebeta": "fluorescence_beta",
    "fluorescencebetauncertainty": "fluorescence_beta_uncertainty",
    "fluorescencehighqwindow": "fluorescence_high_q_window",
    "fluorescencesourcename": "fluorescence_source_name",
    "fluorescencesourcesha256": "fluorescence_source_sha256",
    "uncertaintymodel": "uncertainty_model",
    "uncertaintytype": "uncertainty_type",
}


def profile_intensity(profile: dict[str, Any]) -> np.ndarray:
    """Return the intensity array without assuming a relative or absolute label."""

    for key in ("intensity", "i_abs", "i_rel"):
        if key in profile:
            return np.asarray(profile[key], dtype=np.float64)
    raise KeyError("profile has no intensity array")


def profile_uncertainty(profile: dict[str, Any]) -> np.ndarray:
    """Return the uncertainty array without assuming a relative or absolute label."""

    for key in ("uncertainty", "err_abs", "err_rel"):
        if key in profile:
            return np.asarray(profile[key], dtype=np.float64)
    raise KeyError("profile has no uncertainty array")


def _attach_intensity_arrays(
    payload: dict[str, Any],
    intensity: np.ndarray,
    uncertainty: np.ndarray,
) -> dict[str, Any]:
    """Expose intensity under a key that matches the assessed scientific state."""

    payload["intensity"] = intensity
    payload["uncertainty"] = uncertainty
    assessment = assess_intensity_state(payload)
    payload["intensity_state"] = assessment.state.value
    if assessment.state is IntensityState.ABSOLUTE_CM_INV:
        payload["i_abs"] = intensity
        payload["err_abs"] = uncertainty
    elif assessment.state is IntensityState.RELATIVE:
        payload["i_rel"] = intensity
        payload["err_rel"] = uncertainty
    return payload


def _operator_provenance_key(value: object) -> str | None:
    normalized = re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())
    return _OPERATOR_PROVENANCE_ALIASES.get(normalized)


def _read_text_operator_provenance(lines: list[str]) -> dict[str, str]:
    provenance: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue
        match = re.match(
            r"^([^:=]+)\s*[:=]\s*(.*?)\s*$",
            stripped.lstrip("#").strip(),
        )
        if match is None:
            continue
        key = _operator_provenance_key(match.group(1))
        if key is not None:
            provenance[key] = match.group(2).strip()
    return provenance


def norm_key(key: Any) -> str:
    if key is None:
        return ""
    s = str(key).strip().lower().replace(" ", "")
    s = s.replace("-", "").replace("_", "")
    return s


def extract_float(raw: Any) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None

    if "," in s and "." not in s:
        grouped = COMMA_THOUSANDS_PATTERN.search(s)
        if grouped:
            s = grouped.group(0).replace(",", "")
        else:
            s = s.replace(",", ".")
    else:
        s = s.replace(",", "")

    m = FLOAT_PATTERN.search(s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


def normalize_transmission(trans: float | None, raw: Any = None, key: Any = None) -> float | None:
    if trans is None:
        return None
    try:
        t = float(trans)
    except Exception:
        return None
    if not np.isfinite(t):
        return None
    raw_s = str(raw).strip().lower() if raw is not None else ""
    key_s = norm_key(key) if key is not None else ""

    has_pct_hint = (
        "%" in raw_s
        or "percent" in raw_s
        or "pct" in raw_s
        or "percent" in key_s
        or "pct" in key_s
    )

    if has_pct_hint:
        t /= 100.0
    elif 2.0 <= t <= 100.0:
        t /= 100.0

    if not np.isfinite(t) or t <= 0 or t > 1.0:
        return None
    return t


def parse_header_values(
    header_mapping: dict[str, Any] | None,
) -> tuple[float | None, float | None, float | None]:
    meta: dict[str, str] = {}

    def add_meta(k: Any, v: Any) -> None:
        if k is None or v is None:
            return
        nk = norm_key(k)
        if nk:
            meta[nk] = str(v).strip()

    for k, v in (header_mapping or {}).items():
        add_meta(k, v)

    exp_keys = ["exposuretime", "counttime", "acqtime", "exposure", "time"]
    mon_keys = ["monitor", "beammonitor", "ionchamber", "mon", "i0", "flux"]
    trans_keys = ["sampletransmission", "transmission", "trans", "abs"]
    exp_exact_only = {"time"}
    mon_exact_only = {"mon", "i0"}
    trans_exact_only = {"abs"}

    def get_val(
        keys: list[str], exact_only: set[str] | None = None
    ) -> tuple[str | None, str | None]:
        exact_only = set(exact_only or set())

        for k in keys:
            if k in meta:
                return meta[k], k

        for k in keys:
            if k in exact_only:
                continue
            for mk, mv in meta.items():
                if mk.startswith(k) or mk.endswith(k):
                    return mv, mk

        for k in keys:
            if k in exact_only or len(k) < 6:
                continue
            for mk, mv in meta.items():
                if k in mk:
                    return mv, mk

        return None, None

    exp_raw, exp_key = get_val(exp_keys, exp_exact_only)
    mon_raw, _ = get_val(mon_keys, mon_exact_only)
    trans_raw, trans_key = get_val(trans_keys, trans_exact_only)

    exp = extract_float(exp_raw)
    mon = extract_float(mon_raw)
    trans = extract_float(trans_raw)

    if exp is not None:
        raw_l = str(exp_raw or "").strip().lower()
        key_l = str(exp_key or "").strip().lower().rstrip(")]}")
        is_ms = bool(
            re.search(
                r"(?:^|[\d\s/(\[])(?:ms|msec|millisecond|milliseconds)(?=$|[^a-z])",
                raw_l,
            )
        ) or key_l.endswith(("ms", "msec", "millisecond", "milliseconds"))
        is_us = bool(
            re.search(
                r"(?:^|[\d\s/(\[])(?:us|µs|μs|usec|microsecond|microseconds)(?=$|[^a-z])",
                raw_l,
            )
        ) or key_l.endswith(("us", "µs", "μs", "usec", "microsecond", "microseconds"))
        if is_ms:
            exp /= 1000.0
        elif is_us:
            exp /= 1_000_000.0

    trans = normalize_transmission(trans, raw=trans_raw, key=trans_key)
    return exp, mon, trans


# ---------------------------------------------------------------------------
# Acquisition timestamp extraction (for 机时 / session grouping)
# ---------------------------------------------------------------------------

_ACQ_TIME_KEYS = [
    # common synchrotron / area detector header keys (case-insensitive after norm)
    "starttime",
    "acquisitiontime",
    "exposurestart",
    "startdate",
    "collectiontime",
    "headertime",
    "datetime",
    "date",
    "time",
    "unixepoch",
    "epoc",
    "mtime",  # last resort in some detectors
]

_NON_TIMESTAMP_TIME_KEYS = frozenset(
    {
        "exposuretime",
        "exposureperiod",
        "counttime",
        "acqtime",
        "livetime",
        "realtime",
        "deadtime",
        "dwelltime",
        "frametime",
        "integrationtime",
        "readouttime",
        "shuttertime",
    }
)
_NON_TIMESTAMP_SUBSTRINGS = (
    "exposure",
    "period",
    "duration",
    "dwell",
    "counttime",
    "acqtime",
    "livetime",
    "deadtime",
    "readout",
)
_CALENDAR_OR_CLOCK_HINT = re.compile(
    r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
    r"|\d{1,2}:\d{2}"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"mon|tue|wed|thu|fri|sat|sun)\b)",
    re.IGNORECASE,
)


def _is_non_timestamp_key(normalized_key: str) -> bool:
    if normalized_key in _NON_TIMESTAMP_TIME_KEYS:
        return True
    if normalized_key == "exposurestart":
        return False
    return any(part in normalized_key for part in _NON_TIMESTAMP_SUBSTRINGS)


def _try_parse_datetime(value: Any) -> float | None:
    """Best-effort conversion of many date/time header formats to unix timestamp."""

    def parse_numeric_epoch(number: float) -> float | None:
        if not np.isfinite(number):
            return None
        # Choose the unit whose conversion lands in a plausible Unix epoch
        # range.  Testing the converted value, rather than only the raw
        # magnitude, distinguishes seconds, milliseconds, microseconds and
        # nanoseconds for both native numerics and numeric strings.
        for scale in (1.0, 1.0e3, 1.0e6, 1.0e9):
            seconds = number / scale
            if 1.0e9 <= seconds <= 5.0e9:
                return seconds
        return None

    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.number)):
        return parse_numeric_epoch(float(value))

    s = str(value).strip()
    if not s or s.lower() in ("none", "null", "nan"):
        return None

    # Try common numeric unix cases first
    try:
        parsed = parse_numeric_epoch(float(s))
        if parsed is not None:
            return parsed
    except (TypeError, ValueError):
        pass

    # Try python's datetime + dateutil if present
    try:
        from datetime import datetime

        # Native ISO-8601 parsing handles fractional seconds and Z / +HH:MM offsets.
        iso_candidate = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
        try:
            dt_iso = datetime.fromisoformat(iso_candidate)
            return dt_iso.timestamp()
        except ValueError:
            pass

        # Common beamline formats not covered by fromisoformat
        for fmt in (
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%d/%m/%Y %H:%M:%S",
            "%Y-%m-%d",
        ):
            try:
                dt = datetime.strptime(s.split(".")[0], fmt)
                return dt.timestamp()
            except Exception:
                continue
    except Exception:
        pass

    # dateutil is the most robust fallback (optional dependency), but guard
    # against fabricating today's date from bare duration strings like "1.0 s".
    if _CALENDAR_OR_CLOCK_HINT.search(s) is None:
        return None
    try:
        from dateutil import parser as du_parser  # type: ignore

        dt = du_parser.parse(s, fuzzy=True)
        return dt.timestamp()
    except Exception:
        pass

    return None


def extract_acquisition_timestamp(
    header: dict[str, Any] | None,
    *,
    fallback_mtime: float | None = None,
) -> float | None:
    """Extract acquisition / start time from a heterogeneous instrument header.

    Returns a unix timestamp (seconds since epoch) when successful, otherwise None.
    This is intentionally best-effort and used primarily for same-session grouping.
    """
    if not header:
        return fallback_mtime

    # Build normalized lookup (stripping hyphens, underscores, spaces, slashes)
    norm: dict[str, Any] = {}
    for k, v in header.items():
        nk = norm_key(k).replace("/", "")
        if nk:
            norm[nk] = v

    for key in _ACQ_TIME_KEYS:
        if key in norm and not _is_non_timestamp_key(key):
            ts = _try_parse_datetime(norm[key])
            if ts is not None:
                return ts

        # also try contains match for longer keys, excluding exposure/duration fields
        for nk, nv in norm.items():
            if _is_non_timestamp_key(nk):
                continue
            if key in nk and len(nk) <= len(key) + 8:
                ts = _try_parse_datetime(nv)
                if ts is not None:
                    return ts

    return fallback_mtime


def parse_header_values_with_meta(
    header_mapping: dict[str, Any] | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Like parse_header_values but also returns best-effort acquisition timestamp.

    Returns (exp, mon, trans, acq_ts_unix).
    The timestamp is best-effort and may be None.
    """
    exp, mon, trans = parse_header_values(header_mapping)
    ts = extract_acquisition_timestamp(header_mapping)
    return exp, mon, trans, ts
