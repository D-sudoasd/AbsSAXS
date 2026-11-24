"""Internal strict scalar and composition validation helpers for core modules."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

import numpy as np

COMPOSITION_FRACTION_SUM_TOLERANCE = 0.02
COMPOSITION_PERCENT_SUM_TOLERANCE = 2.0
_COMPOSITION_SUM_BOUNDARY_EPS = 1.0e-12

ELEMENT_SYMBOL_RE = re.compile(r"[A-Z][a-z]?")
COMPOSITION_TOKEN_RE = re.compile(
    r"([A-Z][a-z]?)\s*:\s*([+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)


def is_bool_like(value: Any) -> bool:
    """Return True for Python ``bool``, NumPy ``np.bool_``, or boolean arrays."""
    if isinstance(value, (bool, np.bool_)):
        return True
    return isinstance(value, np.ndarray) and value.dtype.kind == "b"


def coerce_finite_float(name: str, value: Any) -> float:
    """Coerce a scalar to a finite ``float``, rejecting booleans."""
    if is_bool_like(value):
        raise ValueError(f"{name} must be a finite real number, not bool")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def coerce_positive_float(name: str, value: Any) -> float:
    """Coerce a scalar to a finite ``float > 0``, rejecting booleans."""
    out = coerce_finite_float(name, value)
    if out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


def coerce_nonnegative_float(name: str, value: Any) -> float:
    """Coerce a scalar to a finite ``float >= 0``, rejecting booleans."""
    out = coerce_finite_float(name, value)
    if out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return out


def coerce_strict_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    """Coerce an exact integer without silently truncating floats or accepting bools."""
    if is_bool_like(value):
        raise ValueError(f"{name} must be an integer, not bool")
    if isinstance(value, (int, np.integer)):
        out = int(value)
    elif isinstance(value, str):
        try:
            out = int(value.strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    elif isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)) or not float(value).is_integer():
            raise ValueError(f"{name} must be an integer, got {value!r}")
        out = int(value)
    else:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return out


def normalize_composition_fractions(composition: Mapping[str, Any]) -> dict[str, float]:
    """Validate weight fractions (~1) or weight percent (~100) and normalize to unit sum.

    Applies a ``1e-12`` IEEE-754 boundary tolerance so sums like ``0.82 + 0.20``
    are accepted consistently across both ``mu_calculator`` and ``material_attenuation``.
    """
    validated: dict[str, float] = {}
    for elem, raw_fraction in composition.items():
        if is_bool_like(raw_fraction):
            raise ValueError(f"Weight fraction for {elem!r} must be a real number, not bool")
        try:
            frac = float(raw_fraction)
        except Exception as exc:
            raise ValueError(f"Weight fraction for {elem!r} must be a real number") from exc
        if not math.isfinite(frac):
            raise ValueError(f"Weight fraction for {elem!r} must be finite")
        if frac < 0.0:
            raise ValueError(f"Weight fraction for {elem!r} cannot be negative")
        validated[elem] = frac

    total = math.fsum(validated.values())
    is_fraction_scale = abs(total - 1.0) <= (
        COMPOSITION_FRACTION_SUM_TOLERANCE + _COMPOSITION_SUM_BOUNDARY_EPS
    )
    is_percent_scale = abs(total - 100.0) <= (
        COMPOSITION_PERCENT_SUM_TOLERANCE + _COMPOSITION_SUM_BOUNDARY_EPS
    )
    if not (is_fraction_scale or is_percent_scale):
        raise ValueError(
            "Composition values must sum to approximately 1 (weight fractions) "
            f"or 100 (weight percent); got {total:.6g}"
        )

    items = list(validated.items())
    # Assign the exact unit-sum remainder to the largest-weight element so a
    # zero-weight trailing entry can never turn negative from IEEE-754 rounding.
    anchor_idx = max(range(len(items)), key=lambda idx: (items[idx][1], idx))
    normalized: dict[str, float] = {}
    for idx, (elem, value) in enumerate(items):
        normalized[elem] = 0.0 if idx == anchor_idx else value / total
    other_total = math.fsum(
        frac for idx, frac in enumerate(normalized.values()) if idx != anchor_idx
    )
    normalized[items[anchor_idx][0]] = max(0.0, 1.0 - other_total)
    return normalized


def parse_composition_weights(text: str) -> dict[str, float]:
    """Parse an explicit ``'Elem:amount, ...'`` string into canonical unit-sum weight fractions."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Cannot parse composition string: {text!r}")

    composition: dict[str, float] = {}
    for raw_part in text.split(","):
        token = raw_part.strip()
        match = COMPOSITION_TOKEN_RE.fullmatch(token)
        if match is None:
            raise ValueError(f"Cannot parse composition string: {text!r}")
        elem, raw_val = match.groups()
        if elem in composition:
            raise ValueError(f"Duplicate element in composition string: {elem}")
        value = coerce_finite_float(f"weight amount for {elem}", raw_val)
        if value < 0.0:
            raise ValueError(f"Negative value for element {elem}: {raw_val}")
        composition[elem] = value

    return normalize_composition_fractions(composition)
