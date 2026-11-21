"""Universal X-ray mass-attenuation / linear-attenuation calculator.

Provides μ/ρ (cm²/g) and μ_linear (cm⁻¹) for any element or multi-element
composition at any photon energy, backed by the Elam database via **xraydb**.

Reference
---------
Elam, W.T., Ravel, B.D. & Sieber, J.R. (2002).
*Radiation Physics and Chemistry* **63**, 121–128.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

try:
    import xraydb
except ImportError as _exc:  # pragma: no cover
    raise ImportError(
        "The 'xraydb' package is required for the universal μ calculator.  "
        "Install it with:  pip install xraydb>=4.5"
    ) from _exc


XRAYDB_VERSION = str(getattr(xraydb, "__version__", "unknown"))


def _coerce_positive_finite_scalar(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        out = float(value)
    except Exception as exc:
        raise ValueError(f"{name} must be a real number, got {value!r}") from exc
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


_COMPOSITION_FRACTION_SUM_TOLERANCE = 0.02
_COMPOSITION_PERCENT_SUM_TOLERANCE = 2.0


def _sum_is_within(value: float, expected: float, tolerance: float) -> bool:
    """Compare composition totals while tolerating binary rounding at the boundary."""
    return abs(value - expected) <= tolerance + 1e-12


def _validate_composition_fractions(composition: dict[str, float]) -> dict[str, float]:
    """Validate a composition and return canonical weight fractions.

    Values must unambiguously use either the fractional scale (total near 1) or
    the weight-percent scale (total near 100). Accepted totals are normalized
    to exact unit sum. Incomplete totals are rejected instead of being used to compute
    a proportionally inflated or deflated attenuation coefficient.
    """
    validated: dict[str, float] = {}
    for elem, fraction in composition.items():
        try:
            frac = float(fraction)
        except Exception as exc:
            raise ValueError(f"Weight fraction for {elem!r} must be a real number") from exc
        if not math.isfinite(frac):
            raise ValueError(f"Weight fraction for {elem!r} must be finite")
        if frac < 0:
            raise ValueError(f"Weight fraction for {elem!r} cannot be negative")
        validated[elem] = frac

    total = math.fsum(validated.values())
    is_fraction_scale = _sum_is_within(
        total,
        1.0,
        _COMPOSITION_FRACTION_SUM_TOLERANCE,
    )
    is_percent_scale = _sum_is_within(
        total,
        100.0,
        _COMPOSITION_PERCENT_SUM_TOLERANCE,
    )
    if is_fraction_scale or is_percent_scale:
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

    raise ValueError(
        "Composition values must sum to approximately 1 (weight fractions) "
        f"or 100 (weight percent); got {total:.6g}"
    )


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MuResult:
    """Result of a linear-attenuation coefficient calculation.

    Attributes
    ----------
    mu_rho_cm2_g : float
        Mass attenuation coefficient of the mixture (cm²/g).
    mu_linear_cm_inv : float
        Linear attenuation coefficient  μ = (μ/ρ)_mix × ρ  (cm⁻¹).
    composition : dict[str, float]
        Element symbol → weight-fraction (0–1 scale, sums to ~1).
    density_g_cm3 : float
        Bulk density used (g/cm³).
    energy_keV : float
        Photon energy used (keV).
    element_contributions : dict[str, float]
        Element → its μ/ρ contribution (w_i × (μ/ρ)_i) in cm²/g.
    """

    mu_rho_cm2_g: float
    mu_linear_cm_inv: float
    composition: dict[str, float] = field(repr=False)
    density_g_cm3: float = 0.0
    energy_keV: float = 0.0
    element_contributions: dict[str, float] = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# Common material presets  { key: (display_name, composition_wt_frac, ρ) }
# Compositions are weight fractions (0–1).
# ---------------------------------------------------------------------------
MATERIAL_PRESETS: dict[str, tuple[str, dict[str, float], float]] = {
    "Ti-6Al-4V": (
        "Ti-6Al-4V (Grade 5)",
        {"Ti": 0.90, "Al": 0.06, "V": 0.04},
        4.43,
    ),
    "SS304": (
        "Stainless Steel 304",
        {"Fe": 0.69, "Cr": 0.19, "Ni": 0.10, "Mn": 0.02},
        7.93,
    ),
    "SS316L": (
        "Stainless Steel 316L",
        {"Fe": 0.65, "Cr": 0.17, "Ni": 0.12, "Mo": 0.025, "Mn": 0.02, "Si": 0.0075},
        7.99,
    ),
    "Al-7075": (
        "Al 7075",
        {"Al": 0.895, "Zn": 0.058, "Mg": 0.025, "Cu": 0.016, "Cr": 0.002},
        2.81,
    ),
    "Pure-Fe": ("Pure Fe", {"Fe": 1.0}, 7.874),
    "Pure-Cu": ("Pure Cu", {"Cu": 1.0}, 8.96),
    "Pure-Ti": ("Pure Ti", {"Ti": 1.0}, 4.506),
    "Pure-Al": ("Pure Al", {"Al": 1.0}, 2.70),
    "H2O": ("Water (H₂O)", {"H": 0.1119, "O": 0.8881}, 1.00),
    "SiO2": ("SiO₂ (quartz capillary)", {"Si": 0.4674, "O": 0.5326}, 2.20),
    "Kapton": (
        "Kapton (polyimide)",
        {"C": 0.6911, "H": 0.0265, "N": 0.0733, "O": 0.2091},
        1.42,
    ),
}


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------
def mu_rho_single(element: str, energy_keV: float) -> float:
    """Return mass attenuation coefficient μ/ρ (cm²/g) for one element.

    Parameters
    ----------
    element : str
        Chemical symbol, e.g. ``"Fe"``, ``"Cu"``.
    energy_keV : float
        Photon energy in **keV**.

    Returns
    -------
    float
        μ/ρ in cm²/g.
    """
    energy_keV = _coerce_positive_finite_scalar("Energy", energy_keV)
    energy_eV = energy_keV * 1000.0
    return float(xraydb.mu_elam(element, energy_eV))


def calculate_mu(
    composition: dict[str, float],
    density_g_cm3: float,
    energy_keV: float,
) -> MuResult:
    """Calculate linear attenuation coefficient for a multi-element material.

    Formula:  ``μ_linear = ρ × Σ(w_i × (μ/ρ)_i)``

    Parameters
    ----------
    composition : dict[str, float]
        Element symbols mapped to weight fractions (sum within 2 % of 1) or weight
        percent (sum within 2 of 100). Accepted values are normalized to sum to 1.
    density_g_cm3 : float
        Bulk density (g/cm³).  Must be > 0.
    energy_keV : float
        Photon energy (keV).  Must be > 0.

    Returns
    -------
    MuResult

    Raises
    ------
    ValueError
        On invalid energy, density, empty composition, or ambiguous composition scale.
    """
    if not composition:
        raise ValueError("Composition dict is empty")

    energy_keV = _coerce_positive_finite_scalar("Energy", energy_keV)
    density_g_cm3 = _coerce_positive_finite_scalar("Density", density_g_cm3)
    composition = _validate_composition_fractions(composition)

    energy_eV = energy_keV * 1000.0
    contributions: dict[str, float] = {}
    mu_rho_mix = 0.0

    for elem, w_i in composition.items():
        mu_rho_i = float(xraydb.mu_elam(elem, energy_eV))
        contrib = w_i * mu_rho_i
        contributions[elem] = contrib
        mu_rho_mix += contrib

    mu_linear = mu_rho_mix * density_g_cm3

    return MuResult(
        mu_rho_cm2_g=mu_rho_mix,
        mu_linear_cm_inv=mu_linear,
        composition=dict(composition),
        density_g_cm3=density_g_cm3,
        energy_keV=energy_keV,
        element_contributions=contributions,
    )


# ---------------------------------------------------------------------------
# Composition parsing
# ---------------------------------------------------------------------------
_COMP_RE = re.compile(
    r"([A-Z][a-z]?)\s*:\s*([+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)


def parse_composition_string(text: str) -> dict[str, float]:
    """Parse ``"Fe:0.69, Cr:0.19, Ni:0.10"`` or ``"Fe:69, Cr:19, Ni:10"`` notation.

    A total within 2 % of 1 is treated as weight fractions. A total within
    2 of 100 is treated as weight percent. Accepted values are normalized to
    exact unit sum. Other totals
    are rejected as incomplete or scale-ambiguous.

    Returns
    -------
    dict[str, float]
        Element → weight fraction (0–1 scale).
    """
    if not text or not text.strip():
        raise ValueError(f"Cannot parse composition string: {text!r}")

    comp: dict[str, float] = {}
    for part in text.split(","):
        token = part.strip()
        match = _COMP_RE.fullmatch(token)
        if match is None:
            raise ValueError(f"Cannot parse composition string: {text!r}")
        elem, val = match.groups()
        if elem in comp:
            raise ValueError(f"Duplicate element in composition string: {elem}")
        value = float(val)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite value for element {elem}: {val}")
        if value < 0:
            raise ValueError(f"Negative value for element {elem}: {val}")
        comp[elem] = value

    return _validate_composition_fractions(comp)
