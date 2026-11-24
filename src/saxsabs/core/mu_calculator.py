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
from dataclasses import dataclass, field

from ._validation import (
    is_bool_like,
    normalize_composition_fractions,
    parse_composition_weights,
)

try:
    import xraydb
except ImportError as _exc:  # pragma: no cover
    raise ImportError(
        "The 'xraydb' package is required for the universal μ calculator.  "
        "Install it with:  pip install xraydb>=4.5"
    ) from _exc


XRAYDB_VERSION = str(getattr(xraydb, "__version__", "unknown"))


def _coerce_positive_finite_scalar(name: str, value: float) -> float:
    if is_bool_like(value):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        out = float(value)
    except Exception as exc:
        raise ValueError(f"{name} must be a real number, got {value!r}") from exc
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


def _validate_composition_fractions(composition: dict[str, float]) -> dict[str, float]:
    """Validate a composition and return canonical weight fractions."""
    return normalize_composition_fractions(composition)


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
        {"Fe": 0.6575, "Cr": 0.17, "Ni": 0.12, "Mo": 0.025, "Mn": 0.02, "Si": 0.0075},
        7.99,
    ),
    "Al-7075": (
        "Al 7075",
        {"Al": 0.899, "Zn": 0.058, "Mg": 0.025, "Cu": 0.016, "Cr": 0.002},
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
    mu_rho = float(xraydb.mu_elam(element, energy_eV))
    if not math.isfinite(mu_rho) or mu_rho <= 0:
        raise ValueError(
            f"xraydb returned non-positive or non-finite mu/rho for {element!r} at {energy_keV} keV"
        )
    return mu_rho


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
        if not math.isfinite(mu_rho_i) or mu_rho_i <= 0:
            raise ValueError(
                f"xraydb returned non-positive or non-finite mu/rho for {elem!r} at {energy_keV} keV"
            )
        contrib = w_i * mu_rho_i
        contributions[elem] = contrib
        mu_rho_mix += contrib

    mu_linear = mu_rho_mix * density_g_cm3
    if not (math.isfinite(mu_rho_mix) and mu_rho_mix > 0 and math.isfinite(mu_linear) and mu_linear > 0):
        raise ValueError("calculated attenuation coefficient must be finite and > 0")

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
    return parse_composition_weights(text)
