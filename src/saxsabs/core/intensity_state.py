"""Machine-readable intensity/correction state for 1-D SAXS profiles.

The workbench accepts external profiles and can apply absolute-scale operators.
Column-name heuristics alone are not sufficient to decide whether those
operators have already been applied.  This module keeps that decision small,
typed, and fail-closed so every UI/CLI path can share the same contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import re
from collections.abc import Iterable, Mapping


class IntensityState(str, Enum):
    """Scientific state of a profile before a requested transformation."""

    RELATIVE = "relative"
    RAW_COUNTS = "raw_counts"
    ABSOLUTE_CM_INV = "absolute_cm^-1"
    AMBIGUOUS = "ambiguous"


ABSOLUTE_CORRECTIONS = frozenset({"thickness", "k"})
CM_INV_UNIT_TOKENS = frozenset({"1cm", "cm1", "cminverse", "percm"})

_UNIT_CHAR_MAP = str.maketrans(
    {
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "⁻": "-",
        "−": "-",
        "–": "-",
        "—": "-",
    }
)
_CM_INV_UNIT_RE = re.compile(
    r"^(?:"
    r"1\s*/\s*cm"
    r"|cm\s*(?:\*\*|\^)?\s*\(?\s*-\s*1\s*\)?"
    r"|cm[\s_-]*inverse"
    r"|per[\s_-]*cm"
    r")$"
)


def _translate_unit_chars(value: object) -> str:
    return str(value or "").strip().lower().translate(_UNIT_CHAR_MAP)


def is_cm_inv_intensity_unit(value: object) -> bool:
    """Return True only for explicit cm^-1 unit strings, not length units or 'absolute'."""

    text = _translate_unit_chars(value).strip("_:()[]{}").strip()
    if not text:
        return False
    return bool(_CM_INV_UNIT_RE.fullmatch(text))


def _column_declares_absolute_cm_inv(value: object) -> bool:
    """Recognize only explicit ``I`` columns carrying a reciprocal-cm unit.

    Column names are not units by themselves.  In particular, names such as
    ``image``/``index`` must not become absolute just because they begin with
    the letter ``I``.  The base field is therefore restricted to ``I`` or
    ``I_abs`` and the suffix must explicitly contain either ``1/cm``, ``/cm``
    or a ``cm^-1`` spelling.
    """

    text = _translate_unit_chars(value)
    match = re.match(r"^i(?:_?abs)?(?=$|[\s_:/([{])", text)
    if match is None:
        return False
    suffix = text[match.end() :]
    stripped_suffix = suffix.strip().lstrip("_:").strip().strip("()[]{}").strip()
    if is_cm_inv_intensity_unit(stripped_suffix):
        return True
    if re.fullmatch(r"/\s*cm", stripped_suffix):
        return True
    return False


def _column_declares_absolute_intensity(value: object) -> bool:
    """Recognize explicit absolute-intensity naming without prefix guessing."""

    text = str(value or "").strip()
    normalized = _normalized_token(text)
    if normalized == "iabs":
        return True
    if _column_declares_absolute_cm_inv(text):
        return True
    if normalized in {"absolute", "absoluteintensity"}:
        return True
    lowered = _translate_unit_chars(text)
    abs_match = re.match(r"^absolute(?:[\s_:/([{]+)(.+)$", lowered)
    if abs_match is not None and is_cm_inv_intensity_unit(abs_match.group(1)):
        return True
    return False


KNOWN_CORRECTIONS = frozenset(
    {
        "dark",
        "background",
        "monitor",
        "transmission",
        "thickness",
        "k",
        "solid_angle",
        "polarization",
        "flat_field",
        "buffer",
        "fluorescence",
    }
)


@dataclass(frozen=True)
class IntensityStateAssessment:
    """Classification result with auditable evidence."""

    state: IntensityState
    corrections_applied: tuple[str, ...]
    evidence: tuple[str, ...]
    do_not_repeat: tuple[str, ...] = ()

    @property
    def is_absolute(self) -> bool:
        return self.state is IntensityState.ABSOLUTE_CM_INV

    @property
    def protected_corrections(self) -> tuple[str, ...]:
        """Corrections blocked from repetition, without treating guards as proof."""

        return tuple(sorted(set(self.corrections_applied) | set(self.do_not_repeat)))


def _normalized_token(value: object) -> str:
    text = str(value or "").strip().lower().translate(
        str.maketrans(
            {
                "⁰": "0",
                "¹": "1",
                "²": "2",
                "³": "3",
                "⁴": "4",
                "⁵": "5",
                "⁶": "6",
                "⁷": "7",
                "⁸": "8",
                "⁹": "9",
                "⁻": "-",
                "−": "-",
                "–": "-",
                "—": "-",
            }
        )
    )
    return re.sub(r"[^a-z0-9]+", "", text)


def _canonical_correction(value: object) -> str:
    token = _normalized_token(value)
    aliases = {
        "dark": "dark",
        "darkfield": "dark",
        "background": "background",
        "bg": "background",
        "monitor": "monitor",
        "mon": "monitor",
        "transmission": "transmission",
        "trans": "transmission",
        "t": "transmission",
        "thickness": "thickness",
        "d": "thickness",
        "k": "k",
        "kfactor": "k",
        "solidangle": "solid_angle",
        "polarization": "polarization",
        "flat": "flat_field",
        "flatfield": "flat_field",
        "buffer": "buffer",
        "fluorescence": "fluorescence",
        "fluo": "fluorescence",
        "xrf": "fluorescence",
        "fluorescencebackground": "fluorescence",
    }
    canonical = aliases.get(token)
    if canonical is None:
        raise ValueError(f"unknown correction ledger entry: {value!r}")
    return canonical


def parse_correction_ledger(value: object) -> tuple[str, ...]:
    """Parse a correction ledger without silently accepting unknown entries."""

    if value is None:
        return ()
    items: Iterable[object]
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"none", "null", "[]"}:
            return ()
        if text.startswith("["):
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError("invalid JSON correction ledger") from exc
            if not isinstance(decoded, list):
                raise ValueError("correction ledger JSON must be a list")
            items = decoded
        else:
            items = re.split(r"[,;|]+", text)
    elif isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray, Mapping)):
        items = value
    else:
        raise ValueError("correction ledger must be a list or delimited string")

    canonical = {_canonical_correction(item) for item in items if str(item).strip()}
    return tuple(sorted(canonical))


def serialize_correction_ledger(corrections: Iterable[object]) -> str:
    """Return a stable JSON representation suitable for text/HDF5 metadata."""

    return json.dumps(list(parse_correction_ledger(corrections)), separators=(",", ":"))


def _state_from_metadata(value: object) -> IntensityState | None:
    token = _normalized_token(value)
    aliases = {
        "relative": IntensityState.RELATIVE,
        "relativeintensity": IntensityState.RELATIVE,
        "raw": IntensityState.RAW_COUNTS,
        "rawcounts": IntensityState.RAW_COUNTS,
        "counts": IntensityState.RAW_COUNTS,
        "absolutecm1": IntensityState.ABSOLUTE_CM_INV,
        "absolute1cm": IntensityState.ABSOLUTE_CM_INV,
        "ambiguous": IntensityState.AMBIGUOUS,
        "unknown": IntensityState.AMBIGUOUS,
    }
    return aliases.get(token) if token else None


def assess_intensity_state(profile: Mapping[str, object]) -> IntensityStateAssessment:
    """Classify an external profile using metadata, units, and column semantics.

    Explicit metadata is strongest.  Conflicting evidence is never resolved by
    guessing; it yields ``AMBIGUOUS`` and must be handled by the caller.
    """

    provenance = profile.get("operator_provenance")
    provenance = provenance if isinstance(provenance, Mapping) else {}
    evidence: list[str] = []

    explicit_states: set[IntensityState] = set()
    invalid_explicit_state = False
    for metadata in (profile, provenance):
        if "intensity_state" not in metadata:
            continue
        metadata_state_value = metadata["intensity_state"]
        metadata_state = _state_from_metadata(metadata_state_value)
        is_nonempty = (
            metadata_state_value is not None
            and bool(str(metadata_state_value).strip())
        )
        if metadata_state is not None:
            explicit_states.add(metadata_state)
        elif is_nonempty:
            invalid_explicit_state = True

    state_metadata_conflict = len(explicit_states) > 1
    explicit_state_is_ambiguous = IntensityState.AMBIGUOUS in explicit_states
    if state_metadata_conflict:
        evidence.append("conflicting_intensity_state_metadata")
    elif explicit_states:
        state_value = next(iter(explicit_states))
        evidence.append(f"metadata:intensity_state={state_value.value}")
    if invalid_explicit_state:
        evidence.append("invalid_metadata:intensity_state")

    profile_corrections_present = "corrections_applied" in profile
    provenance_corrections_present = "corrections_applied" in provenance
    profile_corrections = (
        parse_correction_ledger(profile["corrections_applied"])
        if profile_corrections_present
        else ()
    )
    provenance_corrections = (
        parse_correction_ledger(provenance["corrections_applied"])
        if provenance_corrections_present
        else ()
    )
    correction_metadata_conflict = (
        profile_corrections_present
        and provenance_corrections_present
        and profile_corrections != provenance_corrections
    )
    correction_ledger = (
        provenance_corrections
        if provenance_corrections_present
        else profile_corrections
    )

    profile_repeat_present = "do_not_repeat" in profile
    provenance_repeat_present = "do_not_repeat" in provenance
    profile_repeat_ledger = (
        parse_correction_ledger(profile["do_not_repeat"])
        if profile_repeat_present
        else ()
    )
    provenance_repeat_ledger = (
        parse_correction_ledger(provenance["do_not_repeat"])
        if provenance_repeat_present
        else ()
    )
    repeat_metadata_conflict = (
        profile_repeat_present
        and provenance_repeat_present
        and profile_repeat_ledger != provenance_repeat_ledger
    )
    repeat_ledger = (
        provenance_repeat_ledger if provenance_repeat_present else profile_repeat_ledger
    )
    corrections_present = (
        profile_corrections_present or provenance_corrections_present
    )
    do_not_repeat_present = profile_repeat_present or provenance_repeat_present
    ledger_conflict = (
        (
            corrections_present
            and do_not_repeat_present
            and correction_ledger != repeat_ledger
        )
        or correction_metadata_conflict
        or repeat_metadata_conflict
    )
    if correction_ledger:
        evidence.append("ledger:corrections_applied=" + ",".join(correction_ledger))
    if repeat_ledger:
        evidence.append("ledger:do_not_repeat=" + ",".join(repeat_ledger))
    if ledger_conflict:
        evidence.append("conflicting_correction_ledgers")
    if correction_metadata_conflict or repeat_metadata_conflict:
        evidence.append("conflicting_top_level_and_nested_ledgers")

    semantic_states: set[IntensityState] = set()
    raw_i_col = profile.get("i_col", "")
    i_col = _normalized_token(raw_i_col)
    if _column_declares_absolute_intensity(raw_i_col):
        semantic_states.add(IntensityState.ABSOLUTE_CM_INV)
        evidence.append(f"column:{raw_i_col}")
    elif i_col.startswith("irel") or "relative" in i_col:
        semantic_states.add(IntensityState.RELATIVE)
        evidence.append(f"column:{profile.get('i_col')}")
    elif i_col in {"count", "counts", "signal", "rawintensity"}:
        semantic_states.add(IntensityState.RAW_COUNTS)
        evidence.append(f"column:{profile.get('i_col')}")

    intensity_unit_records: list[tuple[str, str]] = []
    for source_name, metadata in (("profile", profile), ("operator_provenance", provenance)):
        raw_unit = metadata.get("intensity_unit")
        unit_text = str(raw_unit or "").strip()
        if unit_text:
            intensity_unit_records.append((source_name, unit_text))
            if is_cm_inv_intensity_unit(unit_text):
                semantic_states.add(IntensityState.ABSOLUTE_CM_INV)
                evidence.append(f"unit:{unit_text}")
            else:
                evidence.append(f"declared_unit:{source_name}:{unit_text}")

    # Normalize only units already recognized by the shared cm^-1 helper.
    # Other tokens remain opaque; this detects contradictory declarations
    # without inventing conversions or a second unit vocabulary.
    unit_semantics = {
        "cm^-1" if is_cm_inv_intensity_unit(unit) else _normalized_token(unit)
        for _, unit in intensity_unit_records
    }
    unit_metadata_conflict = len(unit_semantics) > 1
    if unit_metadata_conflict:
        evidence.append("conflicting_intensity_unit_metadata")

    # ``corrections_applied`` is evidence about the physical state.  The
    # ``do_not_repeat`` ledger is an execution guard and may be stricter than
    # the recorded state, so it must not by itself relabel a relative profile
    # as absolute.  Both ledgers are still merged above for duplicate-operation
    # checks.
    if ABSOLUTE_CORRECTIONS.issubset(correction_ledger):
        semantic_states.add(IntensityState.ABSOLUTE_CM_INV)
    absolute_state_claim = (
        IntensityState.ABSOLUTE_CM_INV in semantic_states
        or IntensityState.ABSOLUTE_CM_INV in explicit_states
        or ABSOLUTE_CORRECTIONS.issubset(correction_ledger)
    )
    invalid_absolute_unit = absolute_state_claim and any(
        not is_cm_inv_intensity_unit(unit) for _, unit in intensity_unit_records
    )
    if invalid_absolute_unit:
        evidence.append("invalid_metadata:intensity_unit")
    semantic_states.update(explicit_states)

    non_ambiguous = {state for state in semantic_states if state is not IntensityState.AMBIGUOUS}
    if (
        len(non_ambiguous) > 1
        or explicit_state_is_ambiguous
        or state_metadata_conflict
        or invalid_explicit_state
        or ledger_conflict
        or unit_metadata_conflict
        or invalid_absolute_unit
    ):
        state = IntensityState.AMBIGUOUS
        evidence.append("conflict_or_explicit_ambiguity")
    elif non_ambiguous:
        state = next(iter(non_ambiguous))
    else:
        state = IntensityState.AMBIGUOUS
        evidence.append("no_machine_readable_intensity_state")

    return IntensityStateAssessment(
        state=state,
        corrections_applied=correction_ledger,
        evidence=tuple(evidence),
        do_not_repeat=repeat_ledger,
    )


def require_relative_input_for_absolute_scaling(
    profile: Mapping[str, object],
    *,
    profile_name: str = "profile",
    corrections_to_apply: Iterable[object] = ABSOLUTE_CORRECTIONS,
    required_existing_corrections: Iterable[object] = (),
) -> IntensityStateAssessment:
    """Require a relative profile before applying K or K/d.

    Absolute and ambiguous profiles are rejected with distinct messages so the
    UI can explain whether the problem is duplicate correction or missing
    provenance.
    """

    assessment = assess_intensity_state(profile)
    if assessment.state is IntensityState.ABSOLUTE_CM_INV:
        raise ValueError(
            f"{profile_name}: input is already absolute intensity (cm^-1); "
            "refusing to apply K or thickness again"
        )
    if assessment.state is IntensityState.RAW_COUNTS:
        raise ValueError(
            f"{profile_name}: input contains raw counts, not a reduced relative profile; "
            "complete dark/background/monitor/transmission normalization before K or K/d"
        )
    if assessment.state is IntensityState.AMBIGUOUS:
        raise ValueError(
            f"{profile_name}: intensity state is ambiguous; provide machine-readable "
            "intensity_state=relative provenance before applying K or K/d"
        )
    requested = set(parse_correction_ledger(corrections_to_apply))
    required_existing = set(parse_correction_ledger(required_existing_corrections))
    overlap = set(assessment.protected_corrections) & requested
    if overlap:
        raise ValueError(
            f"{profile_name}: correction ledger already contains requested correction(s): "
            + ", ".join(sorted(overlap))
        )
    # Execution guards prevent duplication but are not evidence that a
    # correction was physically applied.  Required inherited corrections must
    # therefore come from corrections_applied only.
    missing = required_existing - set(assessment.corrections_applied)
    if missing:
        raise ValueError(
            f"{profile_name}: correction ledger is missing required existing correction(s): "
            + ", ".join(sorted(missing))
        )
    return assessment


def _resolved_intensity_unit(
    profile: Mapping[str, object], provenance: Mapping[str, object]
) -> object:
    top_unit = profile.get("intensity_unit")
    if top_unit is not None and str(top_unit).strip():
        return top_unit
    return provenance.get("intensity_unit", "")


def require_absolute_input_for_buffer_subtraction(
    profile: Mapping[str, object],
    *,
    profile_name: str = "buffer",
) -> IntensityStateAssessment:
    """Require a fully traceable absolute profile before buffer subtraction."""

    assessment = assess_intensity_state(profile)
    if assessment.state is not IntensityState.ABSOLUTE_CM_INV:
        raise ValueError(
            f"{profile_name}: profile must be explicit absolute intensity in cm^-1"
        )
    provenance = profile.get("operator_provenance")
    provenance = provenance if isinstance(provenance, Mapping) else {}
    raw_unit = _resolved_intensity_unit(profile, provenance)
    if not is_cm_inv_intensity_unit(raw_unit):
        raise ValueError(f"{profile_name}: intensity_unit must be 1/cm")
    corrections = set(assessment.corrections_applied)
    missing = set(ABSOLUTE_CORRECTIONS) - corrections
    if missing:
        raise ValueError(
            f"{profile_name}: absolute {profile_name} ledger is missing: "
            + ", ".join(sorted(missing))
        )
    if "buffer" in assessment.protected_corrections:
        raise ValueError(f"{profile_name}: profile is already buffer-subtracted")
    return assessment


def require_absolute_input_for_fluorescence_subtraction(
    profile: Mapping[str, object],
    *,
    profile_name: str = "sample",
) -> IntensityStateAssessment:
    """Require a traceable absolute profile before subtracting fluorescence."""

    assessment = assess_intensity_state(profile)
    if assessment.state is not IntensityState.ABSOLUTE_CM_INV:
        raise ValueError(
            f"{profile_name}: fluorescence subtraction requires explicit "
            "absolute intensity in cm^-1"
        )
    provenance = profile.get("operator_provenance")
    provenance = provenance if isinstance(provenance, Mapping) else {}
    raw_unit = _resolved_intensity_unit(profile, provenance)
    if not is_cm_inv_intensity_unit(raw_unit):
        raise ValueError(f"{profile_name}: intensity_unit must be 1/cm")
    corrections = set(assessment.corrections_applied)
    missing = set(ABSOLUTE_CORRECTIONS) - corrections
    if missing:
        raise ValueError(
            f"{profile_name}: absolute ledger is missing: "
            + ", ".join(sorted(missing))
        )
    if "fluorescence" in assessment.protected_corrections:
        raise ValueError(
            f"{profile_name}: profile is already fluorescence-subtracted"
        )
    return assessment
