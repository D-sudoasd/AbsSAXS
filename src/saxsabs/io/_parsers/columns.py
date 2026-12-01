"""Unit normalization and column-role inference for external 1-D SAXS tables."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import pandas as pd

from saxsabs.core.intensity_state import is_cm_inv_intensity_unit


_SUPERSCRIPT_TRANSLATION = str.maketrans(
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


def _normalise_unit_text(value: object) -> str:
    """Return a conservative ASCII token for a unit/header fragment."""

    text = unicodedata.normalize("NFKC", str(value or "").strip().lower())
    text = text.replace("å", "angstrom").replace("Å", "angstrom")
    text = re.sub(r"(?<=[a-z])(?:−|–|—)1", "^-1", text)
    text = text.translate(_SUPERSCRIPT_TRANSLATION)
    return text


def _unit_token(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", _normalise_unit_text(value))


def _unit_delimiters_are_balanced(text: str) -> bool:
    """Reject mismatched or unclosed unit delimiters before token inference."""

    matching = {"(": ")", "[": "]", "{": "}"}
    closing = set(matching.values())
    stack: list[str] = []
    for char in text:
        if char in matching:
            stack.append(matching[char])
        elif char in closing:
            if not stack or stack.pop() != char:
                return False
    return not stack


def canonicalize_q_unit(value: object) -> str | None:
    """Canonicalize common reciprocal-length units used for a Q axis.

    Numeric Q values are intentionally left untouched by the parser.  Unknown
    or unsupported units return ``None`` instead of being guessed.  A bare
    length (``nm``/``angstrom``) is not reciprocal; the source must include
    ``1/``, an explicit ``-1`` exponent, or ``inverse``/``inv``.
    """

    if value is None:
        return None
    text = _normalise_unit_text(value)
    if not text or not _unit_delimiters_are_balanced(text):
        return None

    # A column label may include a leading Q (for example ``Q_A^-1``), but
    # the Q prefix is only syntax.  Remove it only at a token boundary so a
    # malformed name such as ``Q_nonsense_nm^-1`` cannot be rescued by a
    # substring match.
    if text.startswith("q") and (len(text) == 1 or not text[1].isalnum()):
        prefix = re.match(r"^q\s*(?:[_:\-]\s*)?", text)
        text = text[prefix.end() :] if prefix is not None else text[1:]

    # Parenthesized/square/braced unit forms are accepted only when the
    # delimiters wrap the complete unit token.  This rejects conflicting
    # forms such as ``Q (nm^-1) [A^-1]``.
    if text and text[:1] in "([{":
        matching = {"(": ")", "[": "]", "{": "}"}
        if not text.endswith(matching[text[0]]):
            return None
        text = text[1:-1].strip()

    unit = r"(?:a|angstrom|nm|m)"
    matched_unit = re.fullmatch(rf"1\s*/\s*({unit})", text)
    if matched_unit is None:
        matched_unit = re.fullmatch(rf"({unit})\s*(?:\^\s*)?-\s*1", text)
    if matched_unit is None:
        matched_unit = re.fullmatch(rf"(?:inverse|inv)\s*({unit})", text)
    if matched_unit is None:
        matched_unit = re.fullmatch(rf"({unit})[\s_-]+(?:inverse|inv)", text)
    if matched_unit is None:
        return None

    matched_name = matched_unit.group(1)
    if matched_name == "nm":
        return "nm^-1"
    if matched_name == "m":
        return "m^-1"
    return "A^-1"


def q_axis_kind(name: object) -> str:
    """Classify a source X-column as Q, chi, two-theta, or unknown."""

    text = _normalise_unit_text(name).strip()
    if re.search(
        r"(?<![a-z0-9])(?:2theta|two[\s_:\-]*theta)(?=$|[^a-z0-9])",
        text,
        flags=re.IGNORECASE,
    ):
        return "two_theta"
    if re.search(r"(?<![a-z0-9])chi(?=$|[^a-z0-9])", text, flags=re.IGNORECASE):
        return "chi"
    # A leading ``q`` is not enough: quality/query/qwerty are ordinary text
    # fields.  Accept an explicit separator, a numeric suffix (q1), or a
    # directly bracketed unit (Q(...)); these are the unambiguous Q forms used
    # by common 1-D exporters.
    if re.fullmatch(r"q", text, flags=re.IGNORECASE):
        return "q"
    if re.fullmatch(
        r"q(?:a|angstrom|nm|m)(?:\s*\^?\s*-\s*1)",
        text,
        flags=re.IGNORECASE,
    ):
        return "q"
    if re.match(
        r"^q(?:\s*[_:\-]\s*|\s*[([{]|\s*\d+|\s+\S+)",
        text,
        flags=re.IGNORECASE,
    ):
        return "q"
    return "unknown"


def infer_q_unit_from_column(name: object) -> str | None:
    """Infer a canonical Q unit from a column header, without guessing plain Q."""

    if q_axis_kind(name) != "q":
        return None
    text = _normalise_unit_text(name)
    match = re.match(r"^q(?:\s*[_:\-]?\s*)(.*)$", text, flags=re.IGNORECASE)
    suffix = match.group(1) if match is not None else ""
    if not suffix.strip(" _-:()[]{}"):
        return None
    return canonicalize_q_unit("q_" + suffix)


def q_column_unit_hint(name: object) -> str | None:
    """Return an explicit, but possibly unsupported, Q-header unit hint."""

    if q_axis_kind(name) != "q":
        return None
    text = _normalise_unit_text(name)
    match = re.match(r"^q(?:\s*[_:\-]?\s*)(.*)$", text, flags=re.IGNORECASE)
    suffix = match.group(1) if match is not None else ""
    suffix = suffix.strip()
    if suffix[:1] in "_:-":
        suffix = suffix[1:].lstrip()
    if not suffix:
        return None
    if suffix[:1] in "([{":
        matching = {"(": ")", "[": "]", "{": "}"}
        opener = suffix[0]
        if (
            _unit_delimiters_are_balanced(suffix)
            and suffix.endswith(matching[opener])
        ):
            inner = suffix[1:-1].strip()
            return inner or suffix
    return suffix


def has_explicit_q_unit_hint(raw_hint: object, x_col: object) -> bool:
    """Recognize unit-like hints while allowing semantic names such as ``q_ref``."""

    hint = str(raw_hint or "").strip().lower()
    column = unicodedata.normalize("NFKC", str(x_col or "")).lower()
    text = f"{hint} {column}"
    if any(marker in text for marker in ("^", "/", "⁻", "−", "inverse")):
        return True
    if any(char in column for char in "()[]{}"):
        return True
    if re.search(r"(?:^|[\s_-])inv(?=$|[\s_-])", text):
        return True
    return any(
        re.search(rf"(?<![a-z]){token}(?![a-z])", text)
        for token in ("a", "angstrom", "nm", "mm", "cm", "m", "um", "pm")
    )


def is_bare_q_length_header(x_col: object) -> bool:
    """Reject ``Q (nm)``/``Q (angstrom)`` before they become reciprocal Q."""

    text = unicodedata.normalize("NFKC", str(x_col or "")).strip().lower()
    text = text.replace("å", "angstrom").replace("Å", "angstrom")
    if not text.startswith("q"):
        return False
    suffix = re.sub(r"[^a-z0-9]+", "", text[1:])
    return suffix in {"a", "angstrom", "nm", "mm", "cm", "m", "um", "pm"}


def _q_header_has_unsupported_unit_syntax(name: object) -> bool:
    """Identify explicit Q-unit syntax that failed full-header parsing."""

    if q_axis_kind(name) != "q" or canonicalize_q_unit(name) is not None:
        return False
    text = _normalise_unit_text(name)
    hint = q_column_unit_hint(name)
    if not hint:
        return False
    if re.search(r"[\^/]|⁻|[−–—]|(?:^|[\s_-])(?:inverse|inv)(?=$|[\s_-])", text):
        return True
    if any(char in text for char in "()[]{}"):
        known_bare_units = {"a", "angstrom", "nm", "mm", "cm", "m", "um", "pm"}
        return (
            hint not in known_bare_units
            or text.count("(") + text.count("[") + text.count("{") != 1
        )
    return bool(
        re.search(
            r"(?<![a-z])(?:a|angstrom|nm|mm|cm|m|um|pm)(?:\^?-?\d+)",
            text,
        )
        or re.fullmatch(
            r"(?:inv|inverse)(?:a|angstrom|nm|mm|cm|m|um|pm)\d*",
            hint,
        )
    )


def _clean_column_name(name: Any) -> str:
    text = _normalise_unit_text(name).replace("σ", "sigma")
    return re.sub(r"[^a-z0-9]+", "", text)


def _error_column_preference(name: Any) -> int:
    """Rank explicit uncertainty semantics before source-column order."""

    normalized = _clean_column_name(name)
    if normalized in {"error", "errorcm1", "error1cm", "err", "errcm1", "idev"}:
        return 0
    if "combined" in normalized:
        return 1
    if "statistical" in normalized:
        return 3
    return 2


def _column_declares_absolute_cm_inv_header(value: object) -> bool:
    """Return whether an I/I_abs header explicitly carries cm^-1."""

    text = _normalise_unit_text(value).strip()
    match = re.match(r"^i(?:_?abs)?(?=$|[\s_:/([{])", text)
    if match is None:
        return False
    suffix = text[match.end() :].strip().strip("()[]{}").strip()
    return is_cm_inv_intensity_unit(suffix) or bool(
        re.fullmatch(r"/\s*cm", suffix)
    )


def _match_column_score(
    name: str,
    *,
    exact: set[str],
    prefixes: tuple[str, ...] = (),
    suffixes: tuple[str, ...] = (),
) -> int:
    if name in exact:
        return 300
    if any(name.startswith(prefix) and len(name) > len(prefix) for prefix in prefixes):
        return 200
    if any(name.endswith(suffix) and len(name) > len(suffix) for suffix in suffixes):
        return 150
    return 0


def _q_column_score(name: Any) -> int:
    """Score Q-like headers without accepting arbitrary q-prefixed words."""

    clean = _clean_column_name(name)
    if clean in {"q", "chi", "radial", "2theta", "twotheta", "s", "x"}:
        return 300
    if q_axis_kind(name) == "q":
        return 200
    text = _normalise_unit_text(name).strip()
    if re.search(r"(?:[_:\-\s])q$", text, flags=re.IGNORECASE):
        return 150
    if clean.startswith(("chi", "radial", "twotheta")):
        return 200
    return 0


def _intensity_column_score(name: Any) -> int:
    """Score intensity headers without treating every ``i...`` name as I."""

    clean = _clean_column_name(name)
    score = _match_column_score(
        clean,
        exact={
            "i",
            "intensity",
            "irel",
            "iref",
            "imeas",
            "iabs",
            "signal",
            "count",
            "counts",
            "y",
        },
        prefixes=("intensity", "signal", "count", "irel"),
        suffixes=("intensity",),
    )
    if clean.startswith("iabs") and (
        clean == "iabs" or _column_declares_absolute_cm_inv_header(name)
    ):
        score = max(score, 200)
    if _column_declares_absolute_cm_inv_header(name):
        score = max(score, 200)
    return score


def _pick_named_column(
    cols: list[Any],
    used: set[Any],
    *,
    exact: set[str],
    prefixes: tuple[str, ...] = (),
    suffixes: tuple[str, ...] = (),
) -> tuple[Any, bool]:
    best = None
    best_score = 0
    for col in cols:
        if col in used:
            continue
        if exact == {"q", "chi", "radial", "2theta", "twotheta", "s", "x"}:
            score = _q_column_score(col)
        elif exact == {
            "i",
            "intensity",
            "irel",
            "iref",
            "imeas",
            "iabs",
            "signal",
            "count",
            "counts",
            "y",
        }:
            score = _intensity_column_score(col)
        else:
            score = _match_column_score(
                _clean_column_name(col),
                exact=exact,
                prefixes=prefixes,
                suffixes=suffixes,
            )
        if score > best_score:
            best = col
            best_score = score
    return best, best_score > 0


def _comment_header_score(tokens: list[str]) -> int:
    score = 0
    for token in tokens:
        name = _clean_column_name(token)
        score += _q_column_score(token)
        score += _intensity_column_score(token)
        score += _match_column_score(
            name,
            exact={
                "err",
                "error",
                "errors",
                "sigma",
                "std",
                "stdev",
                "unc",
                "uncertainty",
                "idev",
            },
            prefixes=("err", "error", "sigma", "std", "unc", "idev"),
            suffixes=("error", "sigma", "uncertainty"),
        )
    return score


def _merge_parenthesized_header_tokens(
    tokens: list[str],
) -> list[str]:
    """Rejoin complete Q-unit syntax without absorbing an I/error column."""

    opening_to_closing = {"(": ")", "[": "]", "{": "}"}

    def consume_bracket_group(start: int) -> int | None:
        opener = tokens[start][:1]
        closer = opening_to_closing.get(opener)
        if closer is None:
            return None
        end = start
        while end < len(tokens):
            candidate = " ".join(tokens[start : end + 1])
            if candidate.endswith(closer) and _unit_delimiters_are_balanced(candidate):
                return end + 1
            end += 1
        return None

    def is_q_unit_token(token: str) -> bool:
        normalized = _normalise_unit_text(token).strip()
        if not normalized:
            return False
        if normalized in {
            "1",
            "/",
            "^",
            "-",
            "-1",
            "inverse",
            "inv",
            "a",
            "angstrom",
            "nm",
            "mm",
            "cm",
            "m",
            "um",
            "pm",
            "q",
        }:
            return True
        if re.fullmatch(
            r"(?:a|angstrom|nm|mm|cm|m|um|pm)(?:\^?-?\d+)?", normalized
        ):
            return True
        if re.fullmatch(
            r"(?:inv|inverse)(?:a|angstrom|nm|mm|cm|m|um|pm)\d*", normalized
        ):
            return True
        if canonicalize_q_unit(normalized) is not None:
            return True
        return any(marker in normalized for marker in ("/", "^", "⁻", "−"))

    merged: list[str] = []
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if q_axis_kind(token) == "q":
            parts = [token]
            end = idx + 1
            consumed = False
            while end < len(tokens):
                next_token = tokens[end]
                if (
                    _intensity_column_score(next_token) > 0
                    or _error_column_preference(next_token) < 2
                ):
                    break
                if next_token[:1] in opening_to_closing:
                    bracket_end = consume_bracket_group(end)
                    if bracket_end is None:
                        break
                    parts.extend(tokens[end:bracket_end])
                    end = bracket_end
                    consumed = True
                    continue
                if is_q_unit_token(next_token):
                    parts.append(next_token)
                    end += 1
                    consumed = True
                    if canonicalize_q_unit(" ".join(parts)) is not None:
                        next_is_bracket = (
                            end < len(tokens)
                            and tokens[end][:1] in opening_to_closing
                        )
                        if not next_is_bracket:
                            break
                    continue
                break
            if consumed:
                merged.append(" ".join(parts))
                idx = end
                continue

        next_token = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        opener = next_token[:1]
        closer = opening_to_closing.get(opener)
        if closer is not None:
            bracket_end = consume_bracket_group(idx + 1)
            if bracket_end is not None:
                merged.append(" ".join(tokens[idx:bracket_end]))
                idx = bracket_end
                continue
        merged.append(token)
        idx += 1
    return merged


def _has_malformed_unit_header_tokens(tokens: list[str]) -> bool:
    """Detect an unclosed or mismatched delimiter after a named Q column."""

    opening_to_closing = {"(": ")", "[": "]", "{": "}"}
    closing = set(opening_to_closing.values())
    for index, token in enumerate(tokens[:-1]):
        if q_axis_kind(token) != "q":
            continue
        next_token = tokens[index + 1]
        if q_axis_kind(next_token) == "q":
            return True
        opener = next_token[:1]
        expected = opening_to_closing.get(opener)
        if expected is None:
            continue
        for candidate in tokens[index + 1 :]:
            if candidate.endswith(expected):
                if not _unit_delimiters_are_balanced(candidate):
                    return True
                break
            if any(char in candidate for char in closing):
                return True
        else:
            return True
    return False


def _normalise_inferred_header_columns(
    df: pd.DataFrame,
    *,
    header_tokens: list[str] | None = None,
    data_width: int | None = None,
) -> pd.DataFrame:
    """Rejoin parenthesized units in a header parsed by pandas.

    A whitespace-delimited header such as ``Q (nm^-1) I`` is read as three
    column names while its data still have three numeric columns.  The unit
    token is part of the Q label, not a data column; any remaining numeric
    column is retained as an unnamed column so it cannot be mistaken for I.
    """

    columns = [str(column) for column in (header_tokens or list(df.columns))]
    data_width = int(data_width if data_width is not None else df.shape[1])
    merged = _merge_parenthesized_header_tokens(columns)
    if merged != columns and len(merged) > data_width:
        raise ValueError(
            "header has more logical columns than the observed data width"
        )
    if merged == columns and header_tokens is None:
        return df
    if len(merged) < df.shape[1]:
        merged.extend(
            f"__unnamed_{index}"
            for index in range(len(merged), df.shape[1])
        )
    else:
        merged = merged[: df.shape[1]]
    out = df.copy()
    out.columns = merged
    return out
