"""Text-table parsing and profile dispatch for external 1-D SAXS profiles."""

from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path
import re
import shlex
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .cansas import read_cansas1d_xml, read_nxcansas_h5
from .columns import (
    _comment_header_score,
    _error_column_preference,
    _has_malformed_unit_header_tokens,
    _normalise_inferred_header_columns,
    _pick_named_column,
    _q_header_has_unsupported_unit_syntax,
    canonicalize_q_unit,
    has_explicit_q_unit_hint,
    infer_q_unit_from_column,
    q_column_unit_hint,
)
from .headers import (
    FLOAT_PATTERN,
    _NONFINITE_NUMERIC_MARKERS,
    _attach_intensity_arrays,
    _is_numeric_syntax_token,
    _read_text_operator_provenance,
)


def _strip_inline_comment(line: str) -> str:
    in_quotes = False
    index = 0
    while index < len(line):
        char = line[index]
        if char == '"':
            if in_quotes and index + 1 < len(line) and line[index + 1] == '"':
                index += 2
                continue
            in_quotes = not in_quotes
        elif char == "#" and not in_quotes:
            return line[:index]
        index += 1
    return line


def _detect_data_delimiter(data_lines: list[str]) -> str | None:
    if not data_lines:
        return None
    if all("\t" in line for line in data_lines):
        return "\t"
    if all(";" in line and "," not in line for line in data_lines):
        return ";"
    if all("," in line for line in data_lines):
        return ","
    return None


def _tokenize_header_line(line: str, *, delimiter: str | None = None) -> list[str]:
    """Tokenize a header or data line without splitting quoted fields."""

    text = str(line).strip()
    if not text:
        return []
    resolved = delimiter
    if resolved is None:
        if "\t" in text:
            resolved = "\t"
        elif ";" in text and "," not in text:
            resolved = ";"
        elif "," in text:
            resolved = ","
    if resolved is not None:
        if '"' not in text:
            return [field.strip() for field in text.split(resolved)]
        return [field.strip() for field in next(csv.reader([text], delimiter=resolved))]
    if '"' not in text and "'" not in text and "\\" not in text:
        return text.split()
    try:
        return [field.strip() for field in shlex.split(text, posix=True)]
    except ValueError:
        return [
            token[1:-1].strip()
            if len(token) >= 2 and token[0] == '"' and token[-1] == '"'
            else token
            for token in re.findall(r'"[^"]*"|\S+', text)
        ]


def _physical_width_from_data_lines(lines: list[str]) -> int:
    data_strings: list[str] = []
    for line in lines:
        stripped = _strip_inline_comment(line).strip()
        if not stripped or stripped.startswith("#"):
            continue
        data_strings.append(stripped)
    if not data_strings:
        return 0
    delimiter = _detect_data_delimiter(data_strings)
    widths = [len(_tokenize_header_line(text, delimiter=delimiter)) for text in data_strings]
    if len(set(widths)) != 1:
        raise ValueError("data rows have inconsistent physical field widths")
    return widths[0]


def _physical_data_width(lines: list[str]) -> int:
    first_data_index: int | None = None
    first_tokens: list[str] = []
    for index, line in enumerate(lines):
        stripped = _strip_inline_comment(line).strip()
        if not stripped or stripped.startswith("#"):
            continue
        first_data_index = index
        first_tokens = _tokenize_header_line(stripped)
        break
    if first_data_index is None:
        return 0
    first_is_numeric = all(_is_numeric_syntax_token(token) for token in first_tokens)
    data_lines = lines[first_data_index:] if first_is_numeric else lines[first_data_index + 1 :]
    return _physical_width_from_data_lines(data_lines)


def _read_plain_header_tokens(lines: list[str]) -> list[str] | None:
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            continue
        tokens = _tokenize_header_line(stripped)
        if len(tokens) >= 2 and any(
            not _is_numeric_syntax_token(token) for token in tokens
        ):
            return tokens
        return None
    return None


def _read_comment_header_dataframe(lines: list[str]) -> pd.DataFrame | None:
    header_candidates: list[tuple[int, list[str], int]] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            candidate = stripped.lstrip("#").strip()
            if not candidate or ":" in candidate or "=" in candidate:
                continue
            tokens = _tokenize_header_line(candidate)
            if _has_malformed_unit_header_tokens(tokens):
                raise ValueError("malformed Q-unit delimiter in comment header")
            score = _comment_header_score(tokens)
            if (
                len(tokens) >= 2
                and score > 0
                and any(FLOAT_PATTERN.fullmatch(token) is None for token in tokens)
            ):
                header_candidates.append((idx, tokens, score))
            continue
        break

    if not header_candidates:
        return None

    header_idx, header_tokens, _ = max(
        header_candidates,
        key=lambda candidate: (candidate[2], candidate[0]),
    )
    data_lines = lines[header_idx + 1 :]
    if not data_lines:
        return None

    text = "\n".join(data_lines).strip()
    if not text:
        return None

    try:
        raw_data = pd.read_csv(
            StringIO(text),
            sep=r"[,\s;]+",
            engine="python",
            comment="#",
            header=None,
        )
        df = _normalise_inferred_header_columns(
            raw_data,
            header_tokens=header_tokens,
            data_width=_physical_width_from_data_lines(data_lines),
        )
    except ValueError:
        raise
    except Exception:
        return None

    if df.empty or df.shape[1] < 2:
        return None
    return df


def _parse_semicolon_decimal_comma_token(value: str) -> float:
    """Parse one value when semicolon is the field delimiter.

    A comma inside a semicolon-delimited field can be a decimal mark or a
    thousands separator.  We accept only decimal-comma spellings that are
    unambiguous from the token itself; ambiguous three-digit groups fail
    closed instead of being silently split into extra columns.
    """

    token = value.strip().strip('"')
    if not token:
        raise ValueError("empty value in semicolon/decimal-comma profile")
    if token.lower() in {"nan", "+nan", "-nan"}:
        return float("nan")
    if token.lower() in {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
        raise ValueError(f"non-finite value {value!r}")
    if "," not in token:
        try:
            number = float(token)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid numeric value {value!r}") from exc
    else:
        if "." in token or token.count(",") != 1:
            raise ValueError(
                f"ambiguous decimal-comma value {value!r}; use a single decimal comma"
            )
        match = re.fullmatch(r"([-+]?\d+),(\d+)([eE][-+]?\d+)?", token)
        if match is None:
            raise ValueError(f"invalid decimal-comma value {value!r}")
        integer, fraction, exponent = match.groups()
        # ``1,234`` without an exponent is equally plausible as 1.234 or 1234.
        # Zero-leading values (``0,234``) and scientific notation
        # (``1,234e-2``) are unambiguous decimal commas.
        if (
            exponent is None
            and len(fraction) == 3
            and len(integer.lstrip("+-")) <= 3
            and int(integer) != 0
        ):
            raise ValueError(f"ambiguous decimal-comma value {value!r}")
        number = float(f"{integer}.{fraction}{exponent or ''}")
    if np.isinf(number):
        raise ValueError(f"non-finite value {value!r}")
    return number


def _read_semicolon_decimal_comma_dataframe(lines: list[str]) -> pd.DataFrame | None:
    """Read an unambiguous semicolon/decimal-comma table, if present.

    The generic pandas delimiter inference treats both delimiters as field
    separators and can turn ``0,10;100,0`` into four columns.  This parser is
    selected only when the data rows clearly use semicolon as the outer
    delimiter, and validates every data value before returning.
    """

    meaningful: list[tuple[int, str]] = []
    comment_header_tokens: list[str] | None = None
    for index, line in enumerate(lines):
        raw_stripped = line.strip()
        if raw_stripped.startswith("#"):
            candidate = raw_stripped.lstrip("#").strip()
            if ";" in candidate:
                candidate_tokens = [
                    field.strip()
                    for field in next(csv.reader([candidate], delimiter=";"))
                ]
                if (
                    len(candidate_tokens) >= 2
                    and _comment_header_score(candidate_tokens) > 0
                    and any(FLOAT_PATTERN.fullmatch(token) is None for token in candidate_tokens)
                ):
                    comment_header_tokens = candidate_tokens
            continue
        stripped = _strip_inline_comment(line).strip()
        if stripped:
            meaningful.append((index, stripped))
    if not meaningful:
        return None

    first_line = meaningful[0][1]
    if ";" not in first_line:
        return None
    first_tokens = [
        field.strip()
        for field in next(csv.reader([first_line], delimiter=";"))
    ]
    if len(first_tokens) < 2:
        return None

    def is_numeric_token(token: str) -> bool:
        if token.strip().lower() in _NONFINITE_NUMERIC_MARKERS:
            return True
        try:
            _parse_semicolon_decimal_comma_token(token)
        except ValueError:
            return False
        return True

    first_is_numeric = all(is_numeric_token(token) for token in first_tokens)
    header_tokens = comment_header_tokens if first_is_numeric else first_tokens
    data_start = 0 if first_is_numeric else 1
    data_rows = meaningful[data_start:]
    if not data_rows:
        return None

    # A semicolon-only table belongs to the normal parser; this special route
    # is needed only when data rows actually use semicolons and commas.
    if not any(";" in text for _, text in data_rows):
        return None
    if not any("," in text for _, text in data_rows):
        return None

    parsed_rows: list[list[float]] = []
    expected_width: int | None = None
    for _, text in data_rows:
        try:
            fields = next(csv.reader([text], delimiter=";"))
        except csv.Error as exc:
            raise ValueError("cannot parse semicolon/decimal-comma profile") from exc
        if expected_width is None:
            expected_width = len(fields)
        if len(fields) != expected_width or len(fields) < 2:
            raise ValueError("data rows have inconsistent semicolon field widths")
        parsed_rows.append([_parse_semicolon_decimal_comma_token(field) for field in fields])

    if header_tokens is not None and len(header_tokens) != expected_width:
        raise ValueError("header and data widths disagree in semicolon profile")
    frame = pd.DataFrame(
        parsed_rows,
        columns=header_tokens if header_tokens is not None else None,
    )
    # Full-file assertion: the special route must never hand a partially
    # parsed table to the heuristic column selector.
    if frame.empty or frame.shape[1] < 2 or np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("semicolon/decimal-comma profile contains invalid data")
    frame.attrs["saxsabs_semicolon_decimal_comma"] = True
    return frame


def read_external_1d_profile(
    path: str | Path,
    *,
    allow_unidentified_intensity: bool = False,
) -> dict[str, Any]:
    """Read a profile using one text snapshot per call; no state survives the call."""
    profile, _ = _read_profile_with_table(
        path, allow_unidentified_intensity=allow_unidentified_intensity
    )
    return profile


def _read_profile_with_table(
    path: str | Path,
    *,
    allow_unidentified_intensity: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Also retain the selected text table for CLI column overrides.

    XML/HDF5 readers keep their existing specialized paths and return no table.
    Text grammar trials share one buffer, while their ranking and validation
    remain unchanged. A subsequent call always reads the current file again.
    """
    p = Path(path)
    ext = p.suffix.lower()

    # Route to specialized readers based on file extension
    if ext == ".xml":
        if not p.exists():
            raise FileNotFoundError(f"canSAS XML file not found: {p}")
        try:
            return read_cansas1d_xml(p), None
        except (ET.ParseError, OSError, UnicodeError, ValueError) as exc:
            raise ValueError(f"Cannot parse canSAS XML file: {p.name}") from exc
    elif ext in (".h5", ".hdf5", ".hdf", ".nxs"):
        return read_nxcansas_h5(p), None

    text = p.read_text(encoding="utf-8-sig", errors="strict")
    lines = text.splitlines()

    dfs: list[pd.DataFrame] = []
    errs: list[str] = []

    # Detect this grammar before any generic pandas trial: splitting both
    # comma and semicolon would otherwise produce a plausible but wrong Q/I
    # pair and the later heuristic cannot recover the lost decimal marks.
    semicolon_decimal_df = _read_semicolon_decimal_comma_dataframe(lines)
    if semicolon_decimal_df is not None:
        dfs.append(semicolon_decimal_df)
        has_comment_header = False
        plain_header_tokens = None
        physical_data_width = semicolon_decimal_df.shape[1]
    else:
        comment_header_df = _read_comment_header_dataframe(lines)
        has_comment_header = comment_header_df is not None
        plain_header_tokens = _read_plain_header_tokens(lines)
        physical_data_width = _physical_data_width(lines)
        if comment_header_df is not None:
            dfs.append(comment_header_df)

    read_trials: list[dict[str, Any]] = [
        {"sep": None, "engine": "python", "comment": "#"},
        {"sep": r"[,\s;]+", "engine": "python", "comment": "#"},
        {"sep": r"[,\s;]+", "engine": "python", "comment": "#", "header": None},
    ]
    malformed_header_detected = False

    for kw in ([] if semicolon_decimal_df is not None else read_trials):
        try:
            df = pd.read_csv(StringIO(text), **kw)
            if kw.get("header") is None and df is not None and not df.empty:
                position_columns = all(
                    isinstance(column, (int, np.integer)) for column in df.columns
                )
                if position_columns:
                    if has_comment_header or plain_header_tokens is not None:
                        continue
            if df is not None and "header" not in kw:
                header_for_malformed_check = (
                    plain_header_tokens
                    or [str(column) for column in df.columns]
                )
                if _has_malformed_unit_header_tokens(header_for_malformed_check):
                    malformed_header_detected = True
                    continue
                df = _normalise_inferred_header_columns(
                    df,
                    header_tokens=plain_header_tokens,
                    data_width=physical_data_width,
                )
            if df is not None and not df.empty and df.shape[1] >= 2:
                dfs.append(df)
        except ValueError as exc:
            if str(exc).startswith("header has more logical columns"):
                malformed_header_detected = True
            errs.append(str(exc))
        except Exception as exc:
            errs.append(str(exc))

    if malformed_header_detected:
        raise ValueError(f"Malformed Q-unit delimiter in {p.name}")
    if not dfs:
        raise ValueError(f"Cannot parse file: {Path(path).name} ({'; '.join(errs[:2])})")

    best: dict[str, Any] | None = None
    best_table: pd.DataFrame | None = None
    best_rank: tuple[int, int] = (-1, -1)

    for df in dfs:
        numeric_cols: dict[Any, np.ndarray] = {}
        for col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
            cnt = int(np.isfinite(arr).sum())
            if cnt >= 3:
                numeric_cols[col] = arr

        if len(numeric_cols) < 2:
            continue

        cols = list(numeric_cols.keys())

        x_col, x_named = _pick_named_column(
            cols,
            set(),
            exact={"q", "chi", "radial", "2theta", "twotheta", "s", "x"},
            prefixes=("q", "chi", "radial", "twotheta"),
            suffixes=("q",),
        )
        if x_col is None:
            x_col = cols[0]

        i_col, i_named = _pick_named_column(
            cols,
            {x_col},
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
            prefixes=("intensity", "signal", "count", "irel", "iabs", "i"),
            suffixes=("intensity",),
        )
        if i_col is None:
            position_columns = all(
                isinstance(column, (int, np.integer)) for column in df.columns
            )
            if not position_columns and not allow_unidentified_intensity:
                continue
            i_col = next((c for c in cols if c != x_col), None)
        if i_col is None:
            continue

        # Search every source column for an explicit uncertainty label, not
        # only columns with three finite values.  An all-NaN combined-standard
        # column is meaningful: it says the uncertainty budget is unknown and
        # must not be silently replaced by a finite statistical-only column.
        err_col, err_named = _pick_named_column(
            sorted(df.columns, key=_error_column_preference),
            {x_col, i_col},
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

        x = numeric_cols[x_col]
        intensity = numeric_cols[i_col]
        if df.attrs.get("saxsabs_semicolon_decimal_comma") and (
            not np.all(np.isfinite(x)) or not np.all(np.isfinite(intensity))
        ):
            raise ValueError("semicolon/decimal-comma Q and I must be finite in every row")
        mask = np.isfinite(x) & np.isfinite(intensity)
        if int(mask.sum()) < 3:
            continue

        x = x[mask]
        intensity = intensity[mask]

        if err_named and err_col is not None:
            error_values = numeric_cols.get(err_col)
            if error_values is None:
                error_values = pd.to_numeric(df[err_col], errors="coerce").to_numpy(
                    dtype=np.float64, na_value=np.nan
                )
            err = error_values[mask]
            err = np.where(np.isfinite(err), err, np.nan)
        else:
            err = np.full_like(intensity, np.nan, dtype=np.float64)

        order = np.argsort(x)
        x = x[order]
        intensity = intensity[order]
        err = err[order]

        pts = int(x.size)
        semantic_score = int(x_named) * 2 + int(i_named) * 3 + int(err_named)
        rank = (pts, semantic_score)
        if rank > best_rank:
            best_rank = rank
            best_table = df
            best = {
                "x": x,
                "intensity": intensity,
                "uncertainty": err,
                "x_col": str(x_col),
                "x_unit": infer_q_unit_from_column(x_col),
                "x_unit_raw": (
                    q_column_unit_hint(x_col)
                    if infer_q_unit_from_column(x_col) is None
                    else ""
                ),
                "i_col": str(i_col),
                "err_col": str(err_col) if err_named and err_col is not None else "",
            }

    if best is None:
        raise ValueError(f"Cannot identify valid numeric columns in {Path(path).name}")
    if _q_header_has_unsupported_unit_syntax(best["x_col"]):
        raise ValueError(f"Unsupported or malformed Q-unit header in {Path(path).name}")
    best["operator_provenance"] = _read_text_operator_provenance(lines)
    raw_header_q_unit = best["operator_provenance"].get("q_unit", "").strip()
    if raw_header_q_unit:
        header_q_unit = canonicalize_q_unit(raw_header_q_unit)
        if header_q_unit is None:
            raise ValueError(
                f"Unsupported Q unit in header of {Path(path).name}: {raw_header_q_unit!r}"
            )
        if best["x_unit"] is not None and best["x_unit"] != header_q_unit:
            raise ValueError(
                f"Conflicting Q unit metadata in {Path(path).name}: "
                f"column {best['x_col']!r} ({best['x_unit']}) vs header q_unit {raw_header_q_unit!r}"
            )
        if best["x_unit"] is None and (
            not best["x_unit_raw"]
            or not has_explicit_q_unit_hint(best["x_unit_raw"], best["x_col"])
        ):
            best["x_unit"] = header_q_unit
            best["x_unit_raw"] = ""
    intensity = np.asarray(best.pop("intensity"), dtype=np.float64)
    uncertainty = np.asarray(best.pop("uncertainty"), dtype=np.float64)
    return _attach_intensity_arrays(best, intensity, uncertainty), best_table
