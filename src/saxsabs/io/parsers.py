"""Robust parsing of SAXS instrument headers and external 1-D profiles.

This facade re-exports the cohesive internal parser modules under
:mod:`saxsabs.io._parsers`:

1. **Header heterogeneity** (:mod:`saxsabs.io._parsers.headers`) –
   :func:`parse_header_values`, :func:`parse_header_values_with_meta`, and
   :func:`extract_acquisition_timestamp`.
2. **Column & unit inference** (:mod:`saxsabs.io._parsers.columns`) –
   :func:`canonicalize_q_unit`, :func:`q_axis_kind`, and
   :func:`infer_q_unit_from_column`.
3. **1-D text tables** (:mod:`saxsabs.io._parsers.tables`) –
   :func:`read_external_1d_profile`.
4. **Community standard formats** (:mod:`saxsabs.io._parsers.cansas`) –
   :func:`read_cansas1d_xml` and :func:`read_nxcansas_h5`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._parsers.cansas import (
    _CANSAS_NS,
    _decode_h5_text,
    _intensity_unit_semantics,
    _validate_i_dev_units,
    _validate_intensity_unit_records,
    read_cansas1d_xml,
    read_nxcansas_h5,
)
from ._parsers.columns import (
    _SUPERSCRIPT_TRANSLATION,
    _clean_column_name,
    _column_declares_absolute_cm_inv_header,
    _comment_header_score,
    _error_column_preference,
    _has_malformed_unit_header_tokens,
    _intensity_column_score,
    _match_column_score,
    _merge_parenthesized_header_tokens,
    _normalise_inferred_header_columns,
    _normalise_unit_text,
    _pick_named_column,
    _q_column_score,
    _q_header_has_unsupported_unit_syntax,
    _unit_delimiters_are_balanced,
    _unit_token,
    canonicalize_q_unit,
    has_explicit_q_unit_hint,
    infer_q_unit_from_column,
    is_bare_q_length_header,
    q_axis_kind,
    q_column_unit_hint,
)
from ._parsers.headers import (
    COMMA_THOUSANDS_PATTERN,
    FLOAT_PATTERN,
    _ACQ_TIME_KEYS,
    _CALENDAR_OR_CLOCK_HINT,
    _NONFINITE_NUMERIC_MARKERS,
    _NON_TIMESTAMP_SUBSTRINGS,
    _NON_TIMESTAMP_TIME_KEYS,
    _OPERATOR_PROVENANCE_ALIASES,
    _attach_intensity_arrays,
    _is_non_timestamp_key,
    _is_numeric_syntax_token,
    _operator_provenance_key,
    _read_text_operator_provenance,
    _try_parse_datetime,
    extract_acquisition_timestamp,
    extract_float,
    norm_key,
    normalize_transmission,
    parse_header_values,
    parse_header_values_with_meta,
    profile_intensity,
    profile_uncertainty,
)
from ._parsers.tables import (
    _detect_data_delimiter,
    _parse_semicolon_decimal_comma_token,
    _physical_data_width,
    _physical_width_from_data_lines,
    _read_comment_header_dataframe,
    _read_plain_header_tokens,
    _read_profile_with_table,
    _read_semicolon_decimal_comma_dataframe,
    _strip_inline_comment,
    _tokenize_header_line,
    read_external_1d_profile,
)

__all__ = [
    "np",
    "pd",
    "FLOAT_PATTERN",
    "COMMA_THOUSANDS_PATTERN",
    "_NONFINITE_NUMERIC_MARKERS",
    "_SUPERSCRIPT_TRANSLATION",
    "_OPERATOR_PROVENANCE_ALIASES",
    "_CANSAS_NS",
    "_ACQ_TIME_KEYS",
    "_NON_TIMESTAMP_TIME_KEYS",
    "_NON_TIMESTAMP_SUBSTRINGS",
    "_CALENDAR_OR_CLOCK_HINT",
    "profile_intensity",
    "profile_uncertainty",
    "canonicalize_q_unit",
    "has_explicit_q_unit_hint",
    "q_axis_kind",
    "infer_q_unit_from_column",
    "is_bare_q_length_header",
    "q_column_unit_hint",
    "norm_key",
    "extract_float",
    "normalize_transmission",
    "parse_header_values",
    "parse_header_values_with_meta",
    "extract_acquisition_timestamp",
    "read_external_1d_profile",
    "read_cansas1d_xml",
    "read_nxcansas_h5",
    "_is_numeric_syntax_token",
    "_attach_intensity_arrays",
    "_operator_provenance_key",
    "_read_text_operator_provenance",
    "_normalise_unit_text",
    "_unit_token",
    "_unit_delimiters_are_balanced",
    "_q_header_has_unsupported_unit_syntax",
    "_clean_column_name",
    "_error_column_preference",
    "_column_declares_absolute_cm_inv_header",
    "_match_column_score",
    "_q_column_score",
    "_intensity_column_score",
    "_pick_named_column",
    "_comment_header_score",
    "_merge_parenthesized_header_tokens",
    "_has_malformed_unit_header_tokens",
    "_strip_inline_comment",
    "_detect_data_delimiter",
    "_physical_width_from_data_lines",
    "_physical_data_width",
    "_read_plain_header_tokens",
    "_tokenize_header_line",
    "_normalise_inferred_header_columns",
    "_read_comment_header_dataframe",
    "_parse_semicolon_decimal_comma_token",
    "_read_semicolon_decimal_comma_dataframe",
    "_read_profile_with_table",
    "_intensity_unit_semantics",
    "_validate_intensity_unit_records",
    "_validate_i_dev_units",
    "_decode_h5_text",
    "_is_non_timestamp_key",
    "_try_parse_datetime",
]
