"""Reference (BG / Dark) library building and best-match selection for batch workflows.

Extracted from the legacy GUI to provide a pure, testable implementation
that can be used by both the Workbench and future CLI batch tools.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from saxsabs.core._validation import is_bool_like
from saxsabs.io.detector_images import load_detector_image


NO_USABLE_REFERENCE_SCORE = 1e9
DEFAULT_MAX_SCORE_THRESHOLD = 0.5
DEFAULT_MIN_MATCHED_FIELDS = 2


@dataclass(frozen=True)
class ReferenceEntry:
    """Normalized entry in a BG or Dark reference library."""

    path: str
    shape: tuple[int, int] | tuple[int, int, int] | None
    exp: float | None
    mon: float | None
    trans: float | None
    mtime: float | None  # unix timestamp seconds


def _relative_diff(a: Any, b: Any) -> float | None:
    """Relative absolute difference, safe for None / non-finite values."""
    if a is None or b is None or is_bool_like(a) or is_bool_like(b):
        return None
    try:
        fa = float(a)
        fb = float(b)
    except Exception:
        return None
    if not (np.isfinite(fa) and np.isfinite(fb)):
        return None
    den = max(abs(fa), 1e-12)
    return abs(fa - fb) / den


def _positive_finite_float(value: Any) -> float | None:
    if is_bool_like(value):
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if not np.isfinite(out) or out <= 0:
        return None
    return out


def _finite_timestamp(value: Any) -> float | None:
    if value is None or is_bool_like(value):
        return None
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def _matched_scientific_fields(
    sample_meta: dict[str, Any],
    ref_meta: dict[str, Any],
    kind: str = "bg",
    *,
    blank_transmission_mode: bool = False,
) -> list[str]:
    """Return sample/ref header fields that are positive finite in both records.

    File modification time is intentionally excluded here. It is useful as a
    tie-breaker in the score, but it is not enough scientific evidence to
    auto-select a BG/Dark reference when headers are missing.
    """
    matched = []
    for field in ("exp", "mon"):
        if (
            _positive_finite_float(sample_meta.get(field)) is not None
            and _positive_finite_float(ref_meta.get(field)) is not None
        ):
            matched.append(field)
    if kind == "bg":
        ref_t = _positive_finite_float(ref_meta.get("trans"))
        if blank_transmission_mode:
            if ref_t is not None:
                matched.append("trans")
        elif _positive_finite_float(sample_meta.get("trans")) is not None and ref_t is not None:
            matched.append("trans")
    return matched


def build_reference_library(
    paths: list[str | Path] | None,
    *,
    parse_header_fn: Callable[[str | Path, dict | None], tuple[float | None, float | None, float | None]] | None = None,
    open_image_fn: Callable[[str | Path], Any] | None = None,
    return_rejections: bool = False,
    header_only: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a list of reference metadata dicts from candidate BG/Dark files.

    This function performs I/O (fabio open + header parsing). It is intentionally
    kept here (rather than pure) because the GUI already depends on fabio for the
    whole batch path. The scoring functions below are pure.

    Parameters
    ----------
    paths
        List of file paths to consider as references.
    parse_header_fn
        Callable(path, header_dict) -> (exp, mon, trans). If None, a no-op that
        returns (None, None, None) is used (caller can enrich later).
    open_image_fn
        Callable(path) -> object with .data and optional .header. Defaults to
        a lazy import of fabio.
    header_only
        When ``True`` and ``open_image_fn`` is ``None``, read TIFF IFD shape/tags
        via ``tifffile`` when available without copying pixel buffers.

    Returns
    -------
    List of dicts with keys: path, shape, exp, mon, trans, mtime (suitable for
    reference_score / select_best_reference).
    """
    if not paths:
        return ([], []) if return_rejections else []

    unique_paths = list(dict.fromkeys(str(p) for p in paths if p))

    if parse_header_fn is None:
        def parse_header_fn(p, header_dict=None):  # type: ignore
            return None, None, None

    refs: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for p in unique_paths:
        try:
            shape: tuple[int, ...] | None = None
            header: dict[str, Any] = {}
            path_obj = Path(p)
            if header_only and open_image_fn is None and path_obj.suffix.lower() in {".tif", ".tiff"}:
                try:
                    import tifffile
                except ImportError:
                    loaded = load_detector_image(p, dtype=None, open_image_fn=open_image_fn)
                    shape = tuple(np.asarray(loaded.data).shape)
                    header = loaded.header
                else:
                    with tifffile.TiffFile(str(path_obj)) as tif:
                        page = tif.pages[0]
                        shape = tuple(int(dim) for dim in page.shape)
                        desc_tag = page.tags.get("ImageDescription")
                        if desc_tag is not None:
                            header["ImageDescription"] = str(desc_tag.value)
                        dt_tag = page.tags.get("DateTime")
                        if dt_tag is not None:
                            header["DateTime"] = str(dt_tag.value)
            else:
                loaded = load_detector_image(p, dtype=None, open_image_fn=open_image_fn)
                shape = tuple(np.asarray(loaded.data).shape)
                header = loaded.header
            exp, mon, trans = parse_header_fn(p, header_dict=header)
            mtime = path_obj.stat().st_mtime if path_obj.exists() else None
            refs.append(
                {
                    "path": str(p),
                    "shape": shape,
                    "exp": exp,
                    "mon": mon,
                    "trans": trans,
                    "mtime": mtime,
                }
            )
        except Exception:
            rejected.append(
                {
                    "path": str(p),
                    "reason": "unreadable_reference",
                }
            )
            continue
    return (refs, rejected) if return_rejections else refs


def reference_score(
    sample_meta: dict[str, Any],
    ref_meta: dict[str, Any],
    kind: str = "bg",
    *,
    blank_transmission_mode: bool = False,
) -> float:
    """Compute a scalar similarity score (lower = better match).

    The scoring logic is:
    - exposure time (weight 1.0)
    - monitor counts (weight 0.8)
    - transmission (only for kind=="bg", weight 1.5): compares ``|T_bg - 1.0|``
      when ``blank_transmission_mode=True`` (NIST blank convention), or
      ``|T_sample - T_bg|`` otherwise
    - file mtime proximity (decaying, max penalty 1.5)

    Returns 1e9 when no usable fields are present (worst possible score).
    """
    score = 0.0
    used = 0.0

    se, re = sample_meta.get("exp"), ref_meta.get("exp")
    sm, rm = sample_meta.get("mon"), ref_meta.get("mon")
    st, rt = sample_meta.get("trans"), ref_meta.get("trans")
    stime, rtime = sample_meta.get("mtime"), ref_meta.get("mtime")

    se_v, re_v = _positive_finite_float(se), _positive_finite_float(re)
    if se_v is not None and re_v is not None:
        d = _relative_diff(se_v, re_v)
        if d is not None:
            score += d * 1.0
            used += 1.0

    sm_v, rm_v = _positive_finite_float(sm), _positive_finite_float(rm)
    if sm_v is not None and rm_v is not None:
        d = _relative_diff(sm_v, rm_v)
        if d is not None:
            score += d * 0.8
            used += 0.8

    st_v, rt_v = _positive_finite_float(st), _positive_finite_float(rt)
    if kind == "bg" and rt_v is not None:
        if blank_transmission_mode:
            score += abs(rt_v - 1.0) * 1.5
            used += 1.5
        elif st_v is not None:
            score += abs(st_v - rt_v) * 1.5
            used += 1.5

    st_time = _finite_timestamp(stime)
    rt_time = _finite_timestamp(rtime)
    if st_time is not None and rt_time is not None:
        dt_h = abs(st_time - rt_time) / 3600.0
        if math.isfinite(dt_h):
            score += min(dt_h / 24.0, 3.0) * 0.5
            used += 0.5

    if used == 0:
        return NO_USABLE_REFERENCE_SCORE
    return score / used


def _normalized_shape(shape: Any) -> tuple[int, ...] | None:
    if shape is None:
        return None
    if isinstance(shape, (tuple, list)):
        try:
            return tuple(int(dim) for dim in shape)
        except (TypeError, ValueError):
            return None
    return None


def score_reference_candidate(
    sample_meta: dict[str, Any],
    ref_meta: dict[str, Any],
    kind: str = "bg",
    *,
    max_score_threshold: float | None = DEFAULT_MAX_SCORE_THRESHOLD,
    require_same_shape: bool = True,
    min_matched_fields: int = DEFAULT_MIN_MATCHED_FIELDS,
    blank_transmission_mode: bool = False,
) -> dict[str, Any]:
    """Score and validate one reference candidate.

    The returned dictionary is deliberately plain so GUI dry-check/report code
    can preserve rejection reasons without depending on implementation classes.
    """
    score = reference_score(
        sample_meta,
        ref_meta,
        kind=kind,
        blank_transmission_mode=blank_transmission_mode,
    )
    matched_fields = _matched_scientific_fields(
        sample_meta,
        ref_meta,
        kind=kind,
        blank_transmission_mode=blank_transmission_mode,
    )
    reasons: list[str] = []

    sample_shape = sample_meta.get("shape")
    ref_shape = ref_meta.get("shape")
    norm_sample_shape = _normalized_shape(sample_shape)
    norm_ref_shape = _normalized_shape(ref_shape)
    if require_same_shape and sample_shape is not None and (
        norm_sample_shape is None or norm_ref_shape != norm_sample_shape
    ):
        reasons.append("shape_mismatch")

    if len(matched_fields) < int(min_matched_fields):
        reasons.append("insufficient_matched_fields")

    if not np.isfinite(score) or score >= NO_USABLE_REFERENCE_SCORE:
        reasons.append("no_usable_score")
    elif max_score_threshold is not None and score > float(max_score_threshold):
        reasons.append("score_above_threshold")

    return {
        "path": str(ref_meta.get("path", "")),
        "score": score,
        "matched_fields": matched_fields,
        "matched_field_count": len(matched_fields),
        "required_matched_fields": int(min_matched_fields),
        "sample_shape": sample_shape,
        "ref_shape": ref_shape,
        "reasons": reasons,
        "accepted": not reasons,
        "reference": ref_meta,
    }


def select_best_reference(
    sample_meta: dict[str, Any],
    refs: list[dict[str, Any]],
    kind: str = "bg",
    *,
    max_score_threshold: float | None = DEFAULT_MAX_SCORE_THRESHOLD,
    require_same_shape: bool = True,
    min_matched_fields: int = DEFAULT_MIN_MATCHED_FIELDS,
    return_rejections: bool = False,
    prefer_same_session: bool = False,
    blank_transmission_mode: bool = False,
) -> tuple[dict[str, Any] | None, float | None] | tuple[
    dict[str, Any] | None,
    float | None,
    list[dict[str, Any]],
]:
    """Return (best_ref_dict, best_score) or (None, None) if no candidates."""
    if not refs:
        return (None, None, []) if return_rejections else (None, None)

    sample_group = sample_meta.get("group_id") if prefer_same_session else None
    scored: list[tuple[int, float, dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    for ref_meta in refs:
        candidate = score_reference_candidate(
            sample_meta,
            ref_meta,
            kind=kind,
            max_score_threshold=max_score_threshold,
            require_same_shape=require_same_shape,
            min_matched_fields=min_matched_fields,
            blank_transmission_mode=blank_transmission_mode,
        )
        if candidate["accepted"]:
            session_rank = (
                0 if (sample_group is not None and ref_meta.get("group_id") == sample_group) else 1
            )
            scored.append((session_rank, candidate["score"], ref_meta))
        else:
            candidate.pop("reference", None)
            rejected.append(candidate)

    if not scored:
        return (None, None, rejected) if return_rejections else (None, None)

    scored.sort(key=lambda x: (x[0], x[1]))
    _, best_score, best_ref = scored[0]
    return (best_ref, best_score, rejected) if return_rejections else (best_ref, best_score)
