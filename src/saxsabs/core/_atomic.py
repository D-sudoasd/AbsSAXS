"""Atomic file publication helpers with fsync and temporary-file cleanup."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np


def json_safe(value: Any) -> Any:
    """Recursively convert NumPy/Path/non-finite float values into strict JSON primitives."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_write_bytes(
    target: str | Path,
    data: bytes,
    *,
    overwrite: bool = True,
    exist_error_message: str | None = None,
) -> Path:
    """Atomically write ``data`` to ``target`` with ``fsync`` and temp cleanup.

    When ``overwrite=True`` (default), publishes via :func:`os.replace`.
    When ``overwrite=False``, refuses to overwrite an existing file and
    publishes via :func:`os.link` so concurrent writers cannot clobber one
    another.
    """
    dest = Path(target)
    err_msg = exist_error_message or f"refusing to overwrite existing file: {dest}"
    if not overwrite and dest.exists():
        raise FileExistsError(err_msg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, dest)
        else:
            try:
                os.link(temporary, dest)
            except FileExistsError as exc:
                raise FileExistsError(err_msg) from exc
    finally:
        temporary.unlink(missing_ok=True)
    return dest


def atomic_write_text(
    target: str | Path,
    text: str,
    *,
    overwrite: bool = True,
    encoding: str = "utf-8",
    newline: str = "\n",
    exist_error_message: str | None = None,
) -> Path:
    """Atomically write text using normalized line endings and ``fsync``."""
    payload = text if newline == "\n" else text.replace("\n", newline)
    return atomic_write_bytes(
        target,
        payload.encode(encoding),
        overwrite=overwrite,
        exist_error_message=exist_error_message,
    )


def atomic_write_json(
    target: str | Path,
    payload: Any,
    *,
    overwrite: bool = True,
    indent: int = 2,
    ensure_ascii: bool = False,
    allow_nan: bool = False,
    sort_keys: bool = False,
    exist_error_message: str | None = None,
) -> Path:
    """Serialize ``payload`` as strict JSON (with trailing newline) and write atomically."""
    serialized = (
        json.dumps(
            payload,
            indent=indent,
            ensure_ascii=ensure_ascii,
            allow_nan=allow_nan,
            sort_keys=sort_keys,
        )
        + "\n"
    )
    return atomic_write_text(
        target,
        serialized,
        overwrite=overwrite,
        exist_error_message=exist_error_message,
    )
