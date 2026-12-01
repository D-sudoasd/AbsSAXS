"""Community standard 1-D SAXS readers (canSAS 1D XML and NXcanSAS HDF5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from saxsabs.core.intensity_state import is_cm_inv_intensity_unit
from .columns import _unit_token, canonicalize_q_unit
from .headers import _attach_intensity_arrays, _operator_provenance_key


_CANSAS_NS = "urn:cansas1d:1.1"


def _intensity_unit_semantics(value: object) -> str | None:
    """Return a stable semantic token for an explicit intensity unit."""

    text = str(value or "").strip()
    if not text:
        return None
    if is_cm_inv_intensity_unit(text):
        return "cm^-1"
    token = _unit_token(text)
    return f"unit:{token}" if token else None


def _validate_intensity_unit_records(
    records: list[str],
    *,
    label: str,
) -> tuple[str | None, str]:
    """Validate per-point unit declarations and return semantic/raw units."""

    present = [bool(str(value).strip()) for value in records]
    if any(present) and not all(present):
        raise ValueError(f"canSAS XML contains mixed/missing {label} units")
    semantics = {_intensity_unit_semantics(value) for value in records if str(value).strip()}
    if len(semantics) > 1:
        raise ValueError(f"canSAS XML contains inconsistent {label} units")
    semantic = next(iter(semantics), None)
    raw = next((str(value).strip() for value in records if str(value).strip()), "")
    return semantic, raw


def _validate_i_dev_units(
    i_semantics: str | None,
    i_dev_records: list[str],
    *,
    has_i_dev: bool,
) -> None:
    if not has_i_dev:
        return
    present = [bool(str(value).strip()) for value in i_dev_records]
    if any(present) and not all(present):
        raise ValueError("canSAS XML contains mixed/missing Idev units")
    if not any(present):
        if i_semantics is not None:
            raise ValueError("canSAS XML Idev units are missing while I has units")
        return
    if i_semantics is None:
        raise ValueError("canSAS XML Idev units conflict with missing I units")
    dev_semantics = {
        _intensity_unit_semantics(value)
        for value in i_dev_records
        if str(value).strip()
    }
    if dev_semantics != {i_semantics}:
        raise ValueError("canSAS XML Idev units do not match I units")


def read_cansas1d_xml(path: str | Path) -> dict[str, Any]:
    """Read a canSAS 1D XML file and return a profile dict.

    Returns the same profile dict as :func:`read_external_1d_profile`, with
    ``intensity`` always present and ``i_abs`` or ``i_rel`` only when the
    assessed state matches.
    """
    p = Path(path)
    tree = ET.parse(str(p))
    root = tree.getroot()

    # Handle both namespaced and non-namespaced XML.
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    # Find SASdata -> Idata elements
    q_vals: list[float] = []
    i_vals: list[float] = []
    e_vals: list[float] = []
    i_unit_records: list[str] = []
    i_dev_unit_records: list[str] = []
    has_i_dev = False
    q_unit_records: list[tuple[str, str | None]] = []

    # Scope to the first SASentry / SASdata containing Idata so multi-entry
    # canSAS XML files are never silently interleaved into one profile.
    entry_scope = root.find(f"{ns}SASentry")
    if entry_scope is None:
        entry_scope = root
    idata_elements: list[ET.Element] = []
    sasdata_elements = list(entry_scope.iter(f"{ns}SASdata"))
    if sasdata_elements:
        for sasdata in sasdata_elements:
            points = list(sasdata.iter(f"{ns}Idata"))
            if points:
                idata_elements = points
                break
    else:
        idata_elements = list(entry_scope.iter(f"{ns}Idata"))
    if not idata_elements:
        raise ValueError(f"canSAS XML contains no Idata points: {p.name}")
    for idata in idata_elements:
        q_el = idata.find(f"{ns}Q")
        i_el = idata.find(f"{ns}I")
        if q_el is None or i_el is None:
            raise ValueError(f"canSAS XML Idata point is missing Q or I: {p.name}")
        try:
            q_value = float((q_el.text or "").strip())
            i_value = float((i_el.text or "").strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"canSAS XML contains non-numeric Q or I: {p.name}") from exc
        q_vals.append(q_value)
        i_vals.append(i_value)
        raw_q_unit = str(q_el.attrib.get("unit", "") or "").strip()
        q_unit_records.append((raw_q_unit, canonicalize_q_unit(raw_q_unit)))
        i_unit_records.append(str(i_el.attrib.get("unit", "") or "").strip())
        e_el = idata.find(f"{ns}Idev")
        if e_el is not None:
            has_i_dev = True
            i_dev_unit_records.append(str(e_el.attrib.get("unit", "") or "").strip())
            try:
                e_value = (
                    np.nan
                    if not (e_el.text or "").strip()
                    else float((e_el.text or "").strip())
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"canSAS XML contains non-numeric Idev: {p.name}") from exc
            e_vals.append(e_value)
        else:
            e_vals.append(np.nan)

    if len(q_vals) < 2:
        raise ValueError(f"canSAS XML contains too few data points: {p.name}")
    x = np.asarray(q_vals, dtype=np.float64)
    intensity = np.asarray(i_vals, dtype=np.float64)
    if x.ndim != 1 or intensity.ndim != 1 or x.shape != intensity.shape:
        raise ValueError(f"canSAS XML Q and I must be matching 1-D arrays: {p.name}")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(intensity)):
        raise ValueError(f"canSAS XML Q and I must contain only finite values: {p.name}")
    err = np.asarray(e_vals, dtype=np.float64)
    if err.shape != x.shape:
        raise ValueError(f"canSAS XML Idev shape does not match Q/I: {p.name}")
    if np.any(np.isinf(err)) or np.any(np.isfinite(err) & (err < 0)):
        raise ValueError(
            f"canSAS XML Idev must be NaN or finite and non-negative: {p.name}"
        )

    intensity_semantics, intensity_unit = _validate_intensity_unit_records(
        i_unit_records,
        label="I",
    )
    _validate_i_dev_units(
        intensity_semantics,
        i_dev_unit_records,
        has_i_dev=has_i_dev,
    )

    canonical_by_point = [canonical for _, canonical in q_unit_records]
    if any(not raw for raw, _ in q_unit_records):
        raise ValueError(f"canSAS XML Q unit is required: {p.name}")
    if any(canonical is None for _, canonical in q_unit_records):
        raise ValueError(f"canSAS XML contains unsupported Q unit: {p.name}")
    known_q_units = set(canonical_by_point)
    # Canonically equivalent spellings (1/A and 1/angstrom) are consistent;
    # conflicting canonical units are rejected.
    if len(known_q_units) > 1:
        raise ValueError(f"canSAS XML contains inconsistent Q units: {p.name}")
    q_unit = next(iter(known_q_units))

    operator_provenance: dict[str, str] = {}
    for process in entry_scope.iter(f"{ns}SASprocess"):
        for term in process.iter(f"{ns}term"):
            key = _operator_provenance_key(term.attrib.get("name", ""))
            if key is not None and term.text is not None:
                operator_provenance[key] = term.text.strip()
    order = np.argsort(x)
    return _attach_intensity_arrays(
        {
            "x": x[order],
            "x_col": "Q",
            "x_unit": q_unit,
            "x_unit_raw": "",
            "i_col": "I",
            "err_col": "Idev" if has_i_dev else "",
            "intensity_unit": intensity_unit,
            "operator_provenance": operator_provenance,
        },
        intensity[order],
        err[order],
    )


def _decode_h5_text(value: Any) -> str:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            value = value.item()
        elif value.size == 1:
            value = value.reshape(-1)[0]
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value if value is not None else "")


def read_nxcansas_h5(path: str | Path) -> dict[str, Any]:
    """Read an NXcanSAS HDF5 file and return a profile dict.

    Requires the ``h5py`` package.  Returns the same profile dict as
    :func:`read_external_1d_profile`.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "h5py is required for reading NXcanSAS files. "
            "Install it with:  pip install saxsabs[hdf5]"
        ) from exc

    p = Path(path)
    operator_provenance: dict[str, str] = {}
    with h5py.File(str(p), "r") as f:
        # Walk groups to find the first SASdata containing Q and I datasets.
        q_ds = None
        i_ds = None
        e_ds = None
        e_col_name = ""
        intensity_unit = ""
        i_dev_unit = ""
        q_unit: str | None = None
        q_unit_raw = ""
        q_unit_declared = False
        matched_entry: Any = None
        visited_groups: set[Any] = set()

        def _is_sasentry(group: Any) -> bool:
            cls = _decode_h5_text(group.attrs.get("canSAS_class", "")).strip()
            nx_cls = _decode_h5_text(group.attrs.get("NX_class", "")).strip()
            group_name = group.name.rsplit("/", 1)[-1].lower()
            return cls == "SASentry" or nx_cls == "NXentry" or group_name.startswith("sasentry")

        def _find_sasdata(group: Any, current_entry: Any = None, depth: int = 0) -> bool:
            nonlocal q_ds, i_ds, e_ds, e_col_name, intensity_unit, i_dev_unit
            nonlocal q_unit, q_unit_raw, q_unit_declared, matched_entry
            if depth > 32:
                return False
            group_key = getattr(group, "ref", group.name)
            if group_key in visited_groups:
                return False
            visited_groups.add(group_key)
            entry_scope = group if _is_sasentry(group) else current_entry
            cls = _decode_h5_text(group.attrs.get("canSAS_class", "")).strip()
            if cls == "SASdata" or group.name.rsplit("/", 1)[-1].lower().startswith("sasdata"):
                if (
                    "Q" in group
                    and "I" in group
                    and isinstance(group["Q"], h5py.Dataset)
                    and isinstance(group["I"], h5py.Dataset)
                ):
                    q_ds = group["Q"][()]
                    i_ds = group["I"][()]
                    raw_q_unit = _decode_h5_text(
                        group["Q"].attrs.get("units", group["Q"].attrs.get("unit", ""))
                    )
                    q_unit_declared = bool(raw_q_unit.strip())
                    q_unit = canonicalize_q_unit(raw_q_unit)
                    q_unit_raw = raw_q_unit if q_unit is None else ""
                    raw_unit = _decode_h5_text(
                        group["I"].attrs.get("units", group["I"].attrs.get("unit", ""))
                    )
                    intensity_unit = raw_unit.strip()
                    err_name = _decode_h5_text(
                        group["I"].attrs.get("uncertainties", "")
                    ).strip()
                    if (
                        not err_name
                        or err_name not in group
                        or not isinstance(group[err_name], h5py.Dataset)
                    ):
                        err_name = (
                            "Idev"
                            if "Idev" in group and isinstance(group["Idev"], h5py.Dataset)
                            else ""
                        )
                    if err_name:
                        e_ds = group[err_name][()]
                        e_col_name = err_name
                        raw_i_dev_unit = _decode_h5_text(
                            group[err_name].attrs.get(
                                "units", group[err_name].attrs.get("unit", "")
                            )
                        )
                        i_dev_unit = raw_i_dev_unit.strip()
                    matched_entry = entry_scope
                    return True
            for key in group:
                try:
                    item = group[key]
                except KeyError:
                    continue
                if isinstance(item, h5py.Group):
                    if _find_sasdata(item, entry_scope, depth + 1):
                        return True
            return False

        _find_sasdata(f)

        def _collect_operator_provenance(_name: str, item: Any) -> None:
            if not isinstance(item, h5py.Group):
                return
            cls = _decode_h5_text(item.attrs.get("canSAS_class", "")).strip()
            group_name = item.name.rsplit("/", 1)[-1].lower()
            if cls != "SASprocess" and not group_name.startswith("sasprocess"):
                return
            for dataset_name, dataset in item.items():
                key = _operator_provenance_key(dataset_name)
                if key is None or not isinstance(dataset, h5py.Dataset):
                    continue
                raw = dataset[()]
                if isinstance(raw, np.ndarray) and raw.size == 1:
                    raw = raw.reshape(()).item()
                if isinstance(raw, bytes):
                    value = raw.decode("utf-8", errors="strict")
                else:
                    value = str(raw)
                operator_provenance[key] = value.strip()

        provenance_root = matched_entry if matched_entry is not None else f
        provenance_root.visititems(_collect_operator_provenance)
    if q_ds is None or i_ds is None:
        raise ValueError(f"Cannot find SASdata/Q,I datasets in {p.name}")
    if not q_unit_declared:
        raise ValueError(f"NXcanSAS Q unit is required: {p.name}")
    if q_unit_raw:
        raise ValueError(f"NXcanSAS contains unsupported Q unit: {p.name}")

    x = np.asarray(q_ds, dtype=np.float64)
    intensity = np.asarray(i_ds, dtype=np.float64)
    if x.ndim != 1 or intensity.ndim != 1:
        raise ValueError(f"NXcanSAS Q and I must be 1-D arrays in {p.name}")
    if x.shape != intensity.shape:
        raise ValueError(
            f"NXcanSAS dataset length mismatch in {p.name}: "
            f"Q has {x.size} points, I has {intensity.size}"
        )
    if x.size < 2:
        raise ValueError(f"NXcanSAS contains too few data points: {p.name}")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(intensity)):
        raise ValueError(f"NXcanSAS Q and I must contain only finite values: {p.name}")
    err = (
        np.asarray(e_ds, dtype=np.float64)
        if e_ds is not None
        else np.full_like(x, np.nan)
    )

    if err.shape != x.shape:
        raise ValueError(
            f"NXcanSAS dataset length mismatch in {p.name}: "
            f"Q has {x.size} points, Idev has {err.size}"
        )
    if np.any(np.isinf(err)) or np.any(np.isfinite(err) & (err < 0)):
        raise ValueError(
            f"NXcanSAS Idev must be NaN or finite and non-negative in {p.name}"
        )
    intensity_semantics = _intensity_unit_semantics(intensity_unit)
    if e_ds is not None:
        if i_dev_unit:
            if (
                intensity_semantics is None
                or _intensity_unit_semantics(i_dev_unit) != intensity_semantics
            ):
                raise ValueError(f"NXcanSAS Idev units do not match I units in {p.name}")
        elif intensity_semantics is not None:
            raise ValueError(f"NXcanSAS Idev unit is missing while I has units in {p.name}")

    order = np.argsort(x)
    return _attach_intensity_arrays(
        {
            "x": x[order],
            "x_col": "Q",
            "x_unit": q_unit,
            "x_unit_raw": q_unit_raw,
            "i_col": "I",
            "err_col": e_col_name if e_ds is not None else "",
            "intensity_unit": intensity_unit,
            "operator_provenance": operator_provenance,
        },
        intensity[order],
        err[order],
    )
